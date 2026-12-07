"""Benchmark: run the labelled dataset through the real Gemini pipeline and measure it.

For every case it runs the same two steps as POST /api/screen (extract, then score),
and records the score, shortlist decision, latency and token usage. It then reports:

- shortlist accuracy, precision and recall against the human labels
- score-in-expected-range rate and mean absolute error vs. the range midpoint
- Spearman rank correlation between expected and actual scores (ranking quality)
- latency (mean / median / p95) and cost per resume from real token counts
- run-to-run score variation when --repeat > 1

Usage (needs GEMINI_API_KEY in .env):
    python evaluation/run_eval.py                 # one pass, raw JSON saved to evaluation/results/
    python evaluation/run_eval.py --repeat 2      # two passes, adds run-to-run variation
"""

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import settings  # noqa: E402
from app.extraction.extractor import ResumeExtractor  # noqa: E402
from app.llm import LLMError, LLMQuotaError  # noqa: E402
from app.scoring.scorer import ResumeScorer  # noqa: E402

# Paid-tier list price for gemini-3.5-flash-lite (USD per 1M tokens), from
# https://ai.google.dev/gemini-api/docs/pricing, checked 2026-12-07. Output includes thinking tokens.
# On the free tier the actual charge is $0; these give the equivalent paid cost.
PRICE_INPUT_PER_M = 0.30
PRICE_OUTPUT_PER_M = 2.50


def run_case(case: Dict[str, Any]) -> Dict[str, Any]:
    extractor, scorer = ResumeExtractor(), ResumeScorer()
    start = time.perf_counter()
    resume = extractor.extract(case["resume_text"])
    result = scorer.score(resume, case["job_description"])
    latency = time.perf_counter() - start

    calls = [r for r in (extractor.last_result, scorer.last_result) if r is not None]
    tokens_in = sum(r.input_tokens for r in calls)
    tokens_out = sum(r.output_tokens for r in calls)
    lo, hi = case["expected_score_range"]
    return {
        "id": case["id"],
        "title": case["title"],
        "expected_range": [lo, hi],
        "expected_shortlist": case["expected_shortlist"],
        "score": result.match_score,
        "verdict": result.verdict,
        "shortlisted": result.is_shortlisted,
        "shortlist_correct": result.is_shortlisted == case["expected_shortlist"],
        "in_range": lo <= result.match_score <= hi,
        "abs_error_vs_midpoint": round(abs(result.match_score - (lo + hi) / 2), 2),
        "latency_s": round(latency, 2),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": tokens_in * PRICE_INPUT_PER_M / 1e6 + tokens_out * PRICE_OUTPUT_PER_M / 1e6,
        "matched_skills": result.matched_skills,
        "missing_skills": result.missing_skills,
        "justification": result.justification,
        "error": None,
    }


def run_case_with_quota_wait(case: Dict[str, Any]) -> Dict[str, Any]:
    """Free-tier rate limits are per minute: on a 429, wait once and try again."""
    for attempt in (1, 2):
        try:
            return run_case(case)
        except LLMQuotaError as e:
            if attempt == 2:
                return {"id": case["id"], "title": case["title"], "error": str(e)}
            print("      rate limited, waiting 60s ...")
            time.sleep(60)
        except (LLMError, ValueError) as e:
            return {"id": case["id"], "title": case["title"], "error": f"{type(e).__name__}: {e}"}
    raise AssertionError("unreachable")


def spearman(xs: List[float], ys: List[float]) -> Optional[float]:
    """Spearman rank correlation with average ranks for ties (no SciPy dependency)."""
    def ranks(values: List[float]) -> List[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        r = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r

    if len(xs) < 3:
        return None
    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    var = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return cov / var if var else None


def summarise(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in results if not r.get("error")]
    n = len(ok)
    if n == 0:
        return {"cases_ok": 0, "cases_failed": len(results)}
    tp = sum(r["shortlisted"] and r["expected_shortlist"] for r in ok)
    fp = sum(r["shortlisted"] and not r["expected_shortlist"] for r in ok)
    fn = sum(not r["shortlisted"] and r["expected_shortlist"] for r in ok)
    latencies = sorted(r["latency_s"] for r in ok)
    return {
        "cases_ok": n,
        "cases_failed": len(results) - n,
        "shortlist_accuracy": sum(r["shortlist_correct"] for r in ok) / n,
        "shortlist_precision": tp / (tp + fp) if tp + fp else None,
        "shortlist_recall": tp / (tp + fn) if tp + fn else None,
        "false_shortlists": fp,
        "missed_shortlists": fn,
        "score_in_range_rate": sum(r["in_range"] for r in ok) / n,
        "mae_vs_midpoint": statistics.mean(r["abs_error_vs_midpoint"] for r in ok),
        "spearman_expected_vs_actual": spearman(
            [sum(r["expected_range"]) / 2 for r in ok], [r["score"] for r in ok]
        ),
        "latency_mean_s": statistics.mean(latencies),
        "latency_median_s": statistics.median(latencies),
        "latency_p95_s": latencies[min(n - 1, int(round(0.95 * (n - 1))))],
        "tokens_in_mean": statistics.mean(r["tokens_in"] for r in ok),
        "tokens_out_mean": statistics.mean(r["tokens_out"] for r in ok),
        "cost_per_resume_usd": statistics.mean(r["cost_usd"] for r in ok),
    }


def run_variation(passes: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
    """How much the same case's score moves between passes (temperature is 0)."""
    by_id: Dict[str, List[float]] = {}
    for results in passes:
        for r in results:
            if not r.get("error"):
                by_id.setdefault(r["id"], []).append(r["score"])
    spreads = [max(s) - min(s) for s in by_id.values() if len(s) == len(passes)]
    decisions: Dict[str, set] = {}
    for results in passes:
        for r in results:
            if not r.get("error"):
                decisions.setdefault(r["id"], set()).add(r["shortlisted"])
    return {
        "cases_compared": len(spreads),
        "identical_scores": sum(s == 0 for s in spreads),
        "max_score_spread": max(spreads) if spreads else None,
        "mean_score_spread": statistics.mean(spreads) if spreads else None,
        "shortlist_decision_flips": sum(len(d) > 1 for d in decisions.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the resume screener against labelled cases.")
    parser.add_argument("--dataset", default="evaluation/dataset.json")
    parser.add_argument("--repeat", type=int, default=1, help="number of full passes (variation needs 2+)")
    parser.add_argument("--delay", type=float, default=4.0, help="seconds between cases (free-tier rate limits)")
    parser.add_argument("--limit", type=int, default=0, help="only run the first N cases (0 = all)")
    parser.add_argument("--out-dir", default="evaluation/results")
    args = parser.parse_args()

    with open(args.dataset, encoding="utf-8") as f:
        dataset = json.load(f)
    if args.limit:
        dataset = dataset[: args.limit]

    print(f"Model: {settings.gemini_model} | cases: {len(dataset)} | passes: {args.repeat}\n")
    passes: List[List[Dict[str, Any]]] = []
    for p in range(1, args.repeat + 1):
        results = []
        for i, case in enumerate(dataset, start=1):
            r = run_case_with_quota_wait(case)
            results.append(r)
            if r.get("error"):
                print(f"[pass {p}] {i:>2}/{len(dataset)} ERROR {case['id']}: {r['error']}")
            else:
                mark = "ok " if r["shortlist_correct"] else "BAD"
                print(f"[pass {p}] {i:>2}/{len(dataset)} {mark} {r['score']:>4} (exp {r['expected_range'][0]}-{r['expected_range'][1]}) "
                      f"{r['latency_s']:>5}s  {case['id']}")
            time.sleep(args.delay)
        passes.append(results)

    report = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": settings.gemini_model,
        "dataset": args.dataset,
        "cases": len(dataset),
        "pricing_usd_per_million": {"input": PRICE_INPUT_PER_M, "output": PRICE_OUTPUT_PER_M},
        "passes": [{"summary": summarise(r), "results": r} for r in passes],
        "run_to_run": run_variation(passes) if len(passes) > 1 else None,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    path = os.path.join(args.out_dir, f"{stamp}_{settings.gemini_model}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    for i, p in enumerate(report["passes"], start=1):
        print(f"\nPass {i} summary:")
        for k, v in p["summary"].items():
            print(f"  {k:<28} {round(v, 4) if isinstance(v, float) else v}")
    if report["run_to_run"]:
        print("\nRun-to-run variation:")
        for k, v in report["run_to_run"].items():
            print(f"  {k:<28} {round(v, 4) if isinstance(v, float) else v}")
    print(f"\nRaw results saved to {path}")


if __name__ == "__main__":
    main()

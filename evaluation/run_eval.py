"""Benchmark Evaluation Runner.

Runs the evaluation dataset (7 diverse resume + JD pairs) through the screening pipeline,
compares LLM predictions against expected human verdicts, and outputs performance metrics.
"""

import json
import os
import sys
import argparse
from typing import Dict, Any, List

# Allow `python evaluation/run_eval.py` from the repo root without PYTHONPATH.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import settings  # noqa: E402
from app.extraction.extractor import ResumeExtractor
from app.scoring.scorer import ResumeScorer
from app.models.resume import StructuredResume
from app.models.scoring import ScoringResult


def run_single_eval(case: Dict[str, Any], extractor: ResumeExtractor, scorer: ResumeScorer) -> Dict[str, Any]:
    """Runs a single test case through extraction and scoring."""
    resume_text = case["resume_text"]
    job_desc = case["job_description"]

    # 1. Structured extraction
    structured_resume = extractor.extract(resume_text)

    # 2. Fit scoring
    scoring_result = scorer.score(structured_resume, job_desc)

    # 3. Metrics comparison
    exp_min, exp_max = case["expected_score_range"]
    score_in_range = exp_min <= scoring_result.match_score <= exp_max
    shortlist_match = scoring_result.is_shortlisted == case["expected_shortlist"]
    midpoint = (exp_min + exp_max) / 2.0
    score_error = abs(scoring_result.match_score - midpoint)

    return {
        "id": case["id"],
        "title": case["title"],
        "expected_score_range": f"{exp_min}-{exp_max}",
        "actual_score": scoring_result.match_score,
        "score_in_range": score_in_range,
        "expected_shortlist": case["expected_shortlist"],
        "actual_shortlist": scoring_result.is_shortlisted,
        "shortlist_match": shortlist_match,
        "expected_verdict": case["expected_verdict"],
        "actual_verdict": scoring_result.verdict,
        "score_error": score_error,
        "matched_skills": scoring_result.matched_skills,
        "missing_skills": scoring_result.missing_skills,
        "justification": scoring_result.justification,
    }


def main():
    parser = argparse.ArgumentParser(description="Run Smart Resume Screener Benchmark Evaluation")
    parser.add_argument("--dataset", default="evaluation/dataset.json", help="Path to evaluation dataset")
    parser.add_argument("--output-md", default="evaluation/eval_results.md", help="Path to save markdown results")
    args = parser.parse_args()

    if not os.path.exists(args.dataset):
        print(f"Error: Dataset not found at {args.dataset}")
        sys.exit(1)

    with open(args.dataset, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"\n=======================================================")
    print(f"  Smart Resume Screener - Benchmark Evaluation Suite  ")
    print(f"  Total Test Cases: {len(dataset)}")
    print(f"  Provider: {settings.llm_provider}")
    print(f"=======================================================\n")

    extractor = ResumeExtractor()
    scorer = ResumeScorer()

    results: List[Dict[str, Any]] = []
    correct_shortlist_count = 0
    in_range_score_count = 0
    total_error = 0.0

    for i, case in enumerate(dataset, start=1):
        print(f"[{i}/{len(dataset)}] Evaluating: {case['title']}...")
        try:
            res = run_single_eval(case, extractor, scorer)
            results.append(res)
            if res["shortlist_match"]:
                correct_shortlist_count += 1
            if res["score_in_range"]:
                in_range_score_count += 1
            total_error += res["score_error"]

            status_icon = "✓ PASS" if res["shortlist_match"] else "✗ FAIL"
            print(f"      {status_icon} | Pred: {res['actual_score']}/10 ({res['actual_verdict']}) | Exp: {res['expected_score_range']} | Shortlist Match: {res['shortlist_match']}")
        except Exception as e:
            print(f"      ✗ ERROR: {e}")

    total_cases = len(results)
    if total_cases == 0:
        print("\nNo evaluations completed successfully.")
        return

    accuracy = (correct_shortlist_count / total_cases) * 100
    score_accuracy = (in_range_score_count / total_cases) * 100
    mae = total_error / total_cases

    print("\n" + "=" * 65)
    print("                 EVALUATION SUMMARY")
    print("=" * 65)
    print(f" Total Evaluated Cases     : {total_cases}")
    print(f" Shortlist Decision Match  : {correct_shortlist_count}/{total_cases} ({accuracy:.1f}%)")
    print(f" Score In Expected Range   : {in_range_score_count}/{total_cases} ({score_accuracy:.1f}%)")
    print(f" Mean Absolute Error (MAE) : {mae:.2f} points (1-10 scale)")
    print("=" * 65)

    # Generate Markdown Table for README
    md_lines = [
        "# Benchmark Evaluation Results\n",
        f"**Date:** System Benchmark",
        f"**LLM Provider:** `{settings.llm_provider}`",
        f"**Decision Accuracy:** `{accuracy:.1f}%` ({correct_shortlist_count}/{total_cases} matches)",
        f"**Score MAE:** `{mae:.2f}` points\n",
        "| # | Test Scenario | Exp. Score | Act. Score | Exp. Shortlist | Act. Shortlist | Decision Match | Matched Skills | Missing Skills |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for idx, r in enumerate(results, start=1):
        match_str = "✅ Match" if r["shortlist_match"] else "❌ Mismatch"
        matched = ", ".join(r["matched_skills"][:3]) or "None"
        missing = ", ".join(r["missing_skills"][:3]) or "None"
        md_lines.append(
            f"| {idx} | {r['title']} | {r['expected_score_range']} | **{r['actual_score']}** | {r['expected_shortlist']} | {r['actual_shortlist']} | {match_str} | {matched} | {missing} |"
        )

    md_content = "\n".join(md_lines)
    with open(args.output_md, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"\nSaved detailed evaluation markdown to: {args.output_md}\n")


if __name__ == "__main__":
    main()

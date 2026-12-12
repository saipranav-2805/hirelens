# HireLens

**Explainable AI resume screening.** Give it a resume (PDF or text) and a job description. It returns a 1–10 fit score, a shortlist decision, which requirements the candidate meets and misses, and a plain-English reason for the score. Blind mode removes the candidate's name and contact details before the AI sees anything.

[![CI](https://github.com/saipranav-2805/hirelens/actions/workflows/ci.yml/badge.svg)](https://github.com/saipranav-2805/hirelens/actions/workflows/ci.yml)

**Live demo:** https://smart-resume-screener-1-363b.onrender.com
(free hosting: the first request after a quiet period takes about a minute while the server wakes up)

![HireLens result: score, shortlist decision, justification, matched and missing skills](docs/images/result.png)

## Measured results

Benchmarked on 25 labelled resume and job-description pairs, each run twice with `gemini-3.5-flash-lite` ([full method, per-case table and limitations](docs/benchmarks.md)):

| | |
|---|---|
| Correct shortlist decisions | **25 / 25** in both passes (precision 100%, recall 100%) |
| Ranking agreement with expected order (Spearman ρ) | **0.89** |
| Time per resume | **2.5 s** median, 5.4 s p95 |
| Cost per resume (Gemini paid-tier prices) | **$0.0017** (about $1.70 per 1,000) |
| Same input twice | 24 / 25 identical scores, 0 decisions changed |

The first benchmark run found a real bias: an overqualified senior engineer was rejected for "retention risk". I changed the scoring prompt, added a test for the rule, and reran the benchmark. The [before and after](docs/benchmarks.md#prompt-fix-overqualification-before--after) shows the fix and its side effects. The data is small and synthetic, and the labels are mine rather than a recruiter's, which the benchmark doc states up front.

## How it works

```
Resume (PDF / text)
   │
   ├─ PDF text extraction ......... pdfplumber, pypdf fallback
   ├─ Blind mode (on in the UI) ... regex redaction of name, email, phone, location, links
   │
   ▼
Gemini call 1: extraction ......... resume → validated JSON (skills, experience, education)
   │                                 schema-enforced output, "never invent a field" prompt
   ▼
Gemini call 2: scoring ............ structured resume + job description → score,
   │                                 matched / missing skills, justification (rubric prompt)
   ▼
Post-processing in code ........... clamp score, recompute shortlist and verdict from the
                                    threshold, re-attach the real name after blind scoring
```

## AI engineering decisions

- **Structured output, not free text.** Both Gemini calls use a Pydantic schema as `response_schema`, so the API returns validated objects. A malformed response is a clear 502 error, never a crash or a half-filled result.
- **The model doesn't make the final decision.** Gemini gives the score. The shortlist flag and the verdict are recomputed in code from that score and the configured threshold, so they can never contradict each other.
- **Rubric-anchored scoring.** The prompt defines what each score band means and how to treat seniority gaps. It also forbids penalising overqualification or guessing at candidates' motives, a rule the benchmark showed was needed.
- **No made-up data.** The extraction prompt requires null or empty values for anything missing. Contact details the model leaves empty are filled in by deterministic regex, never by the model guessing.
- **Blind mode that is tested.** A unit test captures the exact text sent to Gemini and asserts that the name, email, phone and links are absent.
- **Failures are explained.** Gemini errors map to specific responses: bad or missing key (503), rate limit (429), timeout (504), overloaded (retried twice with backoff, then 503). Each carries a message the UI shows.
- **Measured, not claimed.** `evaluation/run_eval.py` reports accuracy, precision and recall, ranking correlation, latency percentiles, token usage, cost and run-to-run variation, and saves the raw output.

## Tech stack

| Area | Choice |
|---|---|
| AI model | Google Gemini (`gemini-3.5-flash-lite`) via `google-genai`, temperature 0 |
| Backend | Python 3.11, FastAPI, Pydantic v2 |
| PDF parsing | pdfplumber with pypdf fallback |
| Storage | SQLite: per-browser-session history, contact details never stored |
| Frontend | A single HTML file (no build step) |
| Quality | pytest (72 tests, no network), ruff, mypy, pip-audit, GitHub Actions CI |
| Hosting | Render (free plan) |

## Screenshots

| Input (blind mode on by default) | Session history |
|---|---|
| ![Input form](docs/images/input.png) | ![History table](docs/images/history.png) |

## Run it locally

You need Python 3.11 and a free Gemini API key from [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/saipranav-2805/hirelens.git
cd hirelens
python3.11 -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                  # then put your key in GEMINI_API_KEY
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000 for the app, or http://localhost:8000/docs for the API.

All settings are in [`.env.example`](.env.example): model, threshold, timeouts and input limits. With `APP_ENV=production`, the server refuses to start if the API key is missing or CORS allows every site.

## Tests and benchmark

```bash
pytest -q                              # 72 tests; Gemini is faked, so no key or network needed
ruff check . && mypy                   # lint and type-check
python evaluation/run_eval.py --repeat 2   # live benchmark, needs GEMINI_API_KEY (about 6 min on the free tier)
```

CI runs lint, type-check, tests and a dependency audit on every pull request. It also checks that a production config without a key refuses to start.

| Test file | What it proves |
|---|---|
| `test_parsing.py` | PDF/TXT parsing incl. 2-column and multi-page PDFs; empty, scanned and corrupt files fail cleanly |
| `test_scoring.py` | Verdict bands, score clamping, shortlist recomputed in code, prompt rules, benchmark dataset format |
| `test_blind_mode.py` | PII redaction, and that Gemini never receives PII in blind mode |
| `test_llm_client.py` | Every Gemini failure type maps to the right error; retries; malformed output |
| `test_api.py` | End-to-end screening, input size limits, error responses, history isolated per session |

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/screen` | Form fields: `resume_file` (PDF/TXT, max 5 MB) or `resume_text`; `job_description`; `blind_mode` (default `false` in the API, on in the UI). Send an `X-Session-Id` header to save the result to that session's history. |
| `GET /api/history` | Past results for the `X-Session-Id` session |
| `GET /health` | Status, model in use, whether a key is configured |

## Limitations

- The benchmark has 25 synthetic cases, and no recruiter has reviewed the labels. It catches big mistakes; it doesn't prove production accuracy.
- Scores cluster at the extremes: most good candidates get 9.5. The tool separates fit from no fit well, but separates "good" from "excellent" poorly.
- Scanned (image-only) PDFs are rejected, because there is no OCR.
- On the free Gemini tier Google may use the inputs to improve its products, so don't screen real candidates' resumes with a free key.
- On the free Render plan, history is lost whenever the server restarts.

## Project structure

```
app/
  llm.py                  Gemini client: structured output, timeouts, retries, error mapping, token usage
  extraction/extractor.py Resume → structured JSON (prompt + regex contact back-fill)
  scoring/scorer.py       Rubric scoring prompt; verdict and shortlist recomputed in code
  parsing/                PDF/text parsing and blind-mode anonymiser
  api/routes.py           /api/screen and /api/history
  storage/db.py           SQLite history per session
  config.py, main.py      Settings with production checks; app, error handlers, static UI
evaluation/               25-case dataset, benchmark runner, raw results
docs/benchmarks.md        Benchmark method and results
static/index.html         Web UI
tests/                    72 automated tests
```

## Credits

Built and owned by [Sai Pranav](https://github.com/saipranav-2805), with [Claude](https://claude.com) used as an AI assistant for research, parts of the code, tests and documentation.

# Smart Resume Screener

A resume screening tool built as a technical assignment. You paste (or upload) a resume and a job description, and it tells you how well the candidate fits, which specific requirements they meet, which they're missing, and why — with a 1–10 score and a shortlist decision.

---

## What It Does

1. **Extracts** structured data from the resume (skills, experience, education, contact info) using an LLM locked to a strict JSON schema — no hallucination allowed
2. **Scores** the candidate against the job description on a 1–10 scale using a rubric-anchored prompt, with matched/missing skills listed explicitly
3. **Explains** the score in plain language derived from the actual data — not a generic template
4. **Blind Screening Mode** — optionally strips the candidate's name, email, phone, location, and profile links before the LLM sees anything, so the score is based purely on skills and experience, not identity markers

Results are stored in SQLite and shown in the web UI history, scoped to your browser session (contact details are not stored).

---

## Architecture

```
┌─────────────────────────────────────────┐
│  Resume (PDF upload or pasted text)     │
└─────────────────┬───────────────────────┘
                  │
          [If Blind Mode ON]
                  │
                  ▼
┌─────────────────────────────────────────┐
│  ResumeAnonymizer                       │
│  Strips name, email, phone, location,   │
│  LinkedIn, GitHub from the text.        │
│  Saves real identity separately.        │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│  PDF/Text Extraction Engine             │
│  pdfplumber (multi-column layout)       │
│  + pypdf fallback                       │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│  LLM Structured Extraction              │
│  Pydantic JSON Schema — zero halluc.    │
│  + regex override for email/phone       │
│  → StructuredResume object              │
└────────┬────────────────────────────────┘
         │
         │   ┌─────────────────────────┐
         │   │  Job Description (text) │
         │   └────────────┬────────────┘
         │                │
         ▼                ▼
┌─────────────────────────────────────────┐
│  Fit Scoring Engine                     │
│  LLM rubric prompt (or deterministic    │
│  mock for offline use)                  │
│  → score, verdict, matched_skills,      │
│     missing_skills, justification       │
└─────────────────┬───────────────────────┘
                  │
          [Re-attach real name if Blind Mode]
                  │
                  ▼
┌─────────────────────────────────────────┐
│  FastAPI Response + SQLite + Web UI     │
└─────────────────────────────────────────┘
```

---

## Tech Stack

| Component | Choice | Reason |
|---|---|---|
| **Backend** | FastAPI + Uvicorn | Native async, auto-generated API docs at `/docs`, clean Pydantic integration |
| **PDF Parsing** | `pdfplumber` + `pypdf` fallback | `pdfplumber` works with bounding boxes, not raw line order — multi-column layouts don't get scrambled |
| **LLM Output** | Pydantic Structured Outputs | Forces the LLM to return a valid schema at the token level — no markdown-wrapped JSON, no missing keys |
| **Scoring** | Single-pass pipeline, no agents | This is one comparison task. LangGraph/CrewAI would add latency and debugging overhead for no benefit here |
| **Database** | SQLite (stdlib `sqlite3`) | Zero setup, zero containers, single file. Perfectly adequate for local screening and demo |
| **PII Redaction** | Regex + first-line heuristic | Covers all structured PII (email, phone, URLs, location) deterministically and is easy to test |

---

## Setup

### Requirements
- Python 3.11 (3.10+ works for the app; the test PDFs need `reportlab`, which requires 3.10+)
- A Google Gemini or OpenAI API key, **or** none at all with `LLM_PROVIDER=mock` (rule-based keyword matching, no AI)

### Steps

```bash
git clone https://github.com/saipranav-2805/smart-resume-screener.git
cd smart-resume-screener

python3.11 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements-dev.txt   # app + test/lint tools (use requirements.txt for the app only)

cp .env.example .env
```

Edit `.env`: choose one:

```env
# Offline mode, no API key, no AI (keyword rules):
LLM_PROVIDER=mock

# Google Gemini:
LLM_PROVIDER=gemini
GEMINI_API_KEY=...            # https://aistudio.google.com/apikey
GEMINI_MODEL=gemini-3.5-flash-lite

# OpenAI:
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

All settings (timeouts, input limits, CORS) are documented in [`.env.example`](.env.example).
With `APP_ENV=production` the server refuses to start if the provider is `mock`, the API key is missing, or `CORS_ORIGINS` is `*`.

Then start the server:

```bash
uvicorn app.main:app --reload --port 8000
```

- Web UI: [http://localhost:8000](http://localhost:8000)
- API docs: [http://localhost:8000/docs](http://localhost:8000/docs)

If the AI call fails, the API says why: missing/invalid key (503), quota or rate limit (429), timeout (504), malformed model output (502).

---

## Tests and checks

```bash
pytest -q          # 71 tests, offline: always uses the mock provider and a temporary database
ruff check .       # lint
mypy               # type-check
```

CI (GitHub Actions) runs all of the above plus `pip-audit` and a Docker build on every push and pull request.

What's covered:
- Parsing: empty, corrupt, scanned and multi-page PDFs, 2-column layouts, non-English text
- Mock extraction/scoring: no invented skills or experience, determinism, seniority penalty
- LLM client (with faked provider responses): quota, invalid key, unknown model, timeout, retry on 5xx, empty or malformed output
- API: input limits (413), error responses, response schema, per-session history isolation
- Config: production refuses unsafe settings
- Blind mode: PII categories redacted, flag persisted

Note: the automated tests never call a real LLM. Real-model quality is measured separately with the evaluation runner below.

---

## LLM Prompts

### Extraction — `app/extraction/extractor.py`

```
You are a strict, objective HR data extraction engine.
Your task is to parse raw resume text and extract candidate data into a structured JSON schema.

CRITICAL CONSTRAINTS - ZERO HALLUCINATION POLICY:
1. NEVER invent, assume, or extrapolate any information. Every extracted field MUST be
   explicitly present in the source text.
2. If a field (email, phone, graduation_year, summary) is missing, set it to null.
3. If an entire section is absent, return an empty list []. Do NOT create fictional
   degrees, companies, or roles.
4. Extract skills ONLY if explicitly mentioned. Group them:
   - technical_skills: languages, databases, algorithms, protocols
   - tools_and_frameworks: frameworks, libraries, cloud, DevOps
   - soft_skills: only if explicitly stated in the text
5. Output must strictly conform to the JSON schema.
```

Why it's written this way: LLMs fill gaps by default when you ask them to "extract" something. Naming this failure mode directly and mandating `null` vs `[]` depending on the situation cuts hallucinated output significantly. `temperature=0.0` is also set — running the same resume three times gives identical output (test: `test_extraction_accuracy.py::test_extraction_determinism_3_runs`).

### Scoring — `app/scoring/scorer.py`

```
You are a rigorous, objective Technical Hiring Screener.
Evaluate the candidate's resume against the job description.

Scoring Rubric (1.0–10.0):
- 9–10: Meets or exceeds all core requirements with strong project evidence
- 7–8.9: Matches all core skills; minor gaps in non-critical areas
- 5–6.9: Partial match or slight experience level mismatch
- 3–4.9: Substantial gaps in core stack
- 1–2.9: Completely different domain or zero overlap

Instructions:
1. List which JD requirements are met (matched_skills) and which are missing.
2. If the role needs 4+ years and the candidate has under 1, penalize heavily
   even if the keywords match.
3. Write a 2–3 sentence justification naming the specific skills that drove the score.
4. Set is_shortlisted = true if match_score >= {threshold}.
```

Why it's written this way: Without explicit score bands, models cluster around 6–7/10 for almost everything (central tendency bias). The rubric forces the model to anchor to something concrete. The seniority instruction exists because keyword-matching alone over-scores junior candidates — a 6-month dev who lists "Python, FastAPI, PostgreSQL" should not score the same as a 5-year senior.

---

## Evaluation Benchmark

7 test scenarios covering the most common edge cases in resume screening. Run with:

```bash
python evaluation/run_eval.py
```

| # | Resume → Role | Expected Score | Shortlist | What's Being Tested |
|---|---|---|---|---|
| 1 | Senior Python Dev → Senior Backend | 8.5–10 | ✅ Yes | Direct stack match: Python, FastAPI, PostgreSQL, Redis, Docker |
| 2 | Junior React Dev → Senior Go/K8s | 1–3.5 | ❌ No | Domain mismatch + seniority gap |
| 3 | Data Analyst → Computer Vision / C++ | 3–5 | ❌ No | Missing PyTorch, C++, OpenCV, CUDA entirely |
| 4 | CS Graduate → Junior Backend | 7.5–9 | ✅ Yes | Good capstone, Python/FastAPI, no experience penalty |
| 5 | Full Stack Engineer → Full Stack Role | 8–9.5 | ✅ Yes | Python + React + PostgreSQL exact match |
| 6 | DevOps Engineer → Cloud Infrastructure | 8.5–10 | ✅ Yes | AWS, Terraform, Kubernetes 100% overlap |
| 7 | Node.js Dev → AWS/K8s Backend | 4–6 | ❌ No | Backend experience but wrong stack (no Go, K8s, AWS) |

---

## API Reference

Full spec at `/docs` when the server is running.

**`POST /api/screen`** — main endpoint, accepts `multipart/form-data`

| Field | Type | Notes |
|---|---|---|
| `resume_file` | File | PDF or TXT — provide this or `resume_text` |
| `resume_text` | string | Raw text — provide this or `resume_file` |
| `job_description` | string | Required |
| `blind_mode` | boolean | Default false. Strips PII before LLM sees the resume |

**`POST /api/screen-json`** — same as above but JSON body instead of form data

**`GET /api/history`**: returns past results for the caller's session (send the same `X-Session-Id` header used with `/api/screen`)

**`GET /health`** — server status and active LLM provider

---

## Blind Screening Mode

AI hiring tools have a well-documented bias problem: names, locations, and university names at the top of a resume can influence the model's score in ways unrelated to the candidate's actual skills. Blind Screening Mode addresses this by redacting identity before any LLM call:

- Name, email, phone, physical location, LinkedIn URL, and GitHub URL are stripped
- Replaced with neutral placeholders so the document structure stays intact
- The LLM only sees technical skills, work history, and education
- The candidate's real name is re-attached to the result *after* scoring, so the UI still shows who it is
- A badge appears on the results card when it was used: _"Scored in Blind Mode — Identifying personal information was redacted prior to LLM evaluation"_
- `is_blind_screened` is stored in SQLite on every run for audit purposes

---

## Project Structure

```
smart-resume-screener/
├── app/
│   ├── api/routes.py              # FastAPI endpoints (/screen, /history, /health)
│   ├── extraction/
│   │   ├── extractor.py           # LLM extraction with zero-hallucination prompt
│   │   └── contact_parser.py      # Regex fallback for email, phone, LinkedIn, GitHub
│   ├── parsing/
│   │   ├── pdf_parser.py          # pdfplumber + pypdf, multi-column layout support
│   │   └── anonymizer.py          # PII redaction for blind screening
│   ├── scoring/scorer.py          # Scoring engine (LLM rubric + offline mock)
│   ├── storage/db.py              # SQLite read/write
│   ├── models/
│   │   ├── resume.py              # StructuredResume Pydantic model
│   │   └── scoring.py             # ScoringResult Pydantic model
│   ├── llm.py                     # Shared LLM client: timeouts, retry, error mapping, token usage
│   ├── config.py                  # .env settings + production validation
│   └── main.py                    # App entry point, static file serving
├── evaluation/
│   ├── dataset.json               # 7-case ground-truth benchmark
│   └── run_eval.py                # Benchmark runner
├── sample_data/                   # Synthetic test resumes (not real people)
├── static/index.html              # Web UI (single file)
├── tests/                         # 71 automated tests
├── .env.example                   # Config template — copy to .env
├── requirements.txt               # Runtime dependencies (pinned)
├── requirements-dev.txt           # Test, lint and audit tools
└── README.md
```


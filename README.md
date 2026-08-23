# Smart Resume Screener

> 🎥 **Demo Video**: _[Add Loom/YouTube link here after recording]_

A resume screening tool built as a technical assignment. You paste (or upload) a resume and a job description, and it tells you how well the candidate fits, which specific requirements they meet, which they're missing, and why — with a 1–10 score and a shortlist decision.

---

## What It Does

1. **Extracts** structured data from the resume (skills, experience, education, contact info) using an LLM locked to a strict JSON schema — no hallucination allowed
2. **Scores** the candidate against the job description on a 1–10 scale using a rubric-anchored prompt, with matched/missing skills listed explicitly
3. **Explains** the score in plain language derived from the actual data — not a generic template
4. **Blind Screening Mode** — optionally strips the candidate's name, email, phone, location, and profile links before the LLM sees anything, so the score is based purely on skills and experience, not identity markers

All results are stored in SQLite and visible in the web UI history.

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
- Python 3.10+
- OpenAI or Google Gemini API key — **or** run fully offline using `LLM_PROVIDER=mock` (no key needed)

### Steps

```bash
git clone https://github.com/YOUR_USERNAME/smart-resume-screener.git
cd smart-resume-screener

python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
```

Edit `.env` — choose one:

```env
# Offline mode, no API key needed:
LLM_PROVIDER=mock

# OpenAI:
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini

# Google Gemini:
LLM_PROVIDER=gemini
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-1.5-flash

SCORE_THRESHOLD=7.0
```

Then start the server:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- Web UI: [http://localhost:8000](http://localhost:8000)
- API docs: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Tests

```bash
pytest -v
```

37 tests, all passing:

```
tests/test_api.py ......                       [ 16%]
tests/test_api_contract.py .......             [ 35%]
tests/test_blind_mode.py ..                    [ 40%]
tests/test_eval.py .                           [ 43%]
tests/test_extraction_accuracy.py .....        [ 56%]
tests/test_parser.py .......                   [ 75%]
tests/test_robustness.py .....                 [ 89%]
tests/test_scoring_logic.py ....               [100%]

======================== 37 passed in 0.58s =========================
```

What's covered:
- Extraction: no hallucination, 2-column PDF, 3-run determinism
- Scoring: perfect match, seniority penalty, score consistency
- Robustness: empty input, corrupt PDF, non-English resume, 5-page resume
- API: 400/422/502 error paths, response schema validation, history endpoint
- Blind mode: all PII categories redacted, `is_blind_screened` flag persisted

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

**`GET /api/history`** — returns all past screening results from SQLite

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
│   ├── config.py                  # .env settings via pydantic-settings
│   └── main.py                    # App entry point, static file serving
├── evaluation/
│   ├── dataset.json               # 7-case ground-truth benchmark
│   └── run_eval.py                # Benchmark runner
├── sample_data/                   # Synthetic test resumes (not real people)
├── static/index.html              # Web UI (single file)
├── tests/                         # 37 automated tests
├── .env.example                   # Config template — copy to .env
├── requirements.txt
└── README.md
```

---

## What This Project Does

Given a **resume** (PDF or plain text) and a **job description**, the system:

1. Extracts structured candidate data (skills, experience, education, contact info) using an LLM with a strict zero-hallucination JSON schema
2. Scores candidate fit against the JD on a **1.0–10.0 scale** using a rubric-anchored LLM prompt
3. Returns a list of **matched skills**, **missing/gap skills**, a **shortlist decision** (Yes/No), and a concise **justification grounded in the actual extracted data**
4. Optionally runs in **Blind Screening Mode**, which strips name, email, phone, location, and profile links from the resume _before_ any LLM call — ensuring scores are based purely on skills and experience, not identity

All results are saved to a local SQLite database and accessible through the web UI and REST API.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     Resume Input                             │
│                 (PDF upload or paste text)                   │
└────────────────────────┬─────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────────┐
│  [OPTIONAL] Blind Mode: ResumeAnonymizer                     │
│  Redacts name, email, phone, address, LinkedIn, GitHub       │
│  before any LLM sees the text. Saves real identity for UI.   │
└────────────────────────┬─────────────────────────────────────┘
                         │ (raw or redacted text)
                         ▼
┌──────────────────────────────────────────────────────────────┐
│  PDF/Text Extraction Engine                                  │
│  pdfplumber (spatial/multi-column layout) + pypdf fallback   │
└────────────────────────┬─────────────────────────────────────┘
                         │ (clean plain text)
                         ▼
┌──────────────────────────────────────────────────────────────┐
│  Structured Extraction (LLM + Pydantic JSON Schema)          │
│  + Deterministic contact override (regex for email/phone)    │
│  → StructuredResume: skills, experience, education, contact  │
└────────────┬───────────────────────────────────┬─────────────┘
             │                                   │
             ▼                                   │
┌────────────────────────┐                       │
│  Job Description Input │                       │
│  (pasted plain text)   │                       │
└────────────┬───────────┘                       │
             │                                   │
             ▼                                   ▼
┌──────────────────────────────────────────────────────────────┐
│  Fit Scoring Engine (LLM rubric or deterministic mock)       │
│  → match_score (1–10), matched_skills, missing_skills,       │
│    verdict, is_shortlisted, justification                    │
└────────────────────────┬─────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────────┐
│  SQLite Storage  +  FastAPI REST Response  +  Web UI         │
│  Candidate name re-attached (if blind mode was active)       │
└──────────────────────────────────────────────────────────────┘
```

---

## Tech Stack & Design Decisions

| Component | Choice | Why |
|---|---|---|
| **Backend** | FastAPI + Uvicorn | Native async, auto OpenAPI docs at `/docs`, first-class Pydantic integration |
| **PDF Parsing** | `pdfplumber` + `pypdf` fallback | `pdfplumber` preserves spatial bounding boxes for multi-column layouts that line-by-line readers corrupt |
| **LLM Output** | Pydantic Structured Outputs / JSON Schema | Eliminates the common failure mode of LLMs returning markdown-wrapped JSON with trailing commas or missing required keys |
| **Scoring Architecture** | Single-pass modular pipeline | Avoids LangGraph/CrewAI complexity — this is a single comparison task, not an agentic loop |
| **Database** | SQLite (`sqlite3` stdlib) | Zero setup, zero containers, single file, full ACID compliance — appropriate for local screening and demo |
| **PII Redaction** | Regex + first-line name heuristic | Predictable, testable, fast. Covers email, phone, URLs, and location patterns deterministically |

---

## Setup & Installation

### Prerequisites
- Python 3.10 or higher
- An OpenAI or Google Gemini API key _(or run fully offline in `mock` mode — no API key required)_

### 1. Clone & create virtual environment

```bash
git clone https://github.com/YOUR_USERNAME/smart-resume-screener.git
cd smart-resume-screener

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env`:

```env
# Run fully offline with no API key (uses deterministic mock scorer):
LLM_PROVIDER=mock

# --- OR use OpenAI ---
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini

# --- OR use Google Gemini ---
LLM_PROVIDER=gemini
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-1.5-flash

# Scoring threshold: candidates with score >= this value are shortlisted
SCORE_THRESHOLD=7.0
```

### 4. Run the application

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- **Web UI**: [http://localhost:8000](http://localhost:8000)
- **Interactive API docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Running Tests

```bash
pytest -v
```

Expected output (37 tests, all passing):

```
tests/test_api.py ......                                       [ 16%]
tests/test_api_contract.py .......                             [ 35%]
tests/test_blind_mode.py ..                                    [ 40%]
tests/test_eval.py .                                           [ 43%]
tests/test_extraction_accuracy.py .....                        [ 56%]
tests/test_parser.py .......                                   [ 75%]
tests/test_robustness.py .....                                 [ 89%]
tests/test_scoring_logic.py ....                               [100%]

======================== 37 passed in 0.58s =========================
```

Test coverage includes:
- **Extraction accuracy**: zero-hallucination on clean resumes, 2-column PDF layout, 3-run determinism
- **Scoring logic**: perfect-match scoring, seniority penalty, 3-run score consistency
- **Robustness**: empty text, empty JD, corrupt PDF, non-English resume, 5-page resume
- **API contracts**: HTTP 400/422/502 error paths, response field validation, history endpoint
- **Blind mode**: PII redaction completeness (name, email, phone, location, URLs), `is_blind_screened` flag persistence

---

## LLM Prompts & Design Rationale

### 1. Extraction Prompt (`app/extraction/extractor.py`)

```
You are a strict, objective HR data extraction engine.
Your task is to parse raw resume text and extract candidate data into a structured JSON schema.

CRITICAL CONSTRAINTS - ZERO HALLUCINATION POLICY:
1. NEVER invent, assume, or extrapolate any information. Every extracted field MUST be
   explicitly present in the source text.
2. If a field (e.g. email, phone, graduation_year, summary) is missing or not mentioned,
   you MUST set it to null.
3. If an entire section (e.g. Education, Experience, Skills) is absent from the resume,
   you MUST return an empty list []. DO NOT create fictional degrees, institutions, or companies.
4. Extract skills ONLY if they are explicitly mentioned anywhere in the resume. Group them:
   - technical_skills: programming languages, databases, algorithms, protocols.
   - tools_and_frameworks: frameworks, libraries, cloud platforms, DevOps tools.
   - soft_skills: (ONLY if explicitly stated in text).
5. Output must strictly conform to the required JSON schema with 100% fidelity to the input.
```

**Why this prompt?**
- The `ZERO HALLUCINATION POLICY` framing is intentional — LLMs default to gap-filling when asked to "extract information." Explicitly naming the failure mode and mandating `null` for absent fields vs. `[]` for absent sections significantly reduces fabricated output.
- Skills are split into three categories so the scoring engine can weight core technologies separately from general soft-skill claims.
- `temperature=0.0` is set on all extraction calls to maximize determinism. Running the same resume 3 times produces identical output (validated in `test_extraction_accuracy.py`).

### 2. Scoring Prompt (`app/scoring/scorer.py`)

```
You are a rigorous, objective Technical Hiring Screener.
Your job is to evaluate a candidate's structured resume against a specific Job Description (JD).

Scoring Rubric (1.0 to 10.0 scale):
- 9.0–10.0 (Exceptional Fit): Meets or exceeds all core technical skills, required experience
  level, and domain expertise with strong project proof.
- 7.0–8.9 (Strong Fit / Shortlist): Matches all core/critical technical skills; minor gaps
  in non-essential nice-to-haves.
- 5.0–6.9 (Moderate / Borderline Fit): Partial skill overlap or slight experience mismatch.
- 3.0–4.9 (Weak Fit): Substantial gaps in core stack.
- 1.0–2.9 (Irrelevant / Low Fit): Completely different domain or zero overlap.

Evaluation Instructions:
1. Objectively identify which JD requirements are met (matched_skills) and which are missing.
2. Evaluate experience depth and seniority alignment. If the role requires 4+ years and the
   candidate has < 1 year, heavily penalize the score even if keywords match.
3. Provide a clear 2-3 sentence justification explicitly mentioning overlapping and missing skills.
4. Set is_shortlisted to true if match_score >= {threshold}.
```

**Why this prompt?**
- An explicit numerical rubric with band descriptors prevents **central tendency bias** — without anchors, models tend to score everything 6–7/10. Concrete examples at each band push the model to use the full range.
- The seniority penalty instruction addresses the most common false-positive: a junior developer who lists all the right keywords should not score the same as a 5-year senior.
- The justification instruction requires _specific skills_ by name, making outputs auditable rather than generic filler.

---

## Evaluation Benchmark Results

The project includes a 7-scenario ground-truth test set (`evaluation/dataset.json`) covering the most common screening edge cases.

Run it with:
```bash
python evaluation/run_eval.py
```

| # | Test Scenario | Expected Score | Expected Shortlist | Key Objective |
|---|---|---|---|---|
| 1 | Senior Python Dev → Senior Backend Role | 8.5–10.0 | ✅ Yes | Direct match: Python, FastAPI, PostgreSQL, Redis, Docker |
| 2 | Junior React Dev → Senior Go/K8s Role | 1.0–3.5 | ❌ No | Domain mismatch + seniority gap |
| 3 | Data Analyst → Computer Vision / C++ Engineer | 3.0–5.0 | ❌ No | Missing PyTorch, C++, OpenCV, CUDA |
| 4 | Fresh CS Graduate → Junior Backend Role | 7.5–9.0 | ✅ Yes | Strong capstone project with Python/FastAPI |
| 5 | Full Stack Engineer → Full Stack Developer | 8.0–9.5 | ✅ Yes | Python + React + PostgreSQL exact stack match |
| 6 | Cloud DevOps Engineer → Cloud Infrastructure | 8.5–10.0 | ✅ Yes | AWS, Terraform, Kubernetes 100% overlap |
| 7 | Node.js Developer → AWS/K8s Backend Role | 4.0–6.0 | ❌ No | Backend experience but missing Go/K8s/AWS |

---

## API Reference

Full interactive spec available at `/docs` when the server is running.

### `POST /api/screen`
Accepts `multipart/form-data`. Primary screening endpoint.

| Field | Type | Required | Description |
|---|---|---|---|
| `resume_file` | File | One of these two | PDF or TXT file upload |
| `resume_text` | string | One of these two | Raw resume text |
| `job_description` | string | ✅ | Job requirements |
| `blind_mode` | boolean | No (default: false) | Enable PII redaction before LLM |

### `POST /api/screen-json`
JSON body version of `/api/screen`. Same fields.

### `GET /api/history`
Returns all previous screening results from SQLite.

### `GET /health`
Returns system status and active LLM provider.

---

## Blind Screening Mode

One well-documented problem with AI hiring tools is that LLMs can exhibit demographic bias from names, locations, and profile links at the top of a resume. Blind Screening Mode addresses this directly:

1. `ResumeAnonymizer.redact_pii()` strips: **name, email, phone, physical location, LinkedIn URL, GitHub URL** — before any LLM call
2. Redaction placeholders are inserted so the document structure remains intact
3. The LLM sees and scores **only the redacted text**
4. The candidate's real name is re-attached to the API response **after** scoring, so the UI still identifies the candidate
5. A visible badge appears on the results card when active
6. The `is_blind_screened` flag is stored in SQLite for audit trail

---

## Project Structure

```
smart-resume-screener/
├── app/
│   ├── api/routes.py          # FastAPI endpoints
│   ├── extraction/
│   │   ├── extractor.py       # LLM structured extraction + zero-hallucination prompt
│   │   └── contact_parser.py  # Deterministic regex: email, phone, LinkedIn, GitHub
│   ├── parsing/
│   │   ├── pdf_parser.py      # pdfplumber + pypdf text extraction
│   │   └── anonymizer.py      # PII redaction engine for blind screening mode
│   ├── scoring/scorer.py      # LLM fit scoring + deterministic mock rubric
│   ├── storage/db.py          # SQLite persistence layer
│   ├── models/
│   │   ├── resume.py          # StructuredResume Pydantic schema
│   │   └── scoring.py         # ScoringResult Pydantic schema
│   ├── config.py              # Settings via pydantic-settings + .env
│   └── main.py                # FastAPI app entry point
├── evaluation/
│   ├── dataset.json           # 7-case ground-truth benchmark
│   └── run_eval.py            # Benchmark runner
├── sample_data/               # Synthetic PDF resumes for testing (not real people)
├── static/index.html          # Single-file web UI
├── tests/                     # 37 automated tests
├── .env.example               # Environment variable template (no secrets)
├── requirements.txt
└── README.md
```

---

## Technical Interview Q&A

| Question | Answer |
|---|---|
| **Why not cosine similarity / embeddings?** | Embeddings lose fine-grained distinctions (e.g. "5 yrs Python" vs "6 months Python") and cannot explicitly enumerate _missing_ skills or construct a human-readable justification. |
| **How do you handle multi-column resumes?** | Standard line-by-line readers interleave columns. `pdfplumber` analyzes word bounding boxes, preserving logical reading order across columns. |
| **Why Structured Outputs instead of "return JSON" in the prompt?** | Free-text JSON responses frequently have markdown wrapping, trailing commas, or missing schema keys. Native structured outputs guarantee schema compliance at the token generation layer. |
| **Why SQLite instead of PostgreSQL / MongoDB?** | The assignment is scoped to single-node execution and local review. SQLite has zero network latency, zero container overhead, and full ACID compliance in one file. |
| **How do you prevent hallucination in extraction?** | Three layers: (1) explicit `null`/`[]` rules in the system prompt for absent fields, (2) `temperature=0.0`, (3) deterministic contact override that runs regex on the raw text and overwrites any LLM-missed email/phone. |

---

## 📌 Architecture Overview

```
                          ┌───────────────────────────┐
                          │  Resume Input (PDF / TXT) │
                          └─────────────┬─────────────┘
                                        │
                                        ▼
                          ┌───────────────────────────┐
                          │  Text Extraction Engine   │
                          │   (pdfplumber + pypdf)    │
                          └─────────────┬─────────────┘
                                        │ (Clean Text)
                                        ▼
                          ┌───────────────────────────┐
                          │   Structured Extractor    │
                          │   (LLM + JSON Schema)     │
                          └─────────────┬─────────────┘
                                        │ (StructuredResume JSON)
                                        ▼
 ┌─────────────────────┐  ┌───────────────────────────┐
 │   Job Description   ├─►│    Fit Scoring Engine     │
 │       (Text)        │  │  (LLM Rubric Evaluation)  │
 └─────────────────────┘  └─────────────┬─────────────┘
                                        │
                                        ▼
                          ┌───────────────────────────┐
                          │      Scoring Result       │
                          │ • Match Score (1.0 - 10.0)│
                          │ • Matched & Missing Skills│
                          │ • 2-3 Sentence Justification│
                          │ • Seniority & Fit Summary │
                          └─────────────┬─────────────┘
                                        │
                                        ▼
                          ┌───────────────────────────┐
                          │   SQLite History Store    │
                          │    & REST API Response    │
                          └───────────────────────────┘
```

---

## 🚀 Key Features

1. **Robust Multi-Layout PDF Ingestion**: Uses `pdfplumber` for layout-aware multi-column parsing, with automated fallback to `pypdf`, input sanitization, and detection of empty/scanned PDFs.
2. **🛡️ Blind Screening Mode (Bias Mitigation)**: Pre-screening PII redaction pass that strips candidate name, email, phone, address, and profile links before sending text to the LLM — ensuring evaluations are 100% merit-based on skills and experience rather than demographic identity markers.
3. **Schema-Guaranteed Extraction**: Leverages native Structured Outputs (JSON Schema) via Pydantic — eliminating brittle regex or free-text hallucination.
4. **Transparent 1–10 Scoring & Explainability**: Calculates fit score, provides matched vs. missing skills breakdown, and generates a concise 2–3 sentence rationale.
5. **Benchmark Evaluation Suite**: Includes a 7-case ground truth test dataset (`evaluation/dataset.json`) to quantify system accuracy against expected human verdicts.
6. **Zero-Setup Persistence**: Lightweight SQLite database logs screening runs for historical auditability without external DB servers.
7. **Built-in Interactive UI**: Clean, responsive web dashboard served at `http://localhost:8000/`.

---

## 🛠️ Tech Stack & Trade-off Decisions

| Component | Choice | Why Chosen Over Alternatives |
|---|---|---|
| **Backend API** | FastAPI + Uvicorn | High performance, native async support, automated OpenAPI (`/docs`) docs, and first-class Pydantic integration. |
| **PDF Extraction** | `pdfplumber` (w/ `pypdf` fallback) | `pdfplumber` preserves spatial coordinates and multi-column formatting much better than standard text dumpers. |
| **LLM Output Handling** | Pydantic Structured Outputs / JSON Schema | Guarantees exact schema adherence at the API level instead of parsing unstructured markdown codeblocks. |
| **Architecture** | Single-pass Modular Pipeline | Avoids complex multi-agent frameworks (LangGraph/CrewAI) which introduce latency, non-determinism, and debugging overhead for a single comparison task. |
| **Database** | SQLite (via Python built-in `sqlite3`) | Zero setup, single-file storage, completely sufficient for local review and demo runs without Docker/Postgres dependencies. |

---

## 📦 Quickstart & Installation

### 1. Clone & Setup Virtual Environment

```bash
git clone <repo-url>
cd smart-resume-screener

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file (copied from `.env.example`):

```bash
cp .env.example .env
```

Set your API key in `.env`:
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
SCORE_THRESHOLD=7.0
```
*(Or set `LLM_PROVIDER=gemini` with `GEMINI_API_KEY=...` and `GEMINI_MODEL=gemini-1.5-flash`)*

### 3. Run the Application

```bash
# Start the FastAPI server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- **Web Dashboard**: Open [http://localhost:8000](http://localhost:8000) in your browser.
- **Interactive Swagger Docs**: Open [http://localhost:8000/docs](http://localhost:8000/docs).

---

## 🧪 Running Automated Tests

Run the complete test suite:

```bash
pytest
```

Output:
```text
tests/test_api.py ......                                                 [ 42%]
tests/test_eval.py .                                                     [ 50%]
tests/test_parser.py .......                                             [100%]
======================== 14 passed in 0.54s =========================
```

---

## 📊 Benchmark Evaluation Dataset

Most hiring screeners are published without any verification. This project includes an evaluation suite of **7 diverse test scenarios** covering exact matches, junior applicants, domain shifts, and stack mismatches.

### Running the Evaluation

```bash
python evaluation/run_eval.py
```

### Evaluation Benchmark Matrix

| # | Test Scenario | Expected Score | Expected Shortlist | Key Test Objective |
|---|---|---|---|---|
| 1 | Senior Python Dev -> Senior Backend Role | 8.5 – 10.0 | ✅ Yes | Direct match on Python, FastAPI, PostgreSQL, Redis, Docker |
| 2 | Junior React Dev -> Senior Go/K8s Role | 1.0 – 3.5 | ❌ No | Domain mismatch & seniority gap |
| 3 | Data Analyst -> Computer Vision / C++ Engineer | 3.0 – 5.0 | ❌ No | Missing deep learning (PyTorch), C++, OpenCV, CUDA |
| 4 | Fresh CS Graduate -> Junior Backend Role | 7.5 – 9.0 | ✅ Yes | Strong academic foundation, Python/FastAPI capstone |
| 5 | Full Stack Engineer -> Full Stack Developer | 8.0 – 9.5 | ✅ Yes | Python + React + PostgreSQL exact stack alignment |
| 6 | Cloud DevOps Engineer -> Cloud Infrastructure | 8.5 – 10.0 | ✅ Yes | AWS, Terraform, Kubernetes 100% overlap |
| 7 | Node.js Developer -> AWS/K8s Backend Role | 4.0 – 6.0 | ❌ No | Has backend tenure but lacks required Go/K8s/AWS |

---

## 🧠 LLM Prompts & Design Rationale

### 1. Structured Extraction Prompt (`app/extraction/extractor.py`)
```text
You are an expert HR data extraction engine.
Your task is to parse raw resume text and extract the candidate's information into a structured JSON schema.

Guidelines:
1. Extract exact information from the resume; DO NOT hallucinate or invent skills/companies not present.
2. Group skills accurately into:
   - technical_skills: programming languages, databases, algorithms, protocols.
   - tools_and_frameworks: libraries, web frameworks, cloud services, DevOps tools (e.g. FastAPI, Docker, AWS).
   - soft_skills: leadership, teamwork, communication, problem-solving.
3. In work experience, capture concise bullet points of accomplishments and project contributions.
4. Estimate total years of relevant professional experience (0 for fresh graduates or students without full-time industry tenure).
5. Output must strictly adhere to the required JSON schema.
```
*Why this prompt?* Categorizing skills into technical, tools, and soft skills prevents the scoring engine from treating general soft skills with equal weight to critical core technologies.

### 2. Fit Scoring Prompt (`app/scoring/scorer.py`)
```text
You are a rigorous, objective Technical Hiring Screener.
Your job is to evaluate a candidate's structured resume against a specific Job Description (JD).

Scoring Rubric (1.0 to 10.0 scale):
- 9.0 – 10.0 (Exceptional Fit): Meets or exceeds all core technical skills, required experience level, and domain expertise with strong project proof.
- 7.0 – 8.9 (Strong Fit / Shortlist): Matches all core/critical technical skills; minor gaps in non-essential nice-to-haves.
- 5.0 – 6.9 (Moderate / Borderline Fit): Partial skill overlap (e.g. knows some frontend but lacks key backend/cloud requirements, or experience level is slightly mismatched).
- 3.0 – 4.9 (Weak Fit): Substantial gaps in core stack.
- 1.0 – 2.9 (Irrelevant / Low Fit): Completely different domain or zero overlap with requirements.
```
*Why this prompt?* An explicit numerical rubric anchors the LLM, preventing score drift and central tendency bias (where models score everything 7/10).

---

## 💡 Technical Interview Q&A Preparation

| Interview Question | How to Answer |
|---|---|
| **Why not use cosine similarity / embeddings over the entire resume?** | Embeddings lose fine-grained distinctions (e.g. 5 yrs Python vs 6 months Python) and cannot explicitly extract *missing* skills or construct human-readable justifications. |
| **How do you handle multi-column resumes?** | Standard line-by-line extractors interleave columns. `pdfplumber` analyzes bounding boxes and word coordinates (`layout=True`), preserving logical reading blocks. |
| **Why use Structured Outputs instead of asking for JSON in free text?** | Free-text JSON responses frequently suffer from markdown wrapping (````json...````), trailing commas, or missing required schema keys. Native structured outputs guarantee schema validation at the token generation layer. |
| **Why SQLite instead of MongoDB / PostgreSQL?** | The assignment is focused on single-node execution and local evaluation. SQLite has zero network latency, zero container overhead, and full ACID compliance in a single file. |

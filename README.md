# Smart Resume Screener 🎯

> **A transparent, explainable, and benchmark-evaluated technical hiring screening service.**  
> Built with **FastAPI**, **Pydantic (Structured Outputs)**, **pdfplumber**, and **SQLite**.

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

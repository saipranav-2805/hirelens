# Benchmark: screening quality, speed and cost

Measured on **2026-12-07** with **`gemini-3.5-flash-lite`**, running the same pipeline as `POST /api/screen` (Gemini extraction, then Gemini scoring). Nothing in this file is estimated: every number comes from the raw output in [`evaluation/results/2026-12-07_1434_gemini-3.5-flash-lite.json`](../evaluation/results/2026-12-07_1434_gemini-3.5-flash-lite.json).

## Headline numbers

| Metric | Pass 1 | Pass 2 |
|---|---|---|
| Shortlist decision matches the label | **24 / 25 (96%)** | 24 / 25 (96%) |
| Shortlist precision (shortlisted candidates who should be) | **100%** (0 false shortlists) | 100% |
| Shortlist recall (good candidates who got shortlisted) | **92.9%** (1 missed) | 92.9% |
| Score inside the expected range | 19 / 25 (76%) | 19 / 25 (76%) |
| Mean absolute error vs. range midpoint | 0.99 points | 0.97 points |
| Ranking quality: Spearman ρ, expected vs. actual score | **0.90** | 0.90 |
| Time per resume: median / mean / p95 | **2.43 s** / 2.67 s / 5.16 s | 2.61 s / 3.26 s / 5.49 s |
| Tokens per resume (both calls): input / output | 1,236 / 534 | 1,237 / 535 |
| Cost per resume at paid-tier prices | **$0.0017** (about $1.70 per 1,000 resumes) | $0.0017 |

**Repeatability:** the same 25 cases were run twice. 24 of 25 got the identical score, one moved by 0.5 points (case 18: 3.0 then 3.5), and **no shortlist decision changed**.

**Actual cost:** $0. The key is on Gemini's free tier. The paid-tier equivalent for all 50 screenings here (61,808 input and 26,720 output tokens) is $0.085.

## Method

1. **Dataset:** [`evaluation/dataset.json`](../evaluation/dataset.json) has 25 synthetic resume and job-description pairs. 14 are labelled "shortlist" and 11 "reject". Each has an expected score range and a one-line rationale.
   - Cases 1–7 come from the original project.
   - Cases 8–25 were added for this benchmark and committed (`9008d7c`) **before** the first full run, so the labels were not adjusted to fit the results.
   - They cover direct matches, freshers, career changers, seniority gaps in both directions, a non-engineering role (product designer), and a keyword-stuffed resume with no real experience.
2. **Run:** `python evaluation/run_eval.py --repeat 2`
   - It goes through the extractor and scorer classes the API uses, at temperature 0.
   - Cases are paced about 4 s apart because of free-tier rate limits. When Gemini returned 429 the runner waited 60 s and retried. Those waits are **not** counted in latency.
   - Retries after Gemini 503 "overloaded" errors **are** counted, which is why p95 is about 5 s.
3. **Metrics:**
   - A case is correct when the app's shortlist decision (score ≥ 7.0) equals the label.
   - Spearman ρ compares the order of the expected-range midpoints with the order of the actual scores, which measures ranking quality.
   - Cost = input tokens × $0.30/M + output tokens × $2.50/M. These are [Google's paid-tier prices](https://ai.google.dev/gemini-api/docs/pricing) for this model, checked 2026-12-07. Output includes thinking tokens.
4. **Environment:** run from a laptop in India against the public Gemini API, so latency includes the network round trip.

## Per-case results

Scores are shown for pass 1 / pass 2. Range = expected score range.

| # | Case | Range | Label | Score | App | Decision | In range |
|---|---|---|---|---|---|---|---|
| 1 | Senior Python Backend Engineer -> Senior Backend Role | 8.5–10.0 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 2 | Junior Frontend Developer -> Senior Go/K8s Role | 1.0–3.5 | No | 1.0 / 1.0 | No | ✅ | ✅ |
| 3 | Data Analyst -> Computer Vision / C++ ML Engineer | 3.0–5.0 | No | 1.5 / 1.5 | No | ✅ | ❌ |
| 4 | Fresh CS Graduate -> Junior Backend Developer | 7.5–9.0 | Yes | 9.5 / 9.5 | Yes | ✅ | ❌ |
| 5 | Full Stack Engineer -> Full Stack Developer Role | 8.0–9.5 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 6 | Cloud DevOps Engineer -> Cloud Infrastructure Role | 8.5–10.0 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 7 | Node.js Developer -> AWS/Kubernetes Backend Role | 4.0–6.0 | No | 2.5 / 2.5 | No | ✅ | ❌ |
| 8 | Fresher with ML projects -> ML Engineer Intern | 7.5–9.5 | Yes | 8.5 / 8.5 | Yes | ✅ | ✅ |
| 9 | Java Spring developer -> Python/Django backend role | 3.5–6.0 | No | 3.5 / 3.5 | No | ✅ | ✅ |
| 10 | Data Scientist -> Data Analyst role | 7.5–9.5 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 11 | Android (Kotlin) developer -> iOS (Swift) role | 3.0–5.5 | No | 1.5 / 1.5 | No | ✅ | ❌ |
| 12 | Senior SRE -> Junior DevOps role (overqualified) | 7.5–10.0 | Yes | 6.5 / 6.5 | No | ❌ | ❌ |
| 13 | QA automation engineer -> SDET role | 8.0–9.5 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 14 | Marketing manager -> Data Engineer role | 1.0–2.5 | No | 1.0 / 1.0 | No | ✅ | ✅ |
| 15 | Fresh graduate -> Staff Engineer (8+ years) | 1.0–3.5 | No | 1.5 / 1.5 | No | ✅ | ✅ |
| 16 | React developer with Node -> MERN full stack role | 8.0–9.5 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 17 | Data Engineer -> Data Engineer role | 8.5–10.0 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 18 | Python/Flask developer -> Go + Kafka backend role | 2.5–5.0 | No | 3.0 / 3.5 | No | ✅ | ✅ |
| 19 | NLP researcher -> production LLM engineer | 4.0–6.5 | No | 4.5 / 4.5 | No | ✅ | ✅ |
| 20 | Embedded C engineer -> Firmware role | 8.5–10.0 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 21 | Security analyst -> Frontend developer role | 1.0–3.0 | No | 1.0 / 1.0 | No | ✅ | ✅ |
| 22 | UI/UX designer -> Product Designer role | 8.5–10.0 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 23 | Fresher with MERN projects -> Junior Full Stack role | 7.5–9.0 | Yes | 9.5 / 9.5 | Yes | ✅ | ❌ |
| 24 | .NET developer -> .NET backend role | 8.5–10.0 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 25 | Keyword-stuffed resume with no real experience -> Senior Cloud role | 1.0–4.0 | No | 1.5 / 1.5 | No | ✅ | ✅ |

## What the results show

- **The only wrong decision is case 12, the overqualified engineer.** The label says a senior SRE with every required skill should be shortlisted for a junior DevOps role. Gemini scored it 6.5 and wrote that 7 years of senior experience "creates a strong risk of underemployment and retention issues". This is a judgement call rather than a skills error, but it is a real bias: the model penalises overqualification even though the rubric only asks about skills and experience gaps.
- **Scores are more extreme than the labels.** Every out-of-range miss goes outward:
  - Strong matches get 9.5 where the label expected at most 9.0 (cases 4, 23).
  - Partial matches get 1.5–2.5 where the label expected 3–6 (cases 3, 7, 11).
  - The shortlist decision is still right in all of these. But 12 of the 14 good candidates scored exactly 9.5, so the score does not separate a good fit from an excellent one. Spearman ρ 0.90 reflects the overall order, not fine ranking among top candidates.
- **Keyword stuffing does not work:** case 25 lists every required skill but has no engineering experience, and it scored 1.5.
- **Seniority is checked in both directions:** the fresher applying for a staff role scored 1.5 (case 15), and the 7-year SRE was marked down for a junior role (case 12).

## Limitations

- **Small and synthetic.** 25 cases is enough to catch large problems, not to report accuracy to one decimal place. The resumes and job descriptions are invented, and real resumes are messier.
- **Labels are not from recruiters.** Cases 1–7 come from the original project. Cases 8–25 were written with AI assistance during development and have not been reviewed by a recruiter or hiring manager.
- **Text input only.** The benchmark sends resume text directly. PDF parsing is covered by the unit tests, not by this benchmark.
- **Blind mode was off** for this run, matching the API default. The UI turns it on by default.
- **Free-tier rate limits.** During the run Gemini returned 429 (rate limit) 5 times and 503 (overloaded) 9 times. All of them recovered with retries, but a busy free-tier key will feel slower than the latency numbers here.
- **Free-tier privacy.** Google's pricing page says free-tier inputs are used to improve Google's products. Don't screen real candidates' resumes on a free-tier key.

## Reproduce

```bash
python evaluation/run_eval.py --repeat 2      # needs GEMINI_API_KEY in .env; about 6 minutes on the free tier
```

Each run writes a new timestamped JSON file to `evaluation/results/`.

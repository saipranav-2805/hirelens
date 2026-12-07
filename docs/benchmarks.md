# Benchmark: screening quality, speed and cost

Measured on **2026-12-07** with **`gemini-3.5-flash-lite`**, running the same pipeline as `POST /api/screen` (Gemini extraction, then Gemini scoring). Nothing in this file is estimated. Every number comes from the raw output files in [`evaluation/results/`](../evaluation/results/):

- **Current** prompt: [`2026-12-07_1457_gemini-3.5-flash-lite.json`](../evaluation/results/2026-12-07_1457_gemini-3.5-flash-lite.json)
- **Before** the overqualification fix: [`2026-12-07_1434_gemini-3.5-flash-lite.json`](../evaluation/results/2026-12-07_1434_gemini-3.5-flash-lite.json)

## Headline numbers (current prompt)

| Metric | Pass 1 | Pass 2 |
|---|---|---|
| Shortlist decision matches the label | **25 / 25 (100%)** | 25 / 25 (100%) |
| Shortlist precision (shortlisted candidates who should be) | **100%** (0 false shortlists) | 100% |
| Shortlist recall (good candidates who got shortlisted) | **100%** (0 missed) | 100% |
| Score inside the expected range | 20 / 25 (80%) | 20 / 25 (80%) |
| Mean absolute error vs. range midpoint | 0.93 points | 0.97 points |
| Ranking quality: Spearman ρ, expected vs. actual score | **0.89** | 0.89 |
| Time per resume: median / mean / p95 | **2.52 s** / 2.71 s / 4.88 s | 2.55 s / 2.78 s / 5.39 s |
| Tokens per resume (both calls): input / output | 1,319 / 537 | 1,315 / 535 |
| Cost per resume at paid-tier prices | **$0.0017** (about $1.70 per 1,000 resumes) | $0.0017 |

**Repeatability:** the same 25 cases were run twice. 24 of 25 got the identical score, one moved by 1.0 point (case 8: 8.5 then 9.5), and **no shortlist decision changed**.

**Actual cost:** $0. The key is on Gemini's free tier. The paid-tier equivalent for all 50 screenings in this run (65,836 input and 26,802 output tokens) is $0.087.

## Prompt fix: overqualification (before → after)

The first run got one decision wrong. Case 12 is a senior SRE with every required skill, applying for a junior DevOps role. Gemini scored it 6.5 and wrote that 7 years of senior experience "creates a strong risk of underemployment and retention issues". That is a guess about the candidate's motives, not a skills gap.

The scoring rubric now says that extra seniority is not a gap. It also says the score must never be lowered for overqualification, retention risk, salary expectations or other guesses about motives. A unit test checks that the rule stays in the prompt. Then the full benchmark was run again, with the labels unchanged.

| Metric (pass 1) | Before | After |
|---|---|---|
| Shortlist accuracy | 96% (24/25) | **100%** (25/25) |
| Recall | 92.9% | **100%** |
| Precision | 100% | 100% |
| Score in range | 76% | 80% |
| MAE vs. midpoint | 0.99 | 0.93 |
| Spearman ρ | 0.90 | 0.89 |

Scores that changed in pass 1:

| # | Case | Before | After | Note |
|---|---|---|---|---|
| 12 | Senior SRE -> Junior DevOps | 6.5 (rejected) | **9.5 (shortlisted)** | the fix |
| 25 | Keyword-stuffed resume -> Senior Cloud | 1.5 | 3.5 | still rejected, still in range (1–4) |
| 15 | Fresh graduate -> Staff Engineer | 1.5 | 2.5 | still rejected, still in range (1–3.5) |
| 18 | Python/Flask -> Go + Kafka | 3.0 | 2.5 | still in range |

The side effect is that the two weakest-seniority cases (15 and 25) now score slightly higher. They stay well below the 7.0 shortlist bar, but this is the trade-off to watch if the prompt changes again.

## Method

1. **Dataset:** [`evaluation/dataset.json`](../evaluation/dataset.json) has 25 synthetic resume and job-description pairs. 14 are labelled "shortlist" and 11 "reject". Each has an expected score range and a one-line rationale.
   - Cases 1–7 come from the original project.
   - Cases 8–25 were added for this benchmark and committed (`9008d7c`) **before** the first full run. No label was changed after either run.
   - They cover direct matches, freshers, career changers, seniority gaps in both directions, a non-engineering role (product designer), and a keyword-stuffed resume with no real experience.
2. **Run:** `python evaluation/run_eval.py --repeat 2`
   - It goes through the extractor and scorer classes the API uses, at temperature 0.
   - Cases are paced about 4 s apart because of free-tier rate limits. When Gemini returned 429 the runner waited 60 s and retried. Those waits are **not** counted in latency.
   - Retries after Gemini 503 "overloaded" errors **are** counted.
3. **Metrics:**
   - A case is correct when the app's shortlist decision (score ≥ 7.0) equals the label.
   - Spearman ρ compares the order of the expected-range midpoints with the order of the actual scores, which measures ranking quality.
   - Cost = input tokens × $0.30/M + output tokens × $2.50/M. These are [Google's paid-tier prices](https://ai.google.dev/gemini-api/docs/pricing) for this model, checked 2026-12-07. Output includes thinking tokens.
4. **Environment:** run from a laptop in India against the public Gemini API, so latency includes the network round trip.

## Per-case results (current prompt)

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
| 8 | Fresher with ML projects -> ML Engineer Intern | 7.5–9.5 | Yes | 8.5 / 9.5 | Yes | ✅ | ✅ |
| 9 | Java Spring developer -> Python/Django backend role | 3.5–6.0 | No | 3.5 / 3.5 | No | ✅ | ✅ |
| 10 | Data Scientist -> Data Analyst role | 7.5–9.5 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 11 | Android (Kotlin) developer -> iOS (Swift) role | 3.0–5.5 | No | 1.5 / 1.5 | No | ✅ | ❌ |
| 12 | Senior SRE -> Junior DevOps role (overqualified) | 7.5–10.0 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 13 | QA automation engineer -> SDET role | 8.0–9.5 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 14 | Marketing manager -> Data Engineer role | 1.0–2.5 | No | 1.0 / 1.0 | No | ✅ | ✅ |
| 15 | Fresh graduate -> Staff Engineer (8+ years) | 1.0–3.5 | No | 2.5 / 2.5 | No | ✅ | ✅ |
| 16 | React developer with Node -> MERN full stack role | 8.0–9.5 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 17 | Data Engineer -> Data Engineer role | 8.5–10.0 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 18 | Python/Flask developer -> Go + Kafka backend role | 2.5–5.0 | No | 2.5 / 2.5 | No | ✅ | ✅ |
| 19 | NLP researcher -> production LLM engineer | 4.0–6.5 | No | 4.5 / 4.5 | No | ✅ | ✅ |
| 20 | Embedded C engineer -> Firmware role | 8.5–10.0 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 21 | Security analyst -> Frontend developer role | 1.0–3.0 | No | 1.0 / 1.0 | No | ✅ | ✅ |
| 22 | UI/UX designer -> Product Designer role | 8.5–10.0 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 23 | Fresher with MERN projects -> Junior Full Stack role | 7.5–9.0 | Yes | 9.5 / 9.5 | Yes | ✅ | ❌ |
| 24 | .NET developer -> .NET backend role | 8.5–10.0 | Yes | 9.5 / 9.5 | Yes | ✅ | ✅ |
| 25 | Keyword-stuffed resume with no real experience -> Senior Cloud role | 1.0–4.0 | No | 3.5 / 3.5 | No | ✅ | ✅ |

## What the results show

- **Every shortlist decision is correct**, in both passes, after the overqualification fix.
- **Scores are more extreme than the labels.** All five out-of-range scores fall outside their ranges on the extreme side:
  - Strong matches get 9.5 where the label expected at most 9.0 (cases 4, 23).
  - Partial matches get 1.5–2.5 where the label expected 3–6 (cases 3, 7, 11).
  - In pass 1, 13 of the 14 good candidates scored exactly 9.5, so the score does not separate a good fit from an excellent one. Spearman ρ 0.89 reflects the overall order, not fine ranking among top candidates.
- **Keyword stuffing does not work:** case 25 lists every required skill but has no engineering experience, and it scored 3.5. The model's justification points to the missing seniority and production experience.
- **Seniority is still checked when the candidate falls short:** the fresher applying for a staff role scored 2.5 (case 15). Only extra seniority stopped counting against the candidate.

## Limitations

- **Small and synthetic.** 25 cases is enough to catch large problems, not to report accuracy to one decimal place. 100% here means "no errors found in 25 cases", not "never wrong". The resumes and job descriptions are invented, and real resumes are messier.
- **Labels are not from recruiters.** Cases 1–7 come from the original project. Cases 8–25 were written with AI assistance during development and have not been reviewed by a recruiter or hiring manager.
- **Tuned on the test set.** The overqualification fix was made after seeing case 12 fail, so the "after" numbers are not from unseen data. The rule is general (it doesn't mention SRE or DevOps), but a fresh set of cases would be the honest check.
- **Text input only.** The benchmark sends resume text directly. PDF parsing is covered by the unit tests, not by this benchmark.
- **Blind mode was off** for this run, matching the API default. The UI turns it on by default.
- **Free-tier rate limits.** During the current run Gemini returned 429 (rate limit) 4 times and 503 (overloaded) 4 times. All of them recovered with retries, but a busy free-tier key will feel slower than the latency numbers here.
- **Free-tier privacy.** Google's pricing page says free-tier inputs are used to improve Google's products. Don't screen real candidates' resumes on a free-tier key.

## Reproduce

```bash
python evaluation/run_eval.py --repeat 2      # needs GEMINI_API_KEY in .env; about 6 minutes on the free tier
```

Each run writes a new timestamped JSON file to `evaluation/results/`.

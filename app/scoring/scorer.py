"""Fit scoring: structured resume + job description -> explainable `ScoringResult` via Gemini.

Returns a 1-10 match score, matched / missing skills, an experience-fit summary and a
short justification. The verdict and shortlist flag are recomputed in code from the
score, so they are always consistent with the configured threshold.
"""

import json
from typing import Optional

from app.config import settings
from app.llm import LLMResult, generate_structured
from app.models.resume import StructuredResume
from app.models.scoring import ScoringResult


def verdict_for(score: float) -> str:
    """Single source of truth for the verdict bands (also stated in the prompt)."""
    if score >= 7.5:
        return "Strong Fit"
    if score >= 5.5:
        return "Moderate Fit"
    return "Low Fit"


SCORING_SYSTEM_PROMPT = """You are a rigorous, objective Technical Hiring Screener.
Your job is to evaluate a candidate's structured resume against a specific Job Description (JD).

Scoring Rubric (1.0 to 10.0 scale):
- 9.0 – 10.0 (Exceptional Fit): Meets or exceeds all core technical skills, required experience level, and domain expertise with strong project proof.
- 7.0 – 8.9 (Strong Fit / Shortlist): Matches all core/critical technical skills; minor gaps in non-essential nice-to-haves.
- 5.0 – 6.9 (Moderate / Borderline Fit): Partial skill overlap (e.g. knows some frontend but lacks key backend/cloud requirements, or experience is slightly below what the role requires).
- 3.0 – 4.9 (Weak Fit): Substantial gaps in core stack (e.g. Python dev applying for C++ Embedded role, or fresh graduate applying for Lead Architect).
- 1.0 – 2.9 (Irrelevant / Low Fit): Completely different domain or zero overlap with requirements (e.g. chef, retail, non-tech applying for software engineering).

Evaluation Instructions:
1. Objectively identify which JD requirements are met (`matched_skills`) and which critical requirements are missing or weak (`missing_skills`).
2. Evaluate experience depth and seniority level alignment in `experience_fit_summary`. If the role requires Senior (4+ years) and the candidate has < 1 year, heavily penalize the score even if keywords match.
   More experience than the role asks for is NOT a gap: a candidate who meets every requirement and has extra seniority must score at least as high as one who just meets them.
   Never lower the score for overqualification, retention or "flight" risk, salary expectations, or any other guess about the candidate's motives. Judge only skills and experience against the JD.
3. Provide a clear, unbiased 2-3 sentence `justification` explicitly mentioning the overlapping and missing skills that justified the score.
4. Set `is_shortlisted` to true if `match_score` is >= {threshold}.
5. Set `verdict` to:
   - "Strong Fit" if score >= 7.5
   - "Moderate Fit" if 5.5 <= score < 7.5
   - "Low Fit" if score < 5.5
"""


class ResumeScorer:
    """Evaluates candidate fit against a job description with the configured Gemini model."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None, threshold: Optional[float] = None):
        self.api_key = api_key
        self.model = model
        self.threshold = threshold if threshold is not None else settings.score_threshold
        self.last_result: Optional[LLMResult] = None

    def _format_prompt(self, resume: StructuredResume, job_description: str) -> str:
        resume_json = json.dumps(resume.model_dump(), indent=2)
        return (
            f"### JOB DESCRIPTION:\n{job_description.strip()}\n\n"
            f"### CANDIDATE RESUME (Structured Data):\n{resume_json}\n\n"
            f"Please evaluate this candidate against the job description strictly according to the scoring rubric."
        )

    def score(self, resume: StructuredResume, job_description: str) -> ScoringResult:
        """Scores a structured resume against a job description."""
        if not job_description or not job_description.strip():
            raise ValueError("Job description cannot be empty.")
        result = generate_structured(
            system=SCORING_SYSTEM_PROMPT.format(threshold=self.threshold),
            user=self._format_prompt(resume, job_description),
            schema=ScoringResult,
            api_key=self.api_key,
            model=self.model,
        )
        self.last_result = result
        scored = result.parsed
        # Never trust the model for derived fields: recompute them from the score.
        scored.match_score = max(1.0, min(10.0, round(scored.match_score, 1)))
        scored.is_shortlisted = scored.match_score >= self.threshold
        scored.verdict = verdict_for(scored.match_score)
        return scored

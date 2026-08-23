"""Fit Scoring Engine.

Compares structured resume data against a job description (JD) using an LLM.
Returns an explainable, structured scoring evaluation including:
- Match score (1.0 to 10.0)
- Matched skills list
- Missing / gap skills list
- Experience fit summary
- Concise justification
"""

import json
import logging
from typing import Optional
from openai import OpenAI
from google import genai
from google.genai import types

from app.config import settings
from app.models.resume import StructuredResume
from app.models.scoring import ScoringResult

logger = logging.getLogger(__name__)

SCORING_SYSTEM_PROMPT = """You are a rigorous, objective Technical Hiring Screener.
Your job is to evaluate a candidate's structured resume against a specific Job Description (JD).

Scoring Rubric (1.0 to 10.0 scale):
- 9.0 – 10.0 (Exceptional Fit): Meets or exceeds all core technical skills, required experience level, and domain expertise with strong project proof.
- 7.0 – 8.9 (Strong Fit / Shortlist): Matches all core/critical technical skills; minor gaps in non-essential nice-to-haves.
- 5.0 – 6.9 (Moderate / Borderline Fit): Partial skill overlap (e.g. knows some frontend but lacks key backend/cloud requirements, or experience level is slightly mismatched).
- 3.0 – 4.9 (Weak Fit): Substantial gaps in core stack (e.g. Python dev applying for C++ Embedded role, or fresh graduate applying for Lead Architect).
- 1.0 – 2.9 (Irrelevant / Low Fit): Completely different domain or zero overlap with requirements.

Evaluation Instructions:
1. Objectively identify which JD requirements are met (`matched_skills`) and which critical requirements are missing or weak (`missing_skills`).
2. Evaluate experience depth and seniority level alignment in `experience_fit_summary`.
3. Provide a clear, unbiased 2-3 sentence `justification` explaining why the score was awarded.
4. Set `is_shortlisted` to true if `match_score` is >= {threshold}.
5. Set `verdict` to:
   - "Strong Fit" if score >= 7.5
   - "Moderate Fit" if 5.5 <= score < 7.5
   - "Low Fit" if score < 5.5
"""


class ResumeScorer:
    """Evaluates candidate fit against a job description using LLM structured output."""

    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        threshold: Optional[float] = None,
    ):
        self.provider = (provider or settings.llm_provider).lower()
        self.api_key = api_key
        self.model = model
        self.threshold = threshold if threshold is not None else settings.score_threshold

    def _format_prompt(self, resume: StructuredResume, job_description: str) -> str:
        resume_json = json.dumps(resume.model_dump(), indent=2)
        return (
            f"### JOB DESCRIPTION:\n{job_description.strip()}\n\n"
            f"### CANDIDATE RESUME (Structured Data):\n{resume_json}\n\n"
            f"Please evaluate this candidate against the job description strictly according to the scoring rubric."
        )

    def _score_with_openai(self, resume: StructuredResume, job_description: str) -> ScoringResult:
        key = self.api_key or settings.openai_api_key
        if not key or key.startswith("mock_") or key == "your_openai_api_key_here":
            raise ValueError("OpenAI API key is missing or not configured in .env.")

        client = OpenAI(api_key=key)
        model_name = self.model or settings.openai_model
        system_prompt = SCORING_SYSTEM_PROMPT.format(threshold=self.threshold)

        response = client.beta.chat.completions.parse(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": self._format_prompt(resume, job_description)},
            ],
            response_format=ScoringResult,
            temperature=0.2,  # Low temperature for consistent scoring
        )
        result = response.choices[0].message.parsed
        # Enforce threshold consistency
        result.is_shortlisted = result.match_score >= self.threshold
        return result

    def _score_with_gemini(self, resume: StructuredResume, job_description: str) -> ScoringResult:
        key = self.api_key or settings.gemini_api_key
        if not key or key.startswith("mock_") or key == "your_gemini_api_key_here":
            raise ValueError("Gemini API key is missing or not configured in .env.")

        client = genai.Client(api_key=key)
        model_name = self.model or settings.gemini_model
        system_prompt = SCORING_SYSTEM_PROMPT.format(threshold=self.threshold)

        prompt = f"{system_prompt}\n\n{self._format_prompt(resume, job_description)}"
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ScoringResult,
                temperature=0.2,
            ),
        )
        data = json.loads(response.text)
        result = ScoringResult.model_validate(data)
        result.is_shortlisted = result.match_score >= self.threshold
        return result

    def score(self, resume: StructuredResume, job_description: str) -> ScoringResult:
        """Scores candidate resume against job description."""
        if not job_description or len(job_description.strip()) == 0:
            raise ValueError("Job description cannot be empty.")

        if self.provider == "openai":
            return self._score_with_openai(resume, job_description)
        elif self.provider == "gemini":
            return self._score_with_gemini(resume, job_description)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

"""Fit Scoring Engine.

Compares structured resume data against a job description (JD) using an LLM or deterministic rubric.
Returns an explainable, structured scoring evaluation including:
- Match score (1.0 to 10.0)
- Matched skills list
- Missing / gap skills list
- Seniority & experience fit summary
- Concise justification citing specific skills
"""

import re
import json
import logging
from typing import Optional, List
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
- 1.0 – 2.9 (Irrelevant / Low Fit): Completely different domain or zero overlap with requirements (e.g. chef, retail, non-tech applying for software engineering).

Evaluation Instructions:
1. Objectively identify which JD requirements are met (`matched_skills`) and which critical requirements are missing or weak (`missing_skills`).
2. Evaluate experience depth and seniority level alignment in `experience_fit_summary`. If the role requires Senior (4+ years) and the candidate has < 1 year, heavily penalize the score even if keywords match.
3. Provide a clear, unbiased 2-3 sentence `justification` explicitly mentioning the overlapping and missing skills that justified the score.
4. Set `is_shortlisted` to true if `match_score` is >= {threshold}.
5. Set `verdict` to:
   - "Strong Fit" if score >= 7.5
   - "Moderate Fit" if 5.5 <= score < 7.5
   - "Low Fit" if score < 5.5
"""


class ResumeScorer:
    """Evaluates candidate fit against a job description using LLM structured output or deterministic scoring."""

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
            temperature=0.0,  # Zero temperature for deterministic, reproducible scoring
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
                temperature=0.0,
            ),
        )
        data = json.loads(response.text)
        result = ScoringResult.model_validate(data)
        result.is_shortlisted = result.match_score >= self.threshold
        return result

    def _score_mock(self, resume: StructuredResume, job_description: str) -> ScoringResult:
        """Deterministic scoring rubric for verification and offline testing."""
        jd_lower = job_description.lower()
        
        all_candidate_skills = (
            resume.skills.technical_skills +
            resume.skills.tools_and_frameworks +
            resume.skills.soft_skills
        )
        candidate_skills_lower = {s.lower() for s in all_candidate_skills}

        # Extract requirements mentioned in JD
        TECH_CATALOG = [
            "python", "fastapi", "flask", "django", "sql", "postgresql", "mysql", "redis",
            "docker", "kubernetes", "aws", "gcp", "azure", "react", "javascript", "typescript",
            "golang", "c++", "java", "terraform", "ci/cd", "git", "linux", "pytorch", "opencv"
        ]
        
        jd_reqs = [t for t in TECH_CATALOG if re.search(rf"\b{re.escape(t)}\b", jd_lower)]
        
        # Check non-tech / completely irrelevant domain
        non_tech_keywords = ["chef", "cook", "culinary", "restaurant", "baking", "pastry", "driver", "carpenter"]
        is_irrelevant_profession = any(
            k in resume.summary.lower() if resume.summary else False for k in non_tech_keywords
        ) or any(
            any(k in exp.role.lower() for k in non_tech_keywords) for exp in resume.experience
        )

        if is_irrelevant_profession and len(candidate_skills_lower.intersection(set(jd_reqs))) == 0:
            return ScoringResult(
                match_score=1.5,
                verdict="Low Fit",
                is_shortlisted=False,
                matched_skills=[],
                missing_skills=[t.capitalize() for t in jd_reqs[:5]],
                experience_fit_summary="Background is in a completely unrelated domain with zero software engineering alignment.",
                justification="Candidate has no software development experience or technical skill overlap with the job description.",
            )

        matched = []
        missing = []
        for req in jd_reqs:
            if req in candidate_skills_lower or any(req in cs for cs in candidate_skills_lower):
                matched.append(req.capitalize())
            else:
                missing.append(req.capitalize())

        # If JD didn't match known tech catalog, extract simple words
        if not jd_reqs:
            matched = [s for s in all_candidate_skills if s.lower() in jd_lower]
            missing = []

        total_reqs = len(matched) + len(missing)
        skill_ratio = (len(matched) / total_reqs) if total_reqs > 0 else 0.0

        # Experience & Seniority alignment
        requires_senior = any(w in jd_lower for w in ["senior", "lead", "staff", "architect", "4+", "5+", "5 years", "4 years"])
        candidate_years = resume.total_years_experience or 0.0
        
        base_score = 1.0 + (skill_ratio * 7.5)  # 1.0 to 8.5 base on skills

        # Seniority bonus / penalty
        if requires_senior:
            if candidate_years >= 4.0:
                base_score += 1.5  # Senior match bonus (up to 10.0)
            elif candidate_years < 1.5:
                base_score -= 2.5  # Heavy penalty for junior applying for senior role
        else:
            if candidate_years >= 1.0:
                base_score += 1.0

        score = max(1.0, min(10.0, round(base_score, 1)))
        is_shortlisted = score >= self.threshold
        verdict = "Strong Fit" if score >= 7.5 else ("Moderate Fit" if score >= 5.5 else "Low Fit")

        matched_str = ", ".join(matched) if matched else "None"
        missing_str = ", ".join(missing) if missing else "None"

        if total_reqs == 1 and len(matched) == 1:
            justification = f"Matches on: {matched_str}. No other technical requirements were listed in the job description to compare against."
        elif total_reqs == 1 and len(missing) == 1:
            justification = f"Missing required skill: {missing_str}. No matching skills found in resume for this position."
        elif len(matched) == 0:
            justification = f"No matching skills found in resume. Missing from job requirements: {missing_str}."
        elif len(missing) == 0:
            justification = f"Matches on all listed requirements: {matched_str}."
        else:
            justification = f"Matches on: {matched_str} ({len(matched)} of {total_reqs} listed requirements). Missing from job requirements: {missing_str}."

        if candidate_years == 0.0:
            if requires_senior:
                exp_summary = "Entry-level candidate (no full-time experience stated) applying for a senior-level position."
            else:
                exp_summary = "Entry-level candidate / student (no full-time industry tenure stated)."
        elif candidate_years >= 4.0 and requires_senior:
            exp_summary = f"Senior candidate with {candidate_years:.1f} years of experience, meeting the senior role expectations."
        elif requires_senior and candidate_years < 2.0:
            exp_summary = f"Candidate has {candidate_years:.1f} years of experience, below the senior-level requirement (4+ years)."
        else:
            exp_summary = f"Documented experience: {candidate_years:.1f} years."

        return ScoringResult(
            match_score=score,
            verdict=verdict,
            is_shortlisted=is_shortlisted,
            matched_skills=matched,
            missing_skills=missing,
            experience_fit_summary=exp_summary,
            justification=justification,
            is_blind_screened=False,
        )

    def score(self, resume: StructuredResume, job_description: str) -> ScoringResult:
        """Scores candidate resume against job description."""
        if not job_description or len(job_description.strip()) == 0:
            raise ValueError("Job description cannot be empty.")

        if self.provider == "mock":
            return self._score_mock(resume, job_description)
        elif self.provider == "openai":
            return self._score_with_openai(resume, job_description)
        elif self.provider == "gemini":
            return self._score_with_gemini(resume, job_description)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

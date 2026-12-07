"""Pydantic schemas for candidate match evaluation and scoring.

Defines the output structure for the LLM scoring engine, ensuring
transparent, explainable evaluation with skill breakdown and justification.
"""

from typing import List

from pydantic import BaseModel, Field


class ScoringResult(BaseModel):
    match_score: float = Field(
        description="Fit rating on a scale from 1.0 (least fit) to 10.0 (perfect fit)"
    )
    verdict: str = Field(
        description="Category verdict: 'Strong Fit', 'Moderate Fit', or 'Low Fit'"
    )
    is_shortlisted: bool = Field(
        description="True if the match score meets or exceeds the shortlisting threshold"
    )
    matched_skills: List[str] = Field(
        default_factory=list,
        description="Key skills and requirements from the JD that are clearly evidenced in the resume"
    )
    missing_skills: List[str] = Field(
        default_factory=list,
        description="Critical skills or requirements in the JD that are absent or poorly supported in the resume"
    )
    experience_fit_summary: str = Field(
        description="A 1-2 sentence analysis of seniority, domain relevance, and experience level alignment"
    )
    justification: str = Field(
        description="2-3 concise sentences summarizing why this score was awarded and whether to interview"
    )
    is_blind_screened: bool = Field(
        default=False,
        description="True if personal identifying information was redacted prior to scoring"
    )


class ScreeningResponse(BaseModel):
    candidate_name: str
    job_title_or_snippet: str
    scoring: ScoringResult
    structured_resume: dict
    is_blind_screened: bool = False

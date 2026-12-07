"""Shared test setup. Runs before any app module is imported.

- No real Gemini calls: the key is blanked, and the `fake_gemini` fixture replaces
  the LLM call with canned responses and records every prompt it receives.
- SQLite points at a throwaway file, never ./resumes.db.
"""

import os
import tempfile

_TMP_DIR = tempfile.mkdtemp(prefix="resume-screener-tests-")
os.environ["APP_ENV"] = "test"
os.environ["GEMINI_API_KEY"] = ""
os.environ["DATABASE_PATH"] = os.path.join(_TMP_DIR, "test.db")
os.environ["CORS_ORIGINS"] = ""

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.llm import LLMResult  # noqa: E402
from app.main import app  # noqa: E402
from app.models.resume import ContactInfo, SkillSet, StructuredResume, WorkExperience  # noqa: E402
from app.models.scoring import ScoringResult  # noqa: E402

SESSION_ID = "test-session-0001"


class FakeGemini:
    """Stands in for `generate_structured`. Configure `.resume` / `.scoring`; inspect `.prompts`."""

    def __init__(self):
        self.prompts: list[str] = []
        self.resume = StructuredResume(
            candidate_name="Jane Doe",
            contact_info=ContactInfo(email="jane@example.com"),
            skills=SkillSet(technical_skills=["Python"], tools_and_frameworks=["FastAPI", "Docker"]),
            experience=[WorkExperience(role="Backend Engineer", company="Acme", duration="2020 - 2023")],
            total_years_experience=3.0,
        )
        self.scoring = ScoringResult(
            match_score=8.2,
            verdict="Strong Fit",
            is_shortlisted=True,
            matched_skills=["Python", "FastAPI", "Docker"],
            missing_skills=[],
            experience_fit_summary="3 years of relevant backend work.",
            justification="Matches all listed requirements.",
        )
        self.error: Exception | None = None

    def __call__(self, system, user, schema, api_key=None, model=None):
        self.prompts.append(user)
        if self.error:
            raise self.error
        parsed = self.resume if schema is StructuredResume else self.scoring
        return LLMResult(parsed=parsed.model_copy(deep=True), input_tokens=1000, output_tokens=200, latency_s=0.01, model="fake")


@pytest.fixture
def fake_gemini(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr("app.extraction.extractor.generate_structured", fake)
    monkeypatch.setattr("app.scoring.scorer.generate_structured", fake)
    return fake


@pytest.fixture
def client():
    with TestClient(app, headers={"X-Session-Id": SESSION_ID}) as c:
        yield c

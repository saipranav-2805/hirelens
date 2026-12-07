"""Integration and unit tests for FastAPI endpoints."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.resume import ContactInfo, Education, SkillSet, StructuredResume, WorkExperience
from app.models.scoring import ScoringResult
from app.storage.db import init_db

client = TestClient(app, headers={"X-Session-Id": "test-session-0001"})


@pytest.fixture(autouse=True)
def setup_database():
    """Ensure clean test database setup."""
    init_db()


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "llm_provider" in data


def test_extract_empty_input_returns_400():
    response = client.post("/api/extract", data={})
    assert response.status_code == 400
    assert "Must provide either" in response.json()["detail"]


def test_extract_empty_string_returns_400():
    response = client.post("/api/extract", data={"resume_text": "   "})
    assert response.status_code == 400
    assert "empty or contains only whitespace" in response.json()["detail"]


def test_screen_empty_jd_returns_400():
    response = client.post(
        "/api/screen",
        data={"job_description": "   ", "resume_text": "Experienced Python Developer"}
    )
    assert response.status_code == 400
    assert "Job description is required" in response.json()["detail"]


def test_screen_scanned_pdf_returns_422():
    # Empty 10-byte corrupted mock binary
    corrupt_file = ("resume.pdf", b"%PDF-1.4\nfake content\n%%EOF", "application/pdf")
    response = client.post(
        "/api/screen",
        data={"job_description": "We need a Python developer."},
        files={"resume_file": corrupt_file}
    )
    assert response.status_code in [400, 422]


@patch("app.extraction.extractor.ResumeExtractor.extract")
@patch("app.scoring.scorer.ResumeScorer.score")
def test_screen_end_to_end_success(mock_score, mock_extract):
    """Verifies complete screening pipeline with mocked LLM outputs."""
    # 1. Mock StructuredResume output
    mock_extract.return_value = StructuredResume(
        candidate_name="Jane Doe",
        contact_info=ContactInfo(email="jane.doe@example.com", phone="123-456-7890"),
        summary="Senior Backend Engineer with 5 years experience.",
        skills=SkillSet(
            technical_skills=["Python", "SQL", "FastAPI"],
            tools_and_frameworks=["Docker", "AWS", "Git"],
            soft_skills=["Communication", "Leadership"],
        ),
        experience=[
            WorkExperience(
                role="Senior Backend Engineer",
                company="Tech Solutions",
                duration="2021 - Present",
                key_responsibilities=["Architected REST APIs handling 50k RPS", "Led team of 4 engineers"],
            )
        ],
        education=[
            Education(degree="B.Tech Computer Science", institution="State University", graduation_year="2020")
        ],
        total_years_experience=5.0,
    )

    # 2. Mock ScoringResult output
    mock_score.return_value = ScoringResult(
        match_score=9.2,
        verdict="Strong Fit",
        is_shortlisted=True,
        matched_skills=["Python", "FastAPI", "Docker", "AWS"],
        missing_skills=[],
        experience_fit_summary="5+ years directly aligned with senior backend engineering role.",
        justification="Candidate demonstrates outstanding alignment with core stack and proven leadership.",
    )

    # 3. Call endpoint
    response = client.post(
        "/api/screen",
        data={
            "resume_text": "Jane Doe - Senior Backend Engineer with Python, FastAPI, Docker, AWS",
            "job_description": "Looking for a Senior Python Developer with FastAPI and AWS experience.",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["candidate_name"] == "Jane Doe"
    assert data["scoring"]["match_score"] == 9.2
    assert data["scoring"]["is_shortlisted"] is True
    assert "FastAPI" in data["scoring"]["matched_skills"]
    assert data["structured_resume"]["candidate_name"] == "Jane Doe"

    # 4. Verify record was stored in SQLite history
    history_response = client.get("/api/history")
    assert history_response.status_code == 200
    history_data = history_response.json()
    assert len(history_data) >= 1
    assert history_data[0]["candidate_name"] == "Jane Doe"
    assert history_data[0]["match_score"] == 9.2

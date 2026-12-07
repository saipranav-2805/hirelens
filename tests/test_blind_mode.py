"""Test Suite for Blind Screening Mode & PII Anonymization."""

import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.parsing.anonymizer import ResumeAnonymizer

client = TestClient(app, headers={"X-Session-Id": "test-session-0001"})


def test_anonymizer_redacts_all_pii():
    """Verify that names, emails, phones, URLs, and locations are fully redacted."""
    raw_text = (
        "Sarah Jenkins\n"
        "sarah.jenkins@techcorp.com | (555) 432-1098 | Austin, TX\n"
        "linkedin.com/in/sarahjenkins | github.com/sjenkins\n\n"
        "SUMMARY\n"
        "Senior Cloud Architect with 6 years experience in AWS, Kubernetes, and Terraform.\n"
        "Sarah Jenkins led cloud migrations for Fortune 500 clients."
    )

    anonymized, identities = ResumeAnonymizer.redact_pii(raw_text)

    # 1. Check preserved identities
    assert identities["candidate_name"] == "Sarah Jenkins"
    assert identities["email"] == "sarah.jenkins@techcorp.com"
    assert identities["phone"] == "(555) 432-1098"

    # 2. Check that identifying markers are gone from anonymized text
    assert "Sarah Jenkins" not in anonymized
    assert "sarah.jenkins@techcorp.com" not in anonymized
    assert "(555) 432-1098" not in anonymized
    assert "linkedin.com/in/sarahjenkins" not in anonymized
    assert "github.com/sjenkins" not in anonymized
    assert "Austin, TX" not in anonymized

    # 3. Check that redaction placeholders are present
    assert "[CANDIDATE_NAME_REDACTED]" in anonymized or "[NAME_REDACTED]" in anonymized
    assert "[EMAIL_REDACTED]" in anonymized
    assert "[PHONE_REDACTED]" in anonymized

    # 4. Check that technical skills and experience are preserved untouched
    assert "AWS" in anonymized
    assert "Kubernetes" in anonymized
    assert "Terraform" in anonymized
    assert "6 years experience" in anonymized


def test_api_screen_with_blind_mode_enabled():
    """Verify that the API returns is_blind_screened=True and preserves real name in response header."""
    resume_text = (
        "John Doe\n"
        "john.doe@example.com | (555) 123-4567\n"
        "Senior Python Engineer with 5 years experience in FastAPI, Redis, and PostgreSQL."
    )
    jd_text = "Looking for a Senior Python Developer with FastAPI."

    response = client.post(
        "/api/screen-json",
        json={
            "resume_text": resume_text,
            "job_description": jd_text,
            "blind_mode": True
        }
    )

    assert response.status_code == 200
    data = response.json()
    assert data["is_blind_screened"] is True
    assert data["scoring"]["is_blind_screened"] is True
    assert data["candidate_name"] == "John Doe"

    # Verify history persists blind mode
    hist_response = client.get("/api/history")
    assert hist_response.status_code == 200
    records = hist_response.json()
    assert len(records) > 0
    assert records[0]["is_blind_screened"] is True

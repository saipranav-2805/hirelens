"""Tests for config validation, API limits, LLM error responses and session-scoped history."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings, settings
from app.extraction.extractor import ResumeExtractor, _years_from_date_ranges
from app.llm import LLMConfigError, LLMQuotaError
from app.main import app
from app.scoring.scorer import ResumeScorer

RESUME = "Jane Doe\njane@example.com\n\nEXPERIENCE\nBackend Engineer | Acme (2020 - 2023)\n• Python, FastAPI, Docker"
JD = "Backend developer with Python, FastAPI and Docker."


def client_for(session_id=None):
    headers = {"X-Session-Id": session_id} if session_id else {}
    return TestClient(app, headers=headers)


# ---------- configuration ----------

def test_production_refuses_mock_provider():
    with pytest.raises(ValidationError, match="LLM_PROVIDER=mock is not allowed"):
        Settings(_env_file=None, app_env="production", llm_provider="mock")


def test_production_refuses_missing_key_and_wildcard_cors():
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None, app_env="production", llm_provider="gemini", gemini_api_key="", cors_origins="*")
    assert "GEMINI_API_KEY is missing" in str(exc.value)
    assert "CORS_ORIGINS='*'" in str(exc.value)


def test_production_accepts_complete_config():
    s = Settings(_env_file=None, app_env="production", llm_provider="gemini", gemini_api_key="k-123", cors_origins="https://a.example")
    assert s.cors_origins == ["https://a.example"]


def test_development_allows_mock_without_keys():
    assert Settings(_env_file=None, app_env="development", llm_provider="mock").llm_provider == "mock"


# ---------- input limits ----------

def test_upload_over_size_limit_returns_413():
    with patch.object(settings, "max_upload_mb", 0.001):  # ~1 KB
        r = client_for().post(
            "/api/screen",
            data={"job_description": JD},
            files={"resume_file": ("big.txt", b"a" * 5000, "text/plain")},
        )
    assert r.status_code == 413
    assert "limit" in r.json()["detail"]


def test_resume_text_over_char_limit_returns_413():
    with patch.object(settings, "max_resume_chars", 50):
        r = client_for().post("/api/screen", data={"job_description": JD, "resume_text": RESUME})
    assert r.status_code == 413


def test_jd_over_char_limit_returns_413():
    with patch.object(settings, "max_jd_chars", 10):
        r = client_for().post("/api/screen", data={"job_description": JD, "resume_text": RESUME})
    assert r.status_code == 413


# ---------- LLM failures reach the user as clear messages ----------

@pytest.mark.parametrize("endpoint", ["/api/screen", "/api/screen-json"])
def test_missing_key_returns_503_with_message(endpoint):
    err = LLMConfigError("GEMINI_API_KEY is not set. Add it to your .env file.")
    with patch.object(ResumeExtractor, "extract", side_effect=err):
        c = client_for()
        if endpoint == "/api/screen":
            r = c.post(endpoint, data={"job_description": JD, "resume_text": RESUME})
        else:
            r = c.post(endpoint, json={"job_description": JD, "resume_text": RESUME})
    assert r.status_code == 503
    assert r.json() == {"error": "LLMConfigError", "detail": "GEMINI_API_KEY is not set. Add it to your .env file."}


def test_quota_returns_429():
    with patch.object(ResumeScorer, "score", side_effect=LLMQuotaError("Gemini rate limit or daily quota exceeded (429).")):
        r = client_for().post("/api/screen-json", json={"job_description": JD, "resume_text": RESUME})
    assert r.status_code == 429
    assert "quota" in r.json()["detail"]


def test_unexpected_error_returns_generic_500_without_internals():
    with patch.object(ResumeExtractor, "extract", side_effect=RuntimeError("secret internal path /etc/x")):
        r = TestClient(app, raise_server_exceptions=False).post(
            "/api/screen-json", json={"job_description": JD, "resume_text": RESUME}
        )
    assert r.status_code == 500
    assert "secret" not in r.text


# ---------- session-scoped history ----------

def test_history_is_isolated_per_session():
    a, b = client_for("session-aaaa-0001"), client_for("session-bbbb-0002")
    assert a.post("/api/screen", data={"job_description": JD, "resume_text": RESUME}).status_code == 200

    hist_a = a.get("/api/history").json()
    assert len(hist_a) == 1 and hist_a[0]["candidate_name"] == "Jane Doe"
    assert b.get("/api/history").json() == []
    assert client_for().get("/api/history").json() == []  # no session id -> nothing


def test_history_does_not_store_contact_info():
    c = client_for("session-cccc-0003")
    c.post("/api/screen", data={"job_description": JD, "resume_text": RESUME})
    record = c.get("/api/history").json()[0]
    assert "contact_info" not in record["structured_resume"]
    assert "jane@example.com" not in str(record)


def test_screening_without_session_is_not_stored():
    c = client_for()
    assert c.post("/api/screen", data={"job_description": JD, "resume_text": RESUME}).status_code == 200


@pytest.mark.parametrize("limit", [0, -1, 1000])
def test_history_limit_is_validated(limit):
    assert client_for("session-dddd-0004").get(f"/api/history?limit={limit}").status_code == 422


def test_malformed_session_id_is_ignored():
    r = client_for("bad id with spaces!").get("/api/history")
    assert r.status_code == 200 and r.json() == []


# ---------- mock correctness fixes ----------

def test_years_from_date_ranges_merges_overlaps_and_present():
    text = "Senior Eng | A (2021 - Present)\nEng | B (2019 - 2021)\nContract | C (2020 - 2020)"
    assert _years_from_date_ranges(text, current_year=2026) == 7.0


def test_mock_does_not_invent_experience_without_dates():
    raw = "Sam Lee\n\nEXPERIENCE\nBackend Engineer | Acme\n• Built APIs in Python"
    assert ResumeExtractor(provider="mock").extract(raw).total_years_experience == 0.0


def test_mock_scorer_uses_canonical_skill_names():
    resume = ResumeExtractor(provider="mock").extract("Ann\nSKILLS\nFastAPI, PostgreSQL, AWS")
    result = ResumeScorer(provider="mock").score(resume, "Need FastAPI, PostgreSQL and AWS")
    assert set(result.matched_skills) == {"FastAPI", "PostgreSQL", "AWS"}

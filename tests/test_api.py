"""API behaviour: happy path, validation, limits, error responses, history, config."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings, settings
from app.llm import LLMConfigError, LLMQuotaError, LLMTimeoutError, LLMUnavailableError
from app.main import app

RESUME = "Jane Doe\njane@example.com\n\nEXPERIENCE\nBackend Engineer | Acme (2020 - 2023)\n• Python, FastAPI, Docker"
JD = "Backend developer with Python, FastAPI and Docker."


def screen(client, **data):
    payload = {"job_description": JD, "resume_text": RESUME}
    payload.update(data)
    return client.post("/api/screen", data=payload)


# ---------- happy path ----------

def test_health_reports_model_and_key_state(client):
    data = client.get("/health").json()
    assert data["status"] == "healthy"
    assert data["llm_model"] == settings.gemini_model
    assert data["api_key_configured"] is False  # tests never use a real key


def test_screen_returns_full_response_and_saves_history(client, fake_gemini):
    r = screen(client)
    assert r.status_code == 200
    body = r.json()
    assert body["candidate_name"] == "Jane Doe"
    assert body["scoring"]["match_score"] == 8.2
    assert body["scoring"]["verdict"] == "Strong Fit"
    assert set(body["scoring"]) >= {"matched_skills", "missing_skills", "justification", "experience_fit_summary", "is_shortlisted"}
    assert body["structured_resume"]["skills"]["tools_and_frameworks"] == ["FastAPI", "Docker"]

    history = client.get("/api/history").json()
    assert history[0]["candidate_name"] == "Jane Doe"
    assert history[0]["match_score"] == 8.2


def test_screen_accepts_pdf_upload(client, fake_gemini):
    with open("sample_data/senior_python_resume.pdf", "rb") as f:
        r = client.post("/api/screen", data={"job_description": JD}, files={"resume_file": ("cv.pdf", f, "application/pdf")})
    assert r.status_code == 200
    assert "Alex Rivera" in fake_gemini.prompts[0]


# ---------- input validation ----------

@pytest.mark.parametrize("data,status,message", [
    ({"job_description": "   "}, 400, "Job description is required"),
    ({"resume_text": "  \n\t "}, 400, "empty or contains only whitespace"),
])
def test_blank_inputs_return_400(client, fake_gemini, data, status, message):
    r = screen(client, **data)
    assert r.status_code == status
    assert message in r.json()["detail"]
    assert fake_gemini.prompts == []


def test_missing_resume_returns_400(client):
    r = client.post("/api/screen", data={"job_description": JD})
    assert r.status_code == 400
    assert "Must provide either" in r.json()["detail"]


def test_missing_jd_field_returns_422(client):
    assert client.post("/api/screen", data={"resume_text": RESUME}).status_code == 422


@pytest.mark.parametrize("filename,content,status", [
    ("empty.pdf", b"", 400),
    ("broken.pdf", b"%PDF-1.4\nfake content\n%%EOF", 422),
    ("cv.docx", b"hello", 400),
])
def test_bad_files_are_rejected(client, filename, content, status):
    r = client.post("/api/screen", data={"job_description": JD}, files={"resume_file": (filename, content, "application/octet-stream")})
    assert r.status_code == status


def test_upload_over_size_limit_returns_413(client):
    with patch.object(settings, "max_upload_mb", 0.001):  # ~1 KB
        r = client.post("/api/screen", data={"job_description": JD}, files={"resume_file": ("big.txt", b"a" * 5000, "text/plain")})
    assert r.status_code == 413


@pytest.mark.parametrize("limit_name", ["max_resume_chars", "max_jd_chars"])
def test_text_over_char_limit_returns_413(client, limit_name):
    with patch.object(settings, limit_name, 10):
        assert screen(client).status_code == 413


# ---------- Gemini failures become clear responses ----------

@pytest.mark.parametrize("error,status", [
    (LLMConfigError("GEMINI_API_KEY is not set."), 503),
    (LLMQuotaError("Gemini rate limit or daily quota exceeded (429)."), 429),
    (LLMTimeoutError("Gemini did not respond within 45s."), 504),
    (LLMUnavailableError("Gemini temporarily unavailable (503)."), 503),
])
def test_llm_errors_map_to_status_and_message(client, fake_gemini, error, status):
    fake_gemini.error = error
    r = screen(client)
    assert r.status_code == status
    assert r.json() == {"error": type(error).__name__, "detail": str(error)}


def test_missing_key_without_fake_returns_503(client):
    r = screen(client)  # no fake_gemini: the real client sees an empty key
    assert r.status_code == 503
    assert "GEMINI_API_KEY is not set" in r.json()["detail"]


def test_unexpected_error_returns_generic_500(fake_gemini):
    fake_gemini.error = RuntimeError("secret internal path /etc/x")
    with TestClient(app, raise_server_exceptions=False, headers={"X-Session-Id": "session-err-0001"}) as c:
        r = screen(c)
    assert r.status_code == 500
    assert "secret" not in r.text


# ---------- session-scoped history ----------

def test_history_is_isolated_per_session(fake_gemini):
    with TestClient(app, headers={"X-Session-Id": "session-aaaa-0001"}) as a, \
         TestClient(app, headers={"X-Session-Id": "session-bbbb-0002"}) as b, \
         TestClient(app) as anonymous:
        assert screen(a).status_code == 200
        assert len(a.get("/api/history").json()) == 1
        assert b.get("/api/history").json() == []
        assert anonymous.get("/api/history").json() == []
        assert screen(anonymous).status_code == 200  # works, just not stored


def test_history_does_not_store_contact_info(fake_gemini):
    with TestClient(app, headers={"X-Session-Id": "session-cccc-0003"}) as c:
        screen(c)
        record = c.get("/api/history").json()[0]
    assert "contact_info" not in record["structured_resume"]
    assert "jane@example.com" not in str(record)


@pytest.mark.parametrize("limit", [0, -1, 1000])
def test_history_limit_is_validated(client, limit):
    assert client.get(f"/api/history?limit={limit}").status_code == 422


def test_malformed_session_id_is_ignored():
    with TestClient(app, headers={"X-Session-Id": "bad id!"}) as c:
        assert c.get("/api/history").json() == []


# ---------- configuration ----------

def test_production_refuses_missing_key_and_wildcard_cors():
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None, app_env="production", gemini_api_key="", cors_origins="*")
    assert "GEMINI_API_KEY is missing" in str(exc.value)
    assert "CORS_ORIGINS='*'" in str(exc.value)


def test_production_accepts_complete_config():
    s = Settings(_env_file=None, app_env="production", gemini_api_key="k-123", cors_origins="https://a.example, https://b.example/")
    assert s.cors_origins == ["https://a.example", "https://b.example"]


def test_development_starts_without_key():
    assert Settings(_env_file=None, app_env="development", gemini_api_key="").app_env == "development"

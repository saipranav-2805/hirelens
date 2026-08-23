"""Test Suite 4: API Level Contract and Error Status Verification.

Verifies:
1. Endpoint error codes: failures return proper 4xx/5xx HTTP codes, NOT 200 with hidden errors.
2. Missing required fields return 400/422, never unhandled 500.
3. Successful responses return clean schema conforming to Swagger OpenAPI contracts.
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_api_extract_missing_inputs_returns_400():
    """Verify omitting both file and text returns HTTP 400."""
    response = client.post("/api/extract", data={})
    assert response.status_code == 400
    assert "detail" in response.json()
    assert response.status_code != 200


def test_api_extract_whitespace_text_returns_400():
    """Verify whitespace-only text returns HTTP 400."""
    response = client.post("/api/extract", data={"resume_text": "   \n\t   "})
    assert response.status_code == 400
    assert "detail" in response.json()


def test_api_screen_missing_jd_returns_400():
    """Verify missing or empty JD returns HTTP 400."""
    response = client.post(
        "/api/screen",
        data={"job_description": "   ", "resume_text": "Jane Doe - Python Developer"}
    )
    assert response.status_code == 400
    assert response.status_code != 200


def test_api_screen_json_missing_fields_returns_422_or_400():
    """Verify missing JSON body fields return 422 validation error."""
    # Missing job_description in JSON payload
    response = client.post(
        "/api/screen-json",
        json={"resume_text": "Some text"}
    )
    assert response.status_code == 422
    assert response.status_code != 200
    assert response.status_code != 500


def test_api_screen_json_empty_jd_returns_400():
    """Verify empty JD in JSON payload returns 400."""
    response = client.post(
        "/api/screen-json",
        json={"resume_text": "Some text", "job_description": "   "}
    )
    assert response.status_code == 400
    assert response.status_code != 200


def test_api_screen_corrupted_file_returns_422():
    """Verify corrupted PDF upload returns HTTP 422 (Unprocessable Content)."""
    corrupted_bytes = b"%PDF-1.4\nFake corrupted body with no EOF"
    response = client.post(
        "/api/screen",
        data={"job_description": "We need a Python developer."},
        files={"resume_file": ("corrupt.pdf", corrupted_bytes, "application/pdf")}
    )
    assert response.status_code == 422
    assert response.status_code != 200
    assert response.status_code != 500


def test_api_history_returns_200():
    """Verify history endpoint returns HTTP 200 and list structure."""
    response = client.get("/api/history")
    assert response.status_code == 200
    assert isinstance(response.json(), list)

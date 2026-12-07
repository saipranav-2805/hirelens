"""Tests for the shared LLM client: key checks, error mapping, retries, usage capture.

No network calls: the provider SDK clients are replaced with fakes.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from google.genai import errors as genai_errors

from app import llm
from app.llm import (
    LLMConfigError,
    LLMQuotaError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    generate_structured,
)
from app.models.scoring import ScoringResult

VALID_JSON = (
    '{"match_score": 8.2, "verdict": "Strong Fit", "is_shortlisted": true, "matched_skills": ["Python"],'
    ' "missing_skills": [], "experience_fit_summary": "ok", "justification": "ok"}'
)


class FakeGeminiClient:
    """Stands in for google.genai.Client; behaviour is a list of results/exceptions per call."""

    behaviours: list = []
    calls = 0

    def __init__(self, *args, **kwargs):
        self.models = self

    def generate_content(self, **kwargs):
        FakeGeminiClient.calls += 1
        outcome = FakeGeminiClient.behaviours.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def gemini_response(text):
    usage = SimpleNamespace(prompt_token_count=1200, candidates_token_count=150, thoughts_token_count=50)
    return SimpleNamespace(text=text, usage_metadata=usage)


@pytest.fixture
def fake_gemini(monkeypatch):
    FakeGeminiClient.behaviours = []
    FakeGeminiClient.calls = 0
    monkeypatch.setattr(llm.genai, "Client", FakeGeminiClient)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    return FakeGeminiClient


def call(**kwargs):
    params = dict(system="sys", user="usr", schema=ScoringResult, api_key="real-looking-key")
    params.update(kwargs)
    return generate_structured(**params)


@pytest.mark.parametrize("key", ["", "   ", "your_gemini_api_key_here"])
def test_missing_or_placeholder_key_raises_config_error(key):
    with patch.object(llm.settings, "gemini_api_key", key):
        with pytest.raises(LLMConfigError, match="GEMINI_API_KEY is not set"):
            generate_structured("s", "u", ScoringResult, api_key=None)


def test_success_returns_parsed_object_and_usage(fake_gemini):
    fake_gemini.behaviours = [gemini_response(VALID_JSON)]
    result = call()
    assert isinstance(result.parsed, ScoringResult)
    assert result.parsed.match_score == 8.2
    assert result.input_tokens == 1200
    assert result.output_tokens == 200  # candidates + thinking tokens (both billed as output)


def test_quota_error_maps_to_429(fake_gemini):
    fake_gemini.behaviours = [genai_errors.ClientError(429, {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}})]
    with pytest.raises(LLMQuotaError) as exc:
        call()
    assert exc.value.status_code == 429
    assert fake_gemini.calls == 1  # quota errors are not retried


def test_invalid_key_maps_to_config_error(fake_gemini):
    fake_gemini.behaviours = [genai_errors.ClientError(400, {"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.", "status": "INVALID_ARGUMENT"}})]
    with pytest.raises(LLMConfigError, match="rejected the API key"):
        call()


def test_unavailable_model_maps_to_config_error_with_googles_reason(fake_gemini):
    msg = "This model models/x is no longer available to new users."
    fake_gemini.behaviours = [genai_errors.ClientError(404, {"error": {"code": 404, "message": msg, "status": "NOT_FOUND"}})]
    with pytest.raises(LLMConfigError, match="no longer available to new users"):
        call(model="x")


def test_server_error_is_retried_then_succeeds(fake_gemini):
    fake_gemini.behaviours = [
        genai_errors.ServerError(503, {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}}),
        gemini_response(VALID_JSON),
    ]
    result = call()
    assert result.parsed.match_score == 8.2
    assert fake_gemini.calls == 2


def test_server_error_gives_up_after_retries_with_503(fake_gemini):
    err = genai_errors.ServerError(503, {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}})
    fake_gemini.behaviours = [err, err, err]
    with patch.object(llm.settings, "llm_max_retries", 2):
        with pytest.raises(LLMUnavailableError, match="after 3 attempts") as exc:
            call()
    assert exc.value.status_code == 503
    assert fake_gemini.calls == 3


def test_timeout_maps_to_504(fake_gemini):
    class ReadTimeout(Exception):
        pass

    fake_gemini.behaviours = [ReadTimeout("timed out")]
    with pytest.raises(LLMTimeoutError) as exc:
        call()
    assert exc.value.status_code == 504


def test_empty_response_is_a_response_error(fake_gemini):
    fake_gemini.behaviours = [gemini_response(None)]
    with pytest.raises(LLMResponseError, match="empty response"):
        call()


def test_schema_mismatch_is_a_response_error(fake_gemini):
    fake_gemini.behaviours = [gemini_response('{"match_score": "high"}')]
    with pytest.raises(LLMResponseError, match="did not match the expected schema"):
        call()


def test_scorer_recomputes_verdict_and_shortlist_from_score(fake_gemini):
    """The model's own verdict/shortlist flags are not trusted."""
    from app.models.resume import StructuredResume
    from app.scoring.scorer import ResumeScorer

    inconsistent = VALID_JSON.replace('"match_score": 8.2', '"match_score": 4.0')  # says Strong Fit + shortlisted
    fake_gemini.behaviours = [gemini_response(inconsistent)]
    scorer = ResumeScorer(api_key="real-looking-key", threshold=7.0)
    result = scorer.score(StructuredResume(candidate_name="A"), "Python developer")
    assert result.verdict == "Low Fit"
    assert result.is_shortlisted is False
    assert scorer.last_result is not None and scorer.last_result.input_tokens == 1200

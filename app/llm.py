"""Gemini client: one place for the API call, timeout, retries and error mapping.

Both the extractor and the scorer call `generate_structured()`, which returns a
validated Pydantic object plus token usage and latency. Gemini failures are
translated into a small set of `LLMError` subclasses so the API can return clear
messages (missing key, quota, timeout, overload, bad output).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Generic, Optional, Type, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ValidationError

from app.config import is_placeholder_key, settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Base class for LLM failures. `status_code` is the HTTP status the API returns."""

    status_code = 502


class LLMConfigError(LLMError):
    """API key missing/invalid or model not available."""

    status_code = 503


class LLMQuotaError(LLMError):
    """Rate limit or quota exhausted."""

    status_code = 429


class LLMTimeoutError(LLMError):
    """Gemini did not answer within the configured timeout."""

    status_code = 504


class LLMUnavailableError(LLMError):
    """Gemini overloaded or unreachable, still failing after retries."""

    status_code = 503


class LLMResponseError(LLMError):
    """Gemini answered, but the output was empty or did not match the schema."""

    status_code = 502


class _Transient(LLMUnavailableError):
    """Internal: error worth retrying (5xx, connection reset)."""


@dataclass
class LLMResult(Generic[T]):
    parsed: T
    input_tokens: int
    output_tokens: int  # includes "thinking" tokens, which are billed as output
    latency_s: float
    model: str


def _call_gemini(key: str, model: str, system: str, user: str, schema: Type[T]) -> LLMResult[T]:
    client = genai.Client(
        api_key=key,
        http_options=genai_types.HttpOptions(timeout=int(settings.llm_timeout_seconds * 1000)),
    )
    start = time.perf_counter()
    try:
        response = client.models.generate_content(
            model=model,
            contents=user,
            config=genai_types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0.0,
            ),
        )
    except genai_errors.ClientError as e:
        if e.code == 429:
            raise LLMQuotaError(
                "Gemini rate limit or daily quota exceeded (429). Wait a minute, or check your quota in Google AI Studio."
            ) from e
        if e.code in (400, 401, 403) and "API key" in str(e):
            raise LLMConfigError("Gemini rejected the API key. Check GEMINI_API_KEY.") from e
        if e.code == 404:
            raise LLMConfigError(f"Gemini model '{model}' is not available: {e.message} Check GEMINI_MODEL.") from e
        raise LLMResponseError(f"Gemini request failed ({e.code}): {e.message}") from e
    except genai_errors.ServerError as e:
        raise _Transient(f"Gemini temporarily unavailable ({e.code}).") from e
    except Exception as e:  # httpx timeouts / connection errors
        name = type(e).__name__.lower()
        if "timeout" in name:
            raise LLMTimeoutError(f"Gemini did not respond within {settings.llm_timeout_seconds:.0f}s.") from e
        if "connect" in name or "network" in name:
            raise _Transient(f"Could not reach Gemini: {e}") from e
        raise
    latency = time.perf_counter() - start

    text = response.text
    if not text:
        raise LLMResponseError("Gemini returned an empty response (possibly blocked by safety filters).")
    try:
        parsed = schema.model_validate_json(text)
    except ValidationError as e:
        raise LLMResponseError(f"Gemini output did not match the expected schema: {e.error_count()} error(s).") from e
    meta = response.usage_metadata
    return LLMResult(
        parsed=parsed,
        input_tokens=(meta.prompt_token_count or 0) if meta else 0,
        output_tokens=((meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)) if meta else 0,
        latency_s=latency,
        model=model,
    )


def generate_structured(
    system: str,
    user: str,
    schema: Type[T],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> LLMResult[T]:
    """Calls Gemini and returns a schema-validated object. Retries overload/network errors."""
    key = api_key or settings.gemini_api_key
    if is_placeholder_key(key):
        raise LLMConfigError("GEMINI_API_KEY is not set. Add it to your .env file (see .env.example).")
    model_name = model or settings.gemini_model

    attempts = settings.llm_max_retries + 1
    for attempt in range(1, attempts + 1):
        try:
            return _call_gemini(key, model_name, system, user, schema)
        except _Transient as e:
            if attempt == attempts:
                raise LLMUnavailableError(f"{e} Still failing after {attempts} attempts; please try again shortly.") from e
            backoff = 2.0 * attempt
            logger.warning("Transient Gemini error (attempt %d/%d): %s. Retrying in %.1fs", attempt, attempts, e, backoff)
            time.sleep(backoff)
    raise AssertionError("unreachable")

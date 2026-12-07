"""Shared LLM client: one place for provider calls, timeouts, retries and error mapping.

Both the extractor and the scorer call `generate_structured()`, which returns a validated
Pydantic object plus token usage and latency. Provider-specific failures are translated
into a small set of `LLMError` subclasses so the API layer can return clear messages.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Generic, Optional, Type, TypeVar

import openai
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ValidationError

from app.config import PLACEHOLDER_KEYS, settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Base class for LLM failures. `status_code` is the HTTP status the API should return."""

    status_code = 502


class LLMConfigError(LLMError):
    """API key missing/invalid or model not available."""

    status_code = 503


class LLMQuotaError(LLMError):
    """Rate limit or quota exhausted at the provider."""

    status_code = 429


class LLMTimeoutError(LLMError):
    """Provider did not answer within the configured timeout."""

    status_code = 504


class LLMResponseError(LLMError):
    """Provider answered, but the output was empty or did not match the schema."""

    status_code = 502


@dataclass
class LLMResult(Generic[T]):
    parsed: T
    input_tokens: int
    output_tokens: int
    latency_s: float
    model: str


def is_placeholder_key(key: Optional[str]) -> bool:
    return key is None or key.strip() in PLACEHOLDER_KEYS or key.startswith("mock_")


def _resolve(provider: str, api_key: Optional[str], model: Optional[str]) -> tuple[str, str]:
    if provider == "openai":
        key, default_model, env = api_key or settings.openai_api_key, settings.openai_model, "OPENAI_API_KEY"
    elif provider == "gemini":
        key, default_model, env = api_key or settings.gemini_api_key, settings.gemini_model, "GEMINI_API_KEY"
    else:
        raise LLMConfigError(f"Unsupported LLM provider: {provider}")
    if is_placeholder_key(key):
        raise LLMConfigError(
            f"{env} is not set. Add it to your .env file, or set LLM_PROVIDER=mock to run without an API key."
        )
    return key, model or default_model


def _call_openai(key: str, model: str, system: str, user: str, schema: Type[T]) -> LLMResult[T]:
    client = openai.OpenAI(api_key=key, timeout=settings.llm_timeout_seconds, max_retries=0)
    start = time.perf_counter()
    try:
        response = client.beta.chat.completions.parse(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format=schema,
            temperature=0.0,
        )
    except openai.APITimeoutError as e:
        raise LLMTimeoutError(f"OpenAI did not respond within {settings.llm_timeout_seconds:.0f}s.") from e
    except openai.AuthenticationError as e:
        raise LLMConfigError("OpenAI rejected the API key (401). Check OPENAI_API_KEY.") from e
    except openai.NotFoundError as e:
        raise LLMConfigError(f"OpenAI model '{model}' was not found. Check OPENAI_MODEL.") from e
    except openai.RateLimitError as e:
        raise LLMQuotaError("OpenAI rate limit or quota exceeded. Wait a minute or check your billing.") from e
    except (openai.APIConnectionError, openai.InternalServerError) as e:
        raise _Transient(f"OpenAI temporarily unavailable: {e}") from e
    except openai.APIError as e:
        raise LLMResponseError(f"OpenAI request failed: {e}") from e
    latency = time.perf_counter() - start

    parsed = response.choices[0].message.parsed
    if parsed is None:
        raise LLMResponseError("OpenAI returned no structured output (refusal or empty response).")
    usage = response.usage
    return LLMResult(
        parsed=parsed,
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
        latency_s=latency,
        model=model,
    )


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
    except Exception as e:  # httpx timeouts / connection errors surface as httpx exceptions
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


class LLMUnavailableError(LLMError):
    """Provider overloaded or unreachable, still failing after retries."""

    status_code = 503


class _Transient(LLMUnavailableError):
    """Internal: error worth retrying (5xx, connection reset)."""


def generate_structured(
    provider: str,
    system: str,
    user: str,
    schema: Type[T],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> LLMResult[T]:
    """Calls the provider and returns a schema-validated object. Retries transient errors."""
    key, model_name = _resolve(provider, api_key, model)
    call = _call_openai if provider == "openai" else _call_gemini

    attempts = settings.llm_max_retries + 1
    for attempt in range(1, attempts + 1):
        try:
            return call(key, model_name, system, user, schema)
        except _Transient as e:
            if attempt == attempts:
                raise LLMUnavailableError(f"{e} Still failing after {attempts} attempts; please try again shortly.") from e
            backoff = 2.0 * attempt
            logger.warning("Transient LLM error (attempt %d/%d): %s. Retrying in %.1fs", attempt, attempts, e, backoff)
            time.sleep(backoff)
    raise AssertionError("unreachable")

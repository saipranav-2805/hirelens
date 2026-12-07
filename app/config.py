"""Application configuration management using Pydantic Settings.

Reads configuration from environment variables and `.env` files.
In production (APP_ENV=production) the settings are validated strictly and the
server refuses to start with missing or unsafe values.
"""

from typing import List, Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from typing_extensions import Annotated

PLACEHOLDER_KEYS = {"", "your_openai_api_key_here", "your_gemini_api_key_here"}


class Settings(BaseSettings):
    # LLM Provider selection: "openai", "gemini", or "mock" (offline demo / zero-setup)
    llm_provider: Literal["openai", "gemini", "mock"] = "mock"

    # OpenAI configuration
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # Gemini configuration
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    # LLM call behaviour
    llm_timeout_seconds: float = 45.0
    llm_max_retries: int = 2  # extra attempts on transient (5xx / network) errors only

    # Application parameters
    app_env: Literal["development", "test", "production"] = "development"
    score_threshold: float = 7.0  # Scores >= 7.0 are considered Shortlist candidates
    database_path: str = "./resumes.db"

    # Input limits
    max_upload_mb: float = 5.0
    max_resume_chars: int = 30_000
    max_jd_chars: int = 15_000

    # Comma-separated list of allowed cross-origin frontends. Empty = same-origin only.
    cors_origins: Annotated[List[str], NoDecode] = []

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, v: object) -> object:
        if isinstance(v, str):
            return [o.strip().rstrip("/") for o in v.split(",") if o.strip()]
        return v

    @model_validator(mode="after")
    def _validate_production(self) -> "Settings":
        if self.app_env != "production":
            return self
        problems = []
        if self.llm_provider == "mock":
            problems.append("LLM_PROVIDER=mock is not allowed in production; use 'gemini' or 'openai'.")
        if self.llm_provider == "gemini" and self.gemini_api_key.strip() in PLACEHOLDER_KEYS:
            problems.append("GEMINI_API_KEY is missing.")
        if self.llm_provider == "openai" and self.openai_api_key.strip() in PLACEHOLDER_KEYS:
            problems.append("OPENAI_API_KEY is missing.")
        if "*" in self.cors_origins:
            problems.append("CORS_ORIGINS='*' is not allowed in production; list explicit origins.")
        if not 1.0 <= self.score_threshold <= 10.0:
            problems.append("SCORE_THRESHOLD must be between 1 and 10.")
        if problems:
            raise ValueError("Refusing to start in production:\n  - " + "\n  - ".join(problems))
        return self


# Instantiate a singleton settings object to be shared across modules
settings = Settings()

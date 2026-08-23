"""Application configuration management using Pydantic Settings.

Reads configuration from environment variables and `.env` files.
Validates required settings and provides sensible defaults for local development.
"""

from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # LLM Provider selection: "openai", "gemini", or "mock" (offline demo / zero-setup)
    llm_provider: Literal["openai", "gemini", "mock"] = "mock"

    # OpenAI configuration
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # Gemini configuration
    gemini_api_key: str = ""
    gemini_model: str = "gemini-1.5-flash"

    # Application parameters
    app_env: str = "development"
    score_threshold: float = 7.0  # Scores >= 7.0 are considered Shortlist candidates
    database_path: str = "./resumes.db"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


# Instantiate a singleton settings object to be shared across modules
settings = Settings()

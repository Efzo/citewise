"""Runtime settings, read from the environment (and a local .env file in development)."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# The chunks.embedding column is declared as vector(1536) in the first migration.
# Changing the model to one with another dimension needs a new migration.
EMBEDDING_DIM = 1536


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str | None = None

    embedding_provider: Literal["openai", "hash"] = "openai"
    embedding_model: str = "text-embedding-3-small"
    openai_api_key: SecretStr | None = None

    # Chat models for the agent, written as "provider:model". "answer" drafts the
    # cited answer; "fast" classifies the question and runs the self-check.
    answer_model: str = "anthropic:claude-sonnet-5-5"
    fast_model: str = "anthropic:claude-haiku-5-5"
    anthropic_api_key: SecretStr | None = None
    model_timeout_seconds: float = 60.0
    # Claude "effort" per role (low, medium, high, xhigh, max). Effort sets how much
    # the model thinks before it replies. Routing and the self-check are quick
    # judgements, so they run at low effort; empty leaves the model's default.
    # Ignored for OpenAI models.
    answer_model_effort: str | None = None
    fast_model_effort: str | None = "low"

    # Agent behaviour.
    retrieval_top_k: int = 6
    # A self-checked answer below this confidence goes to a human reviewer.
    review_confidence_threshold: float = 0.7
    # When set, the review endpoints require "Authorization: Bearer <token>".
    review_api_token: SecretStr | None = None
    # Questions each client IP may ask per hour through POST /v1/ask (the public
    # question page uses it). 0 turns the limit off. Counted per server process.
    ask_rate_limit_per_hour: int = 20

    github_token: SecretStr | None = None
    # Where `citewise ingest-issues` reads closed issues from. Docs sources for
    # every framework live in citewise/frameworks.py.
    fastapi_repo: str = "fastapi/fastapi"

    def require_database_url(self) -> str:
        if not self.database_url:
            raise RuntimeError("DATABASE_URL is not set. Copy .env.example to .env and fill it in.")
        return self.database_url


@lru_cache
def get_settings() -> Settings:
    return Settings()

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
    # The admin usage page (/admin/usage) counts page views and keeps one small row
    # per question, with no visitor details. False stops recording. Rows older than
    # USAGE_KEEP_DAYS are deleted.
    usage_tracking: bool = True
    usage_keep_days: int = 365

    github_token: SecretStr | None = None
    # Where `citewise ingest-issues` reads closed issues from. Docs sources for
    # every framework live in citewise/frameworks.py.
    fastapi_repo: str = "fastapi/fastapi"

    # Signing in to the docs library (/admin) with GitHub. Create a GitHub OAuth app
    # whose callback URL is <PUBLIC_BASE_URL>/admin/callback. Only the logins listed
    # (comma-separated) may sign in. The session cookie is signed with
    # ADMIN_SESSION_SECRET, a long random string. REVIEW_API_TOKEN keeps working
    # for scripts and the CLI.
    github_oauth_client_id: str | None = None
    github_oauth_client_secret: SecretStr | None = None
    admin_session_secret: SecretStr | None = None
    admin_github_logins: str = ""
    admin_session_days: int = 7
    # This site's address, e.g. https://citewise-mu.vercel.app. Worked out from the
    # request when empty.
    public_base_url: str | None = None

    # Adding docs from a link (the admin page at /admin, or `citewise add-docs`).
    # "github" runs each index job in the repository's "Index docs" GitHub Actions
    # workflow, which suits Vercel: a crawl takes minutes, longer than a request may
    # run. "inline" runs it in a thread of this process, for local development only.
    index_runner: Literal["github", "inline"] = "github"
    # A fine-grained GitHub token with "Actions: read and write" on the repository
    # below, used only to start the workflow. (Not named GITHUB_REPOSITORY and so on:
    # GitHub Actions sets those itself, for whichever workflow is running.)
    github_dispatch_token: SecretStr | None = None
    index_github_repo: str = "Efzo/citewise"
    index_workflow: str = "index-docs.yml"
    index_workflow_ref: str = "main"
    # The database's storage allowance (Neon's free plan is 0.5 GB). A job won't
    # start, and stops, once the database reaches storage_stop_ratio of it.
    storage_limit_mb: int = 512
    storage_stop_ratio: float = 0.9
    # Crawl limits for docs added from a link.
    crawl_max_pages: int = 300
    crawl_max_pages_limit: int = 2000
    crawl_delay_seconds: float = 0.25

    def require_database_url(self) -> str:
        if not self.database_url:
            raise RuntimeError("DATABASE_URL is not set. Copy .env.example to .env and fill it in.")
        return self.database_url


@lru_cache
def get_settings() -> Settings:
    return Settings()

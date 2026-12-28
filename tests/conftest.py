import os
from pathlib import Path

import pytest

from citewise.db import apply_migrations, connect, health

FIXTURES = Path(__file__).parent / "fixtures"
TEST_DATABASE_URL = os.environ.get("CITEWISE_TEST_DATABASE_URL")

_TABLES = (
    "usage_questions",
    "usage_hourly",
    "removed_frameworks",
    "index_jobs",
    "docs_sources",
    "review_queue",
    "chunks",
    "issues",
    "documents",
    "schema_migrations",
    # LangGraph's checkpointer tables, recreated by its setup() during migrations
    "checkpoint_writes",
    "checkpoint_blobs",
    "checkpoints",
    "checkpoint_migrations",
)


@pytest.fixture(autouse=True)
def _fresh_database_health():
    """Each test starts with no remembered connection failure."""
    health.reset()
    yield
    health.reset()


@pytest.fixture
def fastapi_repo() -> Path:
    return FIXTURES / "fastapi_repo"


@pytest.fixture(scope="session")
def database_url() -> str:
    """A freshly migrated throwaway database. Skips when none is configured."""
    if not TEST_DATABASE_URL:
        pytest.skip("CITEWISE_TEST_DATABASE_URL is not set")
    with connect(TEST_DATABASE_URL, register_vector_type=False) as conn:
        conn.execute(f"DROP TABLE IF EXISTS {', '.join(_TABLES)} CASCADE")
    apply_migrations(TEST_DATABASE_URL)
    return TEST_DATABASE_URL


@pytest.fixture
def conn(database_url: str):
    with connect(database_url) as connection:
        connection.execute(
            "TRUNCATE documents, docs_sources, index_jobs, removed_frameworks "
            "RESTART IDENTITY CASCADE"
        )
        yield connection

"""Database tests. They run against CITEWISE_TEST_DATABASE_URL and skip without it."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from citewise.api.app import app
from citewise.config import Settings, get_settings
from citewise.db import apply_migrations
from citewise.db.migrate import migration_files
from citewise.embeddings import HashEmbedder
from citewise.ingest.chunking import chunk_markdown
from citewise.ingest.issues import Issue, IssueComment
from citewise.ingest.pipeline import embed_pending, ingest_docs, ingest_issues
from citewise.ingest.store import DocumentRecord, upsert_document
from citewise.retrieval import hybrid_search

pytestmark = pytest.mark.db


def test_migrations_are_recorded_and_idempotent(database_url):
    assert apply_migrations(database_url) == []
    with pytest.importorskip("psycopg").connect(database_url) as conn:
        names = [row[0] for row in conn.execute("SELECT name FROM schema_migrations ORDER BY 1")]
    assert names == [name for name, _ in migration_files()]


def test_schema_has_vector_and_indexes(conn):
    assert conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()
    indexes = {
        row["indexname"]
        for row in conn.execute("SELECT indexname FROM pg_indexes WHERE tablename = 'chunks'")
    }
    assert {"chunks_embedding_hnsw_idx", "chunks_search_tsv_idx"} <= indexes


def _record(text: str) -> DocumentRecord:
    return DocumentRecord(
        source="docs",
        external_id="tutorial/x.md",
        title="X",
        url="https://fastapi.tiangolo.com/tutorial/x/",
        chunks=chunk_markdown(f"# X\n\n{text}"),
    )


def test_upsert_is_idempotent_and_replaces_changed_chunks(conn):
    doc_id, result = upsert_document(conn, _record("first version"))
    assert result == "inserted"
    embed_pending(conn, HashEmbedder())

    assert upsert_document(conn, _record("first version")) == (doc_id, "unchanged")
    kept = conn.execute("SELECT count(embedding) AS n FROM chunks").fetchone()["n"]
    assert kept == 1  # unchanged documents keep their embeddings

    assert upsert_document(conn, _record("second version")) == (doc_id, "updated")
    row = conn.execute("SELECT content, embedding FROM chunks").fetchone()
    assert row["content"] == "second version"
    assert row["embedding"] is None


def test_deleting_a_document_cascades(conn):
    upsert_document(conn, _record("text"))
    conn.execute("DELETE FROM documents")
    assert conn.execute("SELECT count(*) AS n FROM chunks").fetchone()["n"] == 0


def test_generated_tsvector_weights_headings(conn):
    upsert_document(conn, _record("body words"))
    row = conn.execute("SELECT search_tsv::text AS tsv FROM chunks").fetchone()
    assert "'x':1A" in row["tsv"] and "'bodi'" in row["tsv"]


class FakeGitHub:
    repo = "fastapi/fastapi"

    def __init__(self, issues: list[Issue], comments: dict[int, list[IssueComment]]):
        self._issues, self._comments = issues, comments

    def closed_issues(self, since=None):
        yield from self._issues

    def comments(self, number):
        return self._comments.get(number, [])


def _issue(number: int, title: str, body: str, state_reason="completed", comments=0) -> Issue:
    now = datetime(2025, 1, 1, tzinfo=UTC)
    return Issue(
        number=number,
        title=title,
        body=body,
        url=f"https://github.com/fastapi/fastapi/issues/{number}",
        author="alice",
        state_reason=state_reason,
        labels=["question"],
        created_at=now,
        closed_at=now,
        comments_count=comments,
    )


@pytest.fixture
def loaded(conn, fastapi_repo: Path):
    ingest_docs(conn, fastapi_repo, commit="abc123")
    github = FakeGitHub(
        [
            _issue(
                5,
                "Form data returns 422 Unprocessable Entity",
                "Posting a form gives 422.",
                comments=1,
            ),
            _issue(6, "Spam", "buy now", state_reason="not_planned"),
        ],
        {
            5: [
                IssueComment(
                    id=555,
                    author="bob",
                    body="Install python-multipart to read form data.",
                    created_at=datetime(2025, 1, 1, tzinfo=UTC),
                    url="https://github.com/fastapi/fastapi/issues/5#issuecomment-555",
                )
            ]
        },
    )
    report = ingest_issues(conn, github)
    assert report.results["skipped_not_planned"] == 1
    embed_pending(conn, HashEmbedder(), batch_size=2)
    return conn


def test_ingest_loads_docs_and_issues(loaded):
    rows = loaded.execute(
        "SELECT source, count(*) AS n FROM documents GROUP BY source ORDER BY source"
    ).fetchall()
    assert {row["source"]: row["n"] for row in rows} == {"docs": 3, "issue": 1}
    issue = loaded.execute("SELECT number, labels FROM issues").fetchone()
    assert issue == {"number": 5, "labels": ["question"]}
    assert loaded.execute(
        "SELECT count(*) AS n FROM chunks WHERE embedding IS NULL"
    ).fetchone() == {"n": 0}


def test_reingesting_docs_changes_nothing(loaded, fastapi_repo):
    report = ingest_docs(loaded, fastapi_repo)
    assert report.results == {"unchanged": 3}


def test_hybrid_search_finds_the_issue_comment(loaded):
    query = "form data 422 python-multipart"
    [embedding] = HashEmbedder().embed([query])
    hits = hybrid_search(loaded, query, embedding, limit=3)
    assert hits[0].source == "issue"
    assert hits[0].citation_url.endswith("/issues/5#issuecomment-555")
    assert hits[0].vector_rank is not None and hits[0].keyword_rank is not None


def test_hybrid_search_filters_by_source(loaded):
    query = "import FastAPI first steps"
    [embedding] = HashEmbedder().embed([query])
    hits = hybrid_search(loaded, query, embedding, source="docs")
    assert hits and all(hit.source == "docs" for hit in hits)
    assert hits[0].citation_url.startswith("https://fastapi.tiangolo.com/tutorial/first-steps/#")


def test_search_endpoint_and_readiness(loaded, database_url):
    settings = Settings(_env_file=None, database_url=database_url, embedding_provider="hash")
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)
        ready = client.get("/health/ready").json()
        assert ready["status"] == "ready" and ready["embedded_chunks"] == ready["chunks"] > 0
        response = client.post("/v1/search", json={"query": "python-multipart form 422"})
        assert response.status_code == 200
        assert response.json()["results"][0]["url"].endswith("#issuecomment-555")
    finally:
        app.dependency_overrides.clear()


def test_each_framework_keeps_its_own_documents(conn):
    for framework in ("fastapi", "flask"):
        record = DocumentRecord(
            source="docs",
            external_id="index.md",  # the same path in two frameworks
            title=f"{framework} home",
            url=f"https://{framework}.example/",
            chunks=chunk_markdown(f"# Home\n\nRouting requests to views in {framework}."),
            framework=framework,
        )
        assert upsert_document(conn, record)[1] == "inserted"
    embed_pending(conn, HashEmbedder())

    query = "routing requests to views"
    [embedding] = HashEmbedder().embed([query])
    hits = hybrid_search(conn, query, embedding, framework="flask")
    assert hits and {hit.framework for hit in hits} == {"flask"}
    assert hybrid_search(conn, query, embedding, framework="django") == []


def test_frameworks_endpoint_counts_indexed_passages(loaded, database_url):
    settings = Settings(_env_file=None, database_url=database_url, embedding_provider="hash")
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        body = TestClient(app).get("/v1/frameworks").json()
    finally:
        app.dependency_overrides.clear()
    counts = {row["key"]: row["indexed_chunks"] for row in body}
    assert counts["fastapi"] > 0
    assert counts["django"] == 0

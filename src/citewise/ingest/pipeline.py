"""End-to-end ingestion jobs: docs, issues and embeddings."""

import logging
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import psycopg

from citewise.embeddings import Embedder, embedding_input
from citewise.frameworks import Framework, get_framework
from citewise.ingest import sources
from citewise.ingest.chunking import DEFAULT_MAX_TOKENS, chunk_markdown, chunk_sections
from citewise.ingest.docs import DocPage
from citewise.ingest.issues import GitHubClient, issue_sections
from citewise.ingest.store import (
    DocumentRecord,
    delete_missing_docs,
    upsert_document,
    upsert_issue_row,
)

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    results: Counter = field(default_factory=Counter)
    chunks: int = 0
    removed: int = 0
    seen: set[str] = field(default_factory=set, repr=False)

    @property
    def pages(self) -> int:
        return sum(self.results.values())

    @property
    def changed(self) -> int:
        return self.results["inserted"] + self.results["updated"]

    def __str__(self) -> str:
        parts = [f"{name}={count}" for name, count in sorted(self.results.items())]
        parts.append(f"chunks={self.chunks}")
        if self.removed:
            parts.append(f"removed={self.removed}")
        return " ".join(parts)


def ingest_pages(
    conn: psycopg.Connection,
    pages: Iterable[DocPage],
    *,
    framework: Framework,
    metadata: dict | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    min_tokens: int = 0,
    prune: bool = True,
    on_page: Callable[[IngestReport], None] | None = None,
) -> IngestReport:
    """Chunk and store a framework's pages, then remove the pages that are gone.

    ``min_tokens`` joins short neighbouring sections into one chunk (see
    ``chunking.merge_small_sections``); docs crawled from a site use it.

    An unchanged page keeps its chunks and their embeddings, so a refresh only
    costs embeddings for the pages that changed. Pruning runs only after every
    page was read: a crawl that fails halfway never deletes anything.
    """
    report = IngestReport()
    seen = report.seen
    for page in pages:
        chunks = chunk_markdown(page.markdown, max_tokens=max_tokens, min_tokens=min_tokens)
        if not chunks or page.rel_path in seen:
            continue
        record = DocumentRecord(
            source="docs",
            external_id=page.rel_path,
            title=page.title,
            url=page.url,
            chunks=chunks,
            metadata=dict(metadata or {}),
            framework=framework.key,
        )
        _, result = upsert_document(conn, record)
        seen.add(page.rel_path)
        report.results[result] += 1
        report.chunks += len(chunks)
        log.debug("%s %s (%d chunks)", result, page.rel_path, len(chunks))
        if on_page:
            on_page(report)
    if prune and seen:
        report.removed = delete_missing_docs(conn, seen, framework=framework.key)
    return report


def ingest_docs(
    conn: psycopg.Connection,
    repo_root: Path,
    *,
    framework: Framework | None = None,
    commit: str | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    prune: bool = True,
    on_page: Callable[[IngestReport], None] | None = None,
) -> IngestReport:
    """Load one built-in framework's documentation checkout (FastAPI by default)."""
    framework = framework or get_framework("fastapi")
    return ingest_pages(
        conn,
        sources.iter_pages(repo_root, framework),
        framework=framework,
        metadata={"commit": commit, "repo": framework.docs.describe},
        max_tokens=max_tokens,
        prune=prune,
        on_page=on_page,
    )


def ingest_issues(
    conn: psycopg.Connection,
    client: GitHubClient,
    *,
    max_issues: int = 500,
    since: datetime | None = None,
    include_not_planned: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> IngestReport:
    """Load closed issues. By default only issues closed as completed are kept:
    "not planned" closures are mostly duplicates, spam and stale questions."""
    report = IngestReport()
    taken = 0
    for issue in client.closed_issues(since=since):
        if taken >= max_issues:
            break
        if issue.state_reason == "not_planned" and not include_not_planned:
            report.results["skipped_not_planned"] += 1
            continue
        if issue.comments_count:
            issue.comments = client.comments(issue.number)
        chunks = chunk_sections(issue_sections(issue), max_tokens=max_tokens)
        record = DocumentRecord(
            source="issue",
            external_id=str(issue.number),
            title=issue.title,
            url=issue.url,
            chunks=chunks,
            metadata={"repo": client.repo},
        )
        with conn.transaction():
            document_id, result = upsert_document(conn, record)
            upsert_issue_row(conn, document_id, issue)
        report.results[result] += 1
        report.chunks += len(chunks)
        taken += 1
    return report


def embed_pending(
    conn: psycopg.Connection,
    embedder: Embedder,
    *,
    batch_size: int = 64,
    limit: int | None = None,
    framework: str | None = None,
    on_batch: Callable[[int], None] | None = None,
) -> int:
    """Embed chunks that have no embedding, or one from a different model.

    ``framework`` limits it to one framework's chunks; ``on_batch`` is called with
    the running total after each batch.
    """
    done = 0
    while limit is None or done < limit:
        size = batch_size if limit is None else min(batch_size, limit - done)
        rows = conn.execute(
            """
            SELECT c.id, c.heading, c.content, d.title
            FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE (c.embedding IS NULL OR c.embedding_model IS DISTINCT FROM %s)
              AND (%s::text IS NULL OR c.framework = %s)
            ORDER BY c.id
            LIMIT %s
            """,
            (embedder.model, framework, framework, size),
        ).fetchall()
        if not rows:
            break
        vectors = embedder.embed(
            [embedding_input(row["title"], row["heading"], row["content"]) for row in rows]
        )
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                "UPDATE chunks SET embedding = %s, embedding_model = %s WHERE id = %s",
                [
                    (np.asarray(vector, dtype=np.float32), embedder.model, row["id"])
                    for row, vector in zip(rows, vectors, strict=True)
                ],
            )
        done += len(rows)
        log.debug("embedded %d chunks", done)
        if on_batch:
            on_batch(done)
    return done


def pending_embeddings(conn: psycopg.Connection, embedder: Embedder, framework: str) -> int:
    """How many of a framework's chunks still need an embedding from this model."""
    return conn.execute(
        "SELECT count(*) AS n FROM chunks WHERE framework = %s "
        "AND (embedding IS NULL OR embedding_model IS DISTINCT FROM %s)",
        (framework, embedder.model),
    ).fetchone()["n"]

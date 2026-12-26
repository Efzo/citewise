"""Write documents and their chunks to Postgres, idempotently."""

import hashlib
from dataclasses import dataclass, field
from typing import Literal

import psycopg
from psycopg.types.json import Jsonb

from citewise.ingest.chunking import Chunk
from citewise.ingest.issues import Issue

UpsertResult = Literal["inserted", "updated", "unchanged"]


@dataclass
class DocumentRecord:
    source: Literal["docs", "issue"]
    external_id: str
    title: str
    url: str
    chunks: list[Chunk]
    metadata: dict = field(default_factory=dict)
    framework: str = "fastapi"

    @property
    def content_hash(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.title.encode())
        for chunk in self.chunks:
            digest.update(b"\x00")
            digest.update(chunk.heading.encode())
            digest.update(b"\x00")
            digest.update(chunk.content.encode())
        return digest.hexdigest()


def upsert_document(conn: psycopg.Connection, record: DocumentRecord) -> tuple[int, UpsertResult]:
    """Insert or replace a document and its chunks in one transaction.

    An unchanged document (same content hash) is left alone, so its chunks keep
    their embeddings and re-running ingestion costs nothing.
    """
    with conn.transaction():
        existing = conn.execute(
            "SELECT id, content_hash FROM documents "
            "WHERE framework = %s AND source = %s AND external_id = %s",
            (record.framework, record.source, record.external_id),
        ).fetchone()

        if existing and existing["content_hash"] == record.content_hash:
            conn.execute(
                "UPDATE documents SET metadata = %s, url = %s WHERE id = %s",
                (Jsonb(record.metadata), record.url, existing["id"]),
            )
            return existing["id"], "unchanged"

        if existing:
            document_id = existing["id"]
            conn.execute(
                """
                UPDATE documents
                SET title = %s, url = %s, content_hash = %s, metadata = %s, updated_at = now()
                WHERE id = %s
                """,
                (
                    record.title,
                    record.url,
                    record.content_hash,
                    Jsonb(record.metadata),
                    document_id,
                ),
            )
            conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
            result: UpsertResult = "updated"
        else:
            document_id = conn.execute(
                """
                INSERT INTO documents
                    (framework, source, external_id, title, url, content_hash, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    record.framework,
                    record.source,
                    record.external_id,
                    record.title,
                    record.url,
                    record.content_hash,
                    Jsonb(record.metadata),
                ),
            ).fetchone()["id"]
            result = "inserted"

        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO chunks (document_id, framework, chunk_index, heading_path,
                                    heading, anchor, content, token_estimate)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                [
                    (
                        document_id,
                        record.framework,
                        chunk.index,
                        chunk.heading_path,
                        chunk.heading,
                        chunk.anchor,
                        chunk.content,
                        chunk.token_estimate,
                    )
                    for chunk in record.chunks
                ],
            )
    return document_id, result


def upsert_issue_row(conn: psycopg.Connection, document_id: int, issue: Issue) -> None:
    conn.execute(
        """
        INSERT INTO issues (document_id, number, state_reason, labels, author,
                            comments_count, created_at, closed_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (document_id) DO UPDATE SET
            state_reason = EXCLUDED.state_reason,
            labels = EXCLUDED.labels,
            author = EXCLUDED.author,
            comments_count = EXCLUDED.comments_count,
            closed_at = EXCLUDED.closed_at
        """,
        (
            document_id,
            issue.number,
            issue.state_reason,
            issue.labels,
            issue.author,
            issue.comments_count,
            issue.created_at,
            issue.closed_at,
        ),
    )


def delete_missing_docs(
    conn: psycopg.Connection, seen_external_ids: set[str], framework: str = "fastapi"
) -> int:
    """Remove a framework's docs pages that no longer exist upstream (renamed or deleted)."""
    with conn.transaction():
        rows = conn.execute(
            "DELETE FROM documents WHERE framework = %s AND source = 'docs' "
            "AND NOT (external_id = ANY(%s)) RETURNING id",
            (framework, list(seen_external_ids)),
        ).fetchall()
    return len(rows)

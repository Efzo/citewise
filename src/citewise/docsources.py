"""Frameworks added from a docs link, their index jobs, and the database's storage use.

The rows live in ``docs_sources`` and ``index_jobs`` (migration 0004). This module
reads and writes them and loads the ready ones into ``citewise.frameworks.FRAMEWORKS``,
so the agent, the API and the picker treat them like built-in frameworks.
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit

import psycopg

from citewise.db import connect
from citewise.frameworks import BUILT_IN, FRAMEWORKS, Framework, WebDocsSource, framework_key

log = logging.getLogger(__name__)

# A job whose heartbeat is older than this is treated as dead (the runner crashed,
# or GitHub never started it), so a new job for the same framework can start.
STALE_JOB_MINUTES = 30
OPEN = ("queued", "running")


class JobConflict(Exception):
    """A job for this framework is already queued or running."""


@dataclass
class DocsSourceRow:
    key: str
    name: str
    language: str
    scope: str
    start_url: str
    path_prefix: str
    max_pages: int
    examples: list[str]
    ready_at: datetime | None

    def framework(self) -> Framework:
        return Framework(
            key=self.key,
            name=self.name,
            # The prompts say "an experienced <language> developer" and "written in
            # <language>"; the framework's own name reads fine when none was given.
            language=self.language or self.name,
            scope=self.scope or f"{self.name}, as covered by its official documentation",
            docs=WebDocsSource(
                start_url=self.start_url, path_prefix=self.path_prefix, max_pages=self.max_pages
            ),
            examples=tuple(self.examples),
        )


_SOURCE_COLUMNS = (
    "key, name, language, scope, start_url, path_prefix, max_pages, examples, ready_at"
)


def _source(row: dict[str, Any]) -> DocsSourceRow:
    return DocsSourceRow(**{column: row[column] for column in DocsSourceRow.__dataclass_fields__})


def list_sources(conn: psycopg.Connection, *, ready_only: bool = False) -> list[DocsSourceRow]:
    where = "WHERE ready_at IS NOT NULL" if ready_only else ""
    rows = conn.execute(f"SELECT {_SOURCE_COLUMNS} FROM docs_sources {where} ORDER BY name")
    return [_source(row) for row in rows]


def get_source(conn: psycopg.Connection, key: str) -> DocsSourceRow | None:
    row = conn.execute(
        f"SELECT {_SOURCE_COLUMNS} FROM docs_sources WHERE key = %s", (key,)
    ).fetchone()
    return _source(row) if row else None


def save_source(conn: psycopg.Connection, source: DocsSourceRow) -> None:
    """Insert or update a framework added from a link (``ready_at`` is left as it is)."""
    conn.execute(
        """
        INSERT INTO docs_sources
            (key, name, language, scope, start_url, path_prefix, max_pages, examples)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (key) DO UPDATE SET
            name = EXCLUDED.name,
            language = EXCLUDED.language,
            scope = EXCLUDED.scope,
            start_url = EXCLUDED.start_url,
            path_prefix = EXCLUDED.path_prefix,
            max_pages = EXCLUDED.max_pages,
            examples = EXCLUDED.examples,
            updated_at = now()
        """,
        (
            source.key,
            source.name,
            source.language,
            source.scope,
            source.start_url,
            source.path_prefix,
            source.max_pages,
            source.examples,
        ),
    )


def mark_ready(conn: psycopg.Connection, key: str) -> None:
    conn.execute(
        "UPDATE docs_sources SET ready_at = coalesce(ready_at, now()), updated_at = now() "
        "WHERE key = %s",
        (key,),
    )


def delete_framework_rows(conn: psycopg.Connection, key: str) -> int:
    """Remove a never-finished framework's pages (and their chunks) and its source row."""
    with conn.transaction():
        removed = conn.execute(
            "DELETE FROM documents WHERE framework = %s RETURNING id", (key,)
        ).fetchall()
        conn.execute("DELETE FROM docs_sources WHERE key = %s AND ready_at IS NULL", (key,))
    return len(removed)


# Matching a pasted link to a framework Citewise already has ---------------------------


def _host_and_path(url: str) -> tuple[str, str]:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().removeprefix("www.")
    path = parts.path or "/"
    return host, path if path.endswith("/") else f"{path}/"


def known_frameworks(conn: psycopg.Connection) -> list[Framework]:
    """Built-in frameworks and every framework added from a link, ready or not."""
    added = [source.framework() for source in list_sources(conn)]
    return [*BUILT_IN.values(), *(f for f in added if f.key not in BUILT_IN)]


def match_existing(url: str, name: str | None, frameworks: list[Framework]) -> str | None:
    """The key of the framework a pasted link or name refers to, if Citewise has it.

    A name matches a framework with the same key or name. A link matches when it
    sits under a framework's published docs address (https://nextjs.org/docs/app
    is inside Next.js's https://nextjs.org/docs/).
    """
    if name:
        key = framework_key(name)
        for framework in frameworks:
            if key == framework.key or name.strip().lower() == framework.name.lower():
                return framework.key
    host, path = _host_and_path(url)
    best: tuple[int, str] | None = None
    for framework in frameworks:
        docs_host, docs_path = _host_and_path(framework.docs.base_url)
        inside = host == docs_host and path.startswith(docs_path)
        if inside and (best is None or len(docs_path) > best[0]):
            best = (len(docs_path), framework.key)
    return best[1] if best else None


# Registry ------------------------------------------------------------------------------


def load_ready_frameworks(database_url: str) -> list[Framework]:
    """The added frameworks whose first index finished, for the registry."""
    try:
        with connect(database_url, register_vector_type=False) as conn:
            return [source.framework() for source in list_sources(conn, ready_only=True)]
    except psycopg.errors.UndefinedTable:
        return []  # migration 0004 hasn't run yet: only the built-in frameworks
    except psycopg.Error as error:
        log.warning("could not load added frameworks: %s", type(error).__name__)
        raise


def install_registry_loader(database_url: str | None) -> None:
    """Let the registry load added frameworks from this database when it needs to."""
    if database_url:
        FRAMEWORKS.set_loader(lambda: load_ready_frameworks(database_url))
    else:
        FRAMEWORKS.set_loader(None)


def is_built_in(key: str) -> bool:
    return key in BUILT_IN


# Jobs ----------------------------------------------------------------------------------

JOB_COLUMNS = (
    "id, framework, kind, status, stage, pages_found, pages_done, pages_changed, "
    "pages_removed, chunks_to_embed, chunks_embedded, message, run_url, created_at, "
    "started_at, finished_at, updated_at"
)


def create_job(conn: psycopg.Connection, framework: str, kind: str) -> dict[str, Any]:
    """Queue a job, after retiring a dead one for the same framework.

    Raises ``JobConflict`` when a live job for the framework is already open.
    """
    with conn.transaction():
        conn.execute(
            f"""
            UPDATE index_jobs
            SET status = 'failed', finished_at = now(), updated_at = now(),
                message = CASE WHEN status = 'queued'
                    THEN 'the background job never started'
                    ELSE 'the background job stopped responding' END
            WHERE framework = %s AND status IN ('queued', 'running')
              AND updated_at < now() - interval '{STALE_JOB_MINUTES} minutes'
            """,
            (framework,),
        )
        try:
            with conn.transaction():
                return conn.execute(
                    f"INSERT INTO index_jobs (framework, kind) VALUES (%s, %s) "
                    f"RETURNING {JOB_COLUMNS}",
                    (framework, kind),
                ).fetchone()
        except psycopg.errors.UniqueViolation as error:
            raise JobConflict(framework) from error


def get_job(conn: psycopg.Connection, job_id: int) -> dict[str, Any] | None:
    return conn.execute(f"SELECT {JOB_COLUMNS} FROM index_jobs WHERE id = %s", (job_id,)).fetchone()


def list_jobs(conn: psycopg.Connection, limit: int = 10) -> list[dict[str, Any]]:
    return conn.execute(
        f"SELECT {JOB_COLUMNS} FROM index_jobs ORDER BY created_at DESC, id DESC LIMIT %s",
        (limit,),
    ).fetchall()


_JOB_FIELDS = {
    "status",
    "stage",
    "pages_found",
    "pages_done",
    "pages_changed",
    "pages_removed",
    "chunks_to_embed",
    "chunks_embedded",
    "message",
    "run_url",
}


def update_job(conn: psycopg.Connection, job_id: int, **fields: Any) -> None:
    unknown = set(fields) - _JOB_FIELDS
    if unknown:
        raise ValueError(f"unknown job fields: {', '.join(sorted(unknown))}")
    assignments = [f"{name} = %s" for name in fields]
    status = fields.get("status")
    if status == "running":
        assignments.append("started_at = coalesce(started_at, now())")
    if status in ("succeeded", "failed"):
        assignments.append("finished_at = now()")
    assignments.append("updated_at = now()")
    conn.execute(
        f"UPDATE index_jobs SET {', '.join(assignments)} WHERE id = %s",
        (*fields.values(), job_id),
    )


# Storage ---------------------------------------------------------------------------------


@dataclass
class StorageUse:
    used_bytes: int
    limit_bytes: int
    stop_ratio: float

    @property
    def ratio(self) -> float:
        return self.used_bytes / self.limit_bytes if self.limit_bytes else 0.0

    @property
    def near_limit(self) -> bool:
        return self.ratio >= self.stop_ratio

    def describe(self) -> str:
        return f"{self.used_bytes / 1_048_576:.0f} MB of {self.limit_bytes / 1_048_576:.0f} MB used"


def storage_use(conn: psycopg.Connection, limit_mb: int, stop_ratio: float) -> StorageUse:
    """The database's size on disk, against the plan's allowance.

    Neon's free plan counts the logical size of the data, which pg_database_size
    tracks closely.
    """
    used = conn.execute("SELECT pg_database_size(current_database()) AS n").fetchone()["n"]
    return StorageUse(used_bytes=used, limit_bytes=limit_mb * 1_048_576, stop_ratio=stop_ratio)

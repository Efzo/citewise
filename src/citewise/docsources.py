"""Frameworks added from a docs link, their index jobs, and the database's storage use.

The rows live in ``docs_sources`` and ``index_jobs`` (migration 0004). This module
reads and writes them and loads the ready ones into ``citewise.frameworks.FRAMEWORKS``,
so the agent, the API and the picker treat them like built-in frameworks.
"""

import contextlib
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


# Removing a framework -------------------------------------------------------------------


@dataclass
class Removal:
    key: str
    name: str
    documents: int
    chunks: int


def remove_framework(conn: psycopg.Connection, key: str) -> Removal:
    """Delete a framework's pages and passages and take it out of the picker.

    A built-in framework is hidden through ``removed_frameworks`` (pasting its link
    again brings it back); one added from a link loses its ``docs_sources`` row.
    Old jobs for it are deleted too. Raises ValueError for an unknown key and
    JobConflict while a job for it is queued or running.
    """
    source = None
    with contextlib.suppress(psycopg.errors.UndefinedTable):
        source = get_source(conn, key)
    if key not in BUILT_IN and source is None:
        raise ValueError(f"there is no framework {key!r} to remove")
    name = BUILT_IN[key].name if key in BUILT_IN else source.name  # type: ignore[union-attr]
    with conn.transaction():
        open_job = conn.execute(
            "SELECT id FROM index_jobs WHERE framework = %s AND status IN ('queued', 'running') "
            f"AND updated_at > now() - interval '{STALE_JOB_MINUTES} minutes'",
            (key,),
        ).fetchone()
        if open_job:
            raise JobConflict(key)
        chunks = conn.execute(
            "SELECT count(*) AS n FROM chunks WHERE framework = %s", (key,)
        ).fetchone()["n"]
        documents = conn.execute(
            "DELETE FROM documents WHERE framework = %s RETURNING id", (key,)
        ).fetchall()
        conn.execute("DELETE FROM docs_sources WHERE key = %s", (key,))
        conn.execute("DELETE FROM index_jobs WHERE framework = %s", (key,))
        if key in BUILT_IN:
            conn.execute(
                "INSERT INTO removed_frameworks (key) VALUES (%s) ON CONFLICT DO NOTHING", (key,)
            )
    return Removal(key=key, name=name, documents=len(documents), chunks=chunks)


def restore_built_in(conn: psycopg.Connection, key: str) -> None:
    """Put a removed built-in framework back in the picker (after it's indexed again)."""
    with contextlib.suppress(psycopg.errors.UndefinedTable):
        conn.execute("DELETE FROM removed_frameworks WHERE key = %s", (key,))


def is_removed(conn: psycopg.Connection, key: str) -> bool:
    try:
        return (
            conn.execute("SELECT 1 FROM removed_frameworks WHERE key = %s", (key,)).fetchone()
            is not None
        )
    except psycopg.errors.UndefinedTable:
        return False


def reclaim_space(conn: psycopg.Connection) -> None:
    """VACUUM the big tables, so space that deleted rows left is reused right away.

    It doesn't shrink the files (that would need VACUUM FULL, which copies the
    table and needs as much free room again); it marks the space reusable. Runs
    outside a transaction, so the connection must be in autocommit mode.
    """
    for table in ("chunks", "documents"):
        conn.execute(f"VACUUM (ANALYZE) {table}")


@dataclass(frozen=True)
class Shrink:
    """What shrink_space did, for the CLI to print."""

    rebuilt_indexes: tuple[str, ...]
    rewrote_tables: bool
    skipped_rewrite_reason: str | None


# Indexes rebuilt by shrink_space: deleted rows leave dead entries in them that a
# plain VACUUM never gives back to the disk.
_REBUILT_INDEXES = (
    "chunks_embedding_hnsw_idx",
    "chunks_search_tsv_idx",
    "chunks_framework_idx",
    "chunks_pending_embedding_idx",
)


def _relation_bytes(conn: psycopg.Connection, sql: str) -> int:
    return int(conn.execute(sql).fetchone()["n"] or 0)


def shrink_space(conn: psycopg.Connection, limit_mb: int) -> Shrink:
    """Give space left by deleted rows back, so the database's size really drops.

    Safe near the plan's limit because nothing is copied while the old copy still
    exists:

    1. VACUUM, which also cuts empty pages off the end of each table. Rows from
       the last job sit at the end, so this alone returns most of a failed job.
    2. Drop the big chunk indexes, each in its own commit, so their files go away,
       and only then build them again from the rows that are left.
    3. Between the two, rewrite the tables (VACUUM FULL) to close gaps in the
       middle, but only when the copy fits in the room left under the limit.

    While it runs, search falls back to scanning every passage, so answers are
    slower for a minute or two. Needs an autocommit connection.
    """
    reclaim_space(conn)
    definitions = {
        row["indexname"]: row["indexdef"]
        for row in conn.execute(
            "SELECT indexname, indexdef FROM pg_indexes "
            "WHERE schemaname = 'public' AND indexname = ANY(%s)",
            (list(_REBUILT_INDEXES),),
        ).fetchall()
    }
    for name in definitions:
        conn.execute(f'DROP INDEX IF EXISTS "{name}"')

    rewrote, reason = False, None
    try:
        room = limit_mb * 1_048_576 - _relation_bytes(
            conn, "SELECT pg_database_size(current_database()) AS n"
        )
        # VACUUM FULL writes a new copy of the table and its TOAST (indexes are
        # already gone, apart from small b-trees) before dropping the old one.
        copy = _relation_bytes(
            conn,
            "SELECT sum(pg_table_size(c.oid)) AS n FROM pg_class c "
            "WHERE c.relname IN ('chunks', 'documents') "
            "AND c.relnamespace = 'public'::regnamespace",
        )
        if copy < room * 0.8:
            for table in ("documents", "chunks"):
                conn.execute(f"VACUUM (FULL, ANALYZE) {table}")
            rewrote = True
        else:
            reason = (
                f"rewriting the tables needs about {copy / 1_048_576:.0f} MB of room "
                f"and only {room / 1_048_576:.0f} MB is left"
            )
    finally:
        conn.execute("SET maintenance_work_mem = '256MB'")
        for name in _REBUILT_INDEXES:
            if name in definitions:
                conn.execute(
                    definitions[name].replace("CREATE INDEX", "CREATE INDEX IF NOT EXISTS", 1)
                )
        conn.execute("RESET maintenance_work_mem")
    return Shrink(tuple(definitions), rewrote, reason)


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


def removed_built_ins(conn: psycopg.Connection) -> list[str]:
    return [row["key"] for row in conn.execute("SELECT key FROM removed_frameworks")]


def load_ready_frameworks(database_url: str) -> tuple[list[Framework], list[str]]:
    """The added frameworks whose first index finished, and the removed built-ins."""
    try:
        with connect(database_url, register_vector_type=False) as conn:
            added = [source.framework() for source in list_sources(conn, ready_only=True)]
            try:
                removed = removed_built_ins(conn)
            except psycopg.errors.UndefinedTable:
                removed = []  # migration 0005 hasn't run yet
            return added, removed
    except psycopg.errors.UndefinedTable:
        return [], []  # migration 0004 hasn't run yet: only the built-in frameworks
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
    """How much of the plan's allowance the data takes.

    ``on_disk_bytes`` is the database's size. ``reusable_bytes`` is space inside
    the big tables that deleted rows left behind: Postgres keeps it for new rows
    instead of shrinking its files, so new pages fill it before the database
    grows. The check uses what's left once that space is counted as free.
    """

    on_disk_bytes: int
    reusable_bytes: int
    limit_bytes: int
    stop_ratio: float
    measured_free_space: bool = True

    @property
    def used_bytes(self) -> int:
        return max(0, self.on_disk_bytes - self.reusable_bytes)

    @property
    def ratio(self) -> float:
        return self.used_bytes / self.limit_bytes if self.limit_bytes else 0.0

    @property
    def near_limit(self) -> bool:
        return self.ratio >= self.stop_ratio

    def describe(self) -> str:
        used = f"{self.used_bytes / 1_048_576:.0f} MB of {self.limit_bytes / 1_048_576:.0f} MB used"
        if self.reusable_bytes >= 1_048_576:
            used += f", {self.on_disk_bytes / 1_048_576:.0f} MB on disk"
        return used


# Tables whose freed space is measured: they hold nearly all the data.
_MEASURED_TABLES = ("chunks", "documents")


def _reusable_bytes(conn: psycopg.Connection) -> int | None:
    """Free and dead space inside the big tables, their TOAST and their indexes.

    Uses pgstattuple_approx, which reads the visibility map and free space map
    rather than every row, so it's quick. Index free space is estimated from the
    table's: an index shrinks and refills with the rows it points to. Returns None
    when pgstattuple isn't installed.
    """
    total = 0
    try:
        with conn.transaction():
            for table in _MEASURED_TABLES:
                rel = conn.execute(
                    "SELECT oid, reltoastrelid FROM pg_class WHERE relname = %s "
                    "AND relnamespace = 'public'::regnamespace",
                    (table,),
                ).fetchone()
                if rel is None:
                    continue
                table_len = reusable = 0
                for oid in (rel["oid"], rel["reltoastrelid"]):
                    if not oid:
                        continue
                    stats = conn.execute(
                        "SELECT table_len, approx_free_space, dead_tuple_len "
                        "FROM pgstattuple_approx(%s::oid::regclass)",
                        (oid,),
                    ).fetchone()
                    table_len += stats["table_len"]
                    reusable += stats["approx_free_space"] + stats["dead_tuple_len"]
                indexes = conn.execute(
                    "SELECT pg_indexes_size(%s::oid::regclass) AS n", (rel["oid"],)
                ).fetchone()["n"]
                share = reusable / table_len if table_len else 0.0
                total += reusable + int(indexes * share)
    except (psycopg.errors.UndefinedFunction, psycopg.errors.InsufficientPrivilege):
        return None
    return total


def storage_use(conn: psycopg.Connection, limit_mb: int, stop_ratio: float) -> StorageUse:
    """The data's size against the plan's allowance, counting reusable space as free.

    Neon's free plan counts the database's logical size, which pg_database_size
    tracks. Space freed by deleted rows still counts there, but new rows reuse it
    first, so a job can fill it without the database growing.
    """
    on_disk = conn.execute("SELECT pg_database_size(current_database()) AS n").fetchone()["n"]
    reusable = _reusable_bytes(conn)
    return StorageUse(
        on_disk_bytes=on_disk,
        reusable_bytes=min(reusable or 0, on_disk),
        limit_bytes=limit_mb * 1_048_576,
        stop_ratio=stop_ratio,
        measured_free_space=reusable is not None,
    )

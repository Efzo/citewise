"""The review queue: which paused runs are waiting for a person, and what they decided.

A decision is applied in three steps so two reviewers can't both resolve the
same run, and a crash mid-way doesn't strand it:

1. ``claim`` moves the row from ``pending`` to ``resolving`` atomically.
2. The service resumes the graph with the decision.
3. ``complete`` records the outcome, or ``release`` puts the row back to
   ``pending`` if resuming failed.

A claim older than ``STALE_CLAIM`` (the process died between steps 1 and 3)
can be claimed again.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, Protocol

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

ReviewStatus = Literal["pending", "resolving", "approved", "edited", "rejected"]

STALE_CLAIM = timedelta(minutes=5)


class ReviewNotFound(LookupError):
    pass


class ReviewAlreadyDecided(RuntimeError):
    pass


@dataclass
class ReviewRecord:
    thread_id: str
    question: str
    reasons: list[str]
    request: dict
    status: ReviewStatus
    decision: dict | None
    created_at: datetime
    decided_at: datetime | None
    framework: str = "fastapi"


class ReviewStore(Protocol):
    def add(self, thread_id: str, request: dict) -> None: ...

    def list(self, status: ReviewStatus = "pending", limit: int = 50) -> list[ReviewRecord]: ...

    def get(self, thread_id: str) -> ReviewRecord | None: ...

    def claim(self, thread_id: str) -> ReviewRecord: ...

    def release(self, thread_id: str) -> None: ...

    def complete(self, thread_id: str, status: ReviewStatus, decision: dict) -> None: ...


_COLUMNS = (
    "thread_id, question, reasons, request, status, decision, created_at, decided_at, framework"
)


class PostgresReviewStore:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def add(self, thread_id: str, request: dict) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO review_queue (thread_id, question, reasons, request, framework)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (thread_id) DO NOTHING
                """,
                (
                    thread_id,
                    request["question"],
                    request.get("reasons", []),
                    Jsonb(request),
                    request.get("framework", "fastapi"),
                ),
            )

    def list(self, status: ReviewStatus = "pending", limit: int = 50) -> list[ReviewRecord]:
        # Oldest first: the queue is worked in the order people asked.
        order = "ASC" if status in ("pending", "resolving") else "DESC"
        column = "created_at" if order == "ASC" else "decided_at"
        with self._pool.connection() as conn:
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM review_queue WHERE status = %s "
                f"ORDER BY {column} {order} LIMIT %s",
                (status, limit),
            ).fetchall()
        return [ReviewRecord(**row) for row in rows]

    def get(self, thread_id: str) -> ReviewRecord | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                f"SELECT {_COLUMNS} FROM review_queue WHERE thread_id = %s", (thread_id,)
            ).fetchone()
        return ReviewRecord(**row) if row else None

    def claim(self, thread_id: str) -> ReviewRecord:
        with self._pool.connection() as conn:
            row = conn.execute(
                f"""
                UPDATE review_queue SET status = 'resolving', claimed_at = now()
                WHERE thread_id = %s
                  AND (status = 'pending'
                       OR (status = 'resolving' AND claimed_at < now() - %s))
                RETURNING {_COLUMNS}
                """,
                (thread_id, STALE_CLAIM),
            ).fetchone()
        if row:
            return ReviewRecord(**row)
        if self.get(thread_id) is None:
            raise ReviewNotFound(thread_id)
        raise ReviewAlreadyDecided(thread_id)

    def release(self, thread_id: str) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "UPDATE review_queue SET status = 'pending', claimed_at = NULL "
                "WHERE thread_id = %s AND status = 'resolving'",
                (thread_id,),
            )

    def complete(self, thread_id: str, status: ReviewStatus, decision: dict) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "UPDATE review_queue SET status = %s, decision = %s, decided_at = now() "
                "WHERE thread_id = %s",
                (status, Jsonb(decision), thread_id),
            )

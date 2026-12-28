"""How the question page is used: recording it, and summing it up for /admin/usage.

Two tables (``db/migrations/0006_usage.sql``) keep this small:

- ``usage_hourly``: counters by the hour, such as page views of the question page
  and questions the rate limit turned away. One row per metric per hour.
- ``usage_questions``: one compact row per question asked: framework, outcome,
  review reasons, confidence, time taken, tokens, and the question cut short.

Nothing about the visitor is stored: no IP address, cookie or browser details.
Recording never gets in the way of an answer: ``UsageRecorder`` logs and drops
any database error.
"""

import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta

import psycopg
from psycopg_pool import ConnectionPool

from citewise.db import health

log = logging.getLogger(__name__)

PAGE_VIEW = "page_view"
RATE_LIMITED = "rate_limited"
METRICS = (PAGE_VIEW, RATE_LIMITED)

# Outcomes of a question, as the usage page groups them.
OUTCOMES = ("answered", "pending_review", "declined", "error")
QUESTION_CHARS = 160
RANGES = (7, 30, 90)
CONFIDENCE_BUCKETS = 10


def shorten(question: str, limit: int = QUESTION_CHARS) -> str:
    """The question on one line, cut to ``limit`` characters."""
    text = re.sub(r"\s+", " ", question or "").strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


@dataclass
class QuestionEvent:
    framework: str
    outcome: str
    duration_ms: int
    reasons: list[str] = field(default_factory=list)
    confidence: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    question: str = ""

    @staticmethod
    def outcome_of(status: str) -> str:
        """A run's status as the usage page counts it."""
        if status in ("answered", "declined", "pending_review"):
            return status
        if status in ("approved", "edited", "rejected"):  # decided later, not at ask time
            return "pending_review"
        return "error"


# Writing ----------------------------------------------------------------------------


def record_question(conn: psycopg.Connection, event: QuestionEvent) -> None:
    conn.execute(
        """
        INSERT INTO usage_questions (framework, outcome, reasons, confidence, duration_ms,
                                     input_tokens, output_tokens, question)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            event.framework,
            event.outcome,
            event.reasons,
            event.confidence,
            max(0, int(event.duration_ms)),
            max(0, int(event.input_tokens)),
            max(0, int(event.output_tokens)),
            shorten(event.question),
        ),
    )


def bump(conn: psycopg.Connection, metric: str) -> None:
    """Add one to this hour's counter for ``metric``."""
    if metric not in METRICS:
        raise ValueError(f"unknown usage metric {metric!r}")
    conn.execute(
        """
        INSERT INTO usage_hourly (hour, metric, count)
        VALUES (date_trunc('hour', now()), %s, 1)
        ON CONFLICT (hour, metric) DO UPDATE SET count = usage_hourly.count + 1
        """,
        (metric,),
    )


def prune(conn: psycopg.Connection, keep_days: int) -> None:
    """Delete usage older than ``keep_days``."""
    if keep_days <= 0:
        return
    cutoff = "now() - make_interval(days => %s)"
    conn.execute(f"DELETE FROM usage_questions WHERE asked_at < {cutoff}", (keep_days,))
    conn.execute(f"DELETE FROM usage_hourly WHERE hour < {cutoff}", (keep_days,))


class UsageRecorder:
    """Records usage through the service's pool, never raising.

    A failed write (database down, tables not migrated yet) is logged and
    dropped: an answer matters more than its count. Old rows are pruned at most
    once an hour per process.
    """

    PRUNE_EVERY_SECONDS = 3600

    def __init__(self, pool: Callable[[], ConnectionPool], keep_days: int) -> None:
        self._pool = pool
        self.keep_days = keep_days

    _last_prune = 0.0
    _prune_lock = threading.Lock()

    def _write(self, action: Callable[[psycopg.Connection], None]) -> None:
        if health.recent_failure() is not None:
            # The database just failed; don't hold the request up waiting for it.
            log.warning("usage not recorded: database unavailable")
            return
        try:
            with self._pool().connection(timeout=3) as conn:
                action(conn)
                self._maybe_prune(conn)
        except Exception as error:  # counting must never break a request
            log.warning("usage not recorded: %s", type(error).__name__)

    def _maybe_prune(self, conn: psycopg.Connection) -> None:
        cls = type(self)
        now = time.monotonic()
        with cls._prune_lock:
            if cls._last_prune and now - cls._last_prune < self.PRUNE_EVERY_SECONDS:
                return
            cls._last_prune = now
        prune(conn, self.keep_days)

    def question(self, event: QuestionEvent) -> None:
        self._write(lambda conn: record_question(conn, event))

    def count(self, metric: str) -> None:
        self._write(lambda conn: bump(conn, metric))


# Reading ----------------------------------------------------------------------------


def valid_timezone(conn: psycopg.Connection, name: str | None) -> str:
    """``name`` if Postgres knows the time zone, else UTC."""
    if not name or len(name) > 64:
        return "UTC"
    row = conn.execute("SELECT 1 FROM pg_timezone_names WHERE name = %s", (name,)).fetchone()
    return name if row else "UTC"


def _ratio(part: int, whole: int) -> float | None:
    return round(part / whole, 3) if whole else None


def _round(value, digits: int = 3):
    return None if value is None else round(float(value), digits)


def usage_report(
    conn: psycopg.Connection,
    *,
    days: int,
    timezone: str = "UTC",
    threshold: float = 0.7,
    recent_limit: int = 20,
) -> dict:
    """Everything the usage page shows for the last ``days`` days, by local day."""
    if days not in RANGES:
        raise ValueError(f"days must be one of {', '.join(map(str, RANGES))}")
    tz = valid_timezone(conn, timezone)
    params = {"tz": tz, "days": days}
    bounds = conn.execute(
        """
        SELECT start_day, (start_day::timestamp AT TIME ZONE %(tz)s) AS since
        FROM (SELECT (now() AT TIME ZONE %(tz)s)::date - (%(days)s - 1) AS start_day) d
        """,
        params,
    ).fetchone()
    start_day: date = bounds["start_day"]
    params["since"] = bounds["since"]

    question_days = conn.execute(
        """
        SELECT (asked_at AT TIME ZONE %(tz)s)::date AS day, outcome, count(*) AS n
        FROM usage_questions WHERE asked_at >= %(since)s
        GROUP BY 1, 2
        """,
        params,
    ).fetchall()
    metric_days = conn.execute(
        """
        SELECT (hour AT TIME ZONE %(tz)s)::date AS day, metric, sum(count) AS n
        FROM usage_hourly WHERE hour >= %(since)s
        GROUP BY 1, 2
        """,
        params,
    ).fetchall()

    daily = {
        start_day + timedelta(days=offset): {
            "page_views": 0,
            "questions": 0,
            **{outcome: 0 for outcome in OUTCOMES},
        }
        for offset in range(days)
    }
    for row in question_days:
        if row["day"] in daily:
            bucket = daily[row["day"]]
            bucket[row["outcome"] if row["outcome"] in OUTCOMES else "error"] += row["n"]
            bucket["questions"] += row["n"]
    rate_limited = 0
    for row in metric_days:
        if row["metric"] == PAGE_VIEW and row["day"] in daily:
            daily[row["day"]]["page_views"] += int(row["n"])
        elif row["metric"] == RATE_LIMITED:
            rate_limited += int(row["n"])

    totals_row = conn.execute(
        """
        SELECT count(*) AS questions,
               count(*) FILTER (WHERE outcome = 'answered') AS answered,
               count(*) FILTER (WHERE outcome = 'pending_review') AS pending_review,
               count(*) FILTER (WHERE outcome = 'declined') AS declined,
               count(*) FILTER (WHERE outcome NOT IN ('answered', 'pending_review', 'declined'))
                   AS errors,
               avg(confidence) AS avg_confidence,
               percentile_cont(0.5) WITHIN GROUP (ORDER BY duration_ms)
                   FILTER (WHERE outcome <> 'error') AS median_ms,
               percentile_cont(0.95) WITHIN GROUP (ORDER BY duration_ms)
                   FILTER (WHERE outcome <> 'error') AS p95_ms,
               coalesce(sum(input_tokens), 0) AS input_tokens,
               coalesce(sum(output_tokens), 0) AS output_tokens
        FROM usage_questions WHERE asked_at >= %(since)s
        """,
        params,
    ).fetchone()
    questions = totals_row["questions"]
    page_views = sum(day["page_views"] for day in daily.values())
    totals = {
        "page_views": page_views,
        "questions": questions,
        "answered": totals_row["answered"],
        "sent_to_review": totals_row["pending_review"],
        "declined": totals_row["declined"],
        "errors": totals_row["errors"],
        "rate_limited": rate_limited,
        "answered_share": _ratio(totals_row["answered"], questions),
        "review_share": _ratio(totals_row["pending_review"], questions),
        "questions_per_view": _ratio(questions, page_views),
        "avg_confidence": _round(totals_row["avg_confidence"]),
        "median_ms": _round(totals_row["median_ms"], 0),
        "p95_ms": _round(totals_row["p95_ms"], 0),
        "input_tokens": int(totals_row["input_tokens"]),
        "output_tokens": int(totals_row["output_tokens"]),
    }

    frameworks = [
        {
            "key": row["framework"],
            "questions": row["questions"],
            "answered": row["answered"],
            "sent_to_review": row["pending_review"],
            "declined": row["declined"],
            "errors": row["errors"],
            "avg_confidence": _round(row["avg_confidence"]),
            "median_ms": _round(row["median_ms"], 0),
        }
        for row in conn.execute(
            """
            SELECT framework, count(*) AS questions,
                   count(*) FILTER (WHERE outcome = 'answered') AS answered,
                   count(*) FILTER (WHERE outcome = 'pending_review') AS pending_review,
                   count(*) FILTER (WHERE outcome = 'declined') AS declined,
                   count(*) FILTER (
                       WHERE outcome NOT IN ('answered', 'pending_review', 'declined')
                   ) AS errors,
                   avg(confidence) AS avg_confidence,
                   percentile_cont(0.5) WITHIN GROUP (ORDER BY duration_ms)
                       FILTER (WHERE outcome <> 'error') AS median_ms
            FROM usage_questions WHERE asked_at >= %(since)s
            GROUP BY framework ORDER BY count(*) DESC, framework
            """,
            params,
        )
    ]

    def reason_counts(outcome_filter: str) -> list[dict]:
        return [
            {"reason": row["reason"], "count": row["n"]}
            for row in conn.execute(
                f"""
                SELECT reason, count(*) AS n
                FROM usage_questions, unnest(reasons) AS reason
                WHERE asked_at >= %(since)s AND {outcome_filter}
                GROUP BY reason ORDER BY count(*) DESC, reason
                """,
                params,
            )
        ]

    buckets = [0] * CONFIDENCE_BUCKETS
    for row in conn.execute(
        """
        SELECT least(width_bucket(confidence, 0, 1, %(buckets)s), %(buckets)s) AS bucket,
               count(*) AS n
        FROM usage_questions
        WHERE asked_at >= %(since)s AND confidence IS NOT NULL
        GROUP BY 1
        """,
        {**params, "buckets": CONFIDENCE_BUCKETS},
    ):
        index = min(max(int(row["bucket"]), 1), CONFIDENCE_BUCKETS) - 1
        buckets[index] += row["n"]

    reviews = {"waiting": 0, "approved": 0, "edited": 0, "rejected": 0}
    for row in conn.execute(
        """
        SELECT CASE WHEN status IN ('pending', 'resolving') THEN 'waiting' ELSE status END AS s,
               count(*) AS n
        FROM review_queue
        WHERE status IN ('pending', 'resolving') OR decided_at >= %(since)s
        GROUP BY 1
        """,
        params,
    ):
        reviews[row["s"]] = row["n"]

    recent = [
        {
            "asked_at": row["asked_at"].isoformat(),
            "framework": row["framework"],
            "outcome": row["outcome"],
            "reasons": list(row["reasons"]),
            "confidence": _round(row["confidence"]),
            "duration_ms": row["duration_ms"],
            "question": row["question"],
        }
        for row in conn.execute(
            """
            SELECT asked_at, framework, outcome, reasons, confidence, duration_ms, question
            FROM usage_questions WHERE asked_at >= %(since)s
            ORDER BY asked_at DESC, id DESC LIMIT %(limit)s
            """,
            {**params, "limit": recent_limit},
        )
    ]

    stored = conn.execute(
        "SELECT pg_total_relation_size('usage_questions') "
        "+ pg_total_relation_size('usage_hourly') AS bytes"
    ).fetchone()["bytes"]

    return {
        "days": days,
        "timezone": tz,
        "since": bounds["since"].isoformat(),
        "threshold": threshold,
        "totals": totals,
        "daily": [{"day": day.isoformat(), **counts} for day, counts in daily.items()],
        "frameworks": frameworks,
        "review_reasons": reason_counts("outcome = 'pending_review'"),
        "error_kinds": reason_counts("outcome NOT IN ('answered', 'pending_review', 'declined')"),
        "confidence": [
            {
                "low": round(index / CONFIDENCE_BUCKETS, 2),
                "high": round((index + 1) / CONFIDENCE_BUCKETS, 2),
                "count": count,
            }
            for index, count in enumerate(buckets)
        ],
        "reviews": reviews,
        "recent": recent,
        "stored_bytes": int(stored),
    }

"""The admin usage page (/admin/usage), its API, and the page-view counter.

The question page sends one small beacon per load to ``POST /v1/usage/view``,
which adds one to this hour's page-view count. Counting from the page's script,
rather than from the request for ``/``, leaves out most bots and link previews,
which fetch the page but don't run it. Nothing about the visitor is stored.
"""

import logging
import math
import re
from typing import Annotated

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel

from citewise.api.adminauth import AdminDep
from citewise.api.ratelimit import RateLimiter, client_key
from citewise.api.shared import shared_pool
from citewise.config import Settings, get_settings
from citewise.db import connect
from citewise.frameworks import FRAMEWORKS
from citewise.usage import PAGE_VIEW, RANGES, UsageRecorder, usage_report

log = logging.getLogger(__name__)

SettingsDep = Annotated[Settings, Depends(get_settings)]
router = APIRouter()
# The report needs the framework registry; app.py adds that dependency to this router.
admin_router = APIRouter()

# Browsers that announce themselves as automated aren't counted.
_BOT = re.compile(r"bot|crawl|spider|slurp|preview|headless|lighthouse|monitor", re.IGNORECASE)
# A page load sends one beacon; this only stops one address from inflating the count.
VIEWS_PER_HOUR_PER_ADDRESS = 120
_view_limiter = RateLimiter(VIEWS_PER_HOUR_PER_ADDRESS, window_seconds=3600)


def get_usage_recorder(request: Request, settings: SettingsDep) -> UsageRecorder | None:
    """The recorder, or None when there's no database or USAGE_TRACKING is off."""
    if not settings.database_url or not settings.usage_tracking:
        return None
    return UsageRecorder(lambda: shared_pool(request.app.state, settings), settings.usage_keep_days)


UsageDep = Annotated[UsageRecorder | None, Depends(get_usage_recorder)]


@router.post("/v1/usage/view", status_code=204, include_in_schema=False)
def count_view(request: Request, usage: UsageDep) -> Response:
    """Count one load of the question page. Takes no body and returns nothing."""
    agent = request.headers.get("user-agent", "")
    if (
        usage is not None
        and agent
        and not _BOT.search(agent)
        and _view_limiter.hit(client_key(request)) is None
    ):
        usage.count(PAGE_VIEW)
    return Response(status_code=204)


# The report -------------------------------------------------------------------------


class Totals(BaseModel):
    page_views: int
    questions: int
    answered: int
    sent_to_review: int
    declined: int
    errors: int
    rate_limited: int
    answered_share: float | None
    review_share: float | None
    questions_per_view: float | None
    avg_confidence: float | None
    median_ms: float | None
    p95_ms: float | None
    input_tokens: int
    output_tokens: int


class Day(BaseModel):
    day: str
    page_views: int
    questions: int
    answered: int
    pending_review: int
    declined: int
    error: int


class FrameworkUsage(BaseModel):
    key: str
    name: str
    questions: int
    answered: int
    sent_to_review: int
    declined: int
    errors: int
    avg_confidence: float | None
    median_ms: float | None


class ReasonCount(BaseModel):
    reason: str
    count: int


class ConfidenceBucket(BaseModel):
    low: float
    high: float
    count: int


class Reviews(BaseModel):
    waiting: int
    approved: int
    edited: int
    rejected: int


class RecentQuestion(BaseModel):
    asked_at: str
    framework: str
    framework_name: str
    outcome: str
    reasons: list[str]
    confidence: float | None
    duration_ms: int
    question: str


class UsageReport(BaseModel):
    days: int
    timezone: str
    since: str
    threshold: float
    tracking: bool
    keep_days: int
    totals: Totals
    daily: list[Day]
    frameworks: list[FrameworkUsage]
    review_reasons: list[ReasonCount]
    error_kinds: list[ReasonCount]
    confidence: list[ConfidenceBucket]
    reviews: Reviews
    recent: list[RecentQuestion]
    stored_kb: int


def _framework_name(key: str) -> str:
    framework = FRAMEWORKS.get(key)
    return framework.name if framework else key


@admin_router.get(
    "/v1/admin/usage",
    response_model=UsageReport,
    tags=["admin"],
    dependencies=[AdminDep],
)
def admin_usage(
    settings: SettingsDep,
    days: Annotated[int, Query(description=f"One of {', '.join(map(str, RANGES))}.")] = 30,
    tz: Annotated[str, Query(max_length=64, description="An IANA time zone name.")] = "UTC",
) -> UsageReport:
    """Page views and questions over the last 7, 30 or 90 days, by day in ``tz``."""
    if days not in RANGES:
        raise HTTPException(
            status_code=422, detail=f"days must be one of {', '.join(map(str, RANGES))}"
        )
    if not settings.database_url:
        raise HTTPException(status_code=503, detail="DATABASE_URL not set")
    try:
        with connect(settings.database_url, register_vector_type=False) as conn:
            report = usage_report(
                conn,
                days=days,
                timezone=tz,
                threshold=settings.review_confidence_threshold,
            )
    except psycopg.errors.UndefinedTable as error:
        raise HTTPException(
            status_code=503,
            detail="the database needs the usage tables: run `citewise migrate` against it once",
        ) from error
    return _build(report, settings)


def _build(report: dict, settings: Settings) -> UsageReport:
    body = {key: value for key, value in report.items() if key != "stored_bytes"}
    body["frameworks"] = [
        FrameworkUsage(**row, name=_framework_name(row["key"])) for row in report["frameworks"]
    ]
    body["recent"] = [
        RecentQuestion(**row, framework_name=_framework_name(row["framework"]))
        for row in report["recent"]
    ]
    return UsageReport(
        **body,
        tracking=settings.usage_tracking,
        keep_days=settings.usage_keep_days,
        stored_kb=math.ceil(report["stored_bytes"] / 1024),
    )

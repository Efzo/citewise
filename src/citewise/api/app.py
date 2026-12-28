"""The Citewise HTTP service.

A public question page at ``/``, health checks, a retrieval endpoint for
inspecting search results, and the agent: ask a question, then (for answers the
agent wasn't sure of) list the review queue and approve, edit or reject a paused
answer. An admin page at ``/admin`` adds a framework's docs from a link, or
refreshes one, through a background job (see ``citewise.indexjobs``).
"""

import logging
import math
import mimetypes
import secrets
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import AfterValidator, BaseModel, Field

from citewise import __version__
from citewise.agent import (
    AgentService,
    InvalidDecision,
    ReviewAlreadyDecided,
    ReviewDecision,
    ReviewNotFound,
    ReviewRecord,
    RunResult,
)
from citewise.agent.runtime import build_agent_service
from citewise.api.adminauth import AdminDep
from citewise.api.adminauth import router as admin_auth_router
from citewise.api.ratelimit import RateLimiter, client_key
from citewise.api.shared import shared_pool
from citewise.api.usage import UsageDep
from citewise.api.usage import admin_router as usage_admin_router
from citewise.api.usage import router as usage_router
from citewise.config import Settings, get_settings
from citewise.db import connect
from citewise.db import health as db_health
from citewise.db.addresses import ipv4_only
from citewise.docsources import (
    JobConflict,
    delete_framework_rows,
    install_registry_loader,
    list_jobs,
    remove_framework,
    storage_use,
    update_job,
)
from citewise.docsources import get_job as get_index_job
from citewise.docsuggest import SuggestError, suggest
from citewise.embeddings import get_embedder
from citewise.frameworks import DEFAULT_FRAMEWORK, FRAMEWORKS, get_framework
from citewise.indexjobs import DispatchError, IndexRequest, StorageFull, dispatch, request_index
from citewise.models import ModelOutputError
from citewise.retrieval import hybrid_search
from citewise.usage import RATE_LIMITED, QuestionEvent

log = logging.getLogger(__name__)

SettingsDep = Annotated[Settings, Depends(get_settings)]

# How long the list of frameworks added from a link is cached per server instance.
REGISTRY_MAX_AGE_SECONDS = 60
_registry_lock = threading.Lock()
_registry_url: str | None = None


def use_registry(settings: SettingsDep) -> None:
    """Make sure frameworks added from a link are known before a request uses them."""
    global _registry_url
    with _registry_lock:
        if settings.database_url != _registry_url:
            install_registry_loader(settings.database_url)
            _registry_url = settings.database_url
    FRAMEWORKS.refresh(max_age_seconds=REGISTRY_MAX_AGE_SECONDS)


RegistryDep = Depends(use_registry)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
    pool = getattr(app.state, "pool", None)
    if pool is not None:
        pool.close()


app = FastAPI(
    title="Citewise",
    version=__version__,
    summary="Cited, self-checked answers from official framework docs, with human review.",
    lifespan=lifespan,
)


# Database errors ------------------------------------------------------------------

# What a visitor sees when the database can't be used. The reason, with the host and
# user it tried, is for the admin: the logs and GET /v1/admin/database.
DATABASE_DOWN_DETAIL = "citewise can't reach its database right now"


def _database_down(error: BaseException | None) -> JSONResponse:
    settings = get_settings()
    cause = error.cause if isinstance(error, db_health.DatabaseUnavailable) else error
    # Waiting on the pool timed out: the last connection failure says why.
    if cause is None or "PoolTimeout" in type(cause).__name__:
        cause = db_health.last_failure() or cause
    diagnosis = db_health.diagnose(cause)
    line = db_health.sanitize(db_health.first_line(cause), settings.database_url) if cause else ""
    log.error("database unavailable (%s): %s", diagnosis.kind, line or diagnosis.summary)
    return JSONResponse(
        status_code=503,
        content={"detail": DATABASE_DOWN_DETAIL, "code": "database_unavailable"},
    )


@app.exception_handler(db_health.DatabaseUnavailable)
async def database_unavailable_handler(request: Request, error: Exception) -> JSONResponse:
    return _database_down(error)


@app.exception_handler(psycopg.OperationalError)
async def database_error_handler(request: Request, error: Exception) -> JSONResponse:
    return _database_down(error)


def database_ready() -> None:
    """Answer at once, rather than wait on the pool again, after a fresh failure."""
    failure = db_health.recent_failure()
    if failure is not None:
        raise db_health.DatabaseUnavailable(failure)


DatabaseReadyDep = Depends(database_ready)


# Question page --------------------------------------------------------------------

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

# The page loads only its own script and stylesheet and calls only this origin.
_PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}

# Some slim Python images have no type for web fonts, which would serve them as
# text/plain; with nosniff a browser then refuses them.
mimetypes.add_type("font/woff2", ".woff2")

app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
app.include_router(admin_auth_router)
app.include_router(usage_router)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def question_page() -> HTMLResponse:
    """The public page: ask a FastAPI question and read the cited answer."""
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html.replace("{{VERSION}}", __version__), headers=_PAGE_HEADERS)


@app.get("/admin", response_class=HTMLResponse, include_in_schema=False)
def admin_page() -> HTMLResponse:
    """Add docs from a link. The page itself is static; its API calls need the token."""
    html = (WEB_DIR / "admin.html").read_text(encoding="utf-8")
    headers = {**_PAGE_HEADERS, "X-Robots-Tag": "noindex"}
    return HTMLResponse(html.replace("{{VERSION}}", __version__), headers=headers)


@app.get("/admin/usage", response_class=HTMLResponse, include_in_schema=False)
def admin_usage_page() -> HTMLResponse:
    """Usage of the question page. Static too; its API call needs the sign-in or token."""
    html = (WEB_DIR / "usage.html").read_text(encoding="utf-8")
    headers = {**_PAGE_HEADERS, "X-Robots-Tag": "noindex"}
    return HTMLResponse(html.replace("{{VERSION}}", __version__), headers=headers)


@app.get("/health", tags=["health"])
def health() -> dict:
    """Liveness: the process is up. Touches nothing external."""
    return {"status": "ok", "service": "citewise", "version": __version__}


@app.get("/health/ready", tags=["health"])
def ready(settings: SettingsDep) -> JSONResponse:
    """Readiness: the database is reachable, migrated, and has pgvector."""
    if not settings.database_url:
        return JSONResponse(
            status_code=503, content={"status": "unavailable", "reason": "DATABASE_URL not set"}
        )
    try:
        with connect(settings.database_url, register_vector_type=False) as conn:
            vector = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
            migrations = conn.execute(
                "SELECT count(*) AS n FROM information_schema.tables "
                "WHERE table_name = 'schema_migrations'"
            ).fetchone()["n"]
            counts = (
                conn.execute(
                    "SELECT count(*) AS chunks, count(embedding) AS embedded FROM chunks"
                ).fetchone()
                if migrations
                else None
            )
    except psycopg.Error as error:
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable", "reason": type(error).__name__},
        )
    if not vector or not counts:
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable", "reason": "database not migrated"},
        )
    return JSONResponse(
        content={
            "status": "ready",
            "pgvector": vector["extversion"],
            "chunks": counts["chunks"],
            "embedded_chunks": counts["embedded"],
        }
    )


def _known_framework(key: str) -> str:
    return get_framework(key).key  # ValueError becomes a 422


FrameworkKey = Annotated[
    str,
    AfterValidator(_known_framework),
    Field(description=f"One of: {', '.join(FRAMEWORKS)}."),
]


class FrameworkInfo(BaseModel):
    key: str
    name: str
    language: str
    sources: str
    examples: list[str]
    indexed_chunks: int | None = Field(
        description="Embedded passages for this framework, or null if the database is unreachable."
    )


@app.get(
    "/v1/frameworks",
    response_model=list[FrameworkInfo],
    tags=["retrieval"],
    dependencies=[RegistryDep],
)
def list_frameworks(settings: SettingsDep, response: Response) -> list[FrameworkInfo]:
    """The frameworks Citewise knows, with how many passages of each are searchable.

    When the database can't be read, the counts are null and the response carries
    ``X-Citewise-Database: unavailable`` so the page can say so.
    """
    counts: dict[str, int] | None = None
    if settings.database_url:
        try:
            with connect(settings.database_url, register_vector_type=False) as conn:
                rows = conn.execute(
                    "SELECT framework, count(*) AS n FROM chunks "
                    "WHERE embedding IS NOT NULL GROUP BY framework"
                ).fetchall()
            counts = {row["framework"]: row["n"] for row in rows}
        except psycopg.Error as error:
            log.warning("could not count indexed chunks: %s", type(error).__name__)
            response.headers["X-Citewise-Database"] = "unavailable"
    return [
        FrameworkInfo(
            key=framework.key,
            name=framework.name,
            language=framework.language,
            sources=framework.sources_label,
            examples=list(framework.examples),
            indexed_chunks=None if counts is None else counts.get(framework.key, 0),
        )
        for framework in FRAMEWORKS.values()
    ]


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    limit: int = Field(default=8, ge=1, le=50)
    source: Literal["docs", "issue"] | None = None
    framework: FrameworkKey = DEFAULT_FRAMEWORK


class Citation(BaseModel):
    source: str
    title: str
    heading: str
    url: str
    score: float
    vector_rank: int | None
    keyword_rank: int | None
    content: str


class SearchResponse(BaseModel):
    query: str
    results: list[Citation]


@app.post(
    "/v1/search", response_model=SearchResponse, tags=["retrieval"], dependencies=[RegistryDep]
)
def search(request: SearchRequest, settings: SettingsDep) -> SearchResponse:
    """Run hybrid retrieval and return the ranked, citable passages."""
    if not settings.database_url:
        raise HTTPException(status_code=503, detail="DATABASE_URL not set")
    embedder = get_embedder(settings)
    [embedding] = embedder.embed([request.query])
    with connect(settings.database_url) as conn:
        hits = hybrid_search(
            conn,
            request.query,
            embedding,
            limit=request.limit,
            source=request.source,
            framework=request.framework,
        )
    return SearchResponse(
        query=request.query,
        results=[
            Citation(
                source=hit.source,
                title=hit.title,
                heading=hit.heading,
                url=hit.citation_url,
                score=hit.score,
                vector_rank=hit.vector_rank,
                keyword_rank=hit.keyword_rank,
                content=hit.content,
            )
            for hit in hits
        ],
    )


# Agent --------------------------------------------------------------------------

_agent_lock = threading.Lock()


def get_agent_service(request: Request, settings: SettingsDep) -> AgentService:
    """The agent, built on first use and shared for the life of the process."""
    state = request.app.state
    service = getattr(state, "agent_service", None)
    if service is not None:
        return service
    if not settings.database_url:
        raise HTTPException(status_code=503, detail="DATABASE_URL not set")
    with _agent_lock:
        if getattr(state, "agent_service", None) is None:
            try:
                state.agent_service = build_agent_service(settings, shared_pool(state, settings))
            except RuntimeError as error:  # a missing API key, for example
                raise HTTPException(status_code=503, detail=str(error)) from error
    return state.agent_service


AgentDep = Annotated[AgentService, Depends(get_agent_service)]

_limiter_lock = threading.Lock()


def limit_asks(request: Request, settings: SettingsDep, usage: UsageDep) -> None:
    """Cap questions per client IP per hour (ASK_RATE_LIMIT_PER_HOUR; 0 turns it off).

    POST /v1/ask is public because the question page calls it, and every question
    spends model tokens.
    """
    limit = settings.ask_rate_limit_per_hour
    if limit <= 0:
        return
    state = request.app.state
    with _limiter_lock:
        limiter = getattr(state, "ask_limiter", None)
        if limiter is None or limiter.limit != limit:
            limiter = state.ask_limiter = RateLimiter(limit, window_seconds=3600)
    retry_after = limiter.hit(client_key(request))
    if retry_after is not None:
        if usage is not None:
            usage.count(RATE_LIMITED)
        raise HTTPException(
            status_code=429,
            detail="too many questions from this address; try again later",
            headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
        )


def require_reviewer(
    settings: SettingsDep, authorization: Annotated[str | None, Header()] = None
) -> None:
    """Protect the review endpoints with a bearer token when REVIEW_API_TOKEN is set.

    Without a token configured they are open, which suits local development only.
    """
    expected = settings.review_api_token
    if expected is None:
        return
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(
        token.encode(), expected.get_secret_value().encode()
    ):
        raise HTTPException(
            status_code=401,
            detail="a valid reviewer token is required",
            headers={"WWW-Authenticate": "Bearer"},
        )


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    framework: FrameworkKey = DEFAULT_FRAMEWORK


class AnswerCitation(BaseModel):
    number: int
    source: str
    title: str
    heading: str
    url: str


class AskResponse(BaseModel):
    thread_id: str
    status: Literal["answered", "approved", "edited", "rejected", "declined", "pending_review"]
    answer: str | None = Field(description="Empty while the answer waits for a reviewer.")
    citations: list[AnswerCitation]
    review_reasons: list[str]
    usage: list[dict]
    confidence: float | None = Field(
        default=None, description="The self-check's confidence from 0 to 1, if it ran."
    )
    framework: str = DEFAULT_FRAMEWORK
    question: str = ""
    suggested_framework: str | None = Field(
        default=None,
        description="For a declined question, another framework whose docs could answer it.",
    )

    @classmethod
    def from_result(cls, result: RunResult) -> "AskResponse":
        return cls(**vars(result))


class ReviewSummary(BaseModel):
    thread_id: str
    framework: str
    question: str
    reasons: list[str]
    status: str
    draft: str
    created_at: str
    decided_at: str | None

    @classmethod
    def from_record(cls, record: ReviewRecord) -> "ReviewSummary":
        return cls(
            thread_id=record.thread_id,
            framework=record.framework,
            question=record.question,
            reasons=record.reasons,
            status=record.status,
            draft=record.request.get("draft", ""),
            created_at=record.created_at.isoformat(),
            decided_at=record.decided_at.isoformat() if record.decided_at else None,
        )


class ReviewDetail(ReviewSummary):
    citations: list[AnswerCitation]
    passages: list[dict]
    check: dict
    decision: dict | None

    @classmethod
    def from_record(cls, record: ReviewRecord) -> "ReviewDetail":
        return cls(
            **ReviewSummary.from_record(record).model_dump(),
            citations=record.request.get("citations", []),
            passages=record.request.get("passages", []),
            check=record.request.get("check", {}),
            decision=record.decision,
        )


@app.post(
    "/v1/ask",
    response_model=AskResponse,
    tags=["agent"],
    dependencies=[DatabaseReadyDep, RegistryDep, Depends(limit_asks)],
)
def ask(request: AskRequest, agent: AgentDep, usage: UsageDep) -> AskResponse:
    """Answer a question with citations, or hold the answer for human review."""
    started = time.perf_counter()

    def record(outcome: str, **details) -> None:
        if usage is not None:
            usage.question(
                QuestionEvent(
                    framework=request.framework,
                    outcome=outcome,
                    duration_ms=round((time.perf_counter() - started) * 1000),
                    question=request.question,
                    **details,
                )
            )

    try:
        result = agent.ask(request.question, request.framework)
    except ModelOutputError as error:
        log.warning("model output unusable: %s", error)
        record("error", reasons=["model_output"])
        raise HTTPException(
            status_code=502, detail="the model returned an unusable reply"
        ) from error
    except Exception as error:
        record("error", reasons=[type(error).__name__])
        raise
    record(
        QuestionEvent.outcome_of(result.status),
        reasons=list(result.review_reasons),
        confidence=result.confidence,
        input_tokens=sum(int(row.get("input_tokens") or 0) for row in result.usage),
        output_tokens=sum(int(row.get("output_tokens") or 0) for row in result.usage),
    )
    return AskResponse.from_result(result)


@app.get("/v1/ask/{thread_id}", response_model=AskResponse, tags=["agent"])
def get_answer(thread_id: str, agent: AgentDep) -> AskResponse:
    """Poll a run: the final answer once a reviewer has decided, or still pending."""
    result = agent.get(thread_id)
    if result is None:
        raise HTTPException(status_code=404, detail="no such run")
    return AskResponse.from_result(result)


ReviewerDep = Depends(require_reviewer)


@app.get(
    "/v1/reviews",
    response_model=list[ReviewSummary],
    tags=["review"],
    dependencies=[ReviewerDep],
)
def list_reviews(
    agent: AgentDep,
    status: Literal["pending", "approved", "edited", "rejected"] = "pending",
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[ReviewSummary]:
    """The review queue, oldest first for pending runs, newest first for decided ones."""
    return [ReviewSummary.from_record(record) for record in agent.reviews.list(status, limit)]


@app.get(
    "/v1/reviews/{thread_id}",
    response_model=ReviewDetail,
    tags=["review"],
    dependencies=[ReviewerDep],
)
def get_review(thread_id: str, agent: AgentDep) -> ReviewDetail:
    """Everything a reviewer needs: the draft, its citations, the passages and the self-check."""
    record = agent.reviews.get(thread_id)
    if record is None:
        raise HTTPException(status_code=404, detail="no such review")
    return ReviewDetail.from_record(record)


@app.post(
    "/v1/reviews/{thread_id}/decision",
    response_model=AskResponse,
    tags=["review"],
    dependencies=[ReviewerDep],
)
def decide_review(thread_id: str, decision: ReviewDecision, agent: AgentDep) -> AskResponse:
    """Approve, edit or reject a paused answer. The run resumes and returns its final answer."""
    try:
        result = agent.decide(thread_id, decision)
    except ReviewNotFound as error:
        raise HTTPException(status_code=404, detail="no such review") from error
    except ReviewAlreadyDecided as error:
        raise HTTPException(status_code=409, detail="this review was already decided") from error
    except InvalidDecision as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return AskResponse.from_result(result)


# Admin: docs from a link -------------------------------------------------------------


class IndexJob(BaseModel):
    id: int
    framework: str
    kind: Literal["add", "refresh"]
    status: Literal["queued", "running", "succeeded", "failed"]
    stage: str
    pages_found: int
    pages_done: int
    pages_changed: int
    pages_removed: int
    chunks_to_embed: int
    chunks_embedded: int
    message: str
    run_url: str | None
    created_at: str
    started_at: str | None
    finished_at: str | None
    updated_at: str

    @classmethod
    def from_row(cls, row: dict) -> "IndexJob":
        return cls(
            **{
                key: (value.isoformat() if hasattr(value, "isoformat") else value)
                for key, value in row.items()
            }
        )


class AdminFramework(BaseModel):
    key: str
    name: str
    origin: Literal["built-in", "link"]
    source: str = Field(description="The docs repository, or the site a link was crawled from.")
    documents: int
    indexed_chunks: int


class StorageInfo(BaseModel):
    used_mb: float = Field(description="Data in use: size on disk less space freed for reuse.")
    on_disk_mb: float = Field(description="The database's size, which the plan counts.")
    reusable_mb: float = Field(description="Space deleted rows left, which new rows fill first.")
    limit_mb: int
    stop_ratio: float
    near_limit: bool


def _storage_info(storage, settings: Settings) -> "StorageInfo":
    return StorageInfo(
        used_mb=round(storage.used_bytes / 1_048_576, 1),
        on_disk_mb=round(storage.on_disk_bytes / 1_048_576, 1),
        reusable_mb=round(storage.reusable_bytes / 1_048_576, 1),
        limit_mb=settings.storage_limit_mb,
        stop_ratio=settings.storage_stop_ratio,
        near_limit=storage.near_limit,
    )


class PendingSource(BaseModel):
    key: str
    name: str


class AdminOverview(BaseModel):
    frameworks: list[AdminFramework]
    pending: list[PendingSource] = Field(
        description="Frameworks added from a link whose first index hasn't finished."
    )
    storage: StorageInfo
    jobs: list[IndexJob]
    runner: Literal["github", "inline"]
    runner_ready: bool
    max_pages_default: int
    max_pages_limit: int


class IndexBody(BaseModel):
    url: str | None = Field(default=None, max_length=500, description="A docs link.")
    name: str | None = Field(default=None, max_length=60)
    framework: str | None = Field(
        default=None, max_length=40, description="Refresh this framework from its own source."
    )
    language: str = Field(default="", max_length=40)
    description: str = Field(default="", max_length=300)
    path_prefix: str | None = Field(default=None, max_length=200)
    max_pages: int | None = Field(default=None, ge=1)
    examples: list[str] = Field(default_factory=list, max_length=3)


class IndexStarted(BaseModel):
    framework: str
    name: str
    kind: Literal["add", "refresh"]
    job: IndexJob


def _admin_connection(settings: Settings) -> psycopg.Connection:
    if not settings.database_url:
        raise HTTPException(status_code=503, detail="DATABASE_URL not set")
    return connect(settings.database_url)


def _not_migrated() -> HTTPException:
    return HTTPException(
        status_code=503,
        detail="the database needs the new tables: run `citewise migrate` against it once",
    )


class DatabaseCheck(BaseModel):
    ok: bool
    kind: str = Field(
        description="ok, not_set, auth, no_database, unreachable, timeout, busy or unknown."
    )
    summary: str
    fix: str | None = None
    host: str | None = None
    port: str | None = None
    user: str | None = None
    database: str | None = None
    ipv4_only: bool = Field(description="Whether connections go to IPv4 addresses only.")
    addresses: list[str] = Field(description="The addresses this server resolves the host to.")
    error: str | None = Field(default=None, description="The driver's message, password removed.")
    server_version: str | None = None
    elapsed_ms: int


@app.get(
    "/v1/admin/database",
    response_model=DatabaseCheck,
    tags=["admin"],
    dependencies=[AdminDep],
)
def admin_database(settings: SettingsDep) -> DatabaseCheck:
    """Connect once, now, and say whether it worked and, if not, why."""
    four = ipv4_only()
    if not settings.database_url:
        return DatabaseCheck(
            ok=False,
            kind="not_set",
            summary="DATABASE_URL isn't set on this server.",
            fix="Add DATABASE_URL to this server's settings (for Vercel: Production), "
            "then redeploy.",
            ipv4_only=four,
            addresses=[],
            elapsed_ms=0,
        )
    target = db_health.describe_target(settings.database_url)
    addresses = db_health.resolve(target["host"], target["port"], four)
    started = time.perf_counter()
    try:
        with connect(settings.database_url, register_vector_type=False) as conn:
            version = conn.execute("SHOW server_version").fetchone()["server_version"]
    except psycopg.Error as error:
        diagnosis = db_health.diagnose(error)
        return DatabaseCheck(
            ok=False,
            kind=diagnosis.kind,
            summary=diagnosis.summary,
            fix=diagnosis.fix,
            **target,
            ipv4_only=four,
            addresses=addresses,
            error=db_health.sanitize(db_health.first_line(error), settings.database_url),
            elapsed_ms=round((time.perf_counter() - started) * 1000),
        )
    return DatabaseCheck(
        ok=True,
        kind="ok",
        summary="Connected.",
        **target,
        ipv4_only=four,
        addresses=addresses,
        server_version=version,
        elapsed_ms=round((time.perf_counter() - started) * 1000),
    )


@app.get(
    "/v1/admin/overview",
    response_model=AdminOverview,
    tags=["admin"],
    dependencies=[AdminDep, RegistryDep],
)
def admin_overview(settings: SettingsDep) -> AdminOverview:
    """Every framework with its indexed passages, storage use and the recent index jobs."""
    try:
        with _admin_connection(settings) as conn:
            counts = {
                row["framework"]: row
                for row in conn.execute(
                    """
                    SELECT d.framework, count(DISTINCT d.id) AS documents,
                           count(c.embedding) AS chunks
                    FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
                    WHERE d.source = 'docs'
                    GROUP BY d.framework
                    """
                )
            }
            pending = [
                PendingSource(key=row["key"], name=row["name"])
                for row in conn.execute(
                    "SELECT key, name FROM docs_sources WHERE ready_at IS NULL ORDER BY created_at"
                )
            ]
            storage = storage_use(conn, settings.storage_limit_mb, settings.storage_stop_ratio)
            jobs = list_jobs(conn, limit=10)
    except psycopg.errors.UndefinedTable as error:
        raise _not_migrated() from error
    return AdminOverview(
        frameworks=[
            AdminFramework(
                key=framework.key,
                name=framework.name,
                origin="link" if framework.added_from_link else "built-in",
                source=framework.docs.describe,
                documents=counts.get(framework.key, {}).get("documents", 0),
                indexed_chunks=counts.get(framework.key, {}).get("chunks", 0),
            )
            for framework in FRAMEWORKS.values()
        ],
        pending=pending,
        storage=_storage_info(storage, settings),
        jobs=[IndexJob.from_row(row) for row in jobs],
        runner=settings.index_runner,
        runner_ready=settings.index_runner == "inline"
        or settings.github_dispatch_token is not None,
        max_pages_default=settings.crawl_max_pages,
        max_pages_limit=settings.crawl_max_pages_limit,
    )


@app.post(
    "/v1/admin/index",
    response_model=IndexStarted,
    status_code=202,
    tags=["admin"],
    dependencies=[AdminDep, RegistryDep],
)
def start_index(body: IndexBody, settings: SettingsDep) -> IndexStarted:
    """Index a framework's docs from a link, or refresh one Citewise already has.

    A link inside a framework Citewise has (or a name it knows) refreshes that
    framework; anything else adds a new one. The work runs in the background:
    poll GET /v1/admin/jobs/{id} for progress.
    """
    request = IndexRequest(
        url=body.url.strip() if body.url and body.url.strip() else None,
        name=body.name,
        framework=body.framework,
        language=body.language,
        description=body.description,
        path_prefix=body.path_prefix,
        max_pages=body.max_pages,
        examples=body.examples,
    )
    try:
        with _admin_connection(settings) as conn:
            plan = request_index(conn, request, settings)
            try:
                dispatch(plan.job["id"], settings)
            except DispatchError as error:
                update_job(conn, plan.job["id"], status="failed", message=str(error))
                if plan.kind == "add":
                    # Nothing was indexed: don't leave a "not in the picker yet" entry.
                    delete_framework_rows(conn, plan.framework)
                raise HTTPException(status_code=503, detail=str(error)) from error
            job = get_index_job(conn, plan.job["id"])
    except psycopg.errors.UndefinedTable as error:
        raise _not_migrated() from error
    except JobConflict as error:
        raise HTTPException(
            status_code=409, detail=f"{error} is already being indexed; wait for that job"
        ) from error
    except StorageFull as error:
        raise HTTPException(status_code=507, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return IndexStarted(
        framework=plan.framework, name=plan.name, kind=plan.kind, job=IndexJob.from_row(job)
    )


@app.get(
    "/v1/admin/jobs/{job_id}",
    response_model=IndexJob,
    tags=["admin"],
    dependencies=[AdminDep],
)
def get_job_status(job_id: int, settings: SettingsDep) -> IndexJob:
    """One index job's progress."""
    try:
        with _admin_connection(settings) as conn:
            job = get_index_job(conn, job_id)
    except psycopg.errors.UndefinedTable as error:
        raise _not_migrated() from error
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")
    return IndexJob.from_row(job)


class SuggestBody(BaseModel):
    url: str = Field(min_length=3, max_length=500)


class SuggestedExisting(BaseModel):
    key: str
    name: str
    origin: Literal["built-in", "link"]


class SuggestionOut(BaseModel):
    url: str
    existing: SuggestedExisting | None
    name: str
    path_prefix: str
    language: str
    description: str
    examples: list[str]
    used_model: bool
    note: str


@app.post(
    "/v1/admin/suggest",
    response_model=SuggestionOut,
    tags=["admin"],
    dependencies=[AdminDep, RegistryDep],
)
def suggest_docs(body: SuggestBody, settings: SettingsDep) -> SuggestionOut:
    """Suggest the form's fields for a docs link, or name the framework it belongs to."""
    try:
        if settings.database_url:
            with connect(settings.database_url) as conn:
                result = suggest(body.url, settings, conn)
        else:
            result = suggest(body.url, settings)
    except psycopg.errors.UndefinedTable as error:
        raise _not_migrated() from error
    except (SuggestError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return SuggestionOut(**result.as_dict())


class Removed(BaseModel):
    key: str
    name: str
    documents: int
    passages: int
    storage: StorageInfo


@app.delete(
    "/v1/admin/frameworks/{key}",
    response_model=Removed,
    tags=["admin"],
    dependencies=[AdminDep],
)
def remove_docs(key: str, settings: SettingsDep) -> Removed:
    """Delete a framework's pages and passages and take it out of the picker.

    A built-in framework can be brought back by pasting its docs link again.
    Postgres keeps the freed space for reuse (the storage check counts it as
    free); the next index job's clean-up, or autovacuum, makes it reusable.
    """
    try:
        with _admin_connection(settings) as conn:
            removal = remove_framework(conn, key)
            storage = storage_use(conn, settings.storage_limit_mb, settings.storage_stop_ratio)
    except psycopg.errors.UndefinedTable as error:
        raise _not_migrated() from error
    except JobConflict as error:
        raise HTTPException(
            status_code=409, detail=f"{error} is being indexed; wait for that job to end"
        ) from error
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    FRAMEWORKS.refresh()
    return Removed(
        key=removal.key,
        name=removal.name,
        documents=removal.documents,
        passages=removal.chunks,
        storage=_storage_info(storage, settings),
    )


# Admin: usage (citewise.api.usage) -----------------------------------------------------

app.include_router(usage_admin_router, dependencies=[RegistryDep])

"""The Citewise HTTP service.

A public question page at ``/``, health checks, a retrieval endpoint for
inspecting search results, and the agent: ask a question, then (for answers the
agent wasn't sure of) list the review queue and approve, edit or reject a paused
answer.
"""

import logging
import math
import mimetypes
import secrets
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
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
from citewise.api.ratelimit import RateLimiter, client_key
from citewise.config import Settings, get_settings
from citewise.db import connect, open_pool
from citewise.embeddings import get_embedder
from citewise.frameworks import DEFAULT_FRAMEWORK, FRAMEWORKS, get_framework
from citewise.models import ModelOutputError
from citewise.retrieval import hybrid_search

log = logging.getLogger(__name__)

SettingsDep = Annotated[Settings, Depends(get_settings)]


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


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def question_page() -> HTMLResponse:
    """The public page: ask a FastAPI question and read the cited answer."""
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html.replace("{{VERSION}}", __version__), headers=_PAGE_HEADERS)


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


@app.get("/v1/frameworks", response_model=list[FrameworkInfo], tags=["retrieval"])
def list_frameworks(settings: SettingsDep) -> list[FrameworkInfo]:
    """The frameworks Citewise knows, with how many passages of each are searchable."""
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


@app.post("/v1/search", response_model=SearchResponse, tags=["retrieval"])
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
            pool = open_pool(settings.database_url)
            try:
                state.agent_service = build_agent_service(settings, pool)
            except RuntimeError as error:  # a missing API key, for example
                pool.close()
                raise HTTPException(status_code=503, detail=str(error)) from error
            state.pool = pool
    return state.agent_service


AgentDep = Annotated[AgentService, Depends(get_agent_service)]

_limiter_lock = threading.Lock()


def limit_asks(request: Request, settings: SettingsDep) -> None:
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
    dependencies=[Depends(limit_asks)],
)
def ask(request: AskRequest, agent: AgentDep) -> AskResponse:
    """Answer a question with citations, or hold the answer for human review."""
    try:
        result = agent.ask(request.question, request.framework)
    except ModelOutputError as error:
        log.warning("model output unusable: %s", error)
        raise HTTPException(
            status_code=502, detail="the model returned an unusable reply"
        ) from error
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

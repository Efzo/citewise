"""The Citewise HTTP service.

Week 1 ships liveness and readiness checks plus a retrieval endpoint for
inspecting search results. The LangGraph agent mounts here in week 2.
"""

from typing import Annotated, Literal

import psycopg
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from citewise import __version__
from citewise.config import Settings, get_settings
from citewise.db import connect
from citewise.embeddings import get_embedder
from citewise.retrieval import hybrid_search

SettingsDep = Annotated[Settings, Depends(get_settings)]

app = FastAPI(
    title="Citewise",
    version=__version__,
    summary="Cited, evaluated answers to FastAPI questions from the docs and closed issues.",
)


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


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    limit: int = Field(default=8, ge=1, le=50)
    source: Literal["docs", "issue"] | None = None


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
            conn, request.query, embedding, limit=request.limit, source=request.source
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

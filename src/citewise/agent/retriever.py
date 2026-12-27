"""The agent's view of retrieval: a question in, numbered passages out.

The graph depends on the small :class:`Retriever` protocol rather than on
Postgres, so tests can hand it a fixed list of passages and the eval harness
can swap in other retrieval strategies.
"""

from typing import Protocol

from psycopg_pool import ConnectionPool

from citewise.agent.state import Passage
from citewise.embeddings import Embedder
from citewise.retrieval import SearchHit, hybrid_search


class Retriever(Protocol):
    def retrieve(
        self, query: str, framework: str = "fastapi", question: str | None = None
    ) -> list[Passage]: ...


def to_passages(hits: list[SearchHit]) -> list[Passage]:
    return [
        Passage(
            number=number,
            chunk_id=hit.chunk_id,
            source=hit.source,
            title=hit.title,
            heading=hit.heading,
            url=hit.citation_url,
            content=hit.content,
        )
        for number, hit in enumerate(hits, start=1)
    ]


def embedding_text(query: str, question: str | None) -> str:
    if not question or question.strip() == query.strip():
        return query
    return f"{question.strip()}\n{query.strip()}"


class HybridRetriever:
    """Week 1's hybrid search (pgvector + full-text, fused with RRF) behind the protocol."""

    def __init__(self, pool: ConnectionPool, embedder: Embedder, top_k: int = 6) -> None:
        self._pool = pool
        self._embedder = embedder
        self._top_k = top_k

    def retrieve(
        self, query: str, framework: str = "fastapi", question: str | None = None
    ) -> list[Passage]:
        # Keyword search uses the rewritten query. The embedding also gets the question
        # as asked, since a full sentence carries meaning a keyword list drops.
        [embedding] = self._embedder.embed([embedding_text(query, question)])
        with self._pool.connection() as conn:
            hits = hybrid_search(conn, query, embedding, limit=self._top_k, framework=framework)
        return to_passages(hits)

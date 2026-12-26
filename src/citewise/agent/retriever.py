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
    def retrieve(self, query: str, framework: str = "fastapi") -> list[Passage]: ...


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


class HybridRetriever:
    """Week 1's hybrid search (pgvector + full-text, fused with RRF) behind the protocol."""

    def __init__(self, pool: ConnectionPool, embedder: Embedder, top_k: int = 6) -> None:
        self._pool = pool
        self._embedder = embedder
        self._top_k = top_k

    def retrieve(self, query: str, framework: str = "fastapi") -> list[Passage]:
        [embedding] = self._embedder.embed([query])
        with self._pool.connection() as conn:
            hits = hybrid_search(conn, query, embedding, limit=self._top_k, framework=framework)
        return to_passages(hits)

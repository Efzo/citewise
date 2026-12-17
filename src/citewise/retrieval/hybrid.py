"""Hybrid retrieval: pgvector similarity and Postgres full-text, fused with RRF.

Why both: questions are phrased in prose, which suits embeddings, but FastAPI
issues are full of exact identifiers (``Depends``, ``422``, ``BackgroundTasks``)
that keyword search matches and embeddings blur. Reciprocal rank fusion merges
the two ranked lists without having to calibrate their scores against each other.

A cross-encoder reranker over the fused list comes after the week 3 baseline,
so its gain is measured against the recall this module achieves on its own.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import psycopg

RRF_K = 60  # the constant from Cormack et al. (2009); dampens the weight of top ranks

_SQL = """
WITH query AS (
    -- OR the query terms together: a natural-language question rarely contains
    -- every term of the passage that answers it, so plainto_tsquery's AND is too strict.
    SELECT NULLIF(replace(plainto_tsquery('english', %(text)s)::text, '&', '|'), '')::tsquery AS q
),
vector_hits AS (
    SELECT c.id, row_number() OVER (ORDER BY c.embedding <=> %(embedding)s) AS rank
    FROM chunks c JOIN documents d ON d.id = c.document_id
    WHERE c.embedding IS NOT NULL
      AND (%(source)s::text IS NULL OR d.source = %(source)s::text)
    ORDER BY c.embedding <=> %(embedding)s
    LIMIT %(candidates)s
),
keyword_hits AS (
    SELECT c.id, row_number() OVER (ORDER BY ts_rank_cd(c.search_tsv, query.q) DESC) AS rank
    FROM chunks c JOIN documents d ON d.id = c.document_id, query
    WHERE query.q IS NOT NULL
      AND c.search_tsv @@ query.q
      AND (%(source)s::text IS NULL OR d.source = %(source)s::text)
    ORDER BY ts_rank_cd(c.search_tsv, query.q) DESC
    LIMIT %(candidates)s
),
fused AS (
    SELECT COALESCE(v.id, k.id) AS id,
           COALESCE(1.0 / (%(rrf_k)s + v.rank), 0)
             + COALESCE(1.0 / (%(rrf_k)s + k.rank), 0) AS score,
           v.rank AS vector_rank,
           k.rank AS keyword_rank
    FROM vector_hits v FULL OUTER JOIN keyword_hits k ON k.id = v.id
)
SELECT c.id AS chunk_id, d.source, d.external_id, d.title, d.url, c.anchor, c.heading,
       c.content, f.score, f.vector_rank, f.keyword_rank
FROM fused f
JOIN chunks c ON c.id = f.id
JOIN documents d ON d.id = c.document_id
ORDER BY f.score DESC, c.id
LIMIT %(limit)s
"""


@dataclass
class SearchHit:
    chunk_id: int
    source: str
    external_id: str
    title: str
    url: str
    anchor: str | None
    heading: str
    content: str
    score: float
    vector_rank: int | None
    keyword_rank: int | None

    @property
    def citation_url(self) -> str:
        """The link the agent cites: the page or issue, at the exact section or comment."""
        return f"{self.url}#{self.anchor}" if self.anchor else self.url


def hybrid_search(
    conn: psycopg.Connection,
    query: str,
    query_embedding: list[float],
    *,
    limit: int = 8,
    candidates: int = 50,
    source: Literal["docs", "issue"] | None = None,
) -> list[SearchHit]:
    rows = conn.execute(
        _SQL,
        {
            "text": query,
            "embedding": np.asarray(query_embedding, dtype=np.float32),
            "candidates": candidates,
            "rrf_k": RRF_K,
            "limit": limit,
            "source": source,
        },
    ).fetchall()
    return [SearchHit(**{**row, "score": float(row["score"])}) for row in rows]

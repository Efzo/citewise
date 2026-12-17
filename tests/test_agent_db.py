"""The agent against real Postgres: the review queue and durable checkpoints.

The key test here is ``test_paused_review_survives_a_restart``: a run pauses in
one process, that process's pool is closed, and a fresh agent with new
connections resumes it. That is the whole reason for a Postgres checkpointer.
"""

from datetime import timedelta

import pytest
from langgraph.checkpoint.postgres import PostgresSaver

from citewise.agent import (
    AgentService,
    PostgresReviewStore,
    ReviewAlreadyDecided,
    ReviewDecision,
    ReviewNotFound,
)
from citewise.agent.graph import AgentConfig, build_graph
from citewise.agent.retriever import HybridRetriever
from citewise.agent.reviews import STALE_CLAIM
from citewise.db import open_pool
from citewise.embeddings import HashEmbedder
from citewise.ingest.pipeline import embed_pending, ingest_docs
from citewise.models import ModelRouter
from tests.fakes import (
    GOOD_DRAFT,
    IN_SCOPE,
    PASSAGES,
    UNSURE,
    FakeChatModel,
    FakeRetriever,
)

pytestmark = pytest.mark.db


@pytest.fixture
def pool(database_url, conn):  # `conn` empties the documents tables first
    conn.execute("TRUNCATE review_queue, checkpoints, checkpoint_blobs, checkpoint_writes")
    with open_pool(database_url, max_size=3) as pool:
        yield pool


def postgres_agent(pool, fast, answer=()) -> AgentService:
    graph = build_graph(
        ModelRouter(
            {"answer": FakeChatModel(*answer, name="answer"), "fast": FakeChatModel(*fast)}
        ),
        FakeRetriever(PASSAGES),
        PostgresSaver(pool),
        AgentConfig(review_confidence_threshold=0.7),
    )
    return AgentService(graph, PostgresReviewStore(pool))


def test_migrations_create_the_checkpoint_and_review_tables(conn):
    tables = {
        row["table_name"]
        for row in conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
        )
    }
    assert {"review_queue", "checkpoints", "checkpoint_writes", "checkpoint_blobs"} <= tables


def test_paused_review_survives_a_restart(database_url, pool):
    first = postgres_agent(pool, fast=[IN_SCOPE, UNSURE], answer=[GOOD_DRAFT])
    thread_id = first.ask("How do I run code after the response?").thread_id
    assert first.get(thread_id).status == "pending_review"
    pool.close()  # the process "restarts": every connection is gone

    with open_pool(database_url, max_size=2) as fresh_pool:
        # New models with no scripted replies: resuming must not call them.
        second = postgres_agent(fresh_pool, fast=[])
        assert second.get(thread_id).status == "pending_review"
        [queued] = second.reviews.list()
        assert queued.thread_id == thread_id

        result = second.decide(thread_id, ReviewDecision(action="approve", reviewer="efosa"))

        assert result.status == "approved"
        assert result.answer == GOOD_DRAFT["answer"]
        assert second.reviews.get(thread_id).decision["reviewer"] == "efosa"
        assert second.reviews.list() == []


def test_review_store_claims_exactly_once(pool):
    store = PostgresReviewStore(pool)
    request = {"question": "q?", "draft": "d [1]", "reasons": ["low_confidence"]}
    store.add("t1", request)
    store.add("t1", {**request, "question": "duplicate"})  # ignored

    record = store.claim("t1")
    assert (record.status, record.question, record.reasons) == (
        "resolving",
        "q?",
        ["low_confidence"],
    )
    with pytest.raises(ReviewAlreadyDecided):
        store.claim("t1")

    store.release("t1")
    assert store.get("t1").status == "pending"

    store.claim("t1")
    store.complete("t1", "edited", {"action": "edit", "answer": "better [1]"})
    record = store.get("t1")
    assert record.status == "edited"
    assert record.decided_at is not None
    assert [r.thread_id for r in store.list("edited")] == ["t1"]
    with pytest.raises(ReviewAlreadyDecided):
        store.claim("t1")

    with pytest.raises(ReviewNotFound):
        store.claim("missing")


def test_a_stale_claim_can_be_taken_over(pool):
    store = PostgresReviewStore(pool)
    store.add("t2", {"question": "q?", "draft": "d"})
    store.claim("t2")
    with pool.connection() as conn:
        conn.execute(
            "UPDATE review_queue SET claimed_at = now() - %s WHERE thread_id = 't2'",
            (STALE_CLAIM + timedelta(minutes=1),),
        )
    assert store.claim("t2").status == "resolving"


def test_pending_queue_is_oldest_first(pool):
    store = PostgresReviewStore(pool)
    for thread_id in ("a", "b", "c"):
        store.add(thread_id, {"question": f"{thread_id}?"})
    assert [r.thread_id for r in store.list()] == ["a", "b", "c"]
    assert [r.thread_id for r in store.list(limit=2)] == ["a", "b"]


def test_hybrid_retriever_numbers_passages_for_citation(pool, conn, fastapi_repo):
    ingest_docs(conn, fastapi_repo, base_url="https://fastapi.tiangolo.com/")
    embed_pending(conn, HashEmbedder())

    passages = HybridRetriever(pool, HashEmbedder(), top_k=3).retrieve("first steps FastAPI app")

    assert [p["number"] for p in passages] == list(range(1, len(passages) + 1))
    assert 0 < len(passages) <= 3
    assert all(p["url"].startswith("https://fastapi.tiangolo.com/") for p in passages)

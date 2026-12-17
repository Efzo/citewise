"""Wire the real agent together from settings: models, retrieval, Postgres."""

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool

from citewise.agent.graph import AgentConfig, build_graph
from citewise.agent.retriever import HybridRetriever
from citewise.agent.reviews import PostgresReviewStore
from citewise.agent.service import AgentService
from citewise.config import Settings
from citewise.embeddings import get_embedder
from citewise.models import build_router


def build_agent_service(settings: Settings, pool: ConnectionPool) -> AgentService:
    """Build the production agent. Raises RuntimeError when a needed API key is missing.

    The checkpoint tables must already exist: ``citewise migrate`` creates them.
    """
    graph = build_graph(
        router=build_router(settings),
        retriever=HybridRetriever(pool, get_embedder(settings), top_k=settings.retrieval_top_k),
        checkpointer=PostgresSaver(pool),
        config=AgentConfig(review_confidence_threshold=settings.review_confidence_threshold),
    )
    return AgentService(graph, PostgresReviewStore(pool))

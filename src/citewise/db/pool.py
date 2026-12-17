"""A connection pool for the long-running service.

The CLI and the tests open one connection per job (``citewise.db.connect``).
The API serves many requests and the LangGraph checkpointer writes after every
node, so it shares a small pool instead.
"""

from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


def open_pool(database_url: str, *, max_size: int = 5) -> ConnectionPool:
    """Open a pool whose connections suit both our queries and PostgresSaver.

    PostgresSaver needs autocommit and dict rows. ``prepare_threshold=0`` turns
    off server-side prepared statements, which transaction-mode poolers such as
    Neon's and Supabase's do not support.
    """
    return ConnectionPool(
        database_url,
        min_size=1,
        max_size=max_size,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        configure=register_vector,
        open=True,
    )

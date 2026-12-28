"""A connection pool for the long-running service.

The CLI and the tests open one connection per job (``citewise.db.connect``).
The API serves many requests and the LangGraph checkpointer writes after every
node, so it shares a small pool instead.
"""

from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from citewise.db import health
from citewise.db.addresses import prepare_conninfo
from citewise.db.connection import with_connect_timeout

# How long a request waits for a free connection before giving up. Short, so a
# database that is down gives a clear error quickly rather than a long spinner.
POOL_WAIT_SECONDS = 10.0


class _Connection(psycopg.Connection):
    """Applies the address and timeout rules on every new connection, and reports
    each success or failure to ``citewise.db.health``.

    Done per connection rather than once when the pool opens, so a warm server
    instance follows the database's addresses if they change.
    """

    @classmethod
    def connect(cls, conninfo: str = "", **kwargs: Any) -> "_Connection":
        try:
            conn = super().connect(with_connect_timeout(prepare_conninfo(conninfo)), **kwargs)
        except psycopg.Error as error:
            health.note_failure(error)
            raise
        health.note_success()
        return conn


def open_pool(database_url: str, *, max_size: int = 5) -> ConnectionPool:
    """Open a pool whose connections suit both our queries and PostgresSaver.

    PostgresSaver needs autocommit and dict rows. ``prepare_threshold=0`` turns
    off server-side prepared statements, which transaction-mode poolers such as
    Neon's and Supabase's do not support. On Vercel each connection is pinned to
    the host's IPv4 addresses (see ``citewise.db.addresses``).
    """
    return ConnectionPool(
        database_url,
        min_size=1,
        max_size=max_size,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        configure=register_vector,
        connection_class=_Connection,
        timeout=POOL_WAIT_SECONDS,
        open=True,
    )

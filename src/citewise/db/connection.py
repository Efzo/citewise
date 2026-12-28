"""Postgres connections with the pgvector type adapter registered."""

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from citewise.db.addresses import prepare_conninfo


def connect(database_url: str, *, register_vector_type: bool = True) -> psycopg.Connection:
    """Open an autocommit connection that returns rows as dicts.

    Autocommit means every multi-statement write must use ``conn.transaction()``
    explicitly, so transaction boundaries are visible in the code that needs them.

    The vector adapter can only be registered once the extension exists, so the
    migration runner connects with ``register_vector_type=False``.

    On Vercel the host is pinned to its IPv4 addresses (see ``citewise.db.addresses``).
    """
    conn = psycopg.connect(prepare_conninfo(database_url), autocommit=True, row_factory=dict_row)
    if register_vector_type:
        register_vector(conn)
    return conn

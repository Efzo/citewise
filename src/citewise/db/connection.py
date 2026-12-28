"""Postgres connections with the pgvector type adapter registered."""

import psycopg
from pgvector.psycopg import register_vector
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.rows import dict_row

from citewise.db import health
from citewise.db.addresses import prepare_conninfo


def with_connect_timeout(conninfo: str, seconds: int = health.CONNECT_TIMEOUT_SECONDS) -> str:
    """Add ``connect_timeout`` unless DATABASE_URL sets its own.

    Without one, a host that drops packets can hold a request for minutes.
    """
    try:
        params = conninfo_to_dict(conninfo)
    except psycopg.Error:
        return conninfo  # let connect() report the bad string
    if params.get("connect_timeout"):
        return conninfo
    return make_conninfo(conninfo, connect_timeout=seconds)


def open_raw(conninfo: str, **kwargs) -> psycopg.Connection:
    """``psycopg.connect`` with this environment's address and timeout rules.

    Reports each success or failure to ``citewise.db.health`` so a later request
    can say why the database is down.
    """
    try:
        conn = psycopg.connect(with_connect_timeout(prepare_conninfo(conninfo)), **kwargs)
    except psycopg.Error as error:
        health.note_failure(error)
        raise
    health.note_success()
    return conn


def connect(database_url: str, *, register_vector_type: bool = True) -> psycopg.Connection:
    """Open an autocommit connection that returns rows as dicts.

    Autocommit means every multi-statement write must use ``conn.transaction()``
    explicitly, so transaction boundaries are visible in the code that needs them.

    The vector adapter can only be registered once the extension exists, so the
    migration runner connects with ``register_vector_type=False``.

    On Vercel the host is pinned to its IPv4 addresses (see ``citewise.db.addresses``).
    """
    conn = open_raw(database_url, autocommit=True, row_factory=dict_row)
    if register_vector_type:
        register_vector(conn)
    return conn

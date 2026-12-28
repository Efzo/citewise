"""State the API's routes share for the life of the process."""

import threading

from psycopg_pool import ConnectionPool
from starlette.datastructures import State

from citewise.config import Settings
from citewise.db import open_pool

_pool_lock = threading.Lock()


def shared_pool(state: State, settings: Settings) -> ConnectionPool:
    """The service's one connection pool, opened on first use.

    The agent's checkpointer and the usage counters share it, so a warm server
    instance keeps a few open connections rather than opening one per request.
    """
    pool = getattr(state, "pool", None)
    if pool is not None:
        return pool
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL not set")
    with _pool_lock:
        if getattr(state, "pool", None) is None:
            state.pool = open_pool(settings.database_url)
    return state.pool

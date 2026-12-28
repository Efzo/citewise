"""State the API's routes share for the life of the process."""

import threading
import time

from psycopg_pool import ConnectionPool
from starlette.datastructures import State

from citewise.config import Settings
from citewise.db import health, open_pool

_pool_lock = threading.Lock()
# How long opening the pool waits to learn whether its first connection worked.
FIRST_CONNECT_SECONDS = 6.0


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
            started = time.monotonic()
            state.pool = open_pool(settings.database_url)
            # The pool connects in the background. If that first try fails (a wrong
            # password, say), say so now rather than after the pool's wait runs out.
            failure = health.wait_for_first_connection(started, timeout=FIRST_CONNECT_SECONDS)
            if failure is not None:
                raise health.DatabaseUnavailable(failure)
    return state.pool

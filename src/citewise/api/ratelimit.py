"""A small in-memory rate limiter for the public question endpoint.

Every question costs model tokens, and the question page lets anyone ask, so
``POST /v1/ask`` is limited per client IP with a sliding window.

The counts live in process memory. On a serverless host each warm instance keeps
its own counts and a cold start resets them, so this is a guard against one
visitor hammering the page, not a hard budget. Pair it with a spend limit at the
model provider (and, on Vercel, a firewall rate-limit rule) for a real ceiling.
"""

import threading
import time
from collections import deque
from collections.abc import Callable

from fastapi import Request


class RateLimiter:
    """Allow ``limit`` hits per key within any ``window_seconds`` span."""

    def __init__(
        self,
        limit: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str) -> float | None:
        """Record a hit for ``key``. Returns None if allowed, else seconds until a slot frees."""
        now = self._clock()
        cutoff = now - self.window_seconds
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= self.limit:
                return hits[0] + self.window_seconds - now
            hits.append(now)
            if len(self._hits) > 10_000:
                self._prune(cutoff)
            return None

    def _prune(self, cutoff: float) -> None:
        for key in [key for key, hits in self._hits.items() if not hits or hits[-1] <= cutoff]:
            del self._hits[key]


def client_key(request: Request) -> str:
    """The caller's IP address.

    Vercel overwrites ``X-Forwarded-For`` with the real client address at its edge,
    so the first entry can be trusted there. Behind a proxy that passes the header
    through unchanged, a caller could spoof it; adjust this for such a host.
    """
    forwarded = request.headers.get("x-forwarded-for", "")
    first = forwarded.split(",")[0].strip()
    if first:
        return first
    return request.client.host if request.client else "unknown"

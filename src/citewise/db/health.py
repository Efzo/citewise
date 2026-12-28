"""What went wrong when the database couldn't be reached, in plain words.

Every connection attempt (direct or through the pool) reports here, so a request
that times out waiting for the pool can still say why: the last failure is kept.
``diagnose`` turns a driver error into a kind and a sentence an admin can act on;
``sanitize`` keeps the password out of anything shown or logged.
"""

import re
import socket
import threading
import time
from dataclasses import dataclass
from typing import Literal

import psycopg
from psycopg.conninfo import conninfo_to_dict

# A failure this recent makes the question endpoint answer at once instead of
# waiting on the pool again.
RECENT_SECONDS = 15.0
CONNECT_TIMEOUT_SECONDS = 5

Kind = Literal["ok", "not_set", "auth", "no_database", "unreachable", "timeout", "busy", "unknown"]

_lock = threading.Lock()
_last_failure: tuple[float, BaseException] | None = None
_last_success = 0.0


class DatabaseUnavailable(Exception):
    """The database can't be used right now; ``cause`` is the driver error, if any."""

    def __init__(self, cause: BaseException | None = None) -> None:
        super().__init__(str(cause) if cause else "database unavailable")
        self.cause = cause


def note_failure(error: BaseException) -> None:
    global _last_failure
    with _lock:
        _last_failure = (time.monotonic(), error)


def note_success() -> None:
    global _last_failure, _last_success
    with _lock:
        _last_failure = None
        _last_success = time.monotonic()


def last_failure() -> BaseException | None:
    with _lock:
        return _last_failure[1] if _last_failure else None


def recent_failure(within: float = RECENT_SECONDS) -> BaseException | None:
    """The last connection failure, if it happened in the last ``within`` seconds."""
    with _lock:
        if _last_failure and time.monotonic() - _last_failure[0] <= within:
            return _last_failure[1]
    return None


def wait_for_first_connection(since: float, timeout: float) -> BaseException | None:
    """Wait until a connection made after ``since`` succeeds or fails.

    Returns the failure, or None on success or when nothing is known by ``timeout``
    (the caller then goes on and lets the pool's own timeout decide).
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with _lock:
            if _last_success >= since:
                return None
            if _last_failure and _last_failure[0] >= since:
                return _last_failure[1]
        time.sleep(0.05)
    return None


def reset() -> None:
    """Forget what's known (for tests)."""
    global _last_failure, _last_success
    with _lock:
        _last_failure = None
        _last_success = 0.0


# Plain words ------------------------------------------------------------------------


@dataclass(frozen=True)
class Diagnosis:
    kind: Kind
    summary: str
    fix: str


_RULES: list[tuple[Kind, tuple[str, ...], str, str]] = [
    (
        "busy",
        ("too many connections", "remaining connection slots"),
        "The database has no free connections.",
        "Use the pooled host (with -pooler in its name) or wait a minute.",
    ),
    (
        "auth",
        (
            "password authentication failed",
            "authentication failed",
            'role "',
            "no password supplied",
        ),
        "The database rejected the user name or password.",
        "Check that DATABASE_URL in this server's settings (for Vercel: Production) has the "
        "current password, then redeploy.",
    ),
    (
        "no_database",
        ("does not exist",),
        "The server answered, but the database named in DATABASE_URL doesn't exist.",
        "Check the database name at the end of DATABASE_URL.",
    ),
    (
        "timeout",
        ("timeout", "timed out"),
        "The database didn't answer in time.",
        "Check that the database is running (Neon can suspend an idle one; it wakes on the "
        "next try) and that the host in DATABASE_URL is right.",
    ),
    (
        "unreachable",
        (
            "could not translate host name",
            "failed to resolve host",
            "name or service not known",
            "connection refused",
            "cannot assign requested address",
            "network is unreachable",
            "no route to host",
            "endpoint",
            "could not connect",
            "connection failed",
            "connection is bad",
        ),
        "This server couldn't reach the database host.",
        "Check the host in DATABASE_URL and that the database is running.",
    ),
]


def diagnose(error: BaseException | None) -> Diagnosis:
    """Sort a connection error into a kind with a sentence and a likely fix."""
    if error is None:
        return Diagnosis("unknown", "The database couldn't be used.", "See the server logs.")
    text = str(error).lower()
    if isinstance(error, psycopg.errors.ConnectionTimeout):
        text = "timeout " + text
    for kind, needles, summary, fix in _RULES:
        if any(needle in text for needle in needles):
            return Diagnosis(kind, summary, fix)
    return Diagnosis("unknown", "The database couldn't be used.", "See the error below.")


def sanitize(text: str, database_url: str | None = None, limit: int = 400) -> str:
    """One line of ``text`` with the password, and any password=... part, removed."""
    clean = text
    password = None
    if database_url:
        try:
            password = conninfo_to_dict(database_url).get("password")
        except psycopg.Error:
            password = None
    if password:
        clean = clean.replace(str(password), "***")
    clean = re.sub(r"(password\s*=\s*)\S+", r"\1***", clean, flags=re.IGNORECASE)
    clean = re.sub(r"(postgres(?:ql)?://[^:/@\s]+):[^@\s]+@", r"\1:***@", clean)
    clean = " ".join(clean.split())
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def first_line(error: BaseException) -> str:
    """The driver's own first line: for several tries, the last try's failure."""
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    return lines[0] if lines else type(error).__name__


def describe_target(database_url: str) -> dict:
    """Host, port, user and database name from DATABASE_URL, never the password."""
    try:
        params = conninfo_to_dict(database_url)
    except psycopg.Error:
        return {"host": None, "port": None, "user": None, "database": None}
    return {
        "host": params.get("host"),
        "port": str(params.get("port") or "5432"),
        "user": params.get("user"),
        "database": params.get("dbname"),
    }


def resolve(host: str | None, port: str | None, ipv4_only: bool) -> list[str]:
    """The addresses a connection would try (best effort; empty when unknown)."""
    if not host or host.startswith("/"):
        return []
    try:
        found = socket.getaddrinfo(
            host,
            port or "5432",
            family=socket.AF_INET if ipv4_only else socket.AF_UNSPEC,
            type=socket.SOCK_STREAM,
        )
    except OSError:
        return []
    return list(dict.fromkeys(str(entry[4][0]) for entry in found))

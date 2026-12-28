"""Plain reasons when the database can't be used (no database needed)."""

import psycopg
import pytest
from fastapi.testclient import TestClient

from citewise.api.app import app, get_agent_service
from citewise.config import Settings, get_settings
from citewise.db import health

URL = "postgresql://neondb_owner:s3cretpass@ep-x-pooler.us-east-1.aws.neon.tech/neondb"


@pytest.fixture(autouse=True)
def clean_app():
    yield
    app.dependency_overrides.clear()
    for name in ("agent_service", "pool", "ask_limiter"):
        if hasattr(app.state, name):
            delattr(app.state, name)


@pytest.mark.parametrize(
    ("message", "kind"),
    [
        (
            'connection to server at "54.89.36.68", port 5432 failed: ERROR: '
            "password authentication failed for user 'neondb_owner'",
            "auth",
        ),
        ('connection to server failed: FATAL: database "nope" does not exist', "no_database"),
        (
            'connection to server at "2600:1f18::1", port 5432 failed: '
            "Cannot assign requested address",
            "unreachable",
        ),
        ('could not translate host name "db.example" to address', "unreachable"),
        ("connection timeout expired", "timeout"),
        ("FATAL: sorry, too many connections for role", "busy"),
        ("something new", "unknown"),
    ],
)
def test_diagnose_sorts_errors(message, kind):
    assert health.diagnose(psycopg.OperationalError(message)).kind == kind


def test_sanitize_removes_the_password():
    text = f"failed for {URL} and password=s3cretpass and s3cretpass\nsecond line"
    clean = health.sanitize(text, URL)
    assert "s3cretpass" not in clean
    assert "\n" not in clean
    assert "neondb_owner" in clean


def test_describe_target_leaves_out_the_password():
    target = health.describe_target(URL)
    assert target == {
        "host": "ep-x-pooler.us-east-1.aws.neon.tech",
        "port": "5432",
        "user": "neondb_owner",
        "database": "neondb",
    }


def test_recent_failure_is_forgotten_after_a_success():
    error = psycopg.OperationalError("password authentication failed")
    health.note_failure(error)
    assert health.recent_failure() is error
    health.note_success()
    assert health.recent_failure() is None


class _FailingAgent:
    def ask(self, question, framework):
        raise psycopg.OperationalError(
            "connection failed: password authentication failed for user 'neondb_owner'"
        )


def _client(agent=None, **settings) -> TestClient:
    if agent is not None:
        app.dependency_overrides[get_agent_service] = lambda: agent
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, usage_tracking=False, **settings
    )
    return TestClient(app)


def test_a_database_error_is_a_plain_503(caplog):
    response = _client(_FailingAgent(), database_url=URL).post(
        "/v1/ask", json={"question": "How do I start a project?"}
    )
    assert response.status_code == 503
    assert response.json() == {
        "detail": "citewise can't reach its database right now",
        "code": "database_unavailable",
    }
    assert "database unavailable (auth)" in caplog.text
    assert "s3cretpass" not in caplog.text


def test_after_a_fresh_failure_asking_answers_at_once():
    class NeverCalled:
        def ask(self, question, framework):
            raise AssertionError("the agent should not run")

    health.note_failure(psycopg.OperationalError("password authentication failed"))
    response = _client(NeverCalled(), database_url=URL).post(
        "/v1/ask", json={"question": "How do I start a project?"}
    )
    assert response.status_code == 503
    assert response.json()["code"] == "database_unavailable"


def test_admin_database_check_says_why(monkeypatch):
    def refuse(*args, **kwargs):
        raise psycopg.OperationalError(
            'connection to server at "54.89.36.68", port 5432 failed: ERROR: '
            "password authentication failed for user 'neondb_owner'"
        )

    monkeypatch.setattr("citewise.db.connection.psycopg.connect", refuse)
    monkeypatch.setattr(health, "resolve", lambda host, port, ipv4: ["54.89.36.68"])
    body = _client(database_url=URL).get("/v1/admin/database").json()
    assert body["ok"] is False
    assert body["kind"] == "auth"
    assert body["host"] == "ep-x-pooler.us-east-1.aws.neon.tech"
    assert body["user"] == "neondb_owner"
    assert body["addresses"] == ["54.89.36.68"]
    assert "password authentication failed" in body["error"]
    assert "s3cretpass" not in str(body)


def test_admin_database_check_without_a_url():
    body = _client(database_url=None).get("/v1/admin/database").json()
    assert body["ok"] is False
    assert body["kind"] == "not_set"


def test_admin_database_check_needs_admin():
    client = _client(database_url=URL, review_api_token="t0ken")
    assert client.get("/v1/admin/database").status_code == 401


def test_frameworks_say_when_the_database_is_down(monkeypatch):
    def refuse(*args, **kwargs):
        raise psycopg.OperationalError("password authentication failed")

    monkeypatch.setattr("citewise.db.connection.psycopg.connect", refuse)
    response = _client(database_url=URL).get("/v1/frameworks")
    assert response.status_code == 200
    assert response.headers["X-Citewise-Database"] == "unavailable"
    assert all(item["indexed_chunks"] is None for item in response.json())

"""The usage page: recording questions and page views, and the report behind /admin/usage."""

from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from citewise.api import adminauth
from citewise.api import app as app_module
from citewise.api import usage as usage_api
from citewise.api.adminauth import NEXT_COOKIE
from citewise.api.app import app, get_agent_service
from citewise.api.usage import get_usage_recorder
from citewise.config import Settings, get_settings
from citewise.frameworks import FRAMEWORKS
from citewise.models import ModelOutputError
from citewise.usage import (
    PAGE_VIEW,
    RATE_LIMITED,
    QuestionEvent,
    UsageRecorder,
    bump,
    prune,
    record_question,
    shorten,
    usage_report,
)
from tests.fakes import CONFIDENT, GOOD_DRAFT, IN_SCOPE, OFF_TOPIC, UNSURE, make_agent

AUTH = {"Authorization": "Bearer admin-token"}
BROWSER = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) Safari/605.1.15"}


class FakeRecorder:
    def __init__(self) -> None:
        self.questions: list[QuestionEvent] = []
        self.counts: list[str] = []

    def question(self, event: QuestionEvent) -> None:
        self.questions.append(event)

    def count(self, metric: str) -> None:
        self.counts.append(metric)


@pytest.fixture(autouse=True)
def clean_app():
    yield
    app.dependency_overrides.clear()
    FRAMEWORKS.set_loader(None)
    app_module._registry_url = None
    for name in ("agent_service", "pool", "ask_limiter"):
        if hasattr(app.state, name):
            pool = getattr(app.state, name) if name == "pool" else None
            if pool is not None and hasattr(pool, "close"):
                pool.close()
            delattr(app.state, name)
    usage_api._view_limiter._hits.clear()


@pytest.fixture
def usage_conn(conn):
    conn.execute("TRUNCATE usage_questions, usage_hourly, review_queue RESTART IDENTITY")
    return conn


def client_for(agent=None, recorder=None, **settings) -> TestClient:
    if agent is not None:
        app.dependency_overrides[get_agent_service] = lambda: agent
    if recorder is not None:
        app.dependency_overrides[get_usage_recorder] = lambda: recorder
    config = Settings(_env_file=None, **settings)
    app.dependency_overrides[get_settings] = lambda: config
    return TestClient(app)


def event(**overrides) -> QuestionEvent:
    values = {
        "framework": "fastapi",
        "outcome": "answered",
        "duration_ms": 2000,
        "confidence": 0.9,
        "input_tokens": 300,
        "output_tokens": 60,
        "question": "How do I add a dependency?",
        **overrides,
    }
    return QuestionEvent(**values)


def add(conn, ago: str, item: QuestionEvent) -> None:
    record_question(conn, item)
    conn.execute(
        "UPDATE usage_questions SET asked_at = now() - %s::interval "
        "WHERE id = (SELECT max(id) FROM usage_questions)",
        (ago,),
    )


# Recording at ask time -----------------------------------------------------------------


def test_shorten_keeps_questions_short_and_on_one_line():
    assert shorten("  How do\n  I   test?  ") == "How do I test?"
    long = shorten("word " * 100)
    assert len(long) == 160 and long.endswith("…")


def test_each_question_is_recorded_with_its_outcome():
    recorder = FakeRecorder()
    agent, *_ = make_agent(
        fast=[IN_SCOPE, CONFIDENT, IN_SCOPE, UNSURE, OFF_TOPIC], answer=[GOOD_DRAFT, GOOD_DRAFT]
    )
    client = client_for(agent, recorder, ask_rate_limit_per_hour=0)

    for question in ("Run code after response?", "Run code after response?", "Weather?"):
        assert client.post("/v1/ask", json={"question": question}).status_code == 200

    answered, held, declined = recorder.questions
    assert (answered.outcome, held.outcome, declined.outcome) == (
        "answered",
        "pending_review",
        "declined",
    )
    assert answered.confidence == CONFIDENT["confidence"]
    assert answered.input_tokens == 300 and answered.output_tokens == 60  # 3 calls of 100/20
    assert held.reasons == ["low_confidence"]
    assert answered.framework == "fastapi"
    assert answered.question == "Run code after response?"
    assert answered.duration_ms >= 0


def test_a_failed_answer_is_recorded_as_an_error():
    class Broken:
        def ask(self, question, framework):
            raise ModelOutputError("not JSON")

    recorder = FakeRecorder()
    client = client_for(Broken(), recorder, ask_rate_limit_per_hour=0)
    assert client.post("/v1/ask", json={"question": "Anything at all?"}).status_code == 502
    [failed] = recorder.questions
    assert failed.outcome == "error" and failed.reasons == ["model_output"]


def test_questions_turned_away_by_the_limit_are_counted():
    recorder = FakeRecorder()
    agent, *_ = make_agent(fast=[OFF_TOPIC])
    client = client_for(agent, recorder, ask_rate_limit_per_hour=1)
    client.post("/v1/ask", json={"question": "Weather?"})
    assert client.post("/v1/ask", json={"question": "Weather?"}).status_code == 429
    assert recorder.counts == [RATE_LIMITED]
    assert len(recorder.questions) == 1


def test_nothing_is_recorded_without_a_database_or_when_turned_off():
    assert client_for().post("/v1/usage/view", headers=BROWSER).status_code == 204

    config = Settings(
        _env_file=None, database_url="postgresql://x@localhost/x", usage_tracking=False
    )
    assert get_usage_recorder(None, config) is None  # type: ignore[arg-type]


def test_a_failed_write_never_breaks_the_request():
    class DownPool:
        def connection(self, timeout):
            raise OSError("database is down")

    recorder = UsageRecorder(lambda: DownPool(), keep_days=30)
    recorder.question(event())  # logs and returns
    recorder.count(PAGE_VIEW)


# Page views ----------------------------------------------------------------------------


def test_page_views_come_from_browsers_only():
    recorder = FakeRecorder()
    client = client_for(recorder=recorder)
    assert client.post("/v1/usage/view", headers=BROWSER).status_code == 204
    client.post("/v1/usage/view", headers={"User-Agent": "Googlebot/2.1"})
    client.post("/v1/usage/view", headers={"User-Agent": ""})
    assert recorder.counts == [PAGE_VIEW]


def test_one_address_cant_inflate_page_views(monkeypatch):
    monkeypatch.setattr(usage_api, "_view_limiter", usage_api.RateLimiter(2, window_seconds=3600))
    recorder = FakeRecorder()
    client = client_for(recorder=recorder)
    for _ in range(4):
        client.post("/v1/usage/view", headers=BROWSER)
    assert recorder.counts == [PAGE_VIEW, PAGE_VIEW]


def test_the_question_page_sends_the_beacon():
    script = TestClient(app).get("/static/app.js").text
    assert 'sendBeacon?.("/v1/usage/view")' in script


# The report ----------------------------------------------------------------------------


def test_the_report_adds_up(usage_conn):
    add(usage_conn, "1 hour", event(confidence=0.95, duration_ms=1000))
    add(usage_conn, "2 hours", event(confidence=0.85, duration_ms=3000))
    add(
        usage_conn,
        "1 day",
        event(
            outcome="pending_review",
            reasons=["low_confidence"],
            confidence=0.4,
            framework="django",
            duration_ms=5000,
        ),
    )
    add(usage_conn, "2 days", event(outcome="declined", confidence=None, duration_ms=500))
    add(usage_conn, "3 days", event(outcome="error", reasons=["model_output"], confidence=None))
    add(usage_conn, "40 days", event())  # outside the 30-day range
    for _ in range(5):
        bump(usage_conn, PAGE_VIEW)
    bump(usage_conn, RATE_LIMITED)
    usage_conn.execute(
        "INSERT INTO review_queue (thread_id, question, request, status, decided_at) VALUES "
        "('a', 'q', '{}', 'pending', NULL), ('b', 'q', '{}', 'approved', now()), "
        "('c', 'q', '{}', 'rejected', now() - interval '60 days')"
    )

    report = usage_report(usage_conn, days=30, timezone="America/Chicago", threshold=0.7)

    totals = report["totals"]
    assert totals["questions"] == 5
    assert totals["answered"] == 2
    assert totals["sent_to_review"] == 1
    assert totals["declined"] == 1
    assert totals["errors"] == 1
    assert totals["page_views"] == 5
    assert totals["rate_limited"] == 1
    assert totals["answered_share"] == 0.4
    assert totals["questions_per_view"] == 1.0
    assert totals["median_ms"] == 2000  # errors aren't timed: 500, 1000, 3000, 5000
    assert totals["input_tokens"] == 1500

    assert report["timezone"] == "America/Chicago"
    assert len(report["daily"]) == 30
    assert sum(day["questions"] for day in report["daily"]) == 5
    assert sum(day["page_views"] for day in report["daily"]) == 5

    by_framework = {row["key"]: row for row in report["frameworks"]}
    assert by_framework["fastapi"]["questions"] == 4
    assert by_framework["django"]["sent_to_review"] == 1
    assert report["review_reasons"] == [{"reason": "low_confidence", "count": 1}]
    assert report["error_kinds"] == [{"reason": "model_output", "count": 1}]

    buckets = {bucket["low"]: bucket["count"] for bucket in report["confidence"]}
    assert buckets[0.4] == 1 and buckets[0.8] == 1 and buckets[0.9] == 1
    assert sum(buckets.values()) == 3

    assert report["reviews"] == {"waiting": 1, "approved": 1, "edited": 0, "rejected": 0}
    assert [row["outcome"] for row in report["recent"]][:2] == ["answered", "answered"]
    assert report["recent"][0]["question"] == "How do I add a dependency?"
    assert report["stored_bytes"] > 0


def test_a_confidence_of_one_lands_in_the_top_bucket(usage_conn):
    add(usage_conn, "1 minute", event(confidence=1.0))
    report = usage_report(usage_conn, days=7)
    assert report["confidence"][-1]["count"] == 1


def test_an_unknown_time_zone_falls_back_to_utc(usage_conn):
    assert usage_report(usage_conn, days=7, timezone="Mars/Olympus")["timezone"] == "UTC"
    with pytest.raises(ValueError):
        usage_report(usage_conn, days=12)


def test_old_usage_is_pruned(usage_conn):
    add(usage_conn, "400 days", event())
    add(usage_conn, "1 day", event())
    usage_conn.execute(
        "INSERT INTO usage_hourly (hour, metric, count) "
        "VALUES (date_trunc('hour', now() - interval '400 days'), 'page_view', 3)"
    )
    prune(usage_conn, keep_days=365)
    assert usage_conn.execute("SELECT count(*) AS n FROM usage_questions").fetchone()["n"] == 1
    assert usage_conn.execute("SELECT count(*) AS n FROM usage_hourly").fetchone()["n"] == 0


def test_recording_through_the_shared_pool(usage_conn, database_url):
    client = client_for(database_url=database_url, embedding_provider="hash")
    assert client.post("/v1/usage/view", headers=BROWSER).status_code == 204
    total = usage_conn.execute(
        "SELECT sum(count) AS n FROM usage_hourly WHERE metric = 'page_view'"
    ).fetchone()["n"]
    assert total == 1


# The admin API and page ------------------------------------------------------------


def test_the_usage_api_needs_the_admin_sign_in(usage_conn, database_url):
    client = client_for(database_url=database_url, review_api_token="admin-token")
    assert client.get("/v1/admin/usage").status_code == 401

    add(usage_conn, "1 hour", event())
    response = client.get("/v1/admin/usage", params={"days": 7, "tz": "UTC"}, headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["totals"]["questions"] == 1
    assert body["frameworks"][0]["name"] == "FastAPI"
    assert body["recent"][0]["framework_name"] == "FastAPI"
    assert body["keep_days"] == 365 and body["tracking"] is True
    assert body["stored_kb"] >= 1

    assert client.get("/v1/admin/usage", params={"days": 12}, headers=AUTH).status_code == 422


def test_the_usage_page_is_served_locked_down_and_unlisted():
    client = TestClient(app)
    response = client.get("/admin/usage")
    assert response.status_code == 200
    assert 'id="report"' in response.text
    assert response.headers["x-robots-tag"] == "noindex"
    assert "script-src 'self'" in response.headers["content-security-policy"]
    for path in ("/static/usage.js", "/static/usage.css"):
        assert client.get(path).status_code == 200
    assert 'href="/admin/usage"' in client.get("/admin").text


def test_signing_in_from_the_usage_page_comes_back_to_it(monkeypatch):
    config = Settings(
        _env_file=None,
        database_url=None,
        github_oauth_client_id="client-123",
        github_oauth_client_secret="client-secret",
        admin_session_secret="s" * 40,
        admin_github_logins="Efzo",
        public_base_url="https://citewise.example.com",
    )
    app.dependency_overrides[get_settings] = lambda: config
    client = TestClient(app, base_url="https://citewise.example.com", follow_redirects=False)

    start = client.get("/admin/login", params={"next": "usage"})
    assert start.cookies.get(NEXT_COOKIE) == "usage"
    state = parse_qs(urlsplit(start.headers["location"]).query)["state"][0]
    monkeypatch.setattr(adminauth, "github_login_for_code", lambda code, uri, s: "Efzo")
    back = client.get(f"/admin/callback?code=abc&state={state}")
    assert back.headers["location"] == "/admin/usage"

    # Anything else goes back to the docs library.
    client.get("/admin/login", params={"next": "https://evil.example"})
    assert client.cookies.get(NEXT_COOKIE) == "library"

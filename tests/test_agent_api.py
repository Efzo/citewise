"""The ask and review endpoints, with the agent built from fakes."""

import pytest
from fastapi.testclient import TestClient

from citewise.api.app import app, get_agent_service
from citewise.config import Settings, get_settings
from tests.fakes import CONFIDENT, GOOD_DRAFT, IN_SCOPE, OFF_TOPIC, UNSURE, make_agent


@pytest.fixture(autouse=True)
def clean_app():
    yield
    app.dependency_overrides.clear()
    for name in ("agent_service", "pool", "ask_limiter"):
        if hasattr(app.state, name):
            delattr(app.state, name)


def client_for(agent, **settings) -> TestClient:
    app.dependency_overrides[get_agent_service] = lambda: agent
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, **settings)
    return TestClient(app)


def test_ask_returns_a_cited_answer():
    agent, *_ = make_agent(fast=[IN_SCOPE, CONFIDENT], answer=[GOOD_DRAFT])
    response = client_for(agent).post("/v1/ask", json={"question": "Run code after response?"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["answer"] == GOOD_DRAFT["answer"]
    assert [c["number"] for c in body["citations"]] == [1, 2]
    assert len(body["usage"]) == 3


def test_ask_validates_the_question():
    agent, *_ = make_agent(fast=[])
    assert client_for(agent).post("/v1/ask", json={"question": "x"}).status_code == 422


def test_full_review_flow():
    agent, *_ = make_agent(fast=[IN_SCOPE, UNSURE], answer=[GOOD_DRAFT])
    client = client_for(agent)

    asked = client.post("/v1/ask", json={"question": "Run code after response?"}).json()
    assert asked["status"] == "pending_review"
    assert asked["answer"] is None
    thread_id = asked["thread_id"]

    queue = client.get("/v1/reviews").json()
    assert [item["thread_id"] for item in queue] == [thread_id]
    assert queue[0]["reasons"] == ["low_confidence"]

    detail = client.get(f"/v1/reviews/{thread_id}").json()
    assert detail["draft"] == GOOD_DRAFT["answer"]
    assert len(detail["passages"]) == 2
    assert detail["check"]["confidence"] == UNSURE["confidence"]

    edited = "Use `BackgroundTasks.add_task` [1]."
    decided = client.post(
        f"/v1/reviews/{thread_id}/decision", json={"action": "edit", "answer": edited}
    )
    assert decided.status_code == 200
    assert decided.json()["status"] == "edited"
    assert decided.json()["answer"] == edited

    assert client.get(f"/v1/ask/{thread_id}").json()["answer"] == edited
    assert client.get("/v1/reviews").json() == []
    assert client.get("/v1/reviews", params={"status": "edited"}).json()[0]["thread_id"] == (
        thread_id
    )

    again = client.post(f"/v1/reviews/{thread_id}/decision", json={"action": "approve"})
    assert again.status_code == 409


def test_unknown_threads_are_404():
    agent, *_ = make_agent(fast=[])
    client = client_for(agent)
    assert client.get("/v1/ask/missing").status_code == 404
    assert client.get("/v1/reviews/missing").status_code == 404
    assert (
        client.post("/v1/reviews/missing/decision", json={"action": "approve"}).status_code == 404
    )


def test_bad_decisions_are_422():
    agent, *_ = make_agent(fast=[IN_SCOPE], passages=[])
    client = client_for(agent)
    thread_id = client.post("/v1/ask", json={"question": "Something obscure?"}).json()["thread_id"]

    no_answer = client.post(f"/v1/reviews/{thread_id}/decision", json={"action": "edit"})
    assert no_answer.status_code == 422

    empty_draft = client.post(f"/v1/reviews/{thread_id}/decision", json={"action": "approve"})
    assert empty_draft.status_code == 422
    assert "no draft" in empty_draft.json()["detail"]


def test_review_endpoints_require_the_token_when_one_is_set():
    agent, *_ = make_agent(fast=[])
    client = client_for(agent, review_api_token="s3cret")

    assert client.get("/v1/reviews").status_code == 401
    assert client.get("/v1/reviews", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/v1/reviews", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_unusable_model_reply_is_a_502():
    agent, *_ = make_agent(fast=[IN_SCOPE], answer=["not json", "still not json"])
    response = client_for(agent).post("/v1/ask", json={"question": "Run code after response?"})
    assert response.status_code == 502


def test_agent_needs_a_database():
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, database_url=None)
    response = TestClient(app).post("/v1/ask", json={"question": "Run code after response?"})
    assert response.status_code == 503
    assert response.json()["detail"] == "DATABASE_URL not set"


def test_missing_model_key_is_a_503_with_the_reason(monkeypatch):
    def no_key(settings, pool):
        raise RuntimeError("ANTHROPIC_API_KEY is not set")

    class DummyPool:
        closed = False

        def close(self):
            self.closed = True

    pool = DummyPool()
    monkeypatch.setattr("citewise.api.shared.open_pool", lambda url: pool)
    monkeypatch.setattr("citewise.api.app.build_agent_service", no_key)
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, database_url="postgresql://x@localhost/x"
    )

    response = TestClient(app).post("/v1/ask", json={"question": "Run code after response?"})
    assert response.status_code == 503
    assert "ANTHROPIC_API_KEY" in response.json()["detail"]
    # The pool is shared (the usage counters use it too), so it stays open for reuse.
    assert app.state.pool is pool and not pool.closed


def test_ask_is_rate_limited_per_client():
    agent, *_ = make_agent(fast=[OFF_TOPIC, OFF_TOPIC])
    client = client_for(agent, ask_rate_limit_per_hour=1)
    question = {"question": "What's the weather?"}

    assert client.post("/v1/ask", json=question).json()["status"] == "declined"
    limited = client.post("/v1/ask", json=question)
    assert limited.status_code == 429
    assert 1 <= int(limited.headers["Retry-After"]) <= 3600

    other = client.post("/v1/ask", json=question, headers={"X-Forwarded-For": "203.0.113.9"})
    assert other.json()["status"] == "declined"


def test_rate_limit_leaves_polling_and_reviews_alone():
    agent, *_ = make_agent(fast=[IN_SCOPE, UNSURE], answer=[GOOD_DRAFT])
    client = client_for(agent, ask_rate_limit_per_hour=1)
    thread_id = client.post("/v1/ask", json={"question": "Run code after response?"}).json()[
        "thread_id"
    ]

    for _ in range(3):
        assert client.get(f"/v1/ask/{thread_id}").json()["status"] == "pending_review"
    assert client.get("/v1/reviews").status_code == 200


def test_rate_limit_can_be_turned_off():
    agent, *_ = make_agent(fast=[OFF_TOPIC] * 3)
    client = client_for(agent, ask_rate_limit_per_hour=0)
    for _ in range(3):
        assert client.post("/v1/ask", json={"question": "Weather?"}).status_code == 200


def test_ask_scopes_the_run_to_the_chosen_framework():
    agent, fast, _, retriever = make_agent(fast=[IN_SCOPE, CONFIDENT], answer=[GOOD_DRAFT])
    body = (
        client_for(agent)
        .post("/v1/ask", json={"question": "How do blueprints work?", "framework": "flask"})
        .json()
    )

    assert body["framework"] == "flask"
    assert retriever.frameworks == ["flask"]
    assert "Flask" in fast.calls[0]["system"]


def test_ask_rejects_an_unknown_framework():
    agent, *_ = make_agent(fast=[])
    response = client_for(agent).post(
        "/v1/ask", json={"question": "How do I route?", "framework": "cobol"}
    )
    assert response.status_code == 422


def test_frameworks_are_listed_without_a_database():
    body = client_for(make_agent(fast=[])[0]).get("/v1/frameworks").json()
    keys = [row["key"] for row in body]
    assert keys[0] == "fastapi" and "spring-boot" in keys
    assert all(row["indexed_chunks"] is None for row in body)


def test_a_declined_question_carries_the_suggested_framework():
    django = {"category": "off_topic", "search_query": "startproject", "other_framework": "django"}
    agent, *_ = make_agent(fast=[django])
    body = (
        client_for(agent)
        .post("/v1/ask", json={"question": "How do I start a Django project?"})
        .json()
    )

    assert body["status"] == "declined"
    assert body["suggested_framework"] == "django"
    assert body["question"] == "How do I start a Django project?"

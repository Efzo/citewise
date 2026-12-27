"""Signing in to the docs library with GitHub."""

from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from citewise.api import adminauth
from citewise.api.adminauth import SESSION_COOKIE, STATE_COOKIE, make_session, read_session
from citewise.api.app import app
from citewise.config import Settings, get_settings
from citewise.indexjobs import _dispatch_advice

SECRET = "s" * 40
BASE = "https://citewise.example.com"


def settings(**overrides) -> Settings:
    values = {
        "database_url": None,
        "github_oauth_client_id": "client-123",
        "github_oauth_client_secret": "client-secret",
        "admin_session_secret": SECRET,
        "admin_github_logins": "Efzo",
        "review_api_token": "admin-token",
        "public_base_url": BASE,
        **overrides,
    }
    return Settings(_env_file=None, **values)


@pytest.fixture(autouse=True)
def clean_app():
    yield
    app.dependency_overrides.clear()


def client_with(config: Settings) -> TestClient:
    app.dependency_overrides[get_settings] = lambda: config
    return TestClient(app, base_url=BASE, follow_redirects=False)


def sign_in(client: TestClient, monkeypatch, login: str = "Efzo"):
    start = client.get("/admin/login")
    state = parse_qs(urlsplit(start.headers["location"]).query)["state"][0]
    monkeypatch.setattr(adminauth, "github_login_for_code", lambda code, uri, s: login)
    return client.get(f"/admin/callback?code=abc&state={state}")


def test_sessions_are_signed_and_expire():
    value = make_session("Efzo", SECRET, max_age=60, now=1000)
    assert read_session(value, SECRET, now=1030) == "Efzo"
    assert read_session(value, SECRET, now=1061) is None  # expired
    assert read_session(value, "another-secret", now=1030) is None
    _payload, _, signature = value.partition(".")
    forged = make_session("Mallory", "guess", max_age=60, now=1000).partition(".")[0]
    assert read_session(f"{forged}.{signature}", SECRET, now=1030) is None
    assert read_session("garbage", SECRET) is None
    assert read_session(None, SECRET) is None


def test_login_sends_the_browser_to_github_with_a_state_cookie():
    response = client_with(settings()).get("/admin/login")
    assert response.status_code == 302
    location = urlsplit(response.headers["location"])
    query = parse_qs(location.query)
    assert location.netloc == "github.com"
    assert query["client_id"] == ["client-123"]
    assert query["redirect_uri"] == [f"{BASE}/admin/callback"]
    assert query["allow_signup"] == ["false"]
    assert "scope" not in query  # no access to anything private
    cookie = response.headers["set-cookie"]
    assert f"{STATE_COOKIE}={query['state'][0]}" in cookie
    for flag in ("HttpOnly", "Secure", "SameSite=lax", "Path=/admin"):
        assert flag.lower() in cookie.lower()


def test_the_allowed_account_gets_a_secure_session(monkeypatch):
    client = client_with(settings())
    response = sign_in(client, monkeypatch)
    assert response.status_code == 303
    assert response.headers["location"] == "/admin"
    cookies = response.headers.get_list("set-cookie")
    session = next(c for c in cookies if c.startswith(f"{SESSION_COOKIE}="))
    for flag in ("HttpOnly", "Secure", "SameSite=lax", "Path=/", "Max-Age=604800"):
        assert flag.lower() in session.lower()

    info = client.get("/v1/admin/session").json()
    assert info == {"signed_in": True, "login": "Efzo", "github_sign_in": True}


def test_logins_match_without_case(monkeypatch):
    client = client_with(settings())
    assert sign_in(client, monkeypatch, login="efzo").headers["location"] == "/admin"


def test_other_accounts_are_turned_away(monkeypatch):
    client = client_with(settings())
    response = sign_in(client, monkeypatch, login="someone-else")
    assert response.headers["location"] == "/admin?error=not_allowed"
    assert not any(
        c.startswith(f"{SESSION_COOKIE}=") for c in response.headers.get_list("set-cookie")
    )
    assert client.get("/v1/admin/session").json()["signed_in"] is False


def test_a_callback_without_the_matching_state_is_refused(monkeypatch):
    client = client_with(settings())
    client.get("/admin/login")
    monkeypatch.setattr(adminauth, "github_login_for_code", lambda *args: pytest.fail("called"))
    response = client.get("/admin/callback?code=abc&state=forged")
    assert response.headers["location"] == "/admin?error=expired"
    fresh = client_with(settings())
    assert fresh.get("/admin/callback?code=abc&state=x").headers["location"].endswith("expired")


def test_cancelling_at_github(monkeypatch):
    client = client_with(settings())
    response = client.get("/admin/callback?error=access_denied")
    assert response.headers["location"] == "/admin?error=cancelled"


def test_not_configured():
    client = client_with(settings(github_oauth_client_id=None))
    assert client.get("/admin/login").headers["location"] == "/admin?error=not_configured"
    assert client.get("/v1/admin/session").json()["github_sign_in"] is False


def test_the_session_opens_the_admin_api_and_the_token_still_works(monkeypatch):
    client = client_with(settings())
    # The overview needs a database; a 503 means access was granted.
    assert client.get("/v1/admin/jobs/1").status_code == 401
    sign_in(client, monkeypatch)
    assert client.get("/v1/admin/jobs/1").status_code == 503

    token_client = client_with(settings())
    headers = {"Authorization": "Bearer admin-token"}
    assert token_client.get("/v1/admin/jobs/1", headers=headers).status_code == 503
    wrong = {"Authorization": "Bearer nope"}
    assert token_client.get("/v1/admin/jobs/1", headers=wrong).status_code == 401


def test_a_session_for_a_login_no_longer_allowed_stops_working(monkeypatch):
    client = client_with(settings())
    sign_in(client, monkeypatch)
    client_with(settings(admin_github_logins="someone-else"))
    assert client.get("/v1/admin/session").json()["signed_in"] is False


def test_posts_from_another_site_are_refused(monkeypatch):
    client = client_with(settings())
    sign_in(client, monkeypatch)
    evil = client.post(
        "/v1/admin/index", json={"framework": "flask"}, headers={"Origin": "https://evil.test"}
    )
    assert evil.status_code == 403
    ours = client.post("/v1/admin/index", json={"framework": "flask"}, headers={"Origin": BASE})
    assert ours.status_code == 503  # allowed through; no database here
    assert client.post("/admin/logout", headers={"Origin": "https://evil.test"}).status_code == 403


def test_logout_clears_the_session(monkeypatch):
    client = client_with(settings())
    sign_in(client, monkeypatch)
    response = client.post("/admin/logout", headers={"Origin": BASE})
    assert response.status_code == 204
    assert f'{SESSION_COOKIE}=""' in response.headers["set-cookie"]
    assert client.get("/v1/admin/session").json()["signed_in"] is False


def test_the_exchange_with_github(monkeypatch):
    calls = []

    class Reply:
        def __init__(self, status, body):
            self.status_code, self._body = status, body

        def json(self):
            return self._body

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, data):
            calls.append(("post", url, data["code"], data["redirect_uri"]))
            return Reply(200, {"access_token": "gho_x"})

        def get(self, url, headers):
            calls.append(("get", url, headers["Authorization"]))
            return Reply(200, {"login": "Efzo"})

        def request(self, method, url, auth, json):
            calls.append((method, url, json["access_token"]))
            return Reply(204, {})

    monkeypatch.setattr(adminauth.httpx, "Client", FakeClient)
    config = settings()
    assert adminauth.github_login_for_code("code-1", f"{BASE}/admin/callback", config) == "Efzo"
    assert calls[0] == (
        "post",
        "https://github.com/login/oauth/access_token",
        "code-1",
        f"{BASE}/admin/callback",
    )
    assert calls[1] == ("get", "https://api.github.com/user", "Bearer gho_x")
    assert calls[2] == ("DELETE", "https://api.github.com/applications/client-123/token", "gho_x")


def test_open_only_when_nothing_is_configured():
    open_client = client_with(Settings(_env_file=None, database_url=None, review_api_token=None))
    assert open_client.get("/v1/admin/jobs/1").status_code == 503
    locked = client_with(settings(review_api_token=None))
    assert locked.get("/v1/admin/jobs/1").status_code == 401


def test_dispatch_errors_say_what_to_fix():
    config = Settings(_env_file=None, github_dispatch_token=SecretStr("x"))
    forbidden = _dispatch_advice(403, "Resource not accessible by personal access token", config)
    assert "Efzo/citewise" in forbidden and "Read and write" in forbidden
    assert "index-docs.yml" in _dispatch_advice(404, "Not Found", config)
    assert "workflow_dispatch" in _dispatch_advice(422, "Unexpected inputs", config)
    assert "expired" in _dispatch_advice(401, "Bad credentials", config)

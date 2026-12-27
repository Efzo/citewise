"""The public question page and the rate limiter behind POST /v1/ask."""

from fastapi.testclient import TestClient
from starlette.requests import Request

from citewise import __version__
from citewise.api.app import WEB_DIR, app
from citewise.api.ratelimit import RateLimiter, client_key

client = TestClient(app)


def test_root_serves_the_question_page():
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert '<form id="ask-form"' in response.text
    assert f"Citewise v{__version__}" in response.text
    assert "Citewise a Product of Efosa Ojomo Consultancy" in response.text
    assert "{{VERSION}}" not in response.text


def test_page_is_locked_to_its_own_origin():
    csp = client.get("/").headers["content-security-policy"]
    assert "script-src 'self'" in csp
    assert "connect-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp


def test_page_assets_are_served():
    for path, kind in [
        ("/static/app.js", "javascript"),
        ("/static/styles.css", "text/css"),
        ("/static/favicon.svg", "image/svg+xml"),
        ("/static/fonts/newsreader-latin-opsz-normal.woff2", "font/woff2"),
        ("/static/fonts/ibm-plex-sans-latin-400-normal.woff2", "font/woff2"),
    ]:
        response = client.get(path)
        assert response.status_code == 200, path
        assert kind in response.headers["content-type"], path


def test_page_never_carries_the_reviewer_token():
    # The page calls only the public ask endpoints; review routes stay token-only.
    page = (WEB_DIR / "index.html").read_text() + (WEB_DIR / "static" / "app.js").read_text()
    assert "Authorization" not in page
    assert "/v1/reviews" not in page


def test_page_is_not_in_the_api_schema():
    assert "/" not in client.get("/openapi.json").json()["paths"]


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_limiter_allows_up_to_the_limit_then_reports_the_wait():
    clock = FakeClock()
    limiter = RateLimiter(2, window_seconds=60, clock=clock)

    assert limiter.hit("a") is None
    clock.now += 10
    assert limiter.hit("a") is None
    clock.now += 5
    assert limiter.hit("a") == 45  # the first hit leaves the window at t=1060
    assert limiter.hit("b") is None


def test_limiter_window_slides():
    clock = FakeClock()
    limiter = RateLimiter(1, window_seconds=60, clock=clock)

    assert limiter.hit("a") is None
    clock.now += 59
    assert limiter.hit("a") is not None
    clock.now += 1
    assert limiter.hit("a") is None


def _request(headers: dict[str, str], host: str = "10.0.0.1") -> Request:
    raw = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
    return Request({"type": "http", "headers": raw, "client": (host, 1234)})


def test_client_key_uses_the_first_forwarded_address():
    assert client_key(_request({"X-Forwarded-For": "198.51.100.7, 10.1.1.1"})) == "198.51.100.7"
    assert client_key(_request({})) == "10.0.0.1"


def test_stylesheet_fonts_exist():
    # Every font the stylesheet names is shipped with the page.
    import re

    css = (WEB_DIR / "static" / "styles.css").read_text()
    urls = re.findall(r'url\("/static/([^"]+)"\)', css)
    assert urls
    for path in urls:
        assert (WEB_DIR / "static" / path).is_file(), path

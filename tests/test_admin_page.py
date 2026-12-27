"""The docs library page at /admin."""

from fastapi.testclient import TestClient

from citewise import __version__
from citewise.api.app import app

client = TestClient(app)


def test_admin_page_is_served_locked_down_and_unlisted():
    response = client.get("/admin")
    assert response.status_code == 200
    assert '<form id="add"' in response.text
    assert f"Citewise v{__version__}" in response.text
    assert response.headers["x-robots-tag"] == "noindex"
    assert "script-src 'self'" in response.headers["content-security-policy"]


def test_admin_assets_are_served():
    for path in ("/static/admin.js", "/static/admin.css"):
        assert client.get(path).status_code == 200


def test_the_public_page_doesnt_link_to_the_admin_page():
    assert "/admin" not in client.get("/").text

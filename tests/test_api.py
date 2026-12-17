from fastapi.testclient import TestClient

from citewise.api.app import app
from citewise.config import Settings, get_settings


def client_with(settings: Settings) -> TestClient:
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


def teardown_function() -> None:
    app.dependency_overrides.clear()


def test_health_needs_nothing_external():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ready_reports_missing_database():
    response = client_with(Settings(_env_file=None, database_url=None)).get("/health/ready")
    assert response.status_code == 503
    assert response.json()["reason"] == "DATABASE_URL not set"


def test_ready_reports_unreachable_database():
    settings = Settings(_env_file=None, database_url="postgresql://nobody@127.0.0.1:1/none")
    response = client_with(settings).get("/health/ready")
    assert response.status_code == 503
    assert response.json()["status"] == "unavailable"


def test_search_validates_input():
    response = client_with(Settings(_env_file=None)).post("/v1/search", json={"query": "x"})
    assert response.status_code == 422

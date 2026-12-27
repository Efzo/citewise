"""Adding docs from a link and refreshing them, end to end against a real database."""

import pytest
from fastapi.testclient import TestClient

from citewise.api import app as app_module
from citewise.api.app import app
from citewise.config import Settings, get_settings
from citewise.docsources import (
    JobConflict,
    create_job,
    get_job,
    get_source,
    install_registry_loader,
    known_frameworks,
    match_existing,
)
from citewise.embeddings import HashEmbedder
from citewise.frameworks import FRAMEWORKS, get_framework
from citewise.indexjobs import IndexRequest, StorageFull, request_index, run_job
from tests.test_crawl import ORIGIN, FakeSite, page, sitemap

pytestmark = pytest.mark.db


@pytest.fixture(autouse=True)
def reset_registry():
    yield
    FRAMEWORKS.set_loader(None)
    app.dependency_overrides.clear()
    app_module._registry_url = None


def docs_site() -> FakeSite:
    urls = [f"{ORIGIN}/docs/", f"{ORIGIN}/docs/routing", f"{ORIGIN}/docs/forms"]
    routes: dict = {f"{ORIGIN}/sitemap.xml": sitemap(*urls)}
    routes[urls[0]] = page("Welcome to Widget")
    routes[urls[1]] = page("Routing in Widget")
    routes[urls[2]] = page("Forms in Widget")
    return FakeSite(routes)


def settings_for(database_url: str, **overrides) -> Settings:
    values = {
        "database_url": database_url,
        "embedding_provider": "hash",
        "index_runner": "inline",
        "crawl_delay_seconds": 0,
        **overrides,
    }
    return Settings(_env_file=None, **values)


def run(database_url: str, job_id: int, site: FakeSite, settings: Settings | None = None):
    return run_job(
        job_id,
        settings or settings_for(database_url),
        embedder=HashEmbedder(),
        http_client=site.client(),
    )


def add_widget(conn, database_url, site=None, **request):
    site = site or docs_site()
    settings = settings_for(database_url)
    plan = request_index(
        conn,
        IndexRequest(url=f"{ORIGIN}/docs/", name="Widget", language="Python", **request),
        settings,
    )
    return plan, run(database_url, plan.job["id"], site, settings)


def test_adding_docs_from_a_link_puts_the_framework_in_the_picker(conn, database_url):
    install_registry_loader(database_url)
    plan, job = add_widget(conn, database_url, examples=["How do I route?", " ", "x" * 300])

    assert plan.kind == "add"
    assert plan.framework == "widget"
    assert job["status"] == "succeeded"
    assert job["stage"] == "done"
    assert job["pages_done"] == 3
    assert job["chunks_embedded"] == job["chunks_to_embed"] > 0
    assert "3 new" in job["message"]

    source = get_source(conn, "widget")
    assert source.ready_at is not None
    assert source.path_prefix == "/docs/"
    assert source.examples == ["How do I route?", "x" * 200]

    framework = get_framework("widget")
    assert framework.added_from_link
    assert framework.docs.base_url == f"{ORIGIN}/docs/"
    pending = conn.execute(
        "SELECT count(*) AS n FROM chunks WHERE framework = 'widget' AND embedding IS NULL"
    ).fetchone()["n"]
    assert pending == 0


def test_refresh_reembeds_only_changed_pages_and_drops_removed_ones(conn, database_url):
    site = docs_site()
    add_widget(conn, database_url, site=site)
    embedded_before = {
        row["id"]
        for row in conn.execute(
            "SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id "
            "WHERE d.external_id = 'docs/routing'"
        )
    }

    site.routes[f"{ORIGIN}/docs/forms"] = page("Forms in Widget, now with validation")

    settings = settings_for(database_url)
    plan = request_index(conn, IndexRequest(framework="widget"), settings)
    assert plan.kind == "refresh"
    job = run(database_url, plan.job["id"], site, settings)

    assert job["status"] == "succeeded"
    assert job["pages_changed"] == 1
    assert "1 changed, 2 unchanged" in job["message"]
    forms_chunks = conn.execute(
        "SELECT count(*) AS n FROM chunks WHERE framework = 'widget' AND document_id = "
        "(SELECT id FROM documents WHERE external_id = 'docs/forms')"
    ).fetchone()["n"]
    assert job["chunks_to_embed"] == forms_chunks
    embedded_after = {
        row["id"]
        for row in conn.execute(
            "SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id "
            "WHERE d.external_id = 'docs/routing'"
        )
    }
    assert embedded_after == embedded_before  # unchanged page kept its chunks


def test_refresh_removes_a_page_that_is_gone(conn, database_url):
    urls = [f"{ORIGIN}/docs/p{i}" for i in range(4)]
    site = FakeSite({f"{ORIGIN}/sitemap.xml": sitemap(*urls), **{u: page(u) for u in urls}})
    add_widget(conn, database_url, site=site)

    site.routes[f"{ORIGIN}/sitemap.xml"] = sitemap(*urls[:3])
    plan = request_index(conn, IndexRequest(framework="widget"), settings_for(database_url))
    job = run(database_url, plan.job["id"], site)
    assert job["pages_removed"] == 1
    assert "1 removed" in job["message"]


def test_a_crawl_that_finds_far_fewer_pages_keeps_the_rest(conn, database_url):
    urls = [f"{ORIGIN}/docs/p{i}" for i in range(4)]
    site = FakeSite({f"{ORIGIN}/sitemap.xml": sitemap(*urls), **{u: page(u) for u in urls}})
    add_widget(conn, database_url, site=site)

    site.routes[f"{ORIGIN}/sitemap.xml"] = sitemap(urls[0])
    plan = request_index(conn, IndexRequest(framework="widget"), settings_for(database_url))
    job = run(database_url, plan.job["id"], site)
    assert job["pages_removed"] == 0
    assert "kept 3 pages" in job["message"]


def test_a_failed_first_index_removes_what_it_stored(conn, database_url):
    empty = FakeSite({})
    with pytest.raises(RuntimeError):
        add_widget(conn, database_url, site=empty)
    job = get_job(conn, 1)
    assert job["status"] == "failed"
    assert "no documentation pages" in job["message"]
    assert get_source(conn, "widget") is None
    assert "widget" not in FRAMEWORKS


def test_pasting_a_link_to_known_docs_refreshes_them(conn, database_url):
    add_widget(conn, database_url)
    assert match_existing(f"{ORIGIN}/docs/routing", None, known_frameworks(conn)) == "widget"
    assert match_existing("https://x.org/", "widget", known_frameworks(conn)) == "widget"
    plan = request_index(
        conn, IndexRequest(url=f"{ORIGIN}/docs/routing"), settings_for(database_url)
    )
    assert (plan.framework, plan.kind, plan.name) == ("widget", "refresh", "Widget")

    # A link inside a built-in framework's docs refreshes it from its repository.
    plan = request_index(
        conn, IndexRequest(url="https://nextjs.org/docs/app/guides"), settings_for(database_url)
    )
    assert (plan.framework, plan.kind) == ("nextjs", "refresh")


def test_one_open_job_per_framework(conn, database_url):
    create_job(conn, "widget", "add")
    with pytest.raises(JobConflict):
        create_job(conn, "widget", "refresh")
    # A job that stopped responding is retired so a new one can start.
    conn.execute("UPDATE index_jobs SET updated_at = now() - interval '2 hours'")
    job = create_job(conn, "widget", "refresh")
    assert job["status"] == "queued"
    assert get_job(conn, 1)["status"] == "failed"


def test_storage_near_the_limit_refuses_new_jobs(conn, database_url):
    settings = settings_for(database_url, storage_limit_mb=1)
    with pytest.raises(StorageFull):
        request_index(conn, IndexRequest(url=f"{ORIGIN}/docs/", name="Widget"), settings)


def test_bad_requests(conn, database_url):
    settings = settings_for(database_url)
    with pytest.raises(ValueError, match="name"):
        request_index(conn, IndexRequest(url=f"{ORIGIN}/guide/"), settings)
    with pytest.raises(ValueError, match="inside the part"):
        request_index(
            conn, IndexRequest(url=f"{ORIGIN}/docs/a", name="W", path_prefix="/api"), settings
        )
    with pytest.raises(ValueError, match="max pages"):
        request_index(conn, IndexRequest(url=f"{ORIGIN}/docs/", name="W", max_pages=9999), settings)
    with pytest.raises(ValueError, match="unknown framework 'nope'"):
        request_index(conn, IndexRequest(framework="nope"), settings)


# Admin API -----------------------------------------------------------------------------


def admin_client(database_url: str, **overrides) -> TestClient:
    settings = settings_for(database_url, review_api_token="admin-token", **overrides)
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


AUTH = {"Authorization": "Bearer admin-token"}


def test_admin_endpoints_need_the_token(database_url):
    client = admin_client(database_url)
    assert client.get("/v1/admin/overview").status_code == 401
    assert client.post("/v1/admin/index", json={"framework": "flask"}).status_code == 401
    assert client.get("/v1/admin/jobs/1").status_code == 401


def test_admin_adds_docs_and_the_picker_lists_them(conn, database_url, monkeypatch):
    site = docs_site()
    started: list[int] = []

    def run_now(job_id, settings):
        started.append(job_id)
        run_job(job_id, settings, embedder=HashEmbedder(), http_client=site.client())

    monkeypatch.setattr(app_module, "dispatch", run_now)
    client = admin_client(database_url)

    response = client.post(
        "/v1/admin/index",
        json={"url": f"{ORIGIN}/docs/", "name": "Widget", "examples": ["How do I route?"]},
        headers=AUTH,
    )
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["kind"] == "add" and body["framework"] == "widget"
    job = client.get(f"/v1/admin/jobs/{body['job']['id']}", headers=AUTH).json()
    assert job["status"] == "succeeded"

    overview = client.get("/v1/admin/overview", headers=AUTH).json()
    widget = next(f for f in overview["frameworks"] if f["key"] == "widget")
    assert widget["origin"] == "link" and widget["documents"] == 3
    assert overview["storage"]["limit_mb"] == 512
    assert overview["jobs"][0]["framework"] == "widget"
    assert overview["runner"] == "inline" and overview["runner_ready"]

    listed = {f["key"]: f for f in client.get("/v1/frameworks").json()}
    assert listed["widget"]["indexed_chunks"] > 0
    assert listed["widget"]["examples"] == ["How do I route?"]

    conflict = client.post("/v1/admin/index", json={"framework": "widget"}, headers=AUTH)
    assert conflict.status_code == 202  # the first job finished, so a refresh can start


def test_admin_reports_problems_plainly(conn, database_url, monkeypatch):
    client = admin_client(database_url, index_runner="github")
    # No dispatch token: the job is recorded as failed and the reason returned.
    response = client.post(
        "/v1/admin/index", json={"url": f"{ORIGIN}/docs/", "name": "Widget"}, headers=AUTH
    )
    assert response.status_code == 503
    assert "GITHUB_DISPATCH_TOKEN" in response.json()["detail"]
    assert get_job(conn, 1)["status"] == "failed"
    overview = client.get("/v1/admin/overview", headers=AUTH).json()
    assert overview["runner_ready"] is False

    bad = client.post("/v1/admin/index", json={"url": "http://localhost/docs"}, headers=AUTH)
    assert bad.status_code == 422

    monkeypatch.setattr(app_module, "dispatch", lambda job_id, settings: None)
    first = client.post("/v1/admin/index", json={"framework": "flask"}, headers=AUTH)
    assert first.status_code == 202
    second = client.post("/v1/admin/index", json={"framework": "flask"}, headers=AUTH)
    assert second.status_code == 409


def test_github_dispatch_request(monkeypatch):
    from pydantic import SecretStr

    from citewise import indexjobs

    sent = {}

    class Reply:
        status_code = 204

    def fake_post(url, json, headers, timeout):
        sent.update(url=url, json=json, auth=headers["Authorization"])
        return Reply()

    monkeypatch.setattr(indexjobs.httpx, "post", fake_post)
    settings = Settings(_env_file=None, github_dispatch_token=SecretStr("ghp_x"))
    indexjobs.dispatch(42, settings)
    assert sent["url"].endswith("/repos/Efzo/citewise/actions/workflows/index-docs.yml/dispatches")
    assert sent["json"] == {"ref": "main", "inputs": {"job_id": "42"}}
    assert sent["auth"] == "Bearer ghp_x"

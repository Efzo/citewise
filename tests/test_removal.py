"""Removing a framework, measuring freed space, and joining short sections."""

import pytest
from fastapi.testclient import TestClient

from citewise.api import app as app_module
from citewise.api.app import app
from citewise.config import Settings, get_settings
from citewise.docsources import (
    create_job,
    get_source,
    install_registry_loader,
    reclaim_space,
    remove_framework,
    shrink_space,
    storage_use,
)
from citewise.embeddings import HashEmbedder
from citewise.frameworks import FRAMEWORKS, get_framework
from citewise.indexjobs import IndexRequest, request_index, run_job
from citewise.ingest.chunking import chunk_markdown, merge_small_sections, split_sections
from citewise.ingest.store import DocumentRecord, upsert_document
from tests.test_crawl import ORIGIN, FakeSite, page, sitemap

AUTH = {"Authorization": "Bearer admin-token"}


@pytest.fixture(autouse=True)
def reset():
    yield
    FRAMEWORKS.set_loader(None)
    app.dependency_overrides.clear()
    app_module._registry_url = None


def settings_for(database_url: str, **overrides) -> Settings:
    values = {
        "database_url": database_url,
        "embedding_provider": "hash",
        "index_runner": "inline",
        "crawl_delay_seconds": 0,
        "review_api_token": "admin-token",
        **overrides,
    }
    return Settings(_env_file=None, **values)


def store_pages(conn, framework: str, count: int, size: int = 3000) -> None:
    for index in range(count):
        record = DocumentRecord(
            source="docs",
            external_id=f"page-{index}",
            title=f"Page {index}",
            url=f"https://example.com/{index}",
            chunks=chunk_markdown(f"# Page {index}\n\n" + ("word " * size)),
            framework=framework,
        )
        upsert_document(conn, record)


# Joining short sections ---------------------------------------------------------------


API_PAGE = "# fs\n\nIntro.\n\n" + "".join(
    f"## fs.method{i}(path)\n\nDoes thing {i}.\n\n" for i in range(20)
)


def test_short_sections_under_one_parent_are_joined():
    assert len(chunk_markdown(API_PAGE)) == 21
    joined = chunk_markdown(API_PAGE, min_tokens=250)
    assert len(joined) == 1
    assert joined[0].heading_path == ["fs"]
    assert "**fs.method3(path)**" in joined[0].content
    assert "Does thing 19." in joined[0].content


def test_joining_never_crosses_parents_or_the_budget():
    text = "# A\n\n## a1\n\none\n\n## a2\n\ntwo\n\n# B\n\n## b1\n\nthree\n"
    sections = merge_small_sections(split_sections(text), min_tokens=250)
    assert [s.heading_path for s in sections] == [["A", "a1"], ["B", "b1"]]
    big = "# A\n\n" + "".join(f"## s{i}\n\n{'x ' * 300}\n\n" for i in range(6))
    for chunk in chunk_markdown(big, max_tokens=450, min_tokens=250):
        assert chunk.token_estimate <= 450


# Removing -------------------------------------------------------------------------------


@pytest.mark.db
def test_removing_a_built_in_hides_it_until_it_is_indexed_again(conn, database_url):
    store_pages(conn, "flask", 3)
    install_registry_loader(database_url)
    removal = remove_framework(conn, "flask")
    assert (removal.name, removal.documents) == ("Flask", 3)
    assert removal.chunks > 0
    assert (
        conn.execute("SELECT count(*) AS n FROM chunks WHERE framework='flask'").fetchone()["n"]
        == 0
    )
    FRAMEWORKS.refresh()
    assert "flask" not in FRAMEWORKS
    with pytest.raises(ValueError):
        get_framework("flask")

    # Pasting its link again is a fresh add, which brings it back when it finishes.
    plan = request_index(
        conn,
        IndexRequest(url="https://flask.palletsprojects.com/en/stable/"),
        settings_for(database_url),
    )
    assert (plan.framework, plan.kind) == ("flask", "add")


@pytest.mark.db
def test_removing_a_framework_added_from_a_link(conn, database_url):
    urls = [f"{ORIGIN}/docs/a", f"{ORIGIN}/docs/b"]
    site = FakeSite({f"{ORIGIN}/sitemap.xml": sitemap(*urls), **{u: page(u) for u in urls}})
    settings = settings_for(database_url)
    plan = request_index(conn, IndexRequest(url=f"{ORIGIN}/docs/", name="Widget"), settings)
    run_job(plan.job["id"], settings, embedder=HashEmbedder(), http_client=site.client())
    removal = remove_framework(conn, "widget")
    assert removal.documents == 2
    assert get_source(conn, "widget") is None
    assert conn.execute("SELECT count(*) AS n FROM index_jobs").fetchone()["n"] == 0
    with pytest.raises(ValueError):
        remove_framework(conn, "widget")


@pytest.mark.db
def test_a_framework_with_a_running_job_cant_be_removed(conn):
    from citewise.docsources import JobConflict

    create_job(conn, "flask", "refresh")
    with pytest.raises(JobConflict):
        remove_framework(conn, "flask")


# Storage ----------------------------------------------------------------------------------


@pytest.mark.db
def test_space_freed_by_removed_pages_counts_as_free(conn):
    conn.execute("CREATE EXTENSION IF NOT EXISTS pgstattuple")
    store_pages(conn, "widget-a", 40)
    store_pages(conn, "widget-b", 10)  # stored after, so the freed pages are a gap
    reclaim_space(conn)
    full = storage_use(conn, 512, 0.9)
    assert full.measured_free_space
    conn.execute("DELETE FROM documents WHERE framework = 'widget-a'")
    reclaim_space(conn)
    after = storage_use(conn, 512, 0.9)
    assert after.reusable_bytes > full.reusable_bytes
    assert after.used_bytes < full.used_bytes


def index_names(conn) -> set[str]:
    rows = conn.execute("SELECT indexname FROM pg_indexes WHERE tablename = 'chunks'").fetchall()
    return {row["indexname"] for row in rows}


@pytest.mark.db
def test_shrinking_gives_the_space_back_and_keeps_the_indexes(conn):
    store_pages(conn, "widget-a", 40)
    store_pages(conn, "widget-b", 10)
    indexes = index_names(conn)
    conn.execute("DELETE FROM documents WHERE framework = 'widget-a'")
    reclaim_space(conn)
    before = storage_use(conn, 512, 0.9).on_disk_bytes
    result = shrink_space(conn, 512)
    assert result.rewrote_tables and "chunks_embedding_hnsw_idx" in result.rebuilt_indexes
    assert storage_use(conn, 512, 0.9).on_disk_bytes < before
    assert index_names(conn) == indexes
    count = conn.execute("SELECT count(*) AS n FROM chunks").fetchone()["n"]
    assert count > 0


@pytest.mark.db
def test_shrinking_skips_the_rewrite_when_there_is_no_room(conn):
    store_pages(conn, "widget-a", 5)
    indexes = index_names(conn)
    result = shrink_space(conn, 1)  # a 1 MB limit leaves no room for a copy
    assert not result.rewrote_tables
    assert "room" in result.skipped_rewrite_reason
    assert index_names(conn) == indexes


# Admin API ----------------------------------------------------------------------------------


def client_for(database_url: str, **overrides) -> TestClient:
    settings = settings_for(database_url, **overrides)
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


@pytest.mark.db
def test_admin_remove_endpoint(conn, database_url):
    store_pages(conn, "flask", 2)
    client = client_for(database_url)
    assert client.delete("/v1/admin/frameworks/flask").status_code == 401
    response = client.delete("/v1/admin/frameworks/flask", headers=AUTH)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["name"] == "Flask" and body["documents"] == 2
    assert {"used_mb", "on_disk_mb", "reusable_mb"} <= set(body["storage"])
    keys = [f["key"] for f in client.get("/v1/frameworks").json()]
    assert "flask" not in keys and "django" in keys
    overview = client.get("/v1/admin/overview", headers=AUTH).json()
    assert "flask" not in [f["key"] for f in overview["frameworks"]]
    assert client.delete("/v1/admin/frameworks/nope", headers=AUTH).status_code == 404


@pytest.mark.db
def test_a_failed_start_leaves_no_half_added_framework(conn, database_url):
    client = client_for(database_url, index_runner="github")
    response = client.post(
        "/v1/admin/index", json={"url": f"{ORIGIN}/docs/", "name": "Widget"}, headers=AUTH
    )
    assert response.status_code == 503
    assert get_source(conn, "widget") is None
    assert client.get("/v1/admin/overview", headers=AUTH).json()["pending"] == []

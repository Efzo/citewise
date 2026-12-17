from pathlib import Path

import pytest

from citewise.ingest.chunking import chunk_markdown
from citewise.ingest.docs import is_excluded, iter_pages, page_url, preprocess


@pytest.mark.parametrize(
    ("rel_path", "url"),
    [
        ("index.md", "https://fastapi.tiangolo.com/"),
        ("tutorial/index.md", "https://fastapi.tiangolo.com/tutorial/"),
        ("tutorial/first-steps.md", "https://fastapi.tiangolo.com/tutorial/first-steps/"),
    ],
)
def test_page_url(rel_path, url):
    assert page_url(rel_path, "https://fastapi.tiangolo.com") == url


def test_excludes_match_folders_and_exact_files():
    assert is_excluded("reference/apirouter.md")
    assert is_excluded("release-notes.md")
    assert not is_excluded("tutorial/release-notes.md")
    assert not is_excluded("tutorial/first-steps.md")


def test_preprocess_rewrites_fastapi_extensions(fastapi_repo: Path):
    source = (fastapi_repo / "docs/en/docs/tutorial/first-steps.md").read_text()
    text = preprocess(source, fastapi_repo)

    assert "```python\nfrom fastapi import FastAPI\n\napp = FastAPI()\n```" in text
    assert "{*" not in text
    assert "**Tip: Editor support**" in text
    assert "///" not in text
    assert "<div" not in text and "<font" not in text
    assert "$ fastapi dev main.py & wait" in text
    # tabs become a label, and fenced includes are inlined inside their fence
    assert '**Python**\n\n```Python hl_lines="1"\nfrom fastapi import FastAPI' in text
    assert "{!" not in text


def test_fenced_include_without_space(fastapi_repo: Path):
    text = preprocess("```jinja\n{!../../docs_src/first_steps/tutorial001.py!}\n```", fastapi_repo)
    assert text == "```jinja\nfrom fastapi import FastAPI\n\napp = FastAPI()\n```\n"


def test_include_cannot_escape_the_repo(tmp_path: Path):
    text = preprocess("{* ../../../../etc/passwd *}\nkept", tmp_path)
    assert text.strip() == "kept"


def test_iter_pages_skips_excluded_and_maps_urls(fastapi_repo: Path):
    pages = {page.rel_path: page for page in iter_pages(fastapi_repo)}
    assert set(pages) == {"index.md", "tutorial/first-steps.md", "tutorial/index.md"}
    first_steps = pages["tutorial/first-steps.md"]
    assert first_steps.title == "First Steps"
    assert first_steps.url == "https://fastapi.tiangolo.com/tutorial/first-steps/"


def test_docs_chunks_carry_citation_anchors(fastapi_repo: Path):
    page = next(p for p in iter_pages(fastapi_repo) if p.rel_path == "tutorial/first-steps.md")
    chunks = chunk_markdown(page.markdown)
    by_heading = {c.heading: c for c in chunks}
    step = by_heading["First Steps > Step 1: import `FastAPI`"]
    assert step.anchor == "step-1-import-fastapi"
    assert by_heading["First Steps > Recap"].anchor == "recap"

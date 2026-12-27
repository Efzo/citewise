"""Suggesting the docs library form's fields from a pasted link."""

import httpx
import pytest

from citewise import docsuggest
from citewise.config import Settings
from citewise.docsuggest import SuggestError, clean_name, code_language, suggest

NODE_PAGE = """
<html><head><title>File system | Node.js v25.2.1 Documentation</title></head><body>
<nav>Index</nav><main><article><h1>File system</h1>
<p>The node:fs module enables interacting with the file system in a way modeled on
standard POSIX functions. This paragraph has enough words to count as page content.</p>
<pre><code class="language-js">import { readFile } from 'node:fs/promises';</code></pre>
<pre><code class="language-cjs">const { readFile } = require('node:fs');</code></pre>
<pre><code class="language-bash">node app.js</code></pre>
</article></main></body></html>
"""


def client_for(routes: dict[str, httpx.Response]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        return routes.get(str(request.url), httpx.Response(404))

    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


def html(body: str) -> httpx.Response:
    return httpx.Response(200, text=body, headers={"content-type": "text/html"})


SETTINGS = Settings(_env_file=None, anthropic_api_key=None, openai_api_key=None)


def test_suggests_from_the_page_without_a_model():
    url = "https://nodejs.org/api/fs.html"
    result = suggest(
        url, SETTINGS, http_client=client_for({url: html(NODE_PAGE)}), check_host=False
    )
    assert result.existing is None
    assert result.name == "Node.js"
    assert result.path_prefix == "/api/"
    assert result.language == "JavaScript"
    assert not result.used_model


def test_a_link_inside_known_docs_names_that_framework():
    result = suggest("https://nextjs.org/docs/app/guides", SETTINGS, check_host=False)
    assert result.existing is not None
    assert (result.existing.key, result.existing.origin) == ("nextjs", "built-in")
    assert result.name == ""


def test_the_model_writes_the_description_and_questions(monkeypatch):
    url = "https://nodejs.org/api/fs.html"

    class Reply:
        name = "Node.js"
        language = "JavaScript"
        description = "the Node.js runtime API: fs, http, streams and events"
        examples = ("How do I read a file?", " ", "How do I start an HTTP server?", "x", "y")

    monkeypatch.setattr(docsuggest, "_from_model", lambda *args: Reply())
    settings = Settings(_env_file=None, anthropic_api_key="sk-test")
    result = suggest(
        url, settings, http_client=client_for({url: html(NODE_PAGE)}), check_host=False
    )
    assert result.used_model
    assert result.description.startswith("the Node.js runtime API")
    assert result.examples == ["How do I read a file?", "How do I start an HTTP server?", "x"]


def test_a_failed_model_call_falls_back_to_the_page(monkeypatch):
    url = "https://nodejs.org/api/fs.html"

    def broken(*args):
        raise RuntimeError("no key")

    monkeypatch.setattr(docsuggest, "_from_model", broken)
    settings = Settings(_env_file=None, anthropic_api_key="sk-test")
    result = suggest(
        url, settings, http_client=client_for({url: html(NODE_PAGE)}), check_host=False
    )
    assert result.name == "Node.js" and not result.used_model
    assert "title only" in result.note


def test_pages_that_cant_be_read():
    url = "https://docs.example.com/"
    with pytest.raises(SuggestError, match="404"):
        suggest(url, SETTINGS, http_client=client_for({}), check_host=False)
    elsewhere = client_for(
        {
            url: httpx.Response(302, headers={"location": "https://other.example.net/"}),
            "https://other.example.net/": html(NODE_PAGE),
        }
    )
    with pytest.raises(SuggestError, match="another site"):
        suggest(url, SETTINGS, http_client=elsewhere, check_host=False)
    with pytest.raises(ValueError):
        suggest("http://127.0.0.1/docs", SETTINGS)


def test_private_hosts_are_refused(monkeypatch):
    monkeypatch.setattr(
        docsuggest.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("10.0.0.5", 0))]
    )
    with pytest.raises(SuggestError, match="public"):
        suggest("https://internal.example.com/docs", SETTINGS)


def test_clean_name_and_language():
    assert clean_name("Node.js v25.2.1 Documentation", "nodejs.org") == "Node.js"
    assert clean_name("Welcome to Pydantic", "docs.pydantic.dev") == "Pydantic"
    assert clean_name("Docs", "docs.astro.build") == "Astro"
    assert code_language("```py\\nx\\n```\\n```python\\ny\\n```\\n```bash\\nz\\n```") == "Python"
    assert code_language("no code here") == ""

"""Docs pages as published HTML, turned into markdown for chunking."""

from citewise.ingest.chunking import chunk_markdown
from citewise.ingest.html import html_to_page

DOCUSAURUS_LIKE = """
<!doctype html><html lang="en"><head>
<title>Routing | Example Docs</title>
<link rel="canonical" href="https://docs.example.com/guide/routing">
</head><body>
<nav class="navbar"><a href="/">Example</a><a href="/guide/intro">Guide</a></nav>
<div class="main-wrapper">
  <aside class="theme-doc-sidebar-container">
    <ul><li><a href="/guide/install">Install</a></li></ul>
  </aside>
  <main>
    <article>
      <nav class="breadcrumbs"><a href="/">Home</a></nav>
      <header><h1>Routing</h1></header>
      <p>Routes map a URL to a <code>handler</code>. See <a href="./install">Install</a> first.</p>
      <h2 id="dynamic-routes" class="anchor">Dynamic routes<a
        href="#dynamic-routes" class="hash-link">#</a></h2>
      <p>Use <strong>brackets</strong> for a parameter:</p>
      <div class="codeBlockContainer language-ts">
        <pre class="prism-code language-ts"><code><span class="token-line">const a = 1;
</span><span class="token-line">route("/[id]");</span></code></pre>
        <button class="copyButton">Copy</button>
      </div>
      <ul><li>One</li><li>Two<ul><li>Nested</li></ul></li></ul>
      <table><tr><th>Option</th><th>Default</th></tr>
        <tr><td><code>strict</code></td><td>false | true</td></tr></table>
      <div class="theme-doc-footer"><a href="https://github.com/x/edit">Edit this page</a></div>
      <nav class="pagination-nav"><a href="/guide/next">Next</a></nav>
    </article>
  </main>
</div>
<footer class="footer">Copyright</footer>
</body></html>
"""


def test_keeps_the_article_and_drops_the_furniture():
    page = html_to_page(DOCUSAURUS_LIKE, "https://docs.example.com/guide/routing")
    md = page.markdown
    assert page.title == "Routing"
    assert md.startswith("# Routing\n")
    assert "## Dynamic routes { #dynamic-routes }" in md
    for furniture in ("Install</a>", "Edit this page", "Copyright", "Copy", "Home", "Next"):
        assert furniture not in md
    assert "[Install](https://docs.example.com/guide/install)" in md
    assert "Routes map a URL to a `handler`." in md
    assert "Use **brackets** for a parameter:" in md


def test_code_blocks_keep_language_and_lines():
    md = html_to_page(DOCUSAURUS_LIKE, "https://docs.example.com/guide/routing").markdown
    assert '```ts\nconst a = 1;\nroute("/[id]");\n```' in md


def test_lists_and_tables():
    md = html_to_page(DOCUSAURUS_LIKE, "https://docs.example.com/guide/routing").markdown
    assert "- One\n- Two\n  - Nested" in md
    assert "| Option | Default |" in md
    assert "| `strict` | false \\| true |" in md


def test_canonical_links_and_noindex():
    page = html_to_page(DOCUSAURUS_LIKE, "https://docs.example.com/guide/routing/")
    assert page.canonical == "https://docs.example.com/guide/routing"
    assert "https://docs.example.com/guide/install" in page.links  # from the sidebar
    assert not page.noindex
    hidden = html_to_page(
        '<html><head><meta name="robots" content="noindex, follow"></head><body>x</body></html>',
        "https://docs.example.com/",
    )
    assert hidden.noindex


def test_sphinx_sections_give_headings_their_ids():
    html = """
    <html><body><div class="sphinxsidebar">Contents</div>
    <div role="main" class="body">
      <section id="quickstart"><h1>Quickstart<a class="headerlink" href="#quickstart">¶</a></h1>
      <p>Install it with pip. This paragraph is long enough to count as the page's main text,
      which needs a couple of hundred characters before the region is trusted as the content.</p>
      <section id="install"><h2>Install<a class="headerlink" href="#install">¶</a></h2>
      <div class="highlight-console notranslate"><div class="highlight">
      <pre><span></span>$ pip install click
</pre></div></div>
      </section></section>
    </div></body></html>
    """
    md = html_to_page(html, "https://click.example.org/quickstart/").markdown
    assert md.startswith("# Quickstart { #quickstart }")
    assert "## Install { #install }" in md
    assert "```console\n$ pip install click\n```" in md
    assert "Contents" not in md and "¶" not in md


def test_chunks_carry_the_section_anchor():
    md = html_to_page(DOCUSAURUS_LIKE, "https://docs.example.com/guide/routing").markdown
    anchors = {chunk.anchor for chunk in chunk_markdown(md)}
    assert "dynamic-routes" in anchors

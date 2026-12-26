"""Markup converters: reStructuredText, AsciiDoc and the markdown dialects of each docs site."""

from citewise.ingest.chunking import chunk_markdown
from citewise.ingest.markup import (
    absolutize_links,
    adoc_to_markdown,
    map_fences,
    rst_inline,
    rst_to_markdown,
    split_frontmatter,
    strip_html_outside_code,
)
from citewise.ingest.sources import _nest_fence, _next_fences, _next_url, _sphinx_url, _ts_fence

RST = """\
=============
Writing views
=============

A view takes a request. See :class:`~django.http.HttpResponse` and
:doc:`the URL docs </topics/http/urls>`.

A simple view
=============

Here's a view::

    def current_datetime(request):
        return HttpResponse("now")

.. note::

    Views live in ``views.py``.

.. code-block:: console

    $ python manage.py runserver

.. _some-label:

* First item that wraps
  onto a second line.
* Second item.

After the list.

.. toctree::
   :maxdepth: 1

   hidden-page

.. versionadded:: 5.0

    Async views.
"""


def test_rst_headings_code_and_admonitions():
    md = rst_to_markdown(RST, code_language="python")

    assert md.startswith("# Writing views\n")
    assert "## A simple view" in md
    assert "Here's a view:\n\n```python\ndef current_datetime(request):" in md
    assert "**Note:**\n\nViews live in `views.py`." in md
    assert "```console\n$ python manage.py runserver\n```" in md
    assert "- First item that wraps onto a second line." in md
    assert "- Second item.\n\nAfter the list." in md
    assert "hidden-page" not in md  # toctree content is dropped
    assert "some-label" not in md
    assert "**New in version 5.0:**\n\nAsync views." in md


def test_rst_inline_roles():
    assert rst_inline(":class:`~django.http.HttpResponse`") == "`HttpResponse`"
    assert rst_inline(":func:`django.urls.path`") == "`django.urls.path`"
    assert rst_inline(":doc:`the URL docs </topics/http/urls>`") == "the URL docs"
    assert rst_inline("`Flask <https://flask.palletsprojects.com>`_") == (
        "[Flask](https://flask.palletsprojects.com)"
    )
    assert rst_inline("``code``") == "`code`"


def test_rst_chunks_carry_heading_anchors():
    chunks = chunk_markdown(rst_to_markdown(RST))
    assert chunks[1].heading == "Writing views > A simple view"
    assert chunks[1].anchor == "a-simple-view"


ADOC = """\
[[web.servlet]]
= Servlet Web Applications

Build with Spring MVC.

[[web.servlet.spring-mvc]]
== The "`Spring Web MVC Framework`"

Spring MVC lets you create
javadoc:org.springframework.stereotype.Controller[format=annotation] beans.
See xref:web/reactive.adoc#web.reactive[the reactive docs] and the
{url-spring-framework-docs}/web/webmvc.html[reference documentation].

include-code::MyRestController[]

TIP: You can define as many javadoc:org.example.RouterFunction[] beans as you like.

[source,yaml,indent=0]
----
spring:
  mvc:
    format:
      date: "dd/MM/yyyy" <1>
----

// a comment that is dropped
* configprop:spring.mvc.format.date[] sets the date format.
"""


def test_adoc_headings_code_and_macros():
    seen = []

    def include_code(name, section):
        seen.append((name, section))
        return "java", "class MyRestController {}"

    md = adoc_to_markdown(ADOC, include_code=include_code)

    assert "# Servlet Web Applications { #web.servlet }" in md
    assert '## The "Spring Web MVC Framework" { #web.servlet.spring-mvc }' in md
    assert "`@Controller` beans" in md
    assert "See the reactive docs and the" in md
    assert "reference documentation" in md and "{url-spring" not in md
    assert seen == [("MyRestController", "web.servlet.spring-mvc")]
    assert "```java\nclass MyRestController {}\n```" in md
    assert "**Tip:** You can define as many `RouterFunction` beans" in md
    assert '```yaml\nspring:\n  mvc:\n    format:\n      date: "dd/MM/yyyy"\n```' in md
    assert "comment" not in md
    assert "- `spring.mvc.format.date` sets the date format." in md


def test_adoc_attributes_resolve_links():
    md = adoc_to_markdown(
        "= T\n\nSee {docs}/x.html[the docs].\n",
        attributes={"docs": "https://docs.spring.io/spring-framework/reference"},
    )
    assert "[the docs](https://docs.spring.io/spring-framework/reference/x.html)" in md


def test_frontmatter_and_links():
    meta, body = split_frontmatter("---\ntitle: Basics\npermalink: /docs/a.html\n---\nHello\n")
    assert meta == {"title": "Basics", "permalink": "/docs/a.html"}
    assert body == "Hello\n"
    assert absolutize_links("[x](/docs/y) [z](https://a.b/c)", "https://nextjs.org") == (
        "[x](https://nextjs.org/docs/y) [z](https://a.b/c)"
    )


def test_html_is_stripped_from_prose_only():
    md = (
        "<figure><img src='a.png'/></figure>\n"
        "Use `Promise<boolean>` here.\n```ts\nconst a = <div/>;\n```"
    )
    assert strip_html_outside_code(md) == (
        "Use `Promise<boolean>` here.\n```ts\nconst a = <div/>;\n```"
    )


def test_nest_code_blocks_drop_the_javascript_copy():
    md = (
        "```typescript\n@@filename(auth.guard)\nclass AuthGuard {}\n@@switch\nclass JsGuard {}\n```"
    )
    assert map_fences(md, _nest_fence) == "```typescript\n// auth.guard\nclass AuthGuard {}\n```"


def test_next_code_blocks_keep_the_typescript_twin_and_filename():
    md = (
        '```tsx filename="app/page.tsx" switcher\nexport default function Page() {}\n```\n\n'
        '```jsx filename="app/page.js" switcher\nexport default function Page() {}\n```'
    )
    assert _next_fences(md) == "```tsx\n// app/page.tsx\nexport default function Page() {}\n```\n"


def test_typescript_twoslash_setup_is_hidden():
    body = ["// @errors: 2345", "declare function f(): void;", "// ---cut---", "f();", "//  ^?"]
    assert _ts_fence("ts twoslash", body) == ["```ts", "f();", "```"]


def test_published_urls():
    base = "https://nextjs.org/docs/"
    assert _next_url("01-app/01-getting-started/05-server-and-client-components.mdx", base) == (
        "https://nextjs.org/docs/app/getting-started/server-and-client-components"
    )
    assert _next_url("01-app/index.mdx", base) == "https://nextjs.org/docs/app"
    django = "https://docs.djangoproject.com/en/6.1/"
    assert _sphinx_url("topics/http/views.txt", django) == f"{django}topics/http/views/"
    assert _sphinx_url("ref/models/index.txt", django) == f"{django}ref/models/"

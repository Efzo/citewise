"""Crawling a docs site, against a fake site served by httpx's mock transport."""

import gzip

import httpx
import pytest

from citewise.ingest.web import (
    CrawlConfig,
    Crawler,
    CrawlError,
    default_path_prefix,
    validate_docs_url,
)

PARAGRAPH = "This page explains one topic in enough words to count as documentation. " * 4
ORIGIN = "https://example.com"


def page(title: str, links: tuple[str, ...] = (), extra: str = "") -> str:
    nav = "".join(f'<a href="{link}">{link}</a>' for link in links)
    return (
        f"<html><head><title>{title}</title>{extra}</head><body><nav>{nav}</nav>"
        f"<main><h1>{title}</h1><p>{PARAGRAPH}</p></main></body></html>"
    )


def sitemap(*urls: str) -> str:
    entries = "".join(f"<url><loc>{url}</loc></url>" for url in urls)
    return (
        '<?xml version="1.0"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        f"{entries}</urlset>"
    )


class FakeSite:
    """Serves fixed responses by URL and records every request."""

    def __init__(self, routes: dict) -> None:
        self.routes = routes
        self.requests: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requests.append(url)
        body = self.routes.get(url)
        if body is None:
            return httpx.Response(404, text="not found")
        if isinstance(body, tuple):
            return httpx.Response(body[0], text=body[1])
        if isinstance(body, bytes):
            return httpx.Response(200, content=body)
        if url.endswith("robots.txt"):
            kind = "text/plain"
        elif body.lstrip().startswith("<?xml"):
            kind = "application/xml"
        else:
            kind = "text/html; charset=utf-8"
        return httpx.Response(200, text=body, headers={"content-type": kind})

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler), follow_redirects=True)

    def crawler(self, start: str, prefix: str = "/docs/", max_pages: int = 50) -> Crawler:
        return Crawler(
            CrawlConfig(start_url=start, path_prefix=prefix, max_pages=max_pages, delay_seconds=0),
            client=self.client(),
            sleep=lambda seconds: None,
        )


def test_reads_the_sitemap_and_stays_inside_the_prefix():
    site = FakeSite(
        {
            f"{ORIGIN}/robots.txt": (
                f"User-agent: *\nDisallow: /docs/private/\nSitemap: {ORIGIN}/sitemap.xml"
            ),
            f"{ORIGIN}/sitemap.xml": sitemap(
                f"{ORIGIN}/docs/",
                f"{ORIGIN}/docs/guide/routing",
                f"{ORIGIN}/docs/private/secret",
                f"{ORIGIN}/blog/launch",
                "https://other.example.org/docs/x",
                f"{ORIGIN}/docs/logo.png",
            ),
            f"{ORIGIN}/docs/": page("Docs home"),
            f"{ORIGIN}/docs/guide/routing": page("Routing"),
        }
    )
    crawler = site.crawler(f"{ORIGIN}/docs/")
    pages = list(crawler.pages())
    assert [p.rel_path for p in pages] == ["docs", "docs/guide/routing"]
    assert pages[1].url == f"{ORIGIN}/docs/guide/routing"
    assert pages[1].title == "Routing"
    assert crawler.stats.used_sitemap
    assert not any("private" in url or "blog" in url or "other" in url for url in site.requests)


def test_follows_links_when_there_is_no_sitemap():
    site = FakeSite(
        {
            f"{ORIGIN}/docs/intro": page("Intro", ("/docs/a", "/docs/b#part", "/pricing")),
            f"{ORIGIN}/docs/a": page("A", ("/docs/intro", "/docs/c")),
            f"{ORIGIN}/docs/b": page("B"),
            f"{ORIGIN}/docs/c": page("C"),
        }
    )
    crawler = site.crawler(f"{ORIGIN}/docs/intro")
    assert [p.title for p in crawler.pages()] == ["Intro", "A", "B", "C"]
    assert not crawler.stats.used_sitemap
    assert f"{ORIGIN}/pricing" not in site.requests


def test_max_pages_keeps_the_shallow_pages():
    urls = [f"{ORIGIN}/docs/deep/er/page{i}" for i in range(3)] + [f"{ORIGIN}/docs/top"]
    routes: dict = {f"{ORIGIN}/sitemap.xml": sitemap(*urls)}
    routes.update({url: page(url.rsplit("/", 1)[-1]) for url in urls})
    crawler = FakeSite(routes).crawler(f"{ORIGIN}/docs/", max_pages=2)
    assert [p.title for p in crawler.pages()] == ["top", "page0"]
    assert crawler.stats.truncated
    assert crawler.stats.found == 4


def test_gzipped_sitemap_index():
    child = sitemap(f"{ORIGIN}/docs/one")
    site = FakeSite(
        {
            f"{ORIGIN}/robots.txt": f"Sitemap: {ORIGIN}/sitemap_index.xml",
            f"{ORIGIN}/sitemap_index.xml": (
                '<?xml version="1.0"?><sitemapindex xmlns="http://www.sitemaps.org/schemas/'
                f'sitemap/0.9"><sitemap><loc>{ORIGIN}/docs.xml.gz</loc></sitemap></sitemapindex>'
            ),
            f"{ORIGIN}/docs.xml.gz": gzip.compress(child.encode()),
            f"{ORIGIN}/docs/one": page("One"),
        }
    )
    assert [p.title for p in site.crawler(f"{ORIGIN}/docs/").pages()] == ["One"]


def test_duplicates_by_canonical_and_noindex_pages_are_skipped():
    canonical = f'<link rel="canonical" href="{ORIGIN}/docs/a">'
    site = FakeSite(
        {
            f"{ORIGIN}/sitemap.xml": sitemap(
                f"{ORIGIN}/docs/a", f"{ORIGIN}/docs/a-copy", f"{ORIGIN}/docs/hidden"
            ),
            f"{ORIGIN}/docs/a": page("A", extra=canonical),
            f"{ORIGIN}/docs/a-copy": page("A copy", extra=canonical),
            f"{ORIGIN}/docs/hidden": page("Hidden", extra='<meta name="robots" content="noindex">'),
        }
    )
    assert [p.title for p in site.crawler(f"{ORIGIN}/docs/").pages()] == ["A"]


def test_a_redirect_off_the_site_is_not_followed_into_the_index():
    site = FakeSite({f"{ORIGIN}/sitemap.xml": sitemap(f"{ORIGIN}/docs/moved")})
    site.routes[f"{ORIGIN}/docs/moved"] = None

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == f"{ORIGIN}/docs/moved":
            return httpx.Response(301, headers={"location": "https://elsewhere.example.net/x"})
        if str(request.url).startswith("https://elsewhere"):
            return httpx.Response(
                200, text=page("Elsewhere"), headers={"content-type": "text/html"}
            )
        return site.handler(request)

    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
    crawler = Crawler(
        CrawlConfig(start_url=f"{ORIGIN}/docs/", path_prefix="/docs/", max_pages=5),
        client=client,
        sleep=lambda seconds: None,
    )
    assert list(crawler.pages()) == []


def test_robots_txt_can_forbid_the_whole_site():
    site = FakeSite({f"{ORIGIN}/robots.txt": "User-agent: *\nDisallow: /"})
    with pytest.raises(CrawlError):
        list(site.crawler(f"{ORIGIN}/docs/").pages())


def test_robots_txt_server_error_stops_the_crawl():
    site = FakeSite({f"{ORIGIN}/robots.txt": (503, "busy")})
    with pytest.raises(CrawlError):
        list(site.crawler(f"{ORIGIN}/docs/").pages())


def test_crawl_delay_is_respected_up_to_a_cap():
    crawler = FakeSite({f"{ORIGIN}/robots.txt": "User-agent: *\nCrawl-delay: 60"}).crawler(
        f"{ORIGIN}/docs/"
    )
    crawler.read_robots()
    assert crawler.delay == 10.0


def test_validate_docs_url():
    assert validate_docs_url("docs.example.com/guide/") == "https://docs.example.com/guide/"
    assert validate_docs_url("https://Docs.Example.com#top") == "https://docs.example.com/"
    for bad in (
        "ftp://example.com",
        "http://localhost:8000/docs",
        "http://127.0.0.1/docs",
        "http://10.0.0.5/docs",
        "https://user:pass@example.com/",
        "https://intranet/",
    ):
        with pytest.raises(ValueError):
            validate_docs_url(bad)


def test_default_path_prefix():
    assert default_path_prefix("https://docs.example.com/") == "/"
    assert default_path_prefix("https://docs.example.com/intro") == "/"
    assert default_path_prefix("https://example.com/docs/intro") == "/docs/"
    assert default_path_prefix("https://docs.astro.build/en/getting-started/") == "/en/"

"""Crawl a published documentation site into pages, politely.

How a crawl finds pages:

1. ``robots.txt`` is read first. Pages it disallows for Citewise's user agent are
   skipped, and its ``Crawl-delay`` (if any) sets the pause between requests.
2. The site's sitemap is read next: the ``Sitemap:`` lines in robots.txt, or
   ``/sitemap.xml`` and its usual variants. Most docs generators publish one, and
   it lists every page, including ones no link points to.
3. Without a usable sitemap, the crawl follows links from the start page instead,
   breadth first, so the pages nearest the start page come first.

Limits that keep a crawl small and on target:

* Same site only: the host of the pasted link, nothing else.
* Only paths under the docs prefix (``/docs/`` for ``https://example.com/docs/intro``
  by default), so a product site's blog and marketing pages stay out.
* At most ``max_pages`` pages; shallow pages are kept first when there are more.
* HTML only, at most 3 MB a page, pages marked ``noindex`` skipped.
"""

import gzip
import ipaddress
import logging
import re
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser
from xml.etree import ElementTree

import httpx

from citewise import __version__
from citewise.ingest.docs import DocPage
from citewise.ingest.html import html_to_page

log = logging.getLogger(__name__)

USER_AGENT = f"CitewiseBot/{__version__} (+https://citewise-mu.vercel.app; docs indexer)"
MAX_PAGE_BYTES = 3 * 1024 * 1024
MAX_SITEMAPS = 50
MIN_PAGE_CHARS = 200
# Paths that are never documentation pages.
_SKIP_EXTENSIONS = re.compile(
    r"\.(?:png|jpe?g|gif|svg|webp|ico|pdf|zip|gz|tgz|tar|whl|exe|dmg|mp4|mp3|woff2?|ttf|"
    r"css|js|mjs|json|xml|txt|rss|atom|map)$",
    re.IGNORECASE,
)


class CrawlError(RuntimeError):
    """The site can't be crawled at all (bad link, unreachable, blocked by robots.txt)."""


def validate_docs_url(url: str) -> str:
    """Normalize a pasted docs link, refusing anything that isn't a public web page."""
    url = url.strip()
    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = f"https://{url}"
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if parts.scheme not in ("http", "https") or not host or "." not in host:
        raise ValueError("enter a full web address, like https://docs.example.com/")
    if parts.username or parts.password:
        raise ValueError("the address can't contain a user name or password")
    if host == "localhost" or host.endswith((".local", ".internal", ".localhost")):
        raise ValueError("the address must be a public website")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if not address.is_global:
            raise ValueError("the address must be a public website")
    path = parts.path or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


def default_path_prefix(url: str) -> str:
    """The part of the site to index when none is given: the link's first folder.

    https://docs.example.com/intro -> /, https://example.com/docs/intro -> /docs/,
    https://example.com/en/guide/ -> /en/
    """
    path = urlsplit(url).path or "/"
    segments = [segment for segment in path.split("/") if segment]
    if len(segments) <= 1 and not path.endswith("/"):
        return "/"  # /intro is a page at the root
    return f"/{segments[0]}/" if segments else "/"


def normalize_prefix(prefix: str) -> str:
    prefix = "/" + prefix.strip().strip("/")
    return prefix if prefix == "/" else f"{prefix}/"


@dataclass
class CrawlConfig:
    start_url: str
    path_prefix: str
    max_pages: int
    delay_seconds: float = 0.25
    max_delay_seconds: float = 10.0
    user_agent: str = USER_AGENT
    timeout_seconds: float = 20.0


@dataclass
class CrawlStats:
    found: int = 0  # URLs in scope (before the max_pages cap)
    fetched: int = 0
    skipped: int = 0
    truncated: bool = False
    used_sitemap: bool = False
    notes: list[str] = field(default_factory=list)


class Crawler:
    def __init__(
        self,
        config: CrawlConfig,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        start = urlsplit(config.start_url)
        self.scheme = start.scheme
        self.host = start.netloc
        self.origin = f"{start.scheme}://{start.netloc}"
        self.prefix = normalize_prefix(config.path_prefix)
        self.client = client or httpx.Client(
            follow_redirects=True,
            timeout=config.timeout_seconds,
            headers={"User-Agent": config.user_agent},
        )
        self._owns_client = client is None
        self.sleep = sleep
        self.delay = config.delay_seconds
        self.robots: RobotFileParser | None = None
        self.stats = CrawlStats()
        self._last_request = 0.0

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    # Requests ---------------------------------------------------------------------

    def _wait(self) -> None:
        if self._last_request:
            remaining = self.delay - (time.monotonic() - self._last_request)
            if remaining > 0:
                self.sleep(remaining)
        self._last_request = time.monotonic()

    def _get(self, url: str) -> httpx.Response | None:
        for attempt in range(3):
            self._wait()
            try:
                response = self.client.get(url)
            except httpx.HTTPError as error:
                log.debug("fetch %s failed: %s", url, error)
                if attempt == 2:
                    return None
                self.sleep(2**attempt)
                continue
            if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                retry_after = response.headers.get("Retry-After", "")
                wait = float(retry_after) if retry_after.isdigit() else 2 ** (attempt + 1)
                self.sleep(min(wait, 30))
                continue
            return response
        return None

    # Scope ------------------------------------------------------------------------

    def in_scope(self, url: str) -> bool:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or parts.netloc.lower() != self.host:
            return False
        path = parts.path or "/"
        if not (path + ("" if path.endswith("/") else "/")).startswith(self.prefix):
            return False
        if _SKIP_EXTENSIONS.search(path):
            return False
        return self.robots is None or self.robots.can_fetch(self.config.user_agent, url)

    def canonical(self, url: str) -> str:
        """One spelling per page: no fragment, no query, the start link's scheme."""
        url, _ = urldefrag(url)
        parts = urlsplit(url)
        path = re.sub(r"/index\.html?$", "/", parts.path or "/")
        return urlunsplit((self.scheme, parts.netloc.lower(), path, "", ""))

    def page_id(self, url: str) -> str:
        """The page's id in the database: its path, e.g. docs/guides/routing."""
        path = urlsplit(url).path.strip("/")
        return re.sub(r"\.html?$", "", path) or "index"

    # robots.txt and sitemaps --------------------------------------------------------

    def read_robots(self) -> list[str]:
        """Load robots.txt; returns the sitemap URLs it lists."""
        response = self._get(f"{self.origin}/robots.txt")
        parser = RobotFileParser()
        if response is None or response.status_code >= 500:
            # robots.txt that can't be read for a server error: crawl nothing, as the
            # convention asks.
            raise CrawlError(f"couldn't read {self.origin}/robots.txt (server error)")
        if response.status_code >= 400:
            parser.parse([])  # no robots.txt: everything is allowed
        else:
            parser.parse(response.text.splitlines())
        self.robots = parser
        delay = parser.crawl_delay(self.config.user_agent)
        if delay:
            self.delay = min(max(float(delay), self.delay), self.config.max_delay_seconds)
        return list(parser.site_maps() or [])

    def _sitemap_xml(self, url: str) -> ElementTree.Element | None:
        response = self._get(url)
        if response is None or response.status_code != 200:
            return None
        body = response.content
        if url.endswith(".gz") or body[:2] == b"\x1f\x8b":
            try:
                body = gzip.decompress(body)
            except OSError:
                return None
        try:
            return ElementTree.fromstring(body)
        except ElementTree.ParseError:
            return None

    def sitemap_urls(self, listed: list[str]) -> list[str]:
        candidates = listed or [
            f"{self.origin}{self.prefix}sitemap.xml",
            f"{self.origin}/sitemap.xml",
            f"{self.origin}/sitemap_index.xml",
            f"{self.origin}/sitemap-index.xml",
        ]
        queue = deque(dict.fromkeys(candidates))
        seen_maps: set[str] = set()
        pages: dict[str, None] = {}
        while queue and len(seen_maps) < MAX_SITEMAPS:
            sitemap = queue.popleft()
            if sitemap in seen_maps:
                continue
            seen_maps.add(sitemap)
            root = self._sitemap_xml(sitemap)
            if root is None:
                continue
            tag = root.tag.rsplit("}", 1)[-1]
            locs = [
                (element.text or "").strip()
                for element in root.iter()
                if element.tag.rsplit("}", 1)[-1] == "loc" and element.text
            ]
            if tag == "sitemapindex":
                for loc in locs:
                    absolute = urljoin(sitemap, loc)
                    if urlsplit(absolute).netloc.lower() == self.host:
                        queue.append(absolute)
            else:
                for loc in locs:
                    url = self.canonical(urljoin(sitemap, loc))
                    if self.in_scope(url):
                        pages[url] = None
            if pages and not listed:
                break  # the first guessed sitemap that works is enough
        return list(pages)

    # Crawl --------------------------------------------------------------------------

    def _ordered(self, urls: list[str]) -> list[str]:
        """Shallow pages first (an overview beats a deep reference page), then by path."""
        return sorted(urls, key=lambda url: (urlsplit(url).path.count("/"), url))

    def pages(self) -> Iterator[DocPage]:
        """Yield every page in scope, converted to markdown, until ``max_pages``."""
        listed = self.read_robots()
        start = self.canonical(self.config.start_url)
        if self.robots and not self.robots.can_fetch(self.config.user_agent, start):
            raise CrawlError("the site's robots.txt doesn't allow crawling this page")
        sitemap = self.sitemap_urls(listed)
        if sitemap:
            self.stats.used_sitemap = True
            ordered = self._ordered(sitemap)
            self.stats.found = len(ordered)
            if len(ordered) > self.config.max_pages:
                self.stats.truncated = True
            yield from self._fetch_all(ordered[: self.config.max_pages], follow_links=False)
            return
        self.stats.notes.append("no sitemap found; followed links from the start page")
        yield from self._fetch_all([start], follow_links=True)

    def _fetch_all(self, urls: list[str], follow_links: bool) -> Iterator[DocPage]:
        queue = deque(urls)
        queued = set(urls)
        done: set[str] = set()
        produced = 0
        while queue and produced < self.config.max_pages:
            url = queue.popleft()
            response = self._get(url)
            self.stats.fetched += 1
            if response is None or response.status_code != 200:
                self.stats.skipped += 1
                continue
            final = self.canonical(str(response.url))
            content_type = response.headers.get("content-type", "")
            if (
                final in done
                or not self.in_scope(final)
                or "html" not in content_type
                or len(response.content) > MAX_PAGE_BYTES
            ):
                self.stats.skipped += 1
                continue
            done.add(final)
            parsed = html_to_page(response.text, final)
            if follow_links:
                for link in parsed.links:
                    link = self.canonical(link)
                    if link not in queued and self.in_scope(link):
                        queued.add(link)
                        queue.append(link)
                self.stats.found = len(queued)
            canonical = self.canonical(parsed.canonical) if parsed.canonical else final
            if canonical != final and self.in_scope(canonical):
                if canonical in done:
                    self.stats.skipped += 1
                    continue  # a duplicate of a page already read
                done.add(canonical)
                final = canonical
            if parsed.noindex or len(parsed.markdown) < MIN_PAGE_CHARS:
                self.stats.skipped += 1
                continue
            produced += 1
            yield DocPage(
                rel_path=self.page_id(final),
                title=parsed.title,
                url=final,
                markdown=parsed.markdown,
            )
        if follow_links and queue:
            self.stats.truncated = True


def crawl(config: CrawlConfig, client: httpx.Client | None = None) -> Iterator[DocPage]:
    crawler = Crawler(config, client)
    try:
        yield from crawler.pages()
    finally:
        crawler.close()

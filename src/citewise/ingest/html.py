"""Turn a published documentation page (HTML) into clean markdown for chunking.

Docs sites are built by many generators (Docusaurus, MkDocs, Sphinx, VitePress,
Starlight, Nextra, GitBook and hand-written sites), so this works from what they
have in common instead of from any one layout:

* The page's main text sits in ``<article>`` or ``<main>`` (or Sphinx's
  ``role="main"``). Everything around it is navigation and is dropped.
* Inside it, sidebars, tables of contents, "edit this page" links, copy buttons
  and heading permalinks are dropped too.
* Headings keep their ids as ``{ #id }``, so a citation links straight to the
  section (see ``chunking.parse_heading``).
* Code blocks keep their language and line breaks, without line numbers.
"""

import re
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup, NavigableString, Tag

from citewise.ingest.markup import heading, tidy

# Elements that never hold documentation text.
_DROP_TAGS = {
    "script",
    "style",
    "noscript",
    "template",
    "svg",
    "canvas",
    "iframe",
    "object",
    "video",
    "audio",
    "nav",
    "aside",
    "footer",
    "form",
    "button",
    "input",
    "select",
    "textarea",
    "dialog",
}
# Class or id words that mark page furniture rather than content.
_FURNITURE = re.compile(
    r"(?:^|[\s_-])(?:sidebar|toc|table-of-contents|breadcrumbs?|pagination|pager|"
    r"edit-?(?:this-)?page|feedback|headerlink|hash-?link|anchor-?link|heading-?anchor|"
    r"copy(?:-?button|-?code)?|skip-?link|announcement|banner|cookie|theme-?toggle|"
    r"line-?numbers?|linenos|lineno|gutter|prev-?next|footer|navbar|search)(?:$|[\s_-])",
    re.IGNORECASE,
)
_MAIN_SELECTORS = (
    "article",
    "main",
    "[role=main]",
    ".md-content",
    ".theme-doc-markdown",
    ".markdown-body",
    "#content",
    ".content",
    ".document",
)
_BLOCK_TAGS = {
    "p",
    "div",
    "section",
    "article",
    "main",
    "header",
    "ul",
    "ol",
    "li",
    "pre",
    "blockquote",
    "table",
    "dl",
    "dt",
    "dd",
    "figure",
    "figcaption",
    "details",
    "summary",
    "hr",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
}
_LANGUAGE_CLASS = re.compile(r"^(?:language|lang|highlight-source|highlight)-([\w+#.-]+)$")


@dataclass
class HtmlPage:
    title: str
    markdown: str
    canonical: str | None
    links: list[str]  # absolute URLs of every link in the main text and the page's navigation
    noindex: bool


def _classes(tag: Tag) -> str:
    return " ".join(tag.get("class") or []) + " " + str(tag.get("id") or "")


def _is_furniture(tag: Tag) -> bool:
    if tag.name in ("pre", "code"):
        return False  # "copy-code" and similar classes sometimes sit on the block itself
    attrs = _classes(tag)
    if _FURNITURE.search(attrs):
        return True
    if tag.get("aria-hidden") == "true" and tag.name in ("a", "span", "div"):
        return not tag.find(["pre", "code"])
    return tag.get("role") in ("navigation", "search", "banner", "contentinfo")


def _text_length(tag: Tag) -> int:
    return len(tag.get_text(" ", strip=True))


def _main_region(soup: BeautifulSoup) -> Tag:
    body = soup.body or soup
    best: Tag | None = None
    for selector in _MAIN_SELECTORS:
        for candidate in body.select(selector):
            if _text_length(candidate) >= 200:
                best = candidate
                break
        if best is not None:
            break
    return best or body


def _code_language(pre: Tag) -> str:
    for tag in (pre.find("code"), pre, pre.parent, pre.parent.parent if pre.parent else None):
        if not isinstance(tag, Tag):
            continue
        for value in (tag.get("data-language"), tag.get("data-lang")):
            if value:
                return str(value).lower()
        for cls in tag.get("class") or []:
            match = _LANGUAGE_CLASS.match(cls)
            if match and match.group(1) not in ("plaintext", "text", "none", "default"):
                return match.group(1).lower()
    return ""


def _code_text(pre: Tag) -> str:
    code = pre.find("code") or pre
    # Some highlighters render each line as a block element with no newline between.
    lines = code.find_all(class_=re.compile(r"^(?:line|ec-line|code-line|token-line)$"))
    if lines and not any("\n" in str(s) for s in code.find_all(string=True)):
        text = "\n".join(line.get_text() for line in lines)
    else:
        text = code.get_text()
    return text.strip("\n")


def _inline(node, base_url: str) -> str:
    """Render inline content as one line of markdown."""
    if isinstance(node, NavigableString):
        return re.sub(r"\s+", " ", str(node))
    if not isinstance(node, Tag):
        return ""
    name = node.name
    if name == "br":
        return " "
    if name == "img":
        return ""
    inner = "".join(_inline(child, base_url) for child in node.children)
    if name == "code":
        text = node.get_text()
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return ""
        fence = "``" if "`" in text else "`"
        return f"{fence}{text}{fence}"
    if name in ("strong", "b"):
        return f"**{inner.strip()}**" if inner.strip() else ""
    if name in ("em", "i"):
        return f"*{inner.strip()}*" if inner.strip() else ""
    if name == "a":
        href = (node.get("href") or "").strip()
        text = inner.strip()
        if not text:
            return ""
        if not href or href.startswith(("javascript:", "mailto:", "#")):
            return text
        return f"[{text}]({urljoin(base_url, href)})"
    return inner


def _heading_anchor(tag: Tag) -> str | None:
    if tag.get("id"):
        return str(tag["id"])
    for child in tag.find_all("a"):
        if child.get("id") or child.get("name"):
            return str(child.get("id") or child.get("name"))
        href = child.get("href") or ""
        if href.startswith("#") and len(href) > 1:
            return href[1:]
    parent = tag.parent
    if isinstance(parent, Tag) and parent.name == "section" and parent.get("id"):
        return str(parent["id"])
    return None


class _Renderer:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.blocks: list[str] = []

    def emit(self, text: str) -> None:
        if text.strip():
            self.blocks.append(text.rstrip())

    def inline_of(self, tag: Tag) -> str:
        text = "".join(_inline(child, self.base_url) for child in tag.children)
        return re.sub(r"[ \t]+", " ", text).strip()

    def render(self, tag: Tag) -> None:
        buffer: list[str] = []

        def flush() -> None:
            text = re.sub(r"[ \t]+", " ", "".join(buffer)).strip()
            buffer.clear()
            if text:
                self.emit(text)

        for child in tag.children:
            if isinstance(child, NavigableString):
                buffer.append(_inline(child, self.base_url))
                continue
            if not isinstance(child, Tag):
                continue
            if child.name in _BLOCK_TAGS or child.find(_BLOCK_TAGS):
                flush()
                self.block(child)
            else:
                buffer.append(_inline(child, self.base_url))
        flush()

    def block(self, tag: Tag) -> None:
        name = tag.name
        if re.fullmatch(r"h[1-6]", name):
            text = self.inline_of(tag).strip("#¶ ").strip()
            if text:
                self.emit(heading(int(name[1]), text, _heading_anchor(tag)))
        elif name == "pre":
            code = _code_text(tag)
            if code.strip():
                fence = "````" if "```" in code else "```"
                self.emit(f"{fence}{_code_language(tag)}\n{code}\n{fence}")
        elif name == "p":
            self.render(tag)
        elif name in ("ul", "ol"):
            self.emit(self.list_markdown(tag, depth=0))
        elif name == "blockquote":
            inner = _Renderer(self.base_url)
            inner.render(tag)
            quoted = "\n\n".join(inner.blocks)
            self.emit("\n".join(f"> {line}" if line else ">" for line in quoted.splitlines()))
        elif name == "table":
            self.emit(self.table_markdown(tag))
        elif name == "dl":
            for item in tag.find_all(["dt", "dd"], recursive=False):
                if item.name == "dt":
                    term = self.inline_of(item)
                    if term:
                        self.emit(f"**{term}**")
                else:
                    self.render(item)
        elif name == "hr":
            return
        else:
            self.render(tag)

    def list_markdown(self, tag: Tag, depth: int) -> str:
        lines: list[str] = []
        ordered = tag.name == "ol"
        number = 1
        for item in tag.find_all("li", recursive=False):
            marker = f"{number}." if ordered else "-"
            number += 1
            nested: list[str] = []
            parts: list[str] = []
            for child in item.children:
                if isinstance(child, Tag) and child.name in ("ul", "ol"):
                    nested.append(self.list_markdown(child, depth + 1))
                elif isinstance(child, Tag) and child.name == "pre":
                    code = _code_text(child)
                    nested.append(
                        "\n".join(
                            "  " * (depth + 1) + line
                            for line in f"```{_code_language(child)}\n{code}\n```".splitlines()
                        )
                    )
                elif isinstance(child, Tag) and child.name in _BLOCK_TAGS:
                    sub = _Renderer(self.base_url)
                    sub.block(child)
                    parts.append(" ".join(sub.blocks))
                else:
                    parts.append(_inline(child, self.base_url))
            text = re.sub(r"\s+", " ", " ".join(parts)).strip()
            lines.append(f"{'  ' * depth}{marker} {text}".rstrip())
            lines.extend(nested)
        return "\n".join(lines)

    def table_markdown(self, tag: Tag) -> str:
        rows: list[list[str]] = []
        for row in tag.find_all("tr"):
            cells = [
                self.inline_of(cell).replace("|", "\\|") for cell in row.find_all(["th", "td"])
            ]
            if any(cells):
                rows.append(cells)
        if not rows:
            return ""
        width = max(len(row) for row in rows)
        rows = [row + [""] * (width - len(row)) for row in rows]
        out = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * width]
        out.extend("| " + " | ".join(row) + " |" for row in rows[1:])
        return "\n".join(out)


def _page_title(soup: BeautifulSoup, main: Tag) -> str:
    h1 = main.find("h1") or soup.find("h1")
    if h1 and h1.get_text(strip=True):
        return re.sub(r"\s+", " ", h1.get_text(" ", strip=True)).strip("#¶ ").strip()
    og = soup.find("meta", attrs={"property": "og:title"})
    if og and og.get("content"):
        return str(og["content"]).strip()
    if soup.title and soup.title.string:
        return re.split(r"\s+[|\u2013\u2014\u00b7-]\s+", soup.title.string.strip())[0]
    return ""


def html_to_page(html: str, url: str) -> HtmlPage:
    """Parse one docs page. ``url`` is where it was fetched from (for relative links)."""
    soup = BeautifulSoup(html, "html.parser")
    base = soup.find("base", href=True)
    base_url = urljoin(url, str(base["href"])) if base else url

    canonical = None
    link = soup.find("link", rel=lambda value: value and "canonical" in value, href=True)
    if link:
        canonical = urljoin(base_url, str(link["href"]).strip())
    robots = soup.find("meta", attrs={"name": re.compile("^robots$", re.I)})
    noindex = bool(robots and "noindex" in str(robots.get("content", "")).lower())

    # Links are read before anything is dropped: the sidebar is how a crawl without
    # a sitemap finds the other pages.
    links = []
    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if href and not href.startswith(("javascript:", "mailto:", "tel:", "#")):
            links.append(urljoin(base_url, href))

    main = _main_region(soup)
    title = _page_title(soup, main)
    for tag in main.find_all(_DROP_TAGS):
        tag.decompose()
    for tag in main.find_all(True):
        if tag.decomposed:
            continue
        if tag.name not in ("pre", "code") and _is_furniture(tag):
            tag.decompose()

    renderer = _Renderer(base_url)
    renderer.render(main)
    markdown = "\n\n".join(renderer.blocks)
    if title and not re.match(r"^#\s", markdown):
        markdown = f"{heading(1, title)}\n\n{markdown}"
    return HtmlPage(
        title=title or urlsplit(url).path,
        markdown=tidy(markdown),
        canonical=canonical,
        links=links,
        noindex=noindex,
    )

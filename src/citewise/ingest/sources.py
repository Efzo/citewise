"""Readers that turn each framework's documentation checkout into pages.

A reader walks the files of one docs repository, converts them to markdown
(see ``markup.py``) and works out each page's published URL, so every citation
links to the real docs site. ``iter_pages`` picks the reader from the
framework's registry entry.
"""

import re
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

from citewise.frameworks import Framework
from citewise.ingest import docs as fastapi_docs
from citewise.ingest.docs import DocPage
from citewise.ingest.markup import (
    absolutize_links,
    adoc_to_markdown,
    heading,
    map_fences,
    map_prose,
    rst_to_markdown,
    split_frontmatter,
    strip_html_outside_code,
    tidy,
)

Reader = Callable[[Path, Framework], Iterator[DocPage]]

# Pages shorter than this after conversion carry no answer worth citing.
MIN_PAGE_CHARS = 200


def _first_heading(markdown: str) -> str | None:
    for line in markdown.splitlines():
        match = re.match(r"^#{1,6}\s+(.*?)(?:\s*\{\s*#[^}]+\})?\s*$", line)
        if match:
            return match.group(1).strip()
    return None


def _page(rel_path: str, title: str, url: str, markdown: str) -> DocPage | None:
    markdown = tidy(markdown)
    if len(markdown) < MIN_PAGE_CHARS:
        return None
    return DocPage(rel_path=rel_path, title=title, url=url, markdown=markdown)


# FastAPI -----------------------------------------------------------------------------


def read_fastapi(repo_root: Path, framework: Framework) -> Iterator[DocPage]:
    yield from fastapi_docs.iter_pages(repo_root, base_url=framework.docs.base_url)


# NestJS ------------------------------------------------------------------------------


def _nest_fence(info: str, body: list[str]) -> list[str]:
    """Nest code blocks carry @@filename(x) labels and a JavaScript copy after @@switch."""
    out: list[str] = []
    for line in body:
        stripped = line.strip()
        if stripped == "@@switch":
            break
        label = re.match(r"^@@filename\((.*)\)$", stripped)
        if label:
            if label.group(1):
                out.append(f"// {label.group(1)}")
            continue
        out.append(line)
    return [f"```{info.split()[0] if info else ''}", *out, "```"]


def nest_routes(repo_root: Path) -> dict[str, str]:
    """Map each content/*.md path to the route the docs site serves it at.

    The site is an Angular app: each page component's template is built from a
    markdown file, and the route files say which path shows which component.
    File names and paths differ often (content/middlewares.md is served at
    /middleware), so reading the routes is the only reliable way to link.
    """
    app = repo_root / "src" / "app"
    content = repo_root / "content"
    if not app.is_dir():
        return {}

    # Component class -> markdown path.
    component_md: dict[str, str] = {}
    for ts in (app / "homepage" / "pages").rglob("*.component.ts"):
        source = ts.read_text(encoding="utf-8")
        cls = re.search(r"export class (\w+Component)\b", source)
        template = re.search(r"templateUrl:\s*'\./([\w-]+)\.component\.html'", source)
        if not cls or not template:
            continue
        rel_dir = ts.parent.relative_to(app / "homepage" / "pages")
        candidates = [
            content / rel_dir.parent / f"{template.group(1)}.md",
            content / rel_dir / f"{template.group(1)}.md",
            content / f"{template.group(1)}.md",
        ]
        for candidate in candidates:
            if candidate.is_file():
                component_md[cls.group(1)] = candidate.relative_to(content).as_posix()
                break

    routes: dict[str, str] = {}

    def read_routes(file: Path, prefix: str) -> None:
        source = file.read_text(encoding="utf-8")
        for match in re.finditer(r"path:\s*'([^']*)',\s*component:\s*(\w+)", source):
            path, cls = match.groups()
            md = component_md.get(cls)
            if md and md not in routes:
                routes[md] = "/".join(part for part in (prefix, path) if part)
        for match in re.finditer(
            r"path:\s*'([^']*)',\s*loadChildren:\s*\(\)\s*=>\s*import\('([^']+)'\)", source
        ):
            child_prefix, module = match.groups()
            child = (file.parent / f"{module}.ts").resolve()
            if child.is_file():
                read_routes(child, "/".join(p for p in (prefix, child_prefix) if p))

    main_routes = app / "app.routes.ts"
    if main_routes.is_file():
        read_routes(main_routes, "")
    return routes


def read_nestjs(repo_root: Path, framework: Framework) -> Iterator[DocPage]:
    content = repo_root / "content"
    routes = nest_routes(repo_root)
    base = framework.docs.base_url
    for path in sorted(content.rglob("*.md")):
        rel = path.relative_to(content).as_posix()
        if rel.startswith(("discover/", "migration")) or rel in ("enterprise.md", "support.md"):
            continue
        text = path.read_text(encoding="utf-8")
        text = map_fences(text, _nest_fence)
        # "> info **Hint** ..." callouts: drop the style word.
        text = re.sub(r"^>\s*(info|warning|error)\s+", "> ", text, flags=re.MULTILINE)
        text = strip_html_outside_code(text)
        text = absolutize_links(text, base)
        route = routes.get(rel, rel.removesuffix(".md").removesuffix("/index"))
        title = _first_heading(text) or rel
        page = _page(rel, title, f"{base}{route}", text)
        if page:
            yield page


# Next.js -----------------------------------------------------------------------------


def _next_url(rel_path: str, base: str) -> str:
    parts = [re.sub(r"^\d+-", "", part) for part in rel_path.removesuffix(".mdx").split("/")]
    if parts[-1] == "index":
        parts = parts[:-1]
    return base.rstrip("/") + ("/" + "/".join(parts) if parts else "")


def _next_fences(markdown: str) -> str:
    previous_ts = False

    def transform(info: str, body: list[str]) -> list[str] | None:
        nonlocal previous_ts
        language = info.split()[0] if info else ""
        switcher = "switcher" in info
        # A JS copy right after its TS twin (the docs' language switcher) is a duplicate.
        if switcher and language in ("js", "jsx") and previous_ts:
            previous_ts = False
            return None
        previous_ts = switcher and language in ("ts", "tsx")
        filename = re.search(r'filename="([^"]+)"', info)
        lines = [f"// {filename.group(1)}"] if filename and language not in ("bash", "") else []
        return [f"```{language}", *lines, *body, "```"]

    return map_fences(markdown, transform)


def _strip_jsx(prose: str) -> str:
    """Drop MDX components and comments from prose: <Image ... />, <AppOnly>, {/* */}."""
    prose = re.sub(r"\{/\*.*?\*/\}", "", prose, flags=re.DOTALL)
    prose = re.sub(r"<([A-Z][\w.]*)\b[^<>]*?/>", "", prose, flags=re.DOTALL)
    return re.sub(r"^\s*</?[A-Z][\w.]*(?:\s[^<>]*)?>\s*$", "", prose, flags=re.MULTILINE)


def read_nextjs(repo_root: Path, framework: Framework) -> Iterator[DocPage]:
    docs = repo_root / "docs"
    base = framework.docs.base_url
    for path in sorted(docs.rglob("*.mdx")):
        rel = path.relative_to(docs).as_posix()
        if rel.startswith("04-community/"):
            continue
        meta, body = split_frontmatter(path.read_text(encoding="utf-8"))
        if meta.get("source"):
            continue  # the page reuses another page's content
        body = map_prose(body, _strip_jsx)
        body = _next_fences(body)
        body = strip_html_outside_code(body)
        body = absolutize_links(body, "https://nextjs.org")
        title = meta.get("title") or rel
        page = _page(rel, title, _next_url(rel, base), f"{heading(1, title)}\n\n{body}")
        if page:
            yield page


# TypeScript -----------------------------------------------------------------------------


def _ts_fence(info: str, body: list[str]) -> list[str]:
    """Twoslash blocks hide setup above `// ---cut---` and carry `// @` compiler flags."""
    if any(line.strip().startswith("// ---cut") for line in body):
        index = max(i for i, line in enumerate(body) if line.strip().startswith("// ---cut"))
        body = body[index + 1 :]
    body = [line for line in body if not re.match(r"^\s*//\s*(@[\w-]+|\^\?|\^+)", line)]
    language = info.split()[0] if info else ""
    return [f"```{language}", *body, "```"]


def read_typescript(repo_root: Path, framework: Framework) -> Iterator[DocPage]:
    copy = repo_root / "packages" / "documentation" / "copy" / "en"
    origin = framework.docs.base_url.rstrip("/")
    for path in sorted(copy.rglob("*.md")):
        rel = path.relative_to(copy).as_posix()
        if rel.startswith(("handbook-v1/", "content-mappers/")):
            continue
        meta, body = split_frontmatter(path.read_text(encoding="utf-8"))
        permalink = meta.get("permalink")
        if not permalink or meta.get("deprecated_by"):
            continue
        body = map_fences(body, _ts_fence)
        body = strip_html_outside_code(body)
        body = absolutize_links(body, origin)
        title = meta.get("title") or rel
        page = _page(rel, title, f"{origin}{permalink}", f"{heading(1, title)}\n\n{body}")
        if page:
            yield page


# Spring Boot ------------------------------------------------------------------------------

_SPRING_DOCS = "documentation/spring-boot-docs/src/docs/antora"
_SPRING_JAVA = "documentation/spring-boot-docs/src/main/java"


def _spring_code_index(repo_root: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    java_root = repo_root / _SPRING_JAVA
    if java_root.is_dir():
        for path in java_root.rglob("*.java"):
            index.setdefault(path.stem, []).append(path)
    return index


def spring_include_code(repo_root: Path) -> Callable[[str, str | None], tuple[str, str] | None]:
    """Resolve ``include-code::Name[]`` the way Spring's docs build does.

    The example class lives in a package named after the section id it appears
    in (web.servlet.spring-mvc -> .../docs/web/servlet/springmvc/Name.java).
    """
    index = _spring_code_index(repo_root)

    def resolve(name: str, section_id: str | None) -> tuple[str, str] | None:
        candidates = index.get(name, [])
        if not candidates:
            return None
        chosen = candidates[0]
        if section_id and len(candidates) > 1:
            package = "/".join(part.replace("-", "") for part in section_id.split("."))
            matches = [c for c in candidates if c.parent.as_posix().endswith(package)]
            if matches:
                chosen = matches[0]
            else:
                # Otherwise the example sharing the most package names is the closest.
                wanted = set(package.split("/"))
                chosen = max(candidates, key=lambda c: len(wanted & set(c.parent.parts)))
        source = chosen.read_text(encoding="utf-8")
        source = re.sub(r"\A/\*.*?\*/\s*", "", source, flags=re.DOTALL)  # licence header
        return "java", source.strip()

    return resolve


def read_spring_boot(repo_root: Path, framework: Framework) -> Iterator[DocPage]:
    modules = repo_root / _SPRING_DOCS / "modules"
    base = framework.docs.base_url
    include_code = spring_include_code(repo_root)
    attributes = {"url-spring-framework-docs": "https://docs.spring.io/spring-framework/reference"}
    for path in sorted(modules.glob("*/pages/**/*.adoc")):
        module = path.relative_to(modules).parts[0]
        page_path = path.relative_to(modules / module / "pages").as_posix()
        if module in ("api", "appendix", "specification") or page_path in ("redirect.adoc",):
            continue
        markdown = adoc_to_markdown(
            path.read_text(encoding="utf-8"), attributes=attributes, include_code=include_code
        )
        prefix = "" if module == "ROOT" else f"{module}/"
        url = f"{base}{prefix}{page_path.removesuffix('.adoc')}.html"
        rel = f"{module}/{page_path}"
        page = _page(rel, _first_heading(markdown) or rel, url, markdown)
        if page:
            yield page


# Sphinx docs (Django, Flask) ----------------------------------------------------------------


def _sphinx_url(rel_path: str, base: str) -> str:
    path = re.sub(r"\.(txt|rst)$", "", rel_path)
    if path == "index":
        return base
    path = path.removesuffix("/index")
    return f"{base}{path}/"


def _read_sphinx(
    docs: Path, framework: Framework, suffix: str, skip: Callable[[str], bool]
) -> Iterator[DocPage]:
    base = framework.docs.base_url
    for path in sorted(docs.rglob(f"*{suffix}")):
        rel = path.relative_to(docs).as_posix()
        if rel.startswith("_") or skip(rel):
            continue
        markdown = rst_to_markdown(path.read_text(encoding="utf-8"), code_language="python")
        page = _page(rel, _first_heading(markdown) or rel, _sphinx_url(rel, base), markdown)
        if page:
            yield page


def read_django(repo_root: Path, framework: Framework) -> Iterator[DocPage]:
    skipped = ("releases/", "internals/", "man/", "spelling_wordlist", "contents.txt", "index.txt")
    yield from _read_sphinx(
        repo_root / "docs", framework, ".txt", lambda rel: rel.startswith(skipped)
    )


def read_flask(repo_root: Path, framework: Framework) -> Iterator[DocPage]:
    skipped = {"changes.rst", "license.rst", "contributing.rst", "api.rst", "index.rst"}
    yield from _read_sphinx(repo_root / "docs", framework, ".rst", lambda rel: rel in skipped)


READERS: dict[str, Reader] = {
    "fastapi": read_fastapi,
    "nestjs": read_nestjs,
    "nextjs": read_nextjs,
    "typescript": read_typescript,
    "spring-boot": read_spring_boot,
    "django": read_django,
    "flask": read_flask,
}


def iter_pages(repo_root: Path, framework: Framework) -> Iterator[DocPage]:
    """Yield every documentation page of a framework checkout, in a stable order."""
    reader = READERS.get(framework.docs.reader)
    if reader is None:
        raise ValueError(f"no docs reader named {framework.docs.reader!r}")
    yield from reader(repo_root, framework)


def checkout(
    framework: Framework, ref: str | None = None, dest: Path | None = None
) -> tuple[Path, str]:
    """Shallow, sparse clone of just the paths the framework's reader needs.

    Returns (path, commit sha).
    """
    target = dest or Path(tempfile.mkdtemp(prefix=f"citewise-{framework.key}-"))
    url = f"https://github.com/{framework.docs.repo}.git"

    def git(*args: str, cwd: Path | None = None) -> str:
        return subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
        ).stdout.strip()

    branch = ref or framework.docs.ref
    git(
        "clone", "--depth=1", "--filter=blob:none", "--sparse", "--branch", branch, url, str(target)
    )
    git("sparse-checkout", "set", *framework.docs.paths, cwd=target)
    return target, git("rev-parse", "HEAD", cwd=target)

"""Turn the FastAPI documentation source into clean pages ready for chunking.

The docs are MkDocs markdown with a few FastAPI-specific extensions. Each one is
rewritten into plain markdown a model can read:

* ``{* ../../docs_src/x.py hl[3] *}`` includes, and ``{!> ../../docs_src/x.py !}``
  includes inside code fences, are replaced with the code file.
* ``/// tip`` ... ``///`` admonitions and ``//// tab | Python`` tabs become a bold
  label followed by their text.
* ``<div class="termy">`` terminal demos lose their HTML colour markup.
* ``{ #anchor }`` heading ids are kept for citation links (see chunking.py).

Pages that are not documentation (sponsors, people, translations admin) and the
auto-generated API reference are skipped by default.
"""

import html
import re
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from citewise.ingest.chunking import parse_heading

# Paths under docs/<lang>/docs that are not useful for answering questions.
DEFAULT_EXCLUDES: tuple[str, ...] = (
    "reference/",  # mkdocstrings stubs; the content is generated from code
    "release-notes.md",  # very long; better served by issues and versioned docs
    "fastapi-people.md",
    "external-links.md",
    "newsletter.md",
    "management.md",
    "management-tasks.md",
    "contributing.md",
    "help-fastapi.md",
    "benchmarks.md",
    "agent-banner.md",
    "_llm-test.md",
)

_INCLUDE_RE = re.compile(r"\{\*\s+(\S+)(?:\s+[^*]*?)?\s*\*\}")
_FENCED_INCLUDE_RE = re.compile(r"^\s*\{!>?\s*([^\s!]+)\s*!\}\s*$")
_ADMONITION_OPEN_RE = re.compile(r"^/{3,}\s*([A-Za-z]+)(?:\s*\|\s*(.+))?\s*$")
_ADMONITION_CLOSE_RE = re.compile(r"^/{3,}\s*$")
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
_TERMY_DIV_RE = re.compile(r"^\s*</?div[^>]*>\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


@dataclass
class DocPage:
    rel_path: str  # path under docs/<lang>/docs, with forward slashes
    title: str
    url: str
    markdown: str


def page_url(rel_path: str, base_url: str) -> str:
    """Map a docs source path to its published URL (MkDocs directory URLs)."""
    base = base_url if base_url.endswith("/") else f"{base_url}/"
    path = rel_path.removesuffix(".md")
    if path == "index":
        return base
    path = path.removesuffix("/index")
    return f"{base}{path}/"


def is_excluded(rel_path: str, excludes: tuple[str, ...] = DEFAULT_EXCLUDES) -> bool:
    return any(
        rel_path.startswith(rule) if rule.endswith("/") else rel_path == rule for rule in excludes
    )


def _resolve_include(target: str, repo_root: Path) -> Path | None:
    """Includes are written relative to docs/<lang>; resolve them from the repo root."""
    parts = [part for part in Path(target).parts if part not in ("..", ".")]
    candidate = (repo_root / Path(*parts)).resolve()
    if repo_root.resolve() not in candidate.parents or not candidate.is_file():
        return None
    return candidate


def _language_for(path: Path) -> str:
    return {".py": "python", ".toml": "toml", ".json": "json", ".sh": "bash"}.get(path.suffix, "")


def preprocess(markdown: str, repo_root: Path) -> str:
    """Rewrite FastAPI's MkDocs extensions into plain markdown."""
    out: list[str] = []
    fence: str | None = None

    for line in markdown.splitlines():
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
            out.append(line)
            continue

        if fence is not None:
            fenced_include = _FENCED_INCLUDE_RE.match(line)
            if fenced_include:
                source = _resolve_include(fenced_include.group(1), repo_root)
                if source is not None:
                    out.append(source.read_text(encoding="utf-8").rstrip())
                continue
            # Terminal demos carry colour markup inside console fences.
            out.append(html.unescape(_HTML_TAG_RE.sub("", line)))
            continue

        include = _INCLUDE_RE.search(line)
        if include:
            source = _resolve_include(include.group(1), repo_root)
            if source is None:
                continue  # an include we cannot resolve is dropped, not left as noise
            code = source.read_text(encoding="utf-8").rstrip()
            out.extend([f"```{_language_for(source)}", code, "```"])
            continue

        if _TERMY_DIV_RE.match(line):
            continue

        opening = _ADMONITION_OPEN_RE.match(line)
        if opening:
            kind, title = opening.group(1).lower(), (opening.group(2) or "").strip()
            if kind == "tab":
                label = title or "Tab"
            else:
                label = kind.capitalize() + (f": {title}" if title else "")
            out.append(f"**{label}**")
            continue
        if _ADMONITION_CLOSE_RE.match(line):
            continue

        out.append(line)

    return "\n".join(out).strip() + "\n"


def page_title(markdown: str, fallback: str) -> str:
    for line in markdown.splitlines():
        if line.startswith("# "):
            return parse_heading(line[2:])[0]
    return fallback


def iter_pages(
    repo_root: Path,
    *,
    lang: str = "en",
    base_url: str = "https://fastapi.tiangolo.com/",
    excludes: tuple[str, ...] = DEFAULT_EXCLUDES,
) -> Iterator[DocPage]:
    """Yield every documentation page in a FastAPI checkout, in a stable order."""
    docs_root = repo_root / "docs" / lang / "docs"
    if not docs_root.is_dir():
        raise FileNotFoundError(f"No docs found at {docs_root}")

    for path in sorted(docs_root.rglob("*.md")):
        rel_path = path.relative_to(docs_root).as_posix()
        if is_excluded(rel_path, excludes):
            continue
        markdown = preprocess(path.read_text(encoding="utf-8"), repo_root)
        yield DocPage(
            rel_path=rel_path,
            title=page_title(markdown, fallback=rel_path),
            url=page_url(rel_path, base_url),
            markdown=markdown,
        )


def checkout_docs(repo: str, ref: str, dest: Path | None = None) -> tuple[Path, str]:
    """Shallow, sparse clone of just the docs and code samples. Returns (path, commit sha)."""
    target = dest or Path(tempfile.mkdtemp(prefix="citewise-docs-"))
    url = f"https://github.com/{repo}.git"

    def git(*args: str, cwd: Path | None = None) -> str:
        return subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("clone", "--depth=1", "--filter=blob:none", "--sparse", "--branch", ref, url, str(target))
    git("sparse-checkout", "set", "docs/en", "docs_src", cwd=target)
    return target, git("rev-parse", "HEAD", cwd=target)

"""Heading-aware markdown chunking.

Retrieval quality depends more on chunk boundaries than on the embedding model,
so the rules are deliberate:

* Split on headings first. A docs section answers one question, and its heading
  is the best label a chunk can carry.
* Never split inside a fenced code block unless the block alone is over budget.
  Half a code sample is worse than none.
* Keep each chunk's heading path, so a chunk can be cited as
  "First Steps > Step 1: import FastAPI" and linked to its anchor.
"""

import math
import re
from dataclasses import dataclass, field

DEFAULT_MAX_TOKENS = 450
CHARS_PER_TOKEN = 4  # a rough English average; good enough for sizing chunks

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_ANCHOR_RE = re.compile(r"\s*\{\s*#([A-Za-z0-9_\-:.]+)\s*\}\s*$")


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


def slugify(text: str) -> str:
    """Approximate the heading ids MkDocs generates when a heading has no explicit id."""
    text = re.sub(r"`|\*|_{2,}", "", text).lower()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"[\s]+", "-", text).strip("-")


def parse_heading(raw: str) -> tuple[str, str]:
    """Split "Step 1 { #step-1 }" into ("Step 1", "step-1")."""
    match = _ANCHOR_RE.search(raw)
    if match:
        return raw[: match.start()].strip(), match.group(1)
    return raw.strip(), slugify(raw)


@dataclass
class Section:
    heading_path: list[str]
    anchor: str | None
    body: str


@dataclass
class Chunk:
    index: int
    heading_path: list[str]
    anchor: str | None
    content: str
    token_estimate: int = field(init=False)

    def __post_init__(self) -> None:
        self.token_estimate = estimate_tokens(self.content)

    @property
    def heading(self) -> str:
        return " > ".join(self.heading_path)


def split_sections(markdown: str) -> list[Section]:
    """Split markdown into sections at headings that sit outside code fences."""
    sections: list[Section] = []
    stack: list[tuple[int, str, str]] = []  # (level, text, anchor)
    body: list[str] = []
    fence: str | None = None

    def flush() -> None:
        text = "\n".join(body).strip()
        if text:
            sections.append(
                Section(
                    heading_path=[title for _, title, _ in stack],
                    anchor=stack[-1][2] if stack else None,
                    body=text,
                )
            )
        body.clear()

    for line in markdown.splitlines():
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
            body.append(line)
            continue

        heading_match = _HEADING_RE.match(line) if fence is None else None
        if heading_match:
            flush()
            level = len(heading_match.group(1))
            title, anchor = parse_heading(heading_match.group(2))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title, anchor))
            continue

        body.append(line)

    flush()
    return sections


def _blocks(text: str) -> list[str]:
    """Split text into paragraphs, keeping each fenced code block whole."""
    blocks: list[str] = []
    current: list[str] = []
    fence: str | None = None

    for line in text.splitlines():
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
        if fence is None and not fence_match and not line.strip():
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        current.append(line)

    if current:
        blocks.append("\n".join(current))
    return blocks


def _split_oversized(block: str, max_chars: int) -> list[str]:
    """Last resort for one block over budget: cut on line boundaries."""
    pieces: list[str] = []
    current = ""
    for line in block.splitlines():
        while len(line) > max_chars:  # a single giant line
            if current:
                pieces.append(current)
                current = ""
            pieces.append(line[:max_chars])
            line = line[max_chars:]
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > max_chars and current:
            pieces.append(current)
            current = line
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def chunk_sections(sections: list[Section], max_tokens: int = DEFAULT_MAX_TOKENS) -> list[Chunk]:
    """Pack each section's paragraphs into chunks of at most ``max_tokens``."""
    max_chars = max_tokens * CHARS_PER_TOKEN
    chunks: list[Chunk] = []

    for section in sections:
        parts: list[str] = []
        current = ""
        for block in _blocks(section.body):
            for piece in _split_oversized(block, max_chars) if len(block) > max_chars else [block]:
                candidate = f"{current}\n\n{piece}" if current else piece
                if len(candidate) > max_chars and current:
                    parts.append(current)
                    current = piece
                else:
                    current = candidate
        if current:
            parts.append(current)

        for part in parts:
            chunks.append(
                Chunk(
                    index=len(chunks),
                    heading_path=list(section.heading_path),
                    anchor=section.anchor,
                    content=part,
                )
            )
    return chunks


def merge_small_sections(
    sections: list[Section], max_tokens: int = DEFAULT_MAX_TOKENS, min_tokens: int = 0
) -> list[Section]:
    """Join runs of short sections under one parent into one, up to ``max_tokens``.

    API references put a heading on every method, so a page splits into hundreds of
    sections of a line or two. Each chunk costs the same to store whatever its
    length (the embedding is most of it), so short neighbours are joined: the
    joined section keeps the first one's heading and anchor, and the others'
    headings stay in the text as bold lines.
    """
    if min_tokens <= 0:
        return sections
    max_chars = max_tokens * CHARS_PER_TOKEN
    merged: list[Section] = []
    for section in sections:
        if merged:
            last = merged[-1]
            parent = last.heading_path[:-1]
            same_parent = section.heading_path[: len(parent)] == parent
            joined_len = len(last.body) + len(section.body) + 64
            if same_parent and estimate_tokens(last.body) < min_tokens and joined_len <= max_chars:
                title = section.heading_path[-1] if section.heading_path else ""
                label = f"**{title}**\n\n" if title else ""
                last.body = f"{last.body}\n\n{label}{section.body}"
                continue
        merged.append(Section(list(section.heading_path), section.anchor, section.body))
    return merged


def chunk_markdown(
    markdown: str, max_tokens: int = DEFAULT_MAX_TOKENS, min_tokens: int = 0
) -> list[Chunk]:
    """Chunk a page. ``min_tokens`` joins shorter neighbouring sections (see above)."""
    sections = merge_small_sections(split_sections(markdown), max_tokens, min_tokens)
    return chunk_sections(sections, max_tokens=max_tokens)

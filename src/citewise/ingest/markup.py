"""Convert documentation markup into the plain markdown the chunker expects.

Every framework writes its docs in a different dialect: MDX for Next.js,
markdown with build-time markers for NestJS and TypeScript, reStructuredText
for Django and Flask, and AsciiDoc for Spring Boot. Each is turned into
ordinary markdown here, so chunking, citation anchors and the drafter's prompt
work the same way for every framework.

The converters are deliberately small. They cover what these docs actually use
and drop what a reader of an answer doesn't need (tables of contents, index
entries, build directives). Anything unrecognised is kept as text rather than
lost.
"""

import re
import textwrap
from collections.abc import Callable
from dataclasses import dataclass

from citewise.ingest.chunking import slugify

# Shared helpers ---------------------------------------------------------------

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")


def split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Return the simple ``key: value`` pairs of a YAML front matter block and the body.

    Only top-level scalar keys are read, which is all the docs here use; nested
    values and lists are skipped rather than parsed.
    """
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        pair = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", line)
        if pair and pair.group(2) and pair.group(2) not in (">", "|", ">-", "|-"):
            meta[pair.group(1)] = pair.group(2).strip().strip("'\"")
    return meta, text[match.end() :]


def absolutize_links(markdown: str, origin: str) -> str:
    """Turn site-relative links like ``](/docs/x)`` into absolute ones."""
    origin = origin.rstrip("/")
    return re.sub(r"\]\((/[^)\s]*)\)", lambda m: f"]({origin}{m.group(1)})", markdown)


def map_fences(markdown: str, transform: Callable[[str, list[str]], list[str] | None]) -> str:
    """Apply ``transform(info, lines)`` to every fenced code block.

    ``info`` is the text after the opening fence (language and attributes).
    The transform returns the new block, opening and closing fences included,
    or ``None`` to drop the block.
    """
    out: list[str] = []
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        opening = _FENCE_RE.match(lines[i])
        if not opening:
            out.append(lines[i])
            i += 1
            continue
        marker = opening.group(2)
        body: list[str] = []
        i += 1
        while i < len(lines):
            closing = _FENCE_RE.match(lines[i])
            if (
                closing
                and closing.group(2)[0] == marker[0]
                and len(closing.group(2)) >= len(marker)
                and not closing.group(3).strip()
            ):
                break
            body.append(lines[i])
            i += 1
        i += 1  # skip the closing fence
        result = transform(opening.group(3).strip(), body)
        if result is not None:
            out.extend(result)
    return "\n".join(out)


def map_prose(markdown: str, transform: Callable[[str], str]) -> str:
    """Apply ``transform`` to the text between fenced code blocks, leaving code alone."""
    out: list[str] = []
    prose: list[str] = []
    fence: str | None = None

    def flush() -> None:
        if prose:
            out.append(transform("\n".join(prose)))
            prose.clear()

    for line in markdown.splitlines():
        match = _FENCE_RE.match(line)
        if match and fence is None:
            flush()
            fence = match.group(2)
            out.append(line)
        elif fence is not None:
            out.append(line)
            if (
                match
                and match.group(2)[0] == fence[0]
                and len(match.group(2)) >= len(fence)
                and not match.group(3).strip()
            ):
                fence = None
        else:
            prose.append(line)
    flush()
    return "\n".join(out)


def strip_html_outside_code(markdown: str) -> str:
    """Remove HTML tags from prose, leaving inline code and fenced blocks alone."""

    def clean_line(line: str) -> str:
        parts = re.split(r"(`[^`]*`)", line)
        for index in range(0, len(parts), 2):
            parts[index] = re.sub(r"</?[a-z][a-z0-9-]*(?:\s[^<>]*)?/?>", "", parts[index])
        return "".join(parts)

    out: list[str] = []
    fence: str | None = None
    for line in markdown.splitlines():
        match = _FENCE_RE.match(line)
        if match:
            marker = match.group(2)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
            out.append(line)
            continue
        if fence is not None:
            out.append(line)
            continue
        cleaned = clean_line(line)
        if line.strip() and not cleaned.strip():
            continue  # a line that was only markup
        out.append(cleaned)
    return "\n".join(out)


def heading(level: int, title: str, anchor: str | None = None) -> str:
    level = max(1, min(level, 6))
    suffix = f" {{ #{anchor} }}" if anchor else ""
    return f"{'#' * level} {title.strip()}{suffix}"


def tidy(markdown: str) -> str:
    """Collapse runs of blank lines and trailing spaces."""
    lines = [line.rstrip() for line in markdown.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"


# reStructuredText (Django, Flask) ------------------------------------------------

_RST_UNDERLINE_CHARS = set("=-~^\"'`#*+:._")
_RST_DIRECTIVE_RE = re.compile(r"^(\s*)\.\.\s+([\w:-]+)::\s*(.*)$")
_RST_TARGET_RE = re.compile(r"^\s*\.\.\s+_[^:]+:\s*\S*\s*$")
_RST_SUBST_RE = re.compile(r"^\s*\.\.\s+\|[^|]+\|")

# Directives whose content is code.
_RST_CODE = {"code-block", "code", "sourcecode", "console", "parsed-literal", "doctest"}
# Directives that become a bold label followed by their content.
_RST_ADMONITIONS = {
    "note": "Note",
    "warning": "Warning",
    "tip": "Tip",
    "hint": "Hint",
    "important": "Important",
    "caution": "Caution",
    "danger": "Danger",
    "attention": "Attention",
    "seealso": "See also",
}
_RST_VERSIONS = {
    "versionadded": "New in version",
    "versionchanged": "Changed in version",
    "deprecated": "Deprecated since version",
}
# API description directives: keep the signature and the description.
_RST_API = {
    "class",
    "method",
    "function",
    "attribute",
    "data",
    "exception",
    "decorator",
    "classmethod",
    "staticmethod",
    "module",
    "django-admin",
    "django-admin-option",
    "templatetag",
    "templatefilter",
    "fieldlookup",
    "setting",
}
# Directives dropped along with their content.
_RST_DROP = {
    "toctree",
    "contents",
    "currentmodule",
    "index",
    "image",
    "figure",
    "raw",
    "only",
    "include",
    "highlight",
    "autoclass",
    "autofunction",
    "automodule",
    "autodata",
    "automethod",
    "autoattribute",
    "autoexception",
    "literalinclude",
    "glossary",
    "tabularcolumns",
    "default-role",
}


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _read_block(lines: list[str], start: int, base: int) -> tuple[list[str], int]:
    """Read the lines indented deeper than ``base`` from ``start``. Returns (lines, next index)."""
    block: list[str] = []
    i = start
    while i < len(lines):
        line = lines[i]
        if line.strip() and _indent_of(line) <= base:
            break
        block.append(line)
        i += 1
    while block and not block[-1].strip():
        block.pop()
    return block, i


def _dedent(block: list[str]) -> list[str]:
    return textwrap.dedent("\n".join(block)).splitlines()


def rst_inline(text: str) -> str:
    """Rewrite reST inline markup as markdown."""
    # External links: `Text <https://...>`_ or __
    text = re.sub(r"`([^`<]+?)\s*<(https?://[^>]+)>`__?", r"[\1](\2)", text)
    # Roles with an explicit title: :ref:`Title <target>`
    text = re.sub(r":[\w:-]+:`([^`<]+?)\s*<[^>]+>`", r"\1", text)
    # Python object roles become code, keeping only the last name for ~targets.
    text = re.sub(
        r":(?:py:)?(?:class|func|meth|attr|mod|data|exc|obj|setting|ttag|tfilter|lookup|"
        r"djadmin|djadminopt|option|envvar|file|program|command|samp|kbd):`!?~?([^`]+)`",
        lambda m: f"`{m.group(1).split('.')[-1] if m.group(0).count('~') else m.group(1)}`",
        text,
    )
    # Any other role: keep its text.
    text = re.sub(r":[\w:-]+:`([^`]+)`", r"\1", text)
    # ``literal`` -> `literal`
    text = re.sub(r"``([^`]+)``", r"`\1`", text)
    # `Reference`_ and anonymous `Reference`__
    text = re.sub(r"`([^`]+)`__?", r"\1", text)
    return text


def rst_to_markdown(text: str, code_language: str = "") -> str:
    """Convert a reStructuredText page to markdown.

    ``code_language`` labels ``::`` literal blocks until a ``.. highlight::``
    directive changes it (Sphinx projects set a default, usually Python).
    """
    lines = text.expandtabs(4).splitlines()
    state = _RstState(styles=[], language=code_language)
    out = _rst_lines(lines, state, top=True)
    return tidy("\n".join(out))


@dataclass
class _RstState:
    styles: list[tuple[str, bool]]  # heading styles in order of first use
    language: str  # language for :: literal blocks


def _is_underline(line: str, title: str) -> bool:
    stripped = line.strip()
    return (
        len(stripped) >= 3
        and len(set(stripped)) == 1
        and stripped[0] in _RST_UNDERLINE_CHARS
        and len(stripped) >= len(title.strip())
        and _indent_of(line) == 0
    )


def _rst_lines(lines: list[str], state: "_RstState", top: bool) -> list[str]:
    styles = state.styles
    out: list[str] = []
    paragraph: list[str] = []
    i = 0

    def flush() -> None:
        if paragraph:
            out.append(rst_inline(" ".join(part.strip() for part in paragraph)))
            out.append("")
            paragraph.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Section titles, with or without an overline.
        if top and stripped and i + 1 < len(lines):
            overline = (
                _is_underline(line, "")
                and i + 2 < len(lines)
                and lines[i + 1].strip()
                and _is_underline(lines[i + 2], lines[i + 1])
                and lines[i + 2].strip()[0] == stripped[0]
            )
            if overline:
                flush()
                title = lines[i + 1].strip()
                style = (stripped[0], True)
                if style not in styles:
                    styles.append(style)
                out.extend([heading(styles.index(style) + 1, rst_inline(title)), ""])
                i += 3
                continue
            if (
                _indent_of(line) == 0
                and _is_underline(lines[i + 1], line)
                and not _is_underline(line, "")
            ):
                flush()
                style = (lines[i + 1].strip()[0], False)
                if style not in styles:
                    styles.append(style)
                out.extend([heading(styles.index(style) + 1, rst_inline(stripped)), ""])
                i += 2
                continue

        if not stripped:
            flush()
            i += 1
            continue

        if _RST_TARGET_RE.match(line) or _RST_SUBST_RE.match(line):
            flush()
            i += 1
            continue

        directive = _RST_DIRECTIVE_RE.match(line)
        if directive:
            flush()
            base = _indent_of(line)
            name, argument = directive.group(2).lower(), directive.group(3).strip()
            block, i = _read_block(lines, i + 1, base)
            body = _dedent(block)
            # Options like ":linenos:" come first in the content.
            while body and (not body[0].strip() or re.match(r"^:[\w-]+:", body[0])):
                body.pop(0)
            out.extend(_rst_directive(name, argument, body, state))
            continue

        if stripped.startswith(".."):
            # A comment: skip it and anything indented under it.
            flush()
            _, i = _read_block(lines, i + 1, _indent_of(line))
            continue

        # A paragraph ending in "::" introduces a literal (code) block.
        if stripped.endswith("::"):
            text = stripped[:-2].rstrip()
            if text:
                paragraph.append(line[: len(line) - 2].rstrip() + ":")
            flush()
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and _indent_of(lines[j]) > _indent_of(line):
                block, i = _read_block(lines, j, _indent_of(line))
                out.extend([f"```{state.language}", *_dedent(block), "```", ""])
            else:
                i += 1
            continue

        # Indented text after a paragraph: a definition or a block quote.
        if paragraph and _indent_of(line) > _indent_of(paragraph[0]) and not _is_list_item(line):
            term = rst_inline(" ".join(part.strip() for part in paragraph))
            paragraph.clear()
            block, i = _read_block(lines, i, _indent_of(line) - 1)
            body = _rst_lines(_dedent(block), state, top=False)
            out.append(f"**{term}**")
            out.append("")
            out.extend(body)
            continue

        if _is_list_item(line):
            flush()
            marker_end = re.match(r"^(\s*)([-*+]|#\.|\d+[.)])\s+", line)
            assert marker_end is not None
            indent = len(marker_end.group(0))
            item = [line[indent:]]
            i += 1
            while i < len(lines) and (not lines[i].strip() or _indent_of(lines[i]) >= indent):
                if not lines[i].strip():
                    nxt = i + 1
                    if (
                        nxt >= len(lines)
                        or _indent_of(lines[nxt]) < indent
                        or not lines[nxt].strip()
                    ):
                        break
                item.append(lines[i][indent:] if lines[i].strip() else "")
                i += 1
            converted = _rst_lines(item, state, top=False)
            bullet = "1." if marker_end.group(2)[0] not in "-*+" else "-"
            prefix = " " * len(marker_end.group(1))
            first = True
            for converted_line in converted:
                if not converted_line.strip():
                    continue
                if first:
                    out.append(f"{prefix}{bullet} {converted_line}")
                    first = False
                else:
                    out.append(f"{prefix}   {converted_line}")
            following = i
            while following < len(lines) and not lines[following].strip():
                following += 1
            if following >= len(lines) or not _is_list_item(lines[following]):
                out.append("")
            continue

        paragraph.append(line)
        i += 1

    flush()
    return out


def _is_list_item(line: str) -> bool:
    return bool(re.match(r"^\s*([-*+]|#\.|\d+[.)])\s+\S", line))


def _rst_directive(name: str, argument: str, body: list[str], state: _RstState) -> list[str]:
    if name == "highlight":
        state.language = argument.split()[0] if argument else ""
        return []
    if name in _RST_DROP:
        return []
    if name in _RST_CODE:
        language = (
            "console" if name == "console" else argument.split()[0] if argument else state.language
        )
        return [f"```{language}", *body, "```", ""]
    if name in _RST_ADMONITIONS or name == "admonition":
        label = argument if name == "admonition" else _RST_ADMONITIONS[name]
        text = _rst_lines(body, state, top=False)
        if name != "admonition" and argument:
            text = [rst_inline(argument), "", *text]
        return [f"**{rst_inline(label)}:**", "", *text]
    if name in _RST_VERSIONS:
        version = argument.split()[0] if argument else ""
        rest = argument[len(version) :].strip()
        text = _rst_lines(([rest] if rest else []) + body, state, top=False)
        return [f"**{_RST_VERSIONS[name]} {version}:**", "", *text]
    if name in _RST_API:
        signature = argument or name
        text = _rst_lines(body, state, top=False)
        return [f"**`{signature}`**", "", *text]
    if name == "rubric":
        return [f"**{rst_inline(argument)}**", ""]
    # Unknown directive: keep its content as text so nothing useful is lost.
    return _rst_lines(body, state, top=False)


# AsciiDoc (Spring Boot) ---------------------------------------------------------------

_ADOC_ANCHOR_RE = re.compile(r"^\[\[([^\]]+)\]\]\s*$|^\[#([^\],.]+)[^\]]*\]\s*$")
_ADOC_HEADING_RE = re.compile(r"^(={1,6})\s+(.+?)\s*$")
_ADOC_ATTR_RE = re.compile(r"^:([\w-]+):\s*(.*)$")
_ADOC_ADMONITION_RE = re.compile(r"^(NOTE|TIP|IMPORTANT|WARNING|CAUTION):\s+(.*)$")
_ADOC_BLOCK_ATTR_RE = re.compile(r"^\[([^\]]*)\]\s*$")


def adoc_inline(text: str, attributes: dict[str, str]) -> str:
    """Rewrite AsciiDoc inline markup as markdown."""
    text = re.sub(r"\{([\w-]+)\}", lambda m: attributes.get(m.group(1), m.group(0)), text)

    # javadoc:a.b.Thing[format=annotation] -> `@Thing`; javadoc:a.B#method()[] -> `B.method()`
    def javadoc(match: re.Match) -> str:
        target, options = match.group(1), match.group(2)
        name = target.split("#")[0].split(".")[-1]
        if "#" in target:
            name = f"{name}.{target.split('#', 1)[1]}"
        if options and not options.startswith("format="):
            return f"`{options}`"
        return f"`@{name}`" if "annotation" in (options or "") else f"`{name}`"

    text = re.sub(r"javadoc:([\w.$#()\-,]+)\[([^\]]*)\]", javadoc, text)
    text = re.sub(r"(?:configprop|property):([\w.\-\[\]*]+?)\[[^\]]*\]", r"`\1`", text)
    text = re.sub(r"xref:([^\[\s]+)\[([^\]]*)\]", lambda m: m.group(2) or m.group(1), text)
    text = re.sub(r"<<([^,>]+),([^>]+)>>", r"\2", text)
    text = re.sub(r"<<([^>]+)>>", r"\1", text)
    text = re.sub(r"link:(https?://[^\[\s]+)\[([^\]]*)\]", r"[\2](\1)", text)
    text = re.sub(r"(https?://[^\[\s]+)\[([^\]]+)\]", r"[\2](\1)", text)
    text = re.sub(r"(https?://[^\[\s]+)\[\]", r"\1", text)
    # An unresolved {attribute}/path[text] link keeps its text.
    text = re.sub(r"\{[\w-]+\}[^\[\s]*\[([^\]]*)\]", r"\1", text)
    text = re.sub(r"(?:kbd|btn|menu):\[([^\]]*)\]", r"`\1`", text)
    # "`quoted`" and '`quoted`' are AsciiDoc's curved quotes.
    text = re.sub(r"\"`([^`]+)`\"", r'"\1"', text)
    text = re.sub(r"'`([^`]+)`'", r"'\1'", text)
    # +text+ passthrough and `+literal+`
    text = re.sub(r"`\+([^`]+)\+`", r"`\1`", text)
    return text


def adoc_to_markdown(
    text: str,
    attributes: dict[str, str] | None = None,
    include_code: Callable[[str, str | None], tuple[str, str] | None] | None = None,
) -> str:
    """Convert an AsciiDoc page to markdown.

    ``include_code(name, section_id)`` resolves Spring's ``include-code::Name[]``
    macro to ``(language, source)``, or returns ``None`` to drop it.
    """
    attributes = dict(attributes or {})
    lines = text.splitlines()
    out: list[str] = []
    anchor: str | None = None
    section_id: str | None = None
    block_attr: str | None = None
    admonition: str | None = None
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("////"):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("////"):
                i += 1
            i += 1
            continue
        if stripped.startswith("//") or re.match(r"^(ifdef|ifndef|endif|ifeval)::", stripped):
            i += 1
            continue

        attr = _ADOC_ATTR_RE.match(line)
        if attr:
            attributes[attr.group(1)] = attr.group(2)
            i += 1
            continue

        anchor_match = _ADOC_ANCHOR_RE.match(stripped)
        if anchor_match:
            anchor = anchor_match.group(1) or anchor_match.group(2)
            i += 1
            continue

        heading_match = _ADOC_HEADING_RE.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            title = adoc_inline(heading_match.group(2), attributes)
            out.extend(["", heading(level, title, anchor or slugify(title)), ""])
            section_id = anchor or section_id
            anchor = None
            block_attr = None
            i += 1
            continue

        block = _ADOC_BLOCK_ATTR_RE.match(stripped)
        if block and not stripped.startswith("[["):
            block_attr = block.group(1)
            if block_attr.split(",")[0].strip().upper() in _ADOC_ADMONITION_NAMES:
                admonition = block_attr.split(",")[0].strip().capitalize()
            i += 1
            continue

        # Delimited blocks: ---- listing, .... literal, ==== example, **** sidebar.
        if re.match(r"^(-{4,}|\.{4,})$", stripped):
            delimiter = stripped
            body: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip() != delimiter:
                body.append(lines[i])
                i += 1
            i += 1
            language = ""
            if block_attr:
                parts = [part.strip() for part in block_attr.split(",")]
                if len(parts) > 1 and parts[0] in ("source", "configprops", "configblocks"):
                    language = parts[1]
            body = [re.sub(r"\s*<\d+>\s*$", "", b) for b in body]  # callout markers
            out.extend(["", f"```{language}", *body, "```", ""])
            block_attr = None
            continue
        if re.match(r"^(={4,}|\*{4,}|_{4,})$", stripped):
            if admonition:
                out.extend(["", f"**{admonition}:**", ""])
                admonition = None
            block_attr = None
            i += 1
            continue
        if stripped == "|===":
            i += 1
            while i < len(lines) and lines[i].strip() != "|===":
                row = lines[i].strip()
                if row:
                    cells = [
                        adoc_inline(c.strip(), attributes) for c in row.split("|") if c.strip()
                    ]
                    out.append("- " + " | ".join(cells))
                i += 1
            i += 1
            out.append("")
            continue

        macro = re.match(r"^include-code::([\w$]+)\[[^\]]*\]\s*$", stripped)
        if macro:
            resolved = include_code(macro.group(1), section_id) if include_code else None
            if resolved:
                language, source = resolved
                out.extend(["", f"```{language}", source.rstrip(), "```", ""])
            i += 1
            continue
        if re.match(r"^(include|image|video)::", stripped):
            i += 1
            continue

        admonition_line = _ADOC_ADMONITION_RE.match(stripped)
        if admonition_line:
            label = admonition_line.group(1).capitalize()
            out.append(f"**{label}:** {adoc_inline(admonition_line.group(2), attributes)}")
            i += 1
            continue

        if stripped == "+":
            out.append("")
            i += 1
            continue

        list_item = re.match(r"^(\*+|\.+|-)\s+(.*)$", stripped)
        if list_item and not stripped.startswith("...."):
            marker = list_item.group(1)
            depth = len(marker) - 1 if marker[0] in "*." else 0
            bullet = "1." if marker[0] == "." else "-"
            out.append(f"{'  ' * depth}{bullet} {adoc_inline(list_item.group(2), attributes)}")
            i += 1
            continue

        # A ".Title" line labels the next block.
        if re.match(r"^\.[A-Za-z]", stripped) and not stripped.startswith(".."):
            out.append(f"**{adoc_inline(stripped[1:], attributes)}**")
            i += 1
            continue

        block_attr = None if stripped else block_attr
        out.append(adoc_inline(line, attributes))
        i += 1

    return tidy("\n".join(out))


_ADOC_ADMONITION_NAMES = {"NOTE", "TIP", "IMPORTANT", "WARNING", "CAUTION"}

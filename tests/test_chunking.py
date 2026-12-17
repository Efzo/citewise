from citewise.ingest.chunking import (
    Section,
    chunk_markdown,
    chunk_sections,
    estimate_tokens,
    parse_heading,
    slugify,
    split_sections,
)


def test_parse_heading_reads_explicit_anchor():
    assert parse_heading("Step 1: import `FastAPI` { #step-1-import-fastapi }") == (
        "Step 1: import `FastAPI`",
        "step-1-import-fastapi",
    )


def test_parse_heading_falls_back_to_slug():
    assert parse_heading("Query Parameters and String Validations") == (
        "Query Parameters and String Validations",
        "query-parameters-and-string-validations",
    )


def test_slugify_drops_markup_and_punctuation():
    assert slugify("Use `Depends()`, then return!") == "use-depends-then-return"


def test_sections_keep_the_heading_path():
    markdown = "# Page\n\nIntro.\n\n## Part A\n\nA text.\n\n### Detail\n\nDeep.\n\n## Part B\n\nB."
    sections = split_sections(markdown)
    assert [s.heading_path for s in sections] == [
        ["Page"],
        ["Page", "Part A"],
        ["Page", "Part A", "Detail"],
        ["Page", "Part B"],
    ]
    assert sections[2].anchor == "detail"


def test_heading_inside_code_fence_is_not_a_split():
    markdown = "# Page\n\n```python\n# not a heading\nx = 1\n```\n\nAfter."
    sections = split_sections(markdown)
    assert len(sections) == 1
    assert "# not a heading" in sections[0].body


def test_heading_only_sections_produce_no_chunk():
    chunks = chunk_markdown("# Page\n\n## Empty\n\n## Full\n\nText.")
    assert [c.heading for c in chunks] == ["Page > Full"]


def test_long_section_splits_between_paragraphs():
    paragraphs = [(f"Paragraph {i} " + "word " * 60).strip() for i in range(10)]
    chunks = chunk_markdown("# Page\n\n" + "\n\n".join(paragraphs), max_tokens=200)
    assert len(chunks) > 1
    assert all(c.token_estimate <= 200 for c in chunks)
    # paragraphs survive whole, in order
    joined = "\n\n".join(c.content for c in chunks)
    assert joined == "\n\n".join(paragraphs)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_code_block_is_never_split_when_it_fits():
    code = "```python\n" + "\n\nx = 1\n" * 20 + "```"  # blank lines inside the fence
    chunks = chunk_markdown("# Page\n\nBefore " + "word " * 80 + "\n\n" + code, max_tokens=120)
    assert any(c.content == code for c in chunks)


def test_oversized_block_is_cut_on_lines():
    code = "```\n" + "\n".join(f"line {i} " + "x" * 40 for i in range(100)) + "\n```"
    chunks = chunk_sections([Section(["Page"], "page", code)], max_tokens=100)
    assert len(chunks) > 1
    assert all(len(c.content) <= 400 for c in chunks)


def test_estimate_tokens_is_at_least_one():
    assert estimate_tokens("") == 1
    assert estimate_tokens("a" * 400) == 100

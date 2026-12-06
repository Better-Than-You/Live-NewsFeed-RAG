"""Tests for newsrag.generate.prompt: source numbering, context building, messages."""

from newsrag.generate.prompt import (
    SYSTEM_PROMPT,
    build_context,
    build_messages,
    number_sources,
)
from newsrag.models import RetrievedChunk


def make_chunk(
    text: str,
    url: str = "https://news.example/a",
    title: str = "Title A",
    source: str = "news.example",
    published: str = "2026-01-02",
    chunk_index: int = 0,
    id: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        id=id or f"{url}#{chunk_index}",
        text=text,
        url=url,
        title=title,
        published=published,
        source=source,
        chunk_index=chunk_index,
        score=0.9,
    )


# --- number_sources ---------------------------------------------------------


def test_number_sources_numbers_unique_urls_in_first_appearance_order():
    chunks = [
        make_chunk("one", url="https://x.test/b", title="B", chunk_index=0),
        make_chunk("two", url="https://x.test/a", title="A", chunk_index=0),
        make_chunk("three", url="https://x.test/b", title="B", chunk_index=1),
    ]
    sources = number_sources(chunks)

    assert [s.url for s in sources] == ["https://x.test/b", "https://x.test/a"]
    assert [s.index for s in sources] == [1, 2]


def test_number_sources_copies_fields_from_chunk():
    chunks = [
        make_chunk(
            "text",
            url="https://x.test/a",
            title="Bridge vote",
            source="www.cbc.ca",
            published="2026-03-04",
        )
    ]
    (src,) = number_sources(chunks)

    assert src.index == 1
    assert src.title == "Bridge vote"
    assert src.url == "https://x.test/a"
    assert src.source == "www.cbc.ca"
    assert src.published == "2026-03-04"


def test_number_sources_empty_list_returns_empty():
    assert number_sources([]) == []


def test_number_sources_duplicate_chunks_give_one_source():
    chunks = [
        make_chunk("first", chunk_index=0),
        make_chunk("second", chunk_index=1),
        make_chunk("third", chunk_index=2),
    ]
    sources = number_sources(chunks)

    assert len(sources) == 1
    assert sources[0].index == 1


# --- build_context ----------------------------------------------------------


def test_build_context_groups_chunks_of_same_article_under_one_header():
    chunks = [
        make_chunk("alpha sentence", url="https://x.test/a", title="A", chunk_index=0),
        make_chunk("beta sentence", url="https://x.test/b", title="B", chunk_index=0),
        make_chunk("gamma sentence", url="https://x.test/a", title="A", chunk_index=1),
    ]
    context = build_context(chunks)

    assert context.count("[1] A") == 1
    assert context.count("[2] B") == 1
    # Both chunks of article 1 sit under its header, before article 2's block
    block_1, block_2 = context.split("\n\n")
    assert block_1.startswith("[1] A")
    assert "alpha sentence" in block_1
    assert "gamma sentence" in block_1
    assert "beta sentence" not in block_1
    assert block_2.startswith("[2] B")
    assert "beta sentence" in block_2


def test_build_context_articles_appear_in_number_order():
    chunks = [
        make_chunk("from b", url="https://x.test/b", title="B", chunk_index=0),
        make_chunk("from a", url="https://x.test/a", title="A", chunk_index=0),
        make_chunk("more b", url="https://x.test/b", title="B", chunk_index=1),
    ]
    context = build_context(chunks)

    assert context.index("[1] B") < context.index("[2] A")


def test_build_context_includes_every_chunk_text():
    chunks = [
        make_chunk("chunk one text", chunk_index=0),
        make_chunk("chunk two text", chunk_index=1),
    ]
    context = build_context(chunks)

    assert "chunk one text" in context
    assert "chunk two text" in context


def test_build_context_header_contains_title_source_and_published():
    chunks = [
        make_chunk(
            "body",
            title="Ferry delayed",
            source="www.cbc.ca",
            published="2026-05-06",
        )
    ]
    context = build_context(chunks)
    header = context.splitlines()[0]

    assert "Ferry delayed" in header
    assert "www.cbc.ca" in header
    assert "2026-05-06" in header
    assert header.startswith("[1] ")


def test_build_context_empty_list_returns_empty_string():
    assert build_context([]) == ""


# --- build_messages ---------------------------------------------------------


def test_build_messages_returns_system_then_user():
    chunks = [make_chunk("some body")]
    messages = build_messages("What happened?", chunks)

    assert isinstance(messages, list)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"


def test_build_messages_system_content_is_system_prompt():
    messages = build_messages("q", [make_chunk("body")])

    assert messages[0]["content"] == SYSTEM_PROMPT


def test_build_messages_user_content_has_context_and_question():
    chunks = [make_chunk("the bridge opens in June", title="Bridge", chunk_index=0)]
    question = "When does the bridge open?"
    messages = build_messages(question, chunks)
    user = messages[1]["content"]

    assert "Context:" in user
    assert build_context(chunks) in user
    assert f"Question: {question}" in user
    assert user.index("Context:") < user.index(f"Question: {question}")


def test_build_messages_with_no_chunks_still_builds_user_turn():
    messages = build_messages("anything?", [])
    user = messages[1]["content"]

    assert "Context:" in user
    assert "Question: anything?" in user

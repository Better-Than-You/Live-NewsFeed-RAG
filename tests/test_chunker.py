"""Tests for newsrag.index.chunker: stable IDs, splitting, overlap, metadata."""

import re

import pytest

from newsrag.index.chunker import chunk_article, chunk_id
from newsrag.models import Article

URL = "https://www.cbc.ca/news/story-1"
OTHER_URL = "https://www.cbc.ca/news/story-2"


def make_article(text: str, url: str = URL) -> Article:
    return Article(
        url=url,
        title="Test title",
        published="2026-12-01T10:00:00Z",
        source="www.cbc.ca",
        text=text,
    )


# --- chunk_id -------------------------------------------------------------


def test_chunk_id_is_stable() -> None:
    assert chunk_id(URL, 0) == chunk_id(URL, 0)


def test_chunk_id_format() -> None:
    assert re.fullmatch(r"[0-9a-f]{16}-\d+", chunk_id(URL, 3))


def test_chunk_id_differs_by_index() -> None:
    assert chunk_id(URL, 0) != chunk_id(URL, 1)


def test_chunk_id_differs_by_url() -> None:
    assert chunk_id(URL, 0) != chunk_id(OTHER_URL, 0)


def test_chunk_id_empty_url_is_still_well_formed() -> None:
    assert re.fullmatch(r"[0-9a-f]{16}-0", chunk_id("", 0))


# --- chunk_article: empty and short input ---------------------------------


def test_empty_text_returns_empty_list() -> None:
    assert chunk_article(make_article("")) == []


def test_short_text_gives_exactly_one_chunk() -> None:
    text = "A short news story."
    chunks = chunk_article(make_article(text))
    assert len(chunks) == 1
    assert chunks[0].text == text
    assert chunks[0].chunk_index == 0
    assert chunks[0].id == chunk_id(URL, 0)


def test_whitespace_only_text_returns_no_content_chunks() -> None:
    # Bad input: whitespace-only text should not produce non-blank chunks.
    chunks = chunk_article(make_article("   \n\n   "))
    assert all(c.text.strip() for c in chunks)


# --- chunk_article: long input --------------------------------------------


def test_long_text_splits_into_multiple_chunks() -> None:
    chunks = chunk_article(make_article("word " * 1000), size=1000, overlap=200)
    assert len(chunks) > 1


def test_every_chunk_within_size() -> None:
    size = 1000
    chunks = chunk_article(make_article("word " * 1000), size=size, overlap=200)
    assert all(len(c.text) <= size for c in chunks)


def test_chunk_ids_unique_and_match_chunk_id() -> None:
    chunks = chunk_article(make_article("word " * 1000), size=1000, overlap=200)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    assert ids == [chunk_id(URL, i) for i in range(len(chunks))]


def test_chunk_index_is_sequential() -> None:
    chunks = chunk_article(make_article("word " * 1000), size=1000, overlap=200)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_metadata_copied_to_every_chunk() -> None:
    article = make_article("word " * 1000)
    chunks = chunk_article(article, size=1000, overlap=200)
    assert len(chunks) > 1
    for c in chunks:
        assert c.url == article.url
        assert c.title == article.title
        assert c.published == article.published
        assert c.source == article.source


# --- determinism -----------------------------------------------------------


def test_chunking_twice_gives_identical_ids_and_text() -> None:
    article = make_article("word " * 1000)
    first = chunk_article(article, size=1000, overlap=200)
    second = chunk_article(article, size=1000, overlap=200)
    assert [c.id for c in first] == [c.id for c in second]
    assert [c.text for c in first] == [c.text for c in second]


# --- overlap ---------------------------------------------------------------


def test_consecutive_chunks_share_text_when_overlap_positive() -> None:
    text = " ".join(f"token{i}" for i in range(800))
    chunks = chunk_article(make_article(text), size=200, overlap=50)
    assert len(chunks) > 1
    for prev, nxt in zip(chunks, chunks[1:]):
        # The tail of the previous chunk should reappear at the start of the next.
        prev_words = prev.text.split()
        next_words = nxt.text.split()
        assert set(prev_words) & set(next_words), "no shared text between consecutive chunks"


def test_no_overlap_chunks_do_not_repeat_tail() -> None:
    text = " ".join(f"token{i}" for i in range(800))
    chunks = chunk_article(make_article(text), size=200, overlap=0)
    assert len(chunks) > 1
    for prev, nxt in zip(chunks, chunks[1:]):
        assert not (set(prev.text.split()[-3:]) & set(nxt.text.split()[:3]))

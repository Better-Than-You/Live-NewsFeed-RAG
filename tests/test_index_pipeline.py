"""Tests for newsrag.index.pipeline: JSONL loading and article indexing into Chroma."""

import json

import pytest

from newsrag.index.chunker import chunk_article
from newsrag.index.pipeline import index_articles, load_articles
from newsrag.index.store import indexed_urls
from newsrag.models import Article

SIZE = 50
OVERLAP = 10
LONG_TEXT = " ".join(f"word{i}" for i in range(100))  # well over SIZE chars -> many chunks

URL_A = "https://www.cbc.ca/news/story-1"
URL_B = "https://www.cbc.ca/news/story-2"


def make_article(url: str = URL_A, text: str = LONG_TEXT) -> Article:
    # title varies by URL so articles at different URLs are distinct by content hash
    return Article(
        url=url,
        title=f"Test title {url}",
        published="2026-12-01T10:00:00Z",
        source="www.cbc.ca",
        text=text,
    )


def article_dict(url: str, text: str = LONG_TEXT) -> dict[str, str]:
    return {
        "url": url,
        "title": "Test title",
        "published": "2026-12-01T10:00:00Z",
        "source": "www.cbc.ca",
        "text": text,
    }


# --- load_articles ----------------------------------------------------------


def test_load_articles_reads_jsonl_and_skips_blank_lines(tmp_path) -> None:
    path = tmp_path / "articles.jsonl"
    lines = [
        json.dumps(article_dict(URL_A)),
        "",
        json.dumps(article_dict(URL_B)),
        "   ",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    articles = load_articles(str(path))

    assert [a.url for a in articles] == [URL_A, URL_B]
    assert all(isinstance(a, Article) for a in articles)
    assert articles[0].title == "Test title"
    assert articles[0].text == LONG_TEXT


def test_load_articles_empty_file_returns_empty_list(tmp_path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    assert load_articles(str(path)) == []


def test_load_articles_malformed_json_raises(tmp_path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_articles(str(path))


def test_load_articles_missing_field_raises(tmp_path) -> None:
    path = tmp_path / "missing.jsonl"
    incomplete = article_dict(URL_A)
    del incomplete["text"]
    path.write_text(json.dumps(incomplete) + "\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_articles(str(path))


# --- index_articles: normal case -------------------------------------------


def test_index_articles_indexes_new_articles(collection) -> None:
    articles = [make_article(URL_A), make_article(URL_B)]
    expected_chunks = sum(len(chunk_article(a, SIZE, OVERLAP)) for a in articles)

    result = index_articles(articles, collection, SIZE, OVERLAP)

    assert result == (2, expected_chunks)
    assert collection.count() == expected_chunks
    assert indexed_urls(collection) == {URL_A, URL_B}


def test_index_articles_second_call_indexes_nothing(collection) -> None:
    articles = [make_article(URL_A), make_article(URL_B)]
    index_articles(articles, collection, SIZE, OVERLAP)
    count_before = collection.count()

    assert index_articles(articles, collection, SIZE, OVERLAP) == (0, 0)
    assert collection.count() == count_before


# --- index_articles: empty input -------------------------------------------


def test_index_articles_empty_input(collection) -> None:
    assert index_articles([], collection, SIZE, OVERLAP) == (0, 0)
    assert collection.count() == 0


# --- index_articles: duplicate input ---------------------------------------


def test_duplicate_urls_in_input_indexed_once(collection) -> None:
    first = make_article(URL_A, text=LONG_TEXT)
    second = make_article(URL_A, text=LONG_TEXT + " extra words here")
    expected_chunks = len(chunk_article(first, SIZE, OVERLAP))

    result = index_articles([first, second], collection, SIZE, OVERLAP)

    assert result == (1, expected_chunks)
    assert collection.count() == expected_chunks
    assert indexed_urls(collection) == {URL_A}


# --- index_articles: bad / edge input --------------------------------------


def test_article_with_empty_text_not_counted(collection) -> None:
    empty = make_article(URL_A, text="")
    normal = make_article(URL_B)
    expected_chunks = len(chunk_article(normal, SIZE, OVERLAP))

    result = index_articles([empty, normal], collection, SIZE, OVERLAP)

    assert result == (1, expected_chunks)
    assert indexed_urls(collection) == {URL_B}


def test_only_empty_text_articles_index_nothing(collection) -> None:
    result = index_articles([make_article(URL_A, text="")], collection, SIZE, OVERLAP)
    assert result == (0, 0)
    assert collection.count() == 0


def test_same_content_at_two_urls_indexed_once(collection) -> None:
    first = make_article(URL_A)
    second = Article(
        url=URL_B,
        title=first.title,
        published=first.published,
        source="www.theage.com.au",
        text=first.text,
    )
    expected_chunks = len(chunk_article(first, SIZE, OVERLAP))

    result = index_articles([first, second], collection, SIZE, OVERLAP)

    assert result == (1, expected_chunks)
    assert collection.count() == expected_chunks
    assert indexed_urls(collection) == {URL_A}


def test_new_url_with_indexed_content_is_skipped(collection) -> None:
    index_articles([make_article(URL_A)], collection, SIZE, OVERLAP)
    count_before = collection.count()

    mirror = Article(
        url=URL_B,
        title=make_article(URL_A).title,
        published="2026-12-01T12:00:00Z",
        source="www.theage.com.au",
        text=LONG_TEXT,
    )

    assert index_articles([mirror], collection, SIZE, OVERLAP) == (0, 0)
    assert collection.count() == count_before
    assert indexed_urls(collection) == {URL_A}


def test_article_already_indexed_is_skipped_new_one_indexed(collection) -> None:
    old = make_article(URL_A)
    index_articles([old], collection, SIZE, OVERLAP)
    count_after_old = collection.count()

    new = make_article(URL_B)
    expected_new_chunks = len(chunk_article(new, SIZE, OVERLAP))

    result = index_articles([old, new], collection, SIZE, OVERLAP)

    assert result == (1, expected_new_chunks)
    assert collection.count() == count_after_old + expected_new_chunks
    assert indexed_urls(collection) == {URL_A, URL_B}

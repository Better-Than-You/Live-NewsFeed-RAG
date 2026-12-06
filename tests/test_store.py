"""Tests for newsrag.index.store: upsert, idempotency, metadata, batching, indexed URLs."""

import pytest

from newsrag.index.store import indexed_hashes, indexed_urls, upsert_chunks
from newsrag.models import Chunk

URL_A = "https://www.cbc.ca/news/story-1"
URL_B = "https://www.cbc.ca/news/story-2"


def make_chunk(
    chunk_id: str,
    url: str = URL_A,
    text: str = "some chunk text",
    chunk_index: int = 0,
    content_hash: str = "",
) -> Chunk:
    return Chunk(
        id=chunk_id,
        text=text,
        url=url,
        title="Test title",
        published="2026-12-01T10:00:00Z",
        source="www.cbc.ca",
        chunk_index=chunk_index,
        content_hash=content_hash,
    )


# --- upsert_chunks: normal case --------------------------------------------


def test_upsert_returns_count(collection) -> None:
    chunks = [make_chunk("c0", chunk_index=0), make_chunk("c1", chunk_index=1)]
    assert upsert_chunks(collection, chunks) == 2
    assert collection.count() == 2


def test_upsert_twice_is_idempotent(collection) -> None:
    chunks = [make_chunk("c0", chunk_index=0), make_chunk("c1", chunk_index=1)]
    upsert_chunks(collection, chunks)
    count_after_first = collection.count()

    assert upsert_chunks(collection, chunks) == 2
    assert collection.count() == count_after_first == 2


def test_metadata_is_stored(collection) -> None:
    chunk = make_chunk("c0", chunk_index=3)
    upsert_chunks(collection, [chunk])

    data = collection.get(ids=["c0"], include=["metadatas", "documents"])
    assert data["documents"] == [chunk.text]
    assert data["metadatas"] == [
        {
            "title": "Test title",
            "url": URL_A,
            "source": "www.cbc.ca",
            "published": "2026-12-01T10:00:00Z",
            "published_ts": 1796119200,
            "chunk_index": 3,
            "content_hash": "",
        }
    ]


def test_batch_size_one_stores_all(collection) -> None:
    chunks = [make_chunk(f"c{i}", chunk_index=i) for i in range(3)]
    assert upsert_chunks(collection, chunks, batch_size=1) == 3
    assert collection.count() == 3


def test_batch_size_larger_than_input(collection) -> None:
    chunks = [make_chunk(f"c{i}", chunk_index=i) for i in range(3)]
    assert upsert_chunks(collection, chunks, batch_size=100) == 3
    assert collection.count() == 3


# --- upsert_chunks: empty input --------------------------------------------


def test_empty_list_returns_zero(collection) -> None:
    assert upsert_chunks(collection, []) == 0
    assert collection.count() == 0


# --- upsert_chunks: duplicate input ----------------------------------------


def test_same_id_twice_in_one_call_stores_one_row(collection) -> None:
    chunks = [make_chunk("dup", text="first"), make_chunk("dup", text="second")]
    upsert_chunks(collection, chunks, batch_size=64)
    assert collection.count() == 1


# --- upsert_chunks: bad input ----------------------------------------------


def test_batch_size_zero_raises(collection) -> None:
    with pytest.raises(ValueError):
        upsert_chunks(collection, [make_chunk("c0")], batch_size=0)
    assert collection.count() == 0


def test_negative_batch_size_raises(collection) -> None:
    with pytest.raises(ValueError):
        upsert_chunks(collection, [make_chunk("c0")], batch_size=-1)
    assert collection.count() == 0


# --- indexed_urls -----------------------------------------------------------


def test_indexed_urls_returns_distinct_urls(collection) -> None:
    upsert_chunks(
        collection,
        [
            make_chunk("a0", url=URL_A, chunk_index=0),
            make_chunk("a1", url=URL_A, chunk_index=1),
            make_chunk("b0", url=URL_B, chunk_index=0),
        ],
    )
    assert indexed_urls(collection) == {URL_A, URL_B}


def test_indexed_urls_two_chunks_same_article_is_one_url(collection) -> None:
    upsert_chunks(
        collection,
        [
            make_chunk("a0", url=URL_A, chunk_index=0),
            make_chunk("a1", url=URL_A, chunk_index=1),
        ],
    )
    urls = indexed_urls(collection)
    assert urls == {URL_A}
    assert len(urls) == 1


def test_indexed_urls_empty_on_empty_collection(collection) -> None:
    assert indexed_urls(collection) == set()


# --- indexed_hashes ---------------------------------------------------------


def test_indexed_hashes_returns_hashes_of_upserted_chunks(collection) -> None:
    upsert_chunks(
        collection,
        [
            make_chunk("a0", url=URL_A, chunk_index=0, content_hash="hash-a"),
            make_chunk("a1", url=URL_A, chunk_index=1, content_hash="hash-a"),
            make_chunk("b0", url=URL_B, chunk_index=0, content_hash="hash-b"),
        ],
    )
    assert indexed_hashes(collection) == {"hash-a", "hash-b"}


def test_indexed_hashes_empty_on_empty_collection(collection) -> None:
    assert indexed_hashes(collection) == set()

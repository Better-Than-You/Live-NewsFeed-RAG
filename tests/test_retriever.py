"""Tests for newsrag.retrieve.retriever.retrieve: filters, clamping, ordering, metadata, bad input."""

from newsrag.dates import parse_published_ts
from newsrag.index.store import upsert_chunks
from newsrag.models import Chunk, RetrievedChunk
from newsrag.retrieve.retriever import retrieve

CBC = "www.cbc.ca"
BBC = "www.bbc.com"

PUB_CBC_NEW = "Sun, 06 Dec 2026 01:00:57 +0530"  # 1796499057
PUB_BBC = "2026-12-03T10:00:00Z"
PUB_CBC_OLD = "2026-11-20"
CUTOFF_TEXT = "2026-12-01T00:00:00Z"


def make_chunk(
    chunk_id: str,
    text: str,
    source: str,
    published: str,
    chunk_index: int = 0,
    url: str | None = None,
    title: str | None = None,
) -> Chunk:
    return Chunk(
        id=chunk_id,
        text=text,
        url=url if url is not None else f"https://{source}/news/{chunk_id}",
        title=title if title is not None else f"Title {chunk_id}",
        published=published,
        source=source,
        chunk_index=chunk_index,
    )


def populate(collection) -> None:
    """Insert three chunks from two sources with three different published dates."""
    upsert_chunks(
        collection,
        [
            make_chunk("cbc-new", "canadian election coverage today", CBC, PUB_CBC_NEW, 0),
            make_chunk("bbc-mid", "british weather report for the week", BBC, PUB_BBC, 1),
            make_chunk("cbc-old", "archived sports story from november", CBC, PUB_CBC_OLD, 2),
        ],
    )


def cutoff() -> int:
    return parse_published_ts(CUTOFF_TEXT)


# --- blank / empty input -> [] -----------------------------------------------


def test_empty_query_returns_empty(collection) -> None:
    populate(collection)
    assert retrieve(collection, "") == []


def test_whitespace_query_returns_empty(collection) -> None:
    populate(collection)
    assert retrieve(collection, "   \t\n") == []


def test_none_query_returns_empty(collection) -> None:
    populate(collection)
    assert retrieve(collection, None) == []  # type: ignore[arg-type]


def test_empty_collection_returns_empty(collection) -> None:
    assert retrieve(collection, "anything", k=5) == []


def test_k_zero_returns_empty(collection) -> None:
    populate(collection)
    assert retrieve(collection, "election", k=0) == []


def test_negative_k_returns_empty(collection) -> None:
    populate(collection)
    assert retrieve(collection, "election", k=-3) == []


# --- normal case, k clamping, structure ----------------------------------------


def test_returns_retrieved_chunk_objects(collection) -> None:
    populate(collection)
    hits = retrieve(collection, "election", k=3)
    assert len(hits) == 3
    assert all(isinstance(h, RetrievedChunk) for h in hits)


def test_k_larger_than_count_is_clamped(collection) -> None:
    populate(collection)
    hits = retrieve(collection, "election", k=100)
    assert len(hits) == 3
    assert len({h.id for h in hits}) == 3


def test_k_limits_result_count(collection) -> None:
    populate(collection)
    assert len(retrieve(collection, "election", k=1)) == 1


def test_results_ordered_by_score_descending(collection) -> None:
    populate(collection)
    hits = retrieve(collection, "election coverage", k=3)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_metadata_fields_are_populated(collection) -> None:
    upsert_chunks(
        collection,
        [
            make_chunk(
                "meta-1",
                "metadata check text",
                CBC,
                PUB_CBC_NEW,
                chunk_index=7,
                url="https://www.cbc.ca/news/story-7",
                title="A Story Title",
            )
        ],
    )
    (hit,) = retrieve(collection, "metadata", k=1)
    assert hit.id == "meta-1"
    assert hit.text == "metadata check text"
    assert hit.url == "https://www.cbc.ca/news/story-7"
    assert hit.title == "A Story Title"
    assert hit.published == PUB_CBC_NEW
    assert hit.source == CBC
    assert hit.chunk_index == 7
    assert isinstance(hit.score, float)


# --- source filter -------------------------------------------------------------


def test_source_filter_returns_only_that_source(collection) -> None:
    populate(collection)
    hits = retrieve(collection, "news", k=10, source=BBC)
    assert len(hits) == 1
    assert all(h.source == BBC for h in hits)
    assert hits[0].id == "bbc-mid"


def test_source_filter_with_multiple_matches(collection) -> None:
    populate(collection)
    hits = retrieve(collection, "news", k=10, source=CBC)
    assert {h.id for h in hits} == {"cbc-new", "cbc-old"}
    assert all(h.source == CBC for h in hits)


# --- since_ts filter -----------------------------------------------------------


def test_since_ts_excludes_older_chunks(collection) -> None:
    populate(collection)
    hits = retrieve(collection, "news", k=10, since_ts=cutoff())
    ids = {h.id for h in hits}
    assert "cbc-old" not in ids
    assert ids == {"cbc-new", "bbc-mid"}


def test_since_ts_in_future_returns_empty(collection) -> None:
    populate(collection)
    assert retrieve(collection, "news", k=10, since_ts=cutoff() + 10**9) == []


# --- combined and non-matching filters -----------------------------------------


def test_source_and_since_ts_combine(collection) -> None:
    populate(collection)
    hits = retrieve(collection, "news", k=10, source=CBC, since_ts=cutoff())
    assert [h.id for h in hits] == ["cbc-new"]


def test_combined_filter_matching_nothing_returns_empty(collection) -> None:
    populate(collection)
    # A cutoff after every stored date leaves no chunk that also matches the source.
    hits = retrieve(collection, "news", k=10, source=BBC, since_ts=cutoff() + 10**9)
    assert hits == []


def test_source_filter_matching_nothing_returns_empty(collection) -> None:
    populate(collection)
    assert retrieve(collection, "news", k=10, source="www.nonexistent.example") == []


def test_empty_source_string_matches_nothing(collection) -> None:
    populate(collection)
    assert retrieve(collection, "news", k=10, source="") == []


# --- duplicate input -----------------------------------------------------------


def test_duplicate_chunk_ids_are_not_returned_twice(collection) -> None:
    populate(collection)
    upsert_chunks(
        collection,
        [make_chunk("cbc-new", "canadian election coverage, revised", CBC, PUB_CBC_NEW)],
    )
    hits = retrieve(collection, "election", k=10)
    ids = [h.id for h in hits]
    assert len(ids) == len(set(ids)) == 3


def test_duplicate_ids_in_one_upsert_yield_single_hit(collection) -> None:
    upsert_chunks(
        collection,
        [
            make_chunk("dup", "first copy", CBC, PUB_CBC_NEW),
            make_chunk("dup", "second copy", CBC, PUB_CBC_NEW),
        ],
    )
    hits = retrieve(collection, "copy", k=5)
    assert [h.id for h in hits] == ["dup"]
    assert hits[0].text == "second copy"


# --- unparseable published dates -----------------------------------------------


def test_unparseable_published_excluded_by_since_ts_but_returned_without_it(collection) -> None:
    upsert_chunks(collection, [make_chunk("nodate", "undated story", CBC, "")])
    assert [h.id for h in retrieve(collection, "story", k=5)] == ["nodate"]
    assert retrieve(collection, "story", k=5, since_ts=1) == []

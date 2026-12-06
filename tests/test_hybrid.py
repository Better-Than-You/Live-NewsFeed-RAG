"""Tests for newsrag.retrieve.hybrid: tokenize, build_bm25_index, hybrid_retrieve (BM25 + RRF).

The collection fixture uses a length-based fake embedding, so vector rankings are arbitrary.
Tests that need BM25 to matter use rare keywords that appear in exactly one chunk.
"""

import pytest

from newsrag.dates import parse_published_ts
from newsrag.index.store import upsert_chunks
from newsrag.models import Chunk, RetrievedChunk
from newsrag.retrieve.hybrid import (
    BM25Index,
    _bm25_ranking,
    bm25_retrieve,
    build_bm25_index,
    hybrid_retrieve,
    tokenize,
)
from newsrag.retrieve.retriever import retrieve

CBC = "www.cbc.ca"
BBC = "www.bbc.com"

PUB_NEW = "Sun, 06 Dec 2026 01:00:57 +0530"
PUB_BBC = "2026-12-03T10:00:00Z"
PUB_OLD = "2026-11-20"
CUTOFF_TEXT = "2026-12-01T00:00:00Z"


def make_chunk(
    chunk_id: str,
    text: str,
    source: str = CBC,
    published: str = PUB_NEW,
    chunk_index: int = 0,
) -> Chunk:
    return Chunk(
        id=chunk_id,
        text=text,
        url=f"https://{source}/news/{chunk_id}",
        title=f"Title {chunk_id}",
        published=published,
        source=source,
        chunk_index=chunk_index,
    )


def cutoff() -> int:
    return parse_published_ts(CUTOFF_TEXT)


def populate_basic(collection) -> None:
    """Five chunks; the keyword 'zeppelin' appears only in 'z-airship'."""
    upsert_chunks(
        collection,
        [
            make_chunk("z-airship", "the airship zeppelin crossed the atlantic", CBC, PUB_NEW, 0),
            make_chunk("f-election", "canadian election coverage today", CBC, PUB_NEW, 1),
            make_chunk("f-weather", "british weather report for the week", BBC, PUB_BBC, 2),
            make_chunk("f-sports", "archived sports story from november", CBC, PUB_OLD, 3),
            make_chunk("f-markets", "markets rose after quarterly earnings", BBC, PUB_BBC, 4),
        ],
    )


def populate_filters(collection) -> None:
    """'zeppelin' appears in a CBC recent chunk, a BBC recent chunk and a CBC old chunk."""
    upsert_chunks(
        collection,
        [
            make_chunk("z-cbc-new", "zeppelin airship news", CBC, PUB_NEW, 0),
            make_chunk("z-bbc-new", "zeppelin museum opening", BBC, PUB_BBC, 1),
            make_chunk("z-cbc-old", "zeppelin archive from november", CBC, PUB_OLD, 2),
            make_chunk("f-election", "canadian election coverage today", CBC, PUB_NEW, 3),
            make_chunk("f-markets", "markets rose after earnings", BBC, PUB_BBC, 4),
        ],
    )


class FakeCollection:
    """Minimal stand-in for a Chroma collection whose get() returns missing/None fields."""

    def __init__(self, ids, documents, metadatas) -> None:
        self._data = {"ids": ids, "documents": documents, "metadatas": metadatas}

    def get(self, include=None):
        return self._data


# --- tokenize ------------------------------------------------------------------


def test_tokenize_lowercases() -> None:
    assert tokenize("Canadian ELECTION News") == ["canadian", "election", "news"]


def test_tokenize_keeps_numbers() -> None:
    assert tokenize("COVID 19 cases in 2026") == ["covid", "19", "cases", "2026"]


def test_tokenize_drops_stopwords() -> None:
    assert tokenize("the cat is on the mat") == ["cat", "mat"]


def test_tokenize_splits_on_punctuation() -> None:
    assert tokenize("election-day, results!(final)") == [
        "election",
        "day",
        "results",
        "final",
    ]


def test_tokenize_empty_string() -> None:
    assert tokenize("") == []


def test_tokenize_only_punctuation_and_stopwords() -> None:
    assert tokenize("... !!! the of and") == []


# --- build_bm25_index: empty collection -----------------------------------------


def test_build_index_empty_collection(collection) -> None:
    index = build_bm25_index(collection)
    assert isinstance(index, BM25Index)
    assert index.ids == []
    assert index.chunks == []
    assert index.published_ts == []
    assert index.bm25 is None


def test_build_index_collection_with_only_stopwords_has_no_bm25(collection) -> None:
    upsert_chunks(collection, [make_chunk("s1", "the and of to", CBC, PUB_NEW)])
    index = build_bm25_index(collection)
    assert index.ids == ["s1"]
    assert index.bm25 is None


def test_build_index_tolerates_missing_documents_and_metadata() -> None:
    fake = FakeCollection(ids=["a"], documents=[None], metadatas=[None])
    index = build_bm25_index(fake)
    assert index.ids == ["a"]
    assert index.chunks[0].text == ""
    assert index.chunks[0].url == ""
    assert index.chunks[0].chunk_index == 0
    assert index.published_ts == [0]
    assert index.bm25 is None


# --- build_bm25_index: populated collection -------------------------------------


def test_build_index_populated_aligned_lists(collection) -> None:
    populate_basic(collection)
    index = build_bm25_index(collection)
    assert index.bm25 is not None
    assert index.bm25.corpus_size == 5
    assert len(index.ids) == len(index.chunks) == len(index.published_ts) == 5
    assert [c.id for c in index.chunks] == index.ids
    assert set(index.ids) == {
        "z-airship",
        "f-election",
        "f-weather",
        "f-sports",
        "f-markets",
    }


def test_build_index_published_ts_matches_chunk_dates(collection) -> None:
    populate_basic(collection)
    index = build_bm25_index(collection)
    expected = {
        "z-airship": parse_published_ts(PUB_NEW),
        "f-weather": parse_published_ts(PUB_BBC),
        "f-sports": parse_published_ts(PUB_OLD),
    }
    by_id = dict(zip(index.ids, index.published_ts))
    for chunk_id, ts in expected.items():
        assert by_id[chunk_id] == ts
        assert ts > 0


def test_build_index_copies_chunk_metadata(collection) -> None:
    upsert_chunks(
        collection,
        [
            Chunk(
                id="meta-1",
                text="metadata copy check",
                url="https://www.cbc.ca/news/story-9",
                title="A Story Title",
                published=PUB_NEW,
                source=CBC,
                chunk_index=7,
            )
        ],
    )
    index = build_bm25_index(collection)
    (chunk,) = index.chunks
    assert isinstance(chunk, RetrievedChunk)
    assert chunk.id == "meta-1"
    assert chunk.text == "metadata copy check"
    assert chunk.url == "https://www.cbc.ca/news/story-9"
    assert chunk.title == "A Story Title"
    assert chunk.published == PUB_NEW
    assert chunk.source == CBC
    assert chunk.chunk_index == 7
    assert chunk.score == 0.0  # placeholder until a query scores it


# --- hybrid_retrieve: blank / empty / bad input -> [] ---------------------------


@pytest.mark.parametrize("query", ["", "   \t\n", None])
def test_blank_query_returns_empty(collection, query) -> None:
    populate_basic(collection)
    index = build_bm25_index(collection)
    assert hybrid_retrieve(collection, index, query) == []  # type: ignore[arg-type]


def test_empty_collection_returns_empty(collection) -> None:
    index = build_bm25_index(collection)
    assert hybrid_retrieve(collection, index, "zeppelin", k=5) == []


@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_k_returns_empty(collection, k) -> None:
    populate_basic(collection)
    index = build_bm25_index(collection)
    assert hybrid_retrieve(collection, index, "zeppelin", k=k) == []


def test_stopword_only_query_does_not_crash_and_respects_k(collection) -> None:
    populate_basic(collection)
    index = build_bm25_index(collection)
    hits = hybrid_retrieve(collection, index, "the of and", k=2)
    assert len(hits) <= 2
    assert len({h.id for h in hits}) == len(hits)


# --- hybrid_retrieve: BM25 contribution and normal behaviour --------------------


def test_rare_keyword_chunk_ranks_first(collection) -> None:
    populate_basic(collection)
    index = build_bm25_index(collection)
    hits = hybrid_retrieve(collection, index, "zeppelin", k=5)
    assert hits[0].id == "z-airship"


def test_k_limits_results(collection) -> None:
    populate_basic(collection)
    index = build_bm25_index(collection)
    assert len(hybrid_retrieve(collection, index, "zeppelin", k=2)) == 2


def test_k_larger_than_corpus_returns_all_unique(collection) -> None:
    populate_basic(collection)
    index = build_bm25_index(collection)
    hits = hybrid_retrieve(collection, index, "zeppelin", k=50)
    assert len(hits) == 5
    assert {h.id for h in hits} == set(index.ids)


def test_results_sorted_by_fused_score_desc_and_positive(collection) -> None:
    populate_basic(collection)
    index = build_bm25_index(collection)
    hits = hybrid_retrieve(collection, index, "election coverage zeppelin", k=5)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(s > 0 for s in scores)


def test_returned_objects_are_retrieved_chunks_with_metadata(collection) -> None:
    populate_basic(collection)
    index = build_bm25_index(collection)
    (top,) = hybrid_retrieve(collection, index, "zeppelin", k=1)
    assert isinstance(top, RetrievedChunk)
    assert top.id == "z-airship"
    assert top.text == "the airship zeppelin crossed the atlantic"
    assert top.source == CBC
    assert top.chunk_index == 0


def test_keyword_matching_nothing_still_returns_vector_results(collection) -> None:
    populate_basic(collection)
    index = build_bm25_index(collection)
    hits = hybrid_retrieve(collection, index, "xylophone", k=3)
    assert len(hits) == 3
    assert len({h.id for h in hits}) == 3
    assert all(h.score > 0 for h in hits)


def test_no_duplicate_chunk_ids_in_output(collection) -> None:
    populate_basic(collection)
    index = build_bm25_index(collection)
    # Query terms hit both the vector side (any text) and BM25 (matching chunks).
    hits = hybrid_retrieve(collection, index, "zeppelin election weather markets", k=10)
    ids = [h.id for h in hits]
    assert len(ids) == len(set(ids))


# --- hybrid_retrieve: source and since_ts filters apply to BM25 too -------------


def test_source_filter_excludes_other_source_keyword_match(collection) -> None:
    populate_filters(collection)
    index = build_bm25_index(collection)
    hits = hybrid_retrieve(collection, index, "zeppelin", k=10, source=CBC)
    ids = {h.id for h in hits}
    assert "z-bbc-new" not in ids
    assert all(h.source == CBC for h in hits)
    # z-cbc-new and z-cbc-old tie on BM25 (same length and term frequency), so only
    # check that they occupy the top two slots, not their relative order.
    assert {h.id for h in hits[:2]} == {"z-cbc-new", "z-cbc-old"}


def test_since_ts_filter_excludes_older_keyword_match(collection) -> None:
    populate_filters(collection)
    index = build_bm25_index(collection)
    hits = hybrid_retrieve(collection, index, "zeppelin", k=10, since_ts=cutoff())
    ids = {h.id for h in hits}
    assert "z-cbc-old" not in ids
    assert {"z-cbc-new", "z-bbc-new"} <= ids


def test_bm25_side_applies_source_filter_independently(collection) -> None:
    """The BM25 ranking itself must drop other-source matches (vector side is filtered too)."""
    populate_filters(collection)
    index = build_bm25_index(collection)
    ranked = _bm25_ranking(index, "zeppelin", source=CBC, since_ts=None, n_candidates=10)
    assert {c.id for c, _ in ranked} == {"z-cbc-new", "z-cbc-old"}


def test_bm25_side_applies_since_ts_filter_independently(collection) -> None:
    populate_filters(collection)
    index = build_bm25_index(collection)
    ranked = _bm25_ranking(index, "zeppelin", source=None, since_ts=cutoff(), n_candidates=10)
    assert {c.id for c, _ in ranked} == {"z-cbc-new", "z-bbc-new"}


def test_source_and_since_filters_combined_on_keyword(collection) -> None:
    populate_filters(collection)
    index = build_bm25_index(collection)
    hits = hybrid_retrieve(collection, index, "zeppelin", k=10, source=CBC, since_ts=cutoff())
    ids = {h.id for h in hits}
    assert "z-cbc-old" not in ids
    assert "z-bbc-new" not in ids
    assert hits[0].id == "z-cbc-new"


def test_bm25_ranking_empty_when_filters_match_nothing(collection) -> None:
    populate_filters(collection)
    index = build_bm25_index(collection)
    assert (
        _bm25_ranking(index, "zeppelin", source="www.nonexistent.example", since_ts=None, n_candidates=10)
        == []
    )


# --- RRF math ------------------------------------------------------------------


def _rrf_corpus(collection) -> None:
    """'zeppelin' is the only chunk containing the term AND its text equals the query,
    so it is rank 1 in both the vector list (distance ~0) and the BM25 list."""
    upsert_chunks(
        collection,
        [
            make_chunk("exact", "zeppelin", CBC, PUB_NEW, 0),
            make_chunk("other-a", "markets rose after quarterly earnings", BBC, PUB_BBC, 1),
            make_chunk("other-b", "british weather report for the week", BBC, PUB_BBC, 2),
            make_chunk("other-c", "canadian election coverage today", CBC, PUB_NEW, 3),
        ],
    )


def test_chunk_ranked_first_in_both_lists_scores_two_over_k_plus_one(collection) -> None:
    _rrf_corpus(collection)
    index = build_bm25_index(collection)
    (top, *_) = hybrid_retrieve(collection, index, "zeppelin", k=4, rrf_k=60)
    assert top.id == "exact"
    assert top.score == pytest.approx(2 / 61)


def test_rrf_k_parameter_changes_score(collection) -> None:
    _rrf_corpus(collection)
    index = build_bm25_index(collection)
    (top, *_) = hybrid_retrieve(collection, index, "zeppelin", k=4, rrf_k=10)
    assert top.score == pytest.approx(2 / 11)


def test_chunk_in_both_lists_outscores_chunks_in_one_list(collection) -> None:
    _rrf_corpus(collection)
    index = build_bm25_index(collection)
    hits = hybrid_retrieve(collection, index, "zeppelin", k=4, rrf_k=60)
    # Every other chunk is in only the vector list, at rank >= 2, so its score is <= 1/62.
    assert hits[0].id == "exact"
    assert all(h.score < hits[0].score for h in hits[1:])


def test_vector_only_scores_follow_reciprocal_rank(collection) -> None:
    """With no BM25 match, fused score for each chunk is exactly 1 / (rrf_k + vector rank)."""
    _rrf_corpus(collection)
    index = build_bm25_index(collection)
    vector_order = [h.id for h in retrieve(collection, "xylophone", k=4)]
    hits = hybrid_retrieve(collection, index, "xylophone", k=4, rrf_k=60)
    assert [h.id for h in hits] == vector_order
    for rank, hit in enumerate(hits, start=1):
        assert hit.score == pytest.approx(1 / (60 + rank))


def test_tokenize_keeps_accented_letters() -> None:
    assert tokenize("Montréal café") == ["montréal", "café"]


# --- bm25_retrieve: keyword-only retrieval -------------------------------------


def test_bm25_retrieve_rare_keyword_chunk_ranks_first(collection) -> None:
    populate_basic(collection)
    index = build_bm25_index(collection)
    hits = bm25_retrieve(index, "zeppelin", k=5)
    assert [h.id for h in hits] == ["z-airship"]


def test_bm25_retrieve_scores_positive_floats_descending(collection) -> None:
    populate_filters(collection)
    index = build_bm25_index(collection)
    hits = bm25_retrieve(index, "zeppelin museum archive", k=10)
    assert len(hits) >= 2
    scores = [h.score for h in hits]
    assert all(isinstance(s, float) and s > 0 for s in scores)
    assert scores == sorted(scores, reverse=True)


def test_bm25_retrieve_respects_k(collection) -> None:
    populate_filters(collection)
    index = build_bm25_index(collection)
    hits = bm25_retrieve(index, "zeppelin", k=2)
    assert len(hits) == 2
    assert all(h.id.startswith("z-") for h in hits)


def test_bm25_retrieve_source_filter(collection) -> None:
    populate_filters(collection)
    index = build_bm25_index(collection)
    hits = bm25_retrieve(index, "zeppelin", k=10, source=CBC)
    assert {h.id for h in hits} == {"z-cbc-new", "z-cbc-old"}
    assert all(h.source == CBC for h in hits)


def test_bm25_retrieve_since_ts_filter(collection) -> None:
    populate_filters(collection)
    index = build_bm25_index(collection)
    hits = bm25_retrieve(index, "zeppelin", k=10, since_ts=cutoff())
    assert {h.id for h in hits} == {"z-cbc-new", "z-bbc-new"}


@pytest.mark.parametrize("query", ["", "   \t\n", None])
def test_bm25_retrieve_blank_query_returns_empty(collection, query) -> None:
    populate_basic(collection)
    index = build_bm25_index(collection)
    assert bm25_retrieve(index, query, k=5) == []  # type: ignore[arg-type]


def test_bm25_retrieve_k_zero_returns_empty(collection) -> None:
    populate_basic(collection)
    index = build_bm25_index(collection)
    assert bm25_retrieve(index, "zeppelin", k=0) == []


def test_bm25_retrieve_zero_score_chunks_not_returned(collection) -> None:
    populate_basic(collection)
    index = build_bm25_index(collection)
    # No chunk contains 'xylophone', so nothing scores above zero
    assert bm25_retrieve(index, "xylophone", k=5) == []
    # Only one chunk contains 'zeppelin'; the other four score zero and must be dropped
    assert [h.id for h in bm25_retrieve(index, "zeppelin", k=50)] == ["z-airship"]

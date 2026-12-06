"""Tests for newsrag.retrieve.search: strategy dispatch, guard clauses, BM25 index cache.

No real cross-encoder or sentence-transformer is loaded: the conftest fake embedding is used
for Chroma, and a fake rerank model object stands in for the cross-encoder.
"""

import importlib

import pytest

from newsrag.dates import parse_published_ts
from newsrag.index.store import get_collection, upsert_chunks
from newsrag.models import Chunk, RetrievedChunk
from newsrag.retrieve.retriever import retrieve

search_module = importlib.import_module("newsrag.retrieve.search")
search = search_module.search
get_bm25_index = search_module.get_bm25_index

CBC = "www.cbc.ca"
BBC = "www.bbc.com"
NEW_TS = "2026-12-05T10:00:00Z"
OLD_TS = "2026-11-01T00:00:00Z"


class SentinelCollection:
    """Fails loudly if any retrieval code touches it; used for guard-clause tests."""

    def __getattr__(self, name: str):
        raise AssertionError(f"collection must not be touched (accessed {name!r})")


class FakeReranker:
    """Stand-in for a CrossEncoder: predict(pairs) returns one score per (query, text) pair."""

    def __init__(self, scores_by_text: dict[str, float], default: float = 0.0) -> None:
        self.scores_by_text = scores_by_text
        self.default = default
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs):  # noqa: ANN001 - mirrors the CrossEncoder signature
        self.calls.append(list(pairs))
        return [self.scores_by_text.get(text, self.default) for _, text in pairs]


@pytest.fixture(autouse=True)
def clear_bm25_cache():
    """Each test starts with an empty BM25 cache so cache state never leaks between tests."""
    search_module._bm25_cache.clear()
    yield
    search_module._bm25_cache.clear()


def make_chunk(
    chunk_id: str,
    text: str,
    source: str = CBC,
    published: str = NEW_TS,
    url: str | None = None,
) -> Chunk:
    """Build a Chunk with predictable metadata; the URL defaults to one derived from the id."""
    return Chunk(
        id=chunk_id,
        text=text,
        url=url or f"https://{source}/news/{chunk_id}",
        title=f"Title {chunk_id}",
        published=published,
        source=source,
        chunk_index=0,
    )


def populate(collection) -> None:
    """Three chunks sharing query terms: two recent CBC/BBC, one old CBC."""
    upsert_chunks(
        collection,
        [
            make_chunk("cbc-new", "election storm update from the coast", CBC, NEW_TS),
            make_chunk("bbc-new", "election storm report from the capital", BBC, NEW_TS),
            make_chunk("cbc-old", "election storm archive from last year", CBC, OLD_TS),
        ],
    )


def ids_of(chunks: list[RetrievedChunk]) -> list[str]:
    return [c.id for c in chunks]


# --- unknown strategy ----------------------------------------------------------


def test_unknown_strategy_raises_value_error(collection) -> None:
    populate(collection)
    with pytest.raises(ValueError, match="unknown strategy"):
        search(collection, "election", strategy="bm25_only")


def test_unknown_strategy_raises_even_with_blank_query() -> None:
    # Strategy is validated before the query, and the sentinel proves nothing is touched
    with pytest.raises(ValueError):
        search(SentinelCollection(), "   ", strategy="nope")


def test_empty_strategy_string_raises_value_error(collection) -> None:
    with pytest.raises(ValueError):
        search(collection, "election", strategy="")


# --- guard clauses: blank query and k < 1 return [] without touching the collection ---


@pytest.mark.parametrize("strategy", ["vector", "bm25", "hybrid", "hybrid_rerank"])
@pytest.mark.parametrize("query", ["", "   ", "\t\n"])
def test_blank_query_returns_empty_without_touching_collection(strategy: str, query: str) -> None:
    assert search(SentinelCollection(), query, strategy=strategy, rerank_model=FakeReranker({})) == []


@pytest.mark.parametrize("strategy", ["vector", "bm25", "hybrid", "hybrid_rerank"])
@pytest.mark.parametrize("k", [0, -1, -100])
def test_k_below_one_returns_empty_without_touching_collection(strategy: str, k: int) -> None:
    assert (
        search(SentinelCollection(), "election", k=k, strategy=strategy, rerank_model=FakeReranker({}))
        == []
    )


# --- empty collection ----------------------------------------------------------


@pytest.mark.parametrize("strategy", ["vector", "bm25", "hybrid", "hybrid_rerank"])
def test_empty_collection_returns_empty_list(collection, strategy: str) -> None:
    assert search(collection, "election", strategy=strategy, rerank_model=FakeReranker({})) == []


# --- vector strategy -----------------------------------------------------------


def test_vector_strategy_matches_retriever_ids(collection) -> None:
    populate(collection)
    via_search = search(collection, "election storm", k=3, strategy="vector")
    via_retriever = retrieve(collection, "election storm", k=3)
    assert ids_of(via_search) == ids_of(via_retriever)
    assert len(via_search) == 3


def test_vector_strategy_respects_k(collection) -> None:
    populate(collection)
    assert len(search(collection, "election storm", k=1, strategy="vector")) == 1


def test_vector_strategy_source_filter(collection) -> None:
    populate(collection)
    hits = search(collection, "election storm", k=10, source=BBC, strategy="vector")
    assert ids_of(hits) == ["bbc-new"]


# --- bm25 strategy -------------------------------------------------------------


def test_bm25_strategy_keyword_match_ranks_first(collection) -> None:
    populate(collection)
    upsert_chunks(collection, [make_chunk("zep", "zeppelin crossed the sky", CBC, NEW_TS)])
    hits = search(collection, "zeppelin", k=3, strategy="bm25")
    assert ids_of(hits) == ["zep"]
    assert all(isinstance(h, RetrievedChunk) for h in hits)
    assert hits[0].score > 0


def test_bm25_strategy_does_not_call_vector_retriever(collection, monkeypatch) -> None:
    populate(collection)

    def _fail(*args, **kwargs):
        raise AssertionError("bm25 strategy must not call the vector retriever")

    monkeypatch.setattr(search_module, "retrieve", _fail)
    # "capital" appears in one chunk only; "storm" is in every chunk and would score <= 0
    hits = search(collection, "capital", k=3, strategy="bm25")
    assert ids_of(hits) == ["bbc-new"]


def test_bm25_strategy_is_registered() -> None:
    assert "bm25" in search_module.STRATEGIES


# --- hybrid strategy -----------------------------------------------------------


def test_hybrid_returns_retrieved_chunks(collection) -> None:
    populate(collection)
    hits = search(collection, "election storm", k=3, strategy="hybrid")
    assert hits
    assert all(isinstance(h, RetrievedChunk) for h in hits)
    assert {h.id for h in hits} == {"cbc-new", "bbc-new", "cbc-old"}


def test_hybrid_respects_k(collection) -> None:
    populate(collection)
    assert len(search(collection, "election storm", k=2, strategy="hybrid")) == 2


def test_hybrid_never_calls_reranker(collection) -> None:
    # hybrid must never call the reranker; a fake that fails on use proves it
    class ExplodingReranker:
        def predict(self, pairs):  # noqa: ANN001
            raise AssertionError("hybrid must not rerank")

    populate(collection)
    hits = search(collection, "election storm", k=2, strategy="hybrid", rerank_model=ExplodingReranker())
    assert len(hits) == 2


def test_hybrid_source_filter(collection) -> None:
    populate(collection)
    hits = search(collection, "election storm", k=10, source=CBC, strategy="hybrid")
    assert hits
    assert all(h.source == CBC for h in hits)
    assert {h.id for h in hits} == {"cbc-new", "cbc-old"}


def test_hybrid_since_ts_filter(collection) -> None:
    populate(collection)
    since = parse_published_ts("2026-12-01T00:00:00Z")
    hits = search(collection, "election storm", k=10, since_ts=since, strategy="hybrid")
    assert {h.id for h in hits} == {"cbc-new", "bbc-new"}


def test_hybrid_source_and_since_ts_combined(collection) -> None:
    populate(collection)
    since = parse_published_ts("2026-12-01T00:00:00Z")
    hits = search(
        collection, "election storm", k=10, source=CBC, since_ts=since, strategy="hybrid"
    )
    assert ids_of(hits) == ["cbc-new"]


def test_hybrid_filter_matching_nothing_returns_empty(collection) -> None:
    populate(collection)
    assert search(collection, "election", k=5, source="www.nowhere.example", strategy="hybrid") == []


def test_hybrid_no_keyword_match_still_returns_vector_hits(collection) -> None:
    # The query shares no tokens with the corpus, so BM25 contributes nothing;
    # the vector side still returns hits.
    populate(collection)
    hits = search(collection, "zzzz qqqq", k=3, strategy="hybrid")
    assert len(hits) == 3


def test_duplicate_upsert_yields_single_hit(collection) -> None:
    chunk = make_chunk("dup", "election storm duplicate body")
    upsert_chunks(collection, [chunk, chunk])
    upsert_chunks(collection, [chunk])  # re-ingest of the same chunk id
    assert collection.count() == 1
    hits = search(collection, "election storm", k=5, strategy="hybrid")
    assert ids_of(hits) == ["dup"]


# --- hybrid_rerank strategy ----------------------------------------------------


def populate_four(collection) -> None:
    upsert_chunks(
        collection,
        [
            make_chunk("alpha", "storm alpha report"),
            make_chunk("beta", "storm beta report"),
            make_chunk("gamma", "storm gamma report"),
            make_chunk("delta", "storm delta report"),
        ],
    )


def test_rerank_reorders_by_fake_scores_and_truncates_to_k(collection) -> None:
    populate_four(collection)
    reranker = FakeReranker(
        {"storm alpha report": 0.2, "storm beta report": 0.9, "storm gamma report": 0.5, "storm delta report": 0.7}
    )
    hits = search(collection, "storm report", k=2, strategy="hybrid_rerank", rerank_model=reranker)
    assert len(hits) == 2
    assert ids_of(hits) == ["beta", "delta"]


def test_rerank_replaces_scores_with_cross_encoder_scores(collection) -> None:
    populate_four(collection)
    reranker = FakeReranker(
        {"storm alpha report": 0.2, "storm beta report": 0.9, "storm gamma report": 0.5, "storm delta report": 0.7}
    )
    hits = search(collection, "storm report", k=2, strategy="hybrid_rerank", rerank_model=reranker)
    assert [h.score for h in hits] == pytest.approx([0.9, 0.7])


def test_rerank_passes_query_text_pairs_to_model(collection) -> None:
    populate_four(collection)
    reranker = FakeReranker({}, default=1.0)
    search(collection, "storm report", k=2, strategy="hybrid_rerank", rerank_model=reranker)
    assert len(reranker.calls) == 1
    pairs = reranker.calls[0]
    assert all(query == "storm report" for query, _ in pairs)
    assert {text for _, text in pairs} == {
        "storm alpha report",
        "storm beta report",
        "storm gamma report",
        "storm delta report",
    }


def test_rerank_k_larger_than_candidates_returns_all(collection) -> None:
    populate_four(collection)
    reranker = FakeReranker({}, default=0.5)
    hits = search(collection, "storm report", k=10, strategy="hybrid_rerank", rerank_model=reranker)
    assert len(hits) == 4


def test_rerank_source_filter_limits_candidates(collection) -> None:
    populate(collection)  # cbc-new, bbc-new, cbc-old
    reranker = FakeReranker({}, default=0.5)
    hits = search(
        collection, "election storm", k=5, source=BBC, strategy="hybrid_rerank", rerank_model=reranker
    )
    assert ids_of(hits) == ["bbc-new"]


def test_rerank_default_strategy_is_hybrid_rerank(collection) -> None:
    # Default strategy must be hybrid_rerank; the fake model proves the rerank step ran
    populate_four(collection)
    reranker = FakeReranker({"storm delta report": 5.0}, default=0.0)
    hits = search(collection, "storm report", k=1, rerank_model=reranker)
    assert ids_of(hits) == ["delta"]


# --- get_bm25_index cache ------------------------------------------------------


def test_bm25_index_reused_on_repeated_calls(collection) -> None:
    populate(collection)
    first = get_bm25_index(collection)
    second = get_bm25_index(collection)
    assert first is second


def test_bm25_index_rebuilt_after_count_changes(collection) -> None:
    populate(collection)
    before = get_bm25_index(collection)
    upsert_chunks(collection, [make_chunk("extra", "brand new election storm item")])
    after = get_bm25_index(collection)
    assert after is not before
    assert "extra" in after.ids
    assert "extra" not in before.ids


def test_bm25_index_contains_all_chunks(collection) -> None:
    populate(collection)
    index = get_bm25_index(collection)
    assert sorted(index.ids) == ["bbc-new", "cbc-new", "cbc-old"]


def test_bm25_index_empty_collection_has_no_bm25(collection) -> None:
    index = get_bm25_index(collection)
    assert index.ids == []
    assert index.bm25 is None


def test_bm25_cache_does_not_share_index_between_same_named_collections(
    tmp_path, fake_embedding
) -> None:
    """Two collections with the same name and the same chunk count must get separate indexes."""
    coll_a = get_collection(str(tmp_path / "db_a"), "news_feed", embedding_fn=fake_embedding)
    coll_b = get_collection(str(tmp_path / "db_b"), "news_feed", embedding_fn=fake_embedding)
    upsert_chunks(coll_a, [make_chunk("a1", "alpha topic text"), make_chunk("a2", "alpha other text")])
    upsert_chunks(coll_b, [make_chunk("b1", "beta topic text"), make_chunk("b2", "beta other text")])
    assert coll_a.name == coll_b.name
    assert coll_a.count() == coll_b.count() == 2

    index_a = get_bm25_index(coll_a)
    index_b = get_bm25_index(coll_b)

    assert index_a is not index_b
    assert sorted(index_a.ids) == ["a1", "a2"]
    assert sorted(index_b.ids) == ["b1", "b2"]


def test_bm25_cache_keeps_both_same_named_collections_correct(tmp_path, fake_embedding) -> None:
    """Interleaved calls on two same-shaped collections must each return their own chunks."""
    coll_a = get_collection(str(tmp_path / "db_a"), "news_feed", embedding_fn=fake_embedding)
    coll_b = get_collection(str(tmp_path / "db_b"), "news_feed", embedding_fn=fake_embedding)
    upsert_chunks(coll_a, [make_chunk("a1", "alpha topic text"), make_chunk("a2", "alpha other text")])
    upsert_chunks(coll_b, [make_chunk("b1", "beta topic text"), make_chunk("b2", "beta other text")])

    get_bm25_index(coll_a)
    get_bm25_index(coll_b)
    hits_a = search(coll_a, "alpha topic", k=2, strategy="hybrid")
    hits_b = search(coll_b, "beta topic", k=2, strategy="hybrid")

    assert {h.id for h in hits_a} == {"a1", "a2"}
    assert {h.id for h in hits_b} == {"b1", "b2"}


@pytest.mark.xfail(
    strict=True,
    reason="source bug: _bm25_cache key is (collection id, count); re-upserting a chunk id with "
    "changed text keeps the count, so the stale BM25 index is reused",
)
def test_bm25_index_reflects_text_updated_without_count_change(collection) -> None:
    upsert_chunks(collection, [make_chunk("x", "alpha pineapple text")])
    get_bm25_index(collection)  # warm the cache
    upsert_chunks(collection, [make_chunk("x", "completely different zebra words")])
    # Check the cached BM25 index directly: hybrid's vector side would mask the stale text
    index = get_bm25_index(collection)
    assert [c.text for c in index.chunks] == ["completely different zebra words"]

"""Strategy-based entry point over the retrievers: vector, bm25, hybrid, or hybrid plus rerank."""

from typing import Any

from newsrag.models import RetrievedChunk
from newsrag.retrieve.hybrid import (
    BM25Index,
    bm25_retrieve,
    build_bm25_index,
    hybrid_retrieve,
)
from newsrag.retrieve.rerank import rerank
from newsrag.retrieve.retriever import retrieve

STRATEGIES: tuple[str, ...] = ("vector", "bm25", "hybrid", "hybrid_rerank")
RERANK_CANDIDATES = 50  # candidates handed to the cross-encoder before it picks the top k

# Keyed by (collection id, chunk count): the id is unique per Chroma collection, and a new
# chunk count (after ingestion) invalidates the index automatically
_bm25_cache: dict[tuple[str, int], BM25Index] = {}


def get_bm25_index(collection: Any) -> BM25Index:
    """Return a cached BM25 index for the collection, rebuilding when its chunk count changes."""
    name = str(collection.id)
    key = (name, collection.count())
    cached = _bm25_cache.get(key)
    if cached is not None:
        return cached
    # Drop stale entries for this collection so the cache holds one index per collection
    for old_key in [k for k in _bm25_cache if k[0] == name]:
        del _bm25_cache[old_key]
    index = build_bm25_index(collection)
    _bm25_cache[key] = index
    return index


def search(
    collection: Any,
    query: str,
    k: int = 5,
    source: str | None = None,
    since_ts: int | None = None,
    strategy: str = "hybrid_rerank",
    rerank_model: Any = None,
) -> list[RetrievedChunk]:
    """Return up to k chunks for query using the named retrieval strategy, best first."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy}; choose from {STRATEGIES}")
    if not query or not query.strip() or k < 1:
        return []

    if strategy == "vector":
        return retrieve(collection, query, k=k, source=source, since_ts=since_ts)

    index = get_bm25_index(collection)
    if strategy == "bm25":
        return bm25_retrieve(index, query, k=k, source=source, since_ts=since_ts)
    if strategy == "hybrid":
        return hybrid_retrieve(collection, index, query, k=k, source=source, since_ts=since_ts)

    # hybrid_rerank: fuse a wide candidate pool, then let the cross-encoder pick the top k
    candidates = hybrid_retrieve(
        collection,
        index,
        query,
        k=max(k, RERANK_CANDIDATES),
        source=source,
        since_ts=since_ts,
    )
    return rerank(query, candidates, top_n=k, model=rerank_model)

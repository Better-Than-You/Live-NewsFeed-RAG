"""Cross-encoder reranking: reorder retrieved chunks by query-passage relevance."""

from dataclasses import replace
from functools import lru_cache
from typing import Any

from newsrag.models import RetrievedChunk

DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=None)
def _load_cross_encoder(model_name: str) -> Any:
    """Load a sentence-transformers CrossEncoder once per model name."""
    # Imported here so importing this module stays cheap
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def get_cross_encoder(model_name: str | None = None) -> Any:
    """Return the cached CrossEncoder; None and the default name share one cache entry."""
    return _load_cross_encoder(model_name or DEFAULT_RERANK_MODEL)


get_cross_encoder.cache_clear = _load_cross_encoder.cache_clear  # type: ignore[attr-defined]


def rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_n: int | None = None,
    model: Any = None,
) -> list[RetrievedChunk]:
    """Score each (query, chunk text) pair with a cross-encoder and return chunks best first.

    A cross-encoder reads query and passage together, so it is more accurate than
    comparing embeddings but slower; apply it only to the top candidates.
    """
    if not chunks or not query or not query.strip():
        return list(chunks)

    if model is None:
        model = get_cross_encoder()

    raw_scores = model.predict([(query, c.text) for c in chunks])
    scores = [float(s) for s in raw_scores]

    # Sort by score descending; Python's sort is stable, so ties keep original order
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    reranked = [replace(chunks[i], score=scores[i]) for i in order]

    if top_n is not None:
        reranked = reranked[:top_n]
    return reranked

"""Hybrid retrieval: keyword-only BM25 search, plus vector and BM25 fused with Reciprocal Rank Fusion."""

import re
from dataclasses import dataclass, replace
from typing import Any

from rank_bm25 import BM25Okapi

from newsrag.models import RetrievedChunk
from newsrag.retrieve.retriever import retrieve

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "of", "to", "in", "and", "is", "was", "for", "on", "with",
        "that", "this", "it", "as", "at", "by", "from", "be", "are", "were", "has",
        "have", "had", "who", "what", "when", "where", "why", "how", "did", "does", "do",
    }
)  # fmt: skip


@dataclass
class BM25Index:
    """In-memory keyword index over all stored chunks; bm25 is None when nothing is indexed."""

    ids: list[str]
    chunks: list[RetrievedChunk]  # score is a 0.0 placeholder
    published_ts: list[int]  # parallel to chunks; 0 when unknown
    bm25: BM25Okapi | None


def tokenize(text: str) -> list[str]:
    """Lowercase, split into alphanumeric tokens (numbers kept), and drop stopwords."""
    return [t for t in re.findall(r"[^\W_]+", text.lower()) if t not in _STOPWORDS]


def build_bm25_index(collection: Any) -> BM25Index:
    """Load every chunk from the Chroma collection and build a BM25 index over the texts."""
    data = collection.get(include=["documents", "metadatas"])
    ids = list(data.get("ids") or [])
    docs = list(data.get("documents") or [])
    metas = list(data.get("metadatas") or [])

    chunks: list[RetrievedChunk] = []
    published_ts: list[int] = []
    for chunk_id, doc, meta in zip(ids, docs, metas):
        meta = meta or {}
        chunks.append(
            RetrievedChunk(
                id=chunk_id,
                text=doc or "",
                url=str(meta.get("url", "")),
                title=str(meta.get("title", "")),
                published=str(meta.get("published", "")),
                source=str(meta.get("source", "")),
                chunk_index=int(meta.get("chunk_index", 0)),
                score=0.0,
            )
        )
        published_ts.append(int(meta.get("published_ts", 0) or 0))

    tokenized = [tokenize(c.text) for c in chunks]
    # BM25Okapi cannot be built on an empty corpus or a corpus with no tokens
    bm25 = BM25Okapi(tokenized) if any(tokenized) else None
    return BM25Index(
        ids=[c.id for c in chunks],
        chunks=chunks,
        published_ts=published_ts,
        bm25=bm25,
    )


def _bm25_ranking(
    index: BM25Index,
    query: str,
    source: str | None,
    since_ts: int | None,
    n_candidates: int,
) -> list[tuple[RetrievedChunk, float]]:
    """Return up to n_candidates (chunk, bm25 score) pairs with score > 0, best first, after filters."""
    tokens = tokenize(query)
    if index.bm25 is None or not tokens:
        return []
    scores = index.bm25.get_scores(tokens)
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    ranked: list[tuple[RetrievedChunk, float]] = []
    for i in order:
        if scores[i] <= 0:
            break  # scores are sorted descending, so the rest are zero too
        chunk = index.chunks[i]
        if source is not None and chunk.source != source:
            continue
        if since_ts is not None and index.published_ts[i] < since_ts:
            continue
        ranked.append((chunk, float(scores[i])))
        if len(ranked) >= n_candidates:
            break
    return ranked


def bm25_retrieve(
    index: BM25Index,
    query: str,
    k: int = 5,
    source: str | None = None,
    since_ts: int | None = None,
) -> list[RetrievedChunk]:
    """Return the top k chunks by BM25 score alone (keyword search), best first, after filters."""
    if not query or not query.strip() or k < 1:
        return []
    return [
        replace(chunk, score=score)
        for chunk, score in _bm25_ranking(index, query, source, since_ts, n_candidates=k)
    ]


def hybrid_retrieve(
    collection: Any,
    index: BM25Index,
    query: str,
    k: int = 5,
    source: str | None = None,
    since_ts: int | None = None,
    n_candidates: int = 50,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Return the top k chunks by Reciprocal Rank Fusion of vector and BM25 rankings."""
    if not query or not query.strip() or k < 1:
        return []

    vector_hits = retrieve(
        collection, query, k=n_candidates, source=source, since_ts=since_ts
    )
    bm25_hits = [c for c, _ in _bm25_ranking(index, query, source, since_ts, n_candidates)]

    # RRF: each list adds 1 / (rrf_k + rank) per chunk, rank starting at 1.
    # Chunks ranked high by both lists accumulate the most score.
    fused: dict[str, float] = {}
    vector_rank: dict[str, int] = {}
    bm25_rank: dict[str, int] = {}
    by_id: dict[str, RetrievedChunk] = {}

    for rank, hit in enumerate(vector_hits, start=1):
        vector_rank[hit.id] = rank
        fused[hit.id] = fused.get(hit.id, 0.0) + 1.0 / (rrf_k + rank)
        by_id[hit.id] = hit  # vector object wins when both lists have the chunk

    for rank, hit in enumerate(bm25_hits, start=1):
        bm25_rank[hit.id] = rank
        fused[hit.id] = fused.get(hit.id, 0.0) + 1.0 / (rrf_k + rank)
        by_id.setdefault(hit.id, hit)

    # Sort by fused score; ties go to the better vector rank, then the better BM25 rank
    ordered = sorted(
        fused,
        key=lambda cid: (
            -fused[cid],
            vector_rank.get(cid, float("inf")),
            bm25_rank.get(cid, float("inf")),
        ),
    )
    return [replace(by_id[cid], score=fused[cid]) for cid in ordered[:k]]

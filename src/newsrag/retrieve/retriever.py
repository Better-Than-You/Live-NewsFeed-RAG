"""Query a Chroma collection and map hits to RetrievedChunk objects."""

from typing import Any

from newsrag.models import RetrievedChunk


def _build_where(source: str | None, since_ts: int | None) -> dict[str, Any] | None:
    """Build a Chroma metadata filter from optional source and time bounds."""
    clauses: list[dict[str, Any]] = []
    if source is not None:
        clauses.append({"source": source})
    if since_ts is not None:
        clauses.append({"published_ts": {"$gte": since_ts}})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def retrieve(
    collection: Any,
    query: str,
    k: int = 5,
    source: str | None = None,
    since_ts: int | None = None,
) -> list[RetrievedChunk]:
    """Return up to k chunks most similar to query, best first, with optional filters."""
    if not query or not query.strip():
        return []
    # Chroma errors when n_results exceeds the stored count; clamp it
    count = collection.count()
    if count == 0 or k < 1:
        return []
    n_results = min(k, count)
    where = _build_where(source, since_ts)
    kwargs: dict[str, Any] = {
        "query_texts": [query],
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }
    if where is not None:
        kwargs["where"] = where
    result = collection.query(**kwargs)

    ids = (result.get("ids") or [[]])[0]
    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    dists = (result.get("distances") or [[]])[0]

    hits: list[RetrievedChunk] = []
    for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
        meta = meta or {}
        hits.append(
            RetrievedChunk(
                id=chunk_id,
                text=doc or "",
                url=str(meta.get("url", "")),
                title=str(meta.get("title", "")),
                published=str(meta.get("published", "")),
                source=str(meta.get("source", "")),
                chunk_index=int(meta.get("chunk_index", 0)),
                score=1.0 - float(dist),
            )
        )
    # Chroma already sorts by distance; sort again so order is guaranteed best first
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits

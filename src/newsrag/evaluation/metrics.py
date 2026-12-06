"""Pure ranking metrics for retrieval evaluation (no I/O)."""

from newsrag.models import RetrievedChunk


def unique_urls(chunks: list[RetrievedChunk]) -> list[str]:
    """Return article URLs in rank order, keeping only the first occurrence of each."""
    seen: set[str] = set()
    urls: list[str] = []
    for chunk in chunks:
        if chunk.url not in seen:
            seen.add(chunk.url)
            urls.append(chunk.url)
    return urls


def hit_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Return 1.0 if any relevant URL appears in the top k of ranked, else 0.0."""
    return 1.0 if any(url in relevant for url in ranked[:k]) else 0.0


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    """Return 1/rank of the first relevant URL (1-based), or 0.0 if none is ranked."""
    for rank, url in enumerate(ranked, start=1):
        if url in relevant:
            return 1.0 / rank
    return 0.0


def evaluate_question(ranked: list[str], relevant: set[str]) -> dict:
    """Return hit@1, hit@3, hit@5 and reciprocal rank for one question."""
    return {
        "hit@1": hit_at_k(ranked, relevant, 1),
        "hit@3": hit_at_k(ranked, relevant, 3),
        "hit@5": hit_at_k(ranked, relevant, 5),
        "rr": reciprocal_rank(ranked, relevant),
    }


def summarize(per_question: list[dict]) -> dict:
    """Average per-question metrics into n, hit@1, hit@3, hit@5 and mrr (zeros when empty)."""
    n = len(per_question)
    if n == 0:
        return {"n": 0, "hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "mrr": 0.0}

    def mean(key: str) -> float:
        return sum(float(q[key]) for q in per_question) / n

    return {
        "n": n,
        "hit@1": mean("hit@1"),
        "hit@3": mean("hit@3"),
        "hit@5": mean("hit@5"),
        "mrr": mean("rr"),
    }

"""CLI runner: index an eval corpus, run a retriever over the eval dataset, and report metrics."""

import argparse
import json
import tempfile
import time
from collections.abc import Callable
from typing import Any

from newsrag.config import get_settings
from newsrag.evaluation.metrics import evaluate_question, summarize, unique_urls
from newsrag.index.pipeline import index_articles, load_articles
from newsrag.index.store import get_collection
from newsrag.models import RetrievedChunk
from newsrag.retrieve.hybrid import BM25Index, build_bm25_index, hybrid_retrieve
from newsrag.retrieve.retriever import retrieve


def _vector_retriever(collection: Any, query: str, n: int) -> list[RetrievedChunk]:
    """Retrieve the top n chunks by vector similarity."""
    return retrieve(collection, query, k=n)


_BM25_CACHE: dict[int, BM25Index] = {}  # one BM25 index per collection object


def _hybrid_retriever(collection: Any, query: str, n: int) -> list[RetrievedChunk]:
    """Retrieve the top n chunks by fusing BM25 and vector rankings (RRF)."""
    key = id(collection)
    if key not in _BM25_CACHE:
        _BM25_CACHE[key] = build_bm25_index(collection)
    return hybrid_retrieve(collection, _BM25_CACHE[key], query, k=n)


RETRIEVERS: dict[str, Callable[[Any, str, int], list[RetrievedChunk]]] = {
    "vector": _vector_retriever,
    "hybrid": _hybrid_retriever,
}


def build_index(
    corpus_path: str,
    db_path: str,
    chunk_size: int,
    overlap: int,
    model_name: str,
    collection_name: str = "eval",
) -> Any:
    """Load the corpus JSONL, chunk and embed it into a fresh Chroma collection, and return it."""
    collection = get_collection(db_path, collection_name, model_name=model_name)
    articles = load_articles(corpus_path)
    index_articles(articles, collection, chunk_size, overlap)
    return collection


def _load_dataset(dataset_path: str) -> list[dict]:
    """Read the eval dataset JSONL (one question object per line), skipping blank lines."""
    rows: list[dict] = []
    with open(dataset_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_eval(
    dataset_path: str,
    collection: Any,
    retriever_name: str = "vector",
    fetch_n: int = 30,
) -> dict:
    """Run the named retriever for every dataset question and return summary and per-question results."""
    retriever = RETRIEVERS[retriever_name]
    per_question: list[dict] = []
    for row in _load_dataset(dataset_path):
        chunks = retriever(collection, row["question"], fetch_n)
        ranked = unique_urls(chunks)
        relevant = set(row["relevant_urls"])
        metrics = evaluate_question(ranked, relevant)
        rank_of_first = next(
            (i for i, url in enumerate(ranked, start=1) if url in relevant), None
        )
        per_question.append(
            {
                "id": row["id"],
                "question": row["question"],
                "rank_of_first_relevant": rank_of_first,
                **metrics,
            }
        )
    return {"summary": summarize(per_question), "per_question": per_question}


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments, defaulting to values from settings."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Evaluate retrieval against the eval dataset.")
    parser.add_argument("--corpus", default="eval/corpus.jsonl", help="Article JSONL corpus")
    parser.add_argument("--dataset", default="eval/dataset.jsonl", help="Eval question JSONL")
    parser.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    parser.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap)
    parser.add_argument("--model", default=settings.embed_model, help="Embedding model name")
    parser.add_argument("--retriever", choices=sorted(RETRIEVERS), default="vector")
    parser.add_argument("--db", default=None, help="Chroma directory (default: new temp dir)")
    parser.add_argument("--out", default=None, help="Write full result JSON to this path")
    return parser.parse_args()


def main() -> None:
    """Build the index, run the evaluation, and print a markdown row plus failed questions."""
    args = _parse_args()
    db_path = args.db or tempfile.mkdtemp()

    start = time.perf_counter()
    collection = build_index(
        args.corpus, db_path, args.chunk_size, args.chunk_overlap, args.model
    )
    elapsed = time.perf_counter() - start
    print(f"Indexed {collection.count()} chunks in {elapsed:.1f}s (db: {db_path})")

    result = run_eval(args.dataset, collection, retriever_name=args.retriever)
    summary = result["summary"]

    print("| retriever | chunk_size | overlap | n | Hit@1 | Hit@3 | Hit@5 | MRR |")
    print("|---|---|---|---|---|---|---|---|")
    print(
        f"| {args.retriever} | {args.chunk_size} | {args.chunk_overlap} | {summary['n']} "
        f"| {summary['hit@1']:.3f} | {summary['hit@3']:.3f} "
        f"| {summary['hit@5']:.3f} | {summary['mrr']:.3f} |"
    )

    failed = [q for q in result["per_question"] if q["rank_of_first_relevant"] is None]
    if failed:
        print("Failed questions (no relevant URL in fetched ranking):")
        for q in failed[:10]:
            print(f"{q['id']} {q['question']}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

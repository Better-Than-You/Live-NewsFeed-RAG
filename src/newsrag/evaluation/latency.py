"""Latency benchmark: time retrieval and generation per question and report percentiles."""

import argparse
import dataclasses
import json
import math
import random
import tempfile
import time
from collections import Counter
from typing import Any

from newsrag.config import Settings, get_settings
from newsrag.evaluation.run import build_index, _load_dataset
from newsrag.generate.answerer import answer
from newsrag.generate.prompt import number_sources
from newsrag.retrieve.search import STRATEGIES, search


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolation percentile (same as numpy's default 'linear'), p in [0, 100]. Empty list -> 0.0."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = p / 100.0 * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def summarize_ms(values: list[float]) -> dict:
    """Return {"n", "p50", "p95", "mean", "max"} rounded to 1 decimal place (n is int)."""
    if not values:
        return {"n": 0, "p50": 0.0, "p95": 0.0, "mean": 0.0, "max": 0.0}
    return {
        "n": len(values),
        "p50": round(percentile(values, 50), 1),
        "p95": round(percentile(values, 95), 1),
        "mean": round(sum(values) / len(values), 1),
        "max": round(max(values), 1),
    }


def time_question(question: str, collection: Any, settings: Settings, k: int) -> dict:
    """Run search() then answer() like ask() does, timing each; return a record dict.

    source_index in each context entry is the number of that chunk's article in
    number_sources(chunks), the same numbering the LLM prompt and the answer use.
    """
    start = time.perf_counter()
    chunks = search(collection, question, k, strategy=settings.retriever)
    retrieval_ms = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    result = answer(question, chunks, settings)
    generation_ms = (time.perf_counter() - start) * 1000.0

    number_by_url = {s.url: s.index for s in number_sources(chunks)}
    return {
        "question": question,
        "retrieval_ms": retrieval_ms,
        "generation_ms": generation_ms,
        "total_ms": retrieval_ms + generation_ms,
        "mode": result.mode,
        "model": result.model,
        "answer": result.text,
        "sources": [
            {
                "index": s.index,
                "title": s.title,
                "url": s.url,
                "source": s.source,
                "published": s.published,
            }
            for s in result.sources
        ],
        "context": [
            {
                "source_index": number_by_url[c.url],
                "url": c.url,
                "title": c.title,
                "text": c.text,
            }
            for c in chunks
        ],
    }


def _select_rows(rows: list[dict], n: int, sample_seed: int | None) -> list[dict]:
    """Pick n rows: the first n, or a seeded random sample kept in dataset order."""
    if sample_seed is not None and 0 < n < len(rows):
        picked = sorted(random.Random(sample_seed).sample(range(len(rows)), n))
        return [rows[i] for i in picked]
    return rows[:n] if n > 0 else rows


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments, defaulting to values from settings."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Benchmark query latency (retrieval and generation).")
    parser.add_argument("--corpus", default="eval/corpus.jsonl", help="Article JSONL corpus")
    parser.add_argument("--dataset", default="eval/dataset.jsonl", help="Eval question JSONL")
    parser.add_argument("--db", default=None, help="Chroma directory (default: new temp dir)")
    parser.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    parser.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap)
    parser.add_argument("--model", default=settings.embed_model, help="Embedding model name")
    parser.add_argument(
        "--retriever",
        default=settings.retriever,
        choices=STRATEGIES,
        help="Retrieval strategy to time",
    )
    parser.add_argument(
        "--mode",
        default="extractive",
        choices=("extractive", "llm"),
        help="extractive: no API calls; llm: call the configured LLM (needs LLM_API_KEY)",
    )
    parser.add_argument("--n", type=int, default=0, help="Number of questions (0 = all)")
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=None,
        help="Pick --n questions at random with this seed (dataset order kept)",
    )
    parser.add_argument(
        "--pause", type=float, default=0.0, help="Seconds to sleep between questions"
    )
    parser.add_argument("--out", default=None, help="Write full result JSON to this path")
    return parser.parse_args()


def main() -> None:
    """Build the index, time each selected question, print progress and a summary table."""
    args = _parse_args()
    settings = get_settings()
    if args.mode == "llm" and not settings.llm_api_key:
        raise SystemExit("--mode llm needs LLM_API_KEY (or OPENROUTER_API_KEY) set in the environment")

    # Extractive mode forces an empty key so answer() never calls the LLM
    settings = dataclasses.replace(
        settings,
        retriever=args.retriever,
        llm_api_key=settings.llm_api_key if args.mode == "llm" else "",
    )

    rows = _select_rows(_load_dataset(args.dataset), args.n, args.sample_seed)
    if not rows:
        raise SystemExit(f"no questions selected from {args.dataset}")

    db_path = args.db or tempfile.mkdtemp()
    collection = build_index(args.corpus, db_path, args.chunk_size, args.chunk_overlap, args.model)
    print(f"Indexed {collection.count()} chunks (db: {db_path})")

    # Warm-up: load the BM25 index and any models so they do not count in the timings
    search(collection, rows[0]["question"], settings.top_k, strategy=settings.retriever)

    records: list[dict] = []
    total = len(rows)
    for i, row in enumerate(rows, start=1):
        record = time_question(row["question"], collection, settings, settings.top_k)
        record["id"] = row["id"]
        record["kind"] = row.get("kind", "unknown")
        records.append(record)
        print(
            f"[{i}/{total}] {record['retrieval_ms']:.0f} ms retrieval, "
            f"{record['generation_ms']:.0f} ms generation, mode={record['mode']}"
        )
        if args.pause > 0 and i < total:
            time.sleep(args.pause)

    summary = {
        "retrieval_ms": summarize_ms([r["retrieval_ms"] for r in records]),
        "generation_ms": summarize_ms([r["generation_ms"] for r in records]),
        "total_ms": summarize_ms([r["total_ms"] for r in records]),
        "modes": dict(Counter(r["mode"] for r in records)),
    }

    print()
    print("| stage (ms) | n | p50 | p95 | mean | max |")
    print("|---|---|---|---|---|---|")
    for label, key in (("retrieval", "retrieval_ms"), ("generation", "generation_ms"), ("total", "total_ms")):
        s = summary[key]
        print(f"| {label} | {s['n']} | {s['p50']} | {s['p95']} | {s['mean']} | {s['max']} |")
    modes = ", ".join(f"{m}={c}" for m, c in sorted(summary["modes"].items()))
    print(f"modes: {modes}")

    if args.out:
        config = {
            **vars(args),
            "db": db_path,
            "llm_model": settings.llm_model,
            "llm_fallback_models": list(settings.llm_fallback_models),
        }
        payload = {"config": config, "summary": summary, "records": records}
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

"""Tests for newsrag.evaluation.latency: percentiles, summaries, and the per-question timing record.

Uses the temp Chroma fixture with the fake embedding and BM25 retrieval, and no LLM key,
so no model is loaded and no network call is made.
"""

import dataclasses

import pytest

from newsrag.config import get_settings
from newsrag.evaluation.latency import _select_rows, percentile, summarize_ms, time_question
from newsrag.generate.prompt import number_sources
from newsrag.index.store import upsert_chunks
from newsrag.models import Chunk

URL_A = "https://www.cbc.ca/news/storm-a"
URL_B = "https://www.bbc.com/news/storm-b"


def make_chunk(chunk_id: str, text: str, url: str, title: str, source: str, chunk_index: int = 0) -> Chunk:
    """Build a Chunk with explicit metadata."""
    return Chunk(
        id=chunk_id,
        text=text,
        url=url,
        title=title,
        published="2026-12-05T10:00:00Z",
        source=source,
        chunk_index=chunk_index,
    )


# --- percentile ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "p", "expected"),
    [
        ([1.0, 2.0, 3.0, 4.0], 50, 2.5),
        ([1.0, 2.0, 3.0, 4.0], 95, 3.85),
        ([1.0, 2.0, 3.0, 4.0], 0, 1.0),
        ([1.0, 2.0, 3.0, 4.0], 100, 4.0),
        ([7.0], 50, 7.0),
        ([7.0], 95, 7.0),
        ([4.0, 1.0, 3.0, 2.0], 50, 2.5),  # order of input does not matter
    ],
)
def test_percentile_matches_linear_interpolation(values, p, expected) -> None:
    assert percentile(values, p) == pytest.approx(expected)


def test_percentile_empty_is_zero() -> None:
    assert percentile([], 50) == 0.0
    assert percentile([], 95) == 0.0


# --- summarize_ms --------------------------------------------------------------


def test_summarize_ms_has_expected_keys_and_values() -> None:
    summary = summarize_ms([1.0, 2.0, 3.0, 4.0])
    assert set(summary) == {"n", "p50", "p95", "mean", "max"}
    # p95 is 3.85 exactly, but the float 3.85 is stored just below, so round(..., 1) gives 3.8
    assert summary == {"n": 4, "p50": 2.5, "p95": 3.8, "mean": 2.5, "max": 4.0}
    assert isinstance(summary["n"], int)


def test_summarize_ms_rounds_to_one_decimal() -> None:
    summary = summarize_ms([1.0, 1.0, 2.0])
    assert summary["mean"] == round(4.0 / 3.0, 1)
    assert summary["p95"] == round(percentile([1.0, 1.0, 2.0], 95), 1)


def test_summarize_ms_empty_list() -> None:
    assert summarize_ms([]) == {"n": 0, "p50": 0.0, "p95": 0.0, "mean": 0.0, "max": 0.0}


# --- time_question -------------------------------------------------------------


def _settings():
    """Settings with BM25 retrieval and no LLM key (extractive answers only)."""
    return dataclasses.replace(get_settings(), retriever="bm25", llm_api_key="")


def _populate(collection) -> None:
    """Two articles; the first has two chunks so source numbering must skip duplicates."""
    upsert_chunks(
        collection,
        [
            make_chunk("a-0", "Storm warnings were issued across the coast today.", URL_A, "Storm A", "www.cbc.ca", 0),
            make_chunk("a-1", "The storm caused flooding in several towns.", URL_A, "Storm A", "www.cbc.ca", 1),
            make_chunk("b-0", "Storm damage was reported by the national weather service.", URL_B, "Storm B", "www.bbc.com", 0),
        ],
    )


def test_time_question_returns_record_with_timings(collection) -> None:
    _populate(collection)
    rec = time_question("storm warnings", collection, _settings(), k=5)

    assert rec["question"] == "storm warnings"
    assert rec["retrieval_ms"] >= 0.0
    assert rec["generation_ms"] >= 0.0
    assert rec["total_ms"] == pytest.approx(rec["retrieval_ms"] + rec["generation_ms"])
    assert rec["mode"] == "extractive"
    assert rec["model"] == ""
    assert isinstance(rec["answer"], str) and rec["answer"].strip()


def test_time_question_sources_and_context_share_numbering(collection) -> None:
    _populate(collection)
    rec = time_question("storm", collection, _settings(), k=5)

    # context: one entry per retrieved chunk; source_index follows first appearance by article
    assert rec["context"], "expected retrieved chunks"
    expected_numbers: dict[str, int] = {}
    for entry in rec["context"]:
        expected_numbers.setdefault(entry["url"], len(expected_numbers) + 1)
        assert entry["source_index"] == expected_numbers[entry["url"]]
        assert set(entry) == {"source_index", "url", "title", "text"}

    # cited sources carry the same numbers as the context they come from
    for src in rec["sources"]:
        assert set(src) == {"index", "title", "url", "source", "published"}
        assert src["index"] == expected_numbers[src["url"]]


def test_time_question_context_matches_number_sources(collection) -> None:
    _populate(collection)
    rec = time_question("storm", collection, _settings(), k=5)
    from newsrag.retrieve.search import search

    chunks = search(collection, "storm", 5, strategy="bm25")
    by_url = {s.url: s.index for s in number_sources(chunks)}
    assert [c["source_index"] for c in rec["context"]] == [by_url[c.url] for c in chunks]


# --- _select_rows --------------------------------------------------------------


ROWS = [{"id": f"q{i}", "question": f"question {i}"} for i in range(10)]


def test_select_rows_no_limit_keeps_all_in_order() -> None:
    assert _select_rows(ROWS, 0, None) == ROWS


def test_select_rows_first_n_without_seed() -> None:
    assert [r["id"] for r in _select_rows(ROWS, 3, None)] == ["q0", "q1", "q2"]


def test_select_rows_seeded_sample_is_reproducible_and_in_dataset_order() -> None:
    first = _select_rows(ROWS, 4, 42)
    second = _select_rows(ROWS, 4, 42)
    assert first == second
    assert len(first) == 4
    positions = [ROWS.index(r) for r in first]
    assert positions == sorted(positions)


def test_select_rows_different_seeds_can_differ() -> None:
    picks = {tuple(r["id"] for r in _select_rows(ROWS, 3, seed)) for seed in range(20)}
    assert len(picks) > 1


def test_select_rows_seed_with_n_zero_or_too_large_returns_all() -> None:
    assert _select_rows(ROWS, 0, 7) == ROWS
    assert _select_rows(ROWS, 50, 7) == ROWS

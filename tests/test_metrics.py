"""Tests for newsrag.evaluation.metrics: URL dedupe, hit@k, reciprocal rank, summaries."""

import pytest

from newsrag.evaluation.metrics import (
    evaluate_question,
    hit_at_k,
    reciprocal_rank,
    summarize,
    unique_urls,
)
from newsrag.models import RetrievedChunk

URL_A = "https://www.cbc.ca/news/a"
URL_B = "https://www.cbc.ca/news/b"
URL_C = "https://www.cbc.ca/news/c"
URL_D = "https://www.cbc.ca/news/d"
URL_E = "https://www.cbc.ca/news/e"


def make_hit(chunk_id: str, url: str) -> RetrievedChunk:
    return RetrievedChunk(
        id=chunk_id,
        text="text",
        url=url,
        title="title",
        published="2026-12-01T10:00:00Z",
        source="www.cbc.ca",
        chunk_index=0,
        score=0.5,
    )


# --- unique_urls -------------------------------------------------------------


def test_unique_urls_keeps_first_occurrence_order() -> None:
    chunks = [
        make_hit("c1", URL_B),
        make_hit("c2", URL_A),
        make_hit("c3", URL_B),
        make_hit("c4", URL_C),
        make_hit("c5", URL_A),
    ]
    assert unique_urls(chunks) == [URL_B, URL_A, URL_C]


def test_unique_urls_empty_input() -> None:
    assert unique_urls([]) == []


def test_unique_urls_all_duplicates_collapse_to_one() -> None:
    chunks = [make_hit(f"c{i}", URL_A) for i in range(4)]
    assert unique_urls(chunks) == [URL_A]


# --- hit_at_k ----------------------------------------------------------------


def test_hit_at_k_relevant_inside_k() -> None:
    assert hit_at_k([URL_A, URL_B, URL_C], {URL_B}, k=2) == 1.0


def test_hit_at_k_relevant_outside_k() -> None:
    assert hit_at_k([URL_A, URL_B, URL_C], {URL_C}, k=2) == 0.0


def test_hit_at_k_zero_k_is_always_miss() -> None:
    assert hit_at_k([URL_A, URL_B], {URL_A}, k=0) == 0.0


def test_hit_at_k_empty_ranked_is_miss() -> None:
    assert hit_at_k([], {URL_A}, k=5) == 0.0


def test_hit_at_k_empty_relevant_is_miss() -> None:
    assert hit_at_k([URL_A, URL_B], set(), k=5) == 0.0


def test_hit_at_k_k_larger_than_ranked_still_works() -> None:
    assert hit_at_k([URL_A], {URL_A}, k=10) == 1.0


# --- reciprocal_rank --------------------------------------------------------


def test_reciprocal_rank_first_position() -> None:
    assert reciprocal_rank([URL_A, URL_B], {URL_A}) == 1.0


def test_reciprocal_rank_third_position() -> None:
    assert reciprocal_rank([URL_A, URL_B, URL_C], {URL_C}) == pytest.approx(1 / 3)


def test_reciprocal_rank_none_relevant_is_zero() -> None:
    assert reciprocal_rank([URL_A, URL_B], {URL_C}) == 0.0


def test_reciprocal_rank_empty_ranked_is_zero() -> None:
    assert reciprocal_rank([], {URL_A}) == 0.0


def test_reciprocal_rank_empty_relevant_is_zero() -> None:
    assert reciprocal_rank([URL_A, URL_B], set()) == 0.0


def test_reciprocal_rank_multiple_relevant_uses_first_hit() -> None:
    # URL_C (rank 2) and URL_E (rank 4) are both relevant; only rank 2 counts.
    ranked = [URL_A, URL_C, URL_D, URL_E]
    assert reciprocal_rank(ranked, {URL_C, URL_E}) == 0.5


# --- evaluate_question -------------------------------------------------------


def test_evaluate_question_mixed_example() -> None:
    # Relevant URL sits at rank 3: hit@1 miss, hit@3 hit, hit@5 hit, rr 1/3.
    ranked = [URL_A, URL_B, URL_C, URL_D, URL_E]
    result = evaluate_question(ranked, {URL_C})
    assert set(result) == {"hit@1", "hit@3", "hit@5", "rr"}
    assert result["hit@1"] == 0.0
    assert result["hit@3"] == 1.0
    assert result["hit@5"] == 1.0
    assert result["rr"] == pytest.approx(1 / 3)


def test_evaluate_question_no_relevant_in_ranking() -> None:
    result = evaluate_question([URL_A, URL_B], {URL_E})
    assert result == {"hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "rr": 0.0}


# --- summarize ---------------------------------------------------------------


def test_summarize_means_over_several_questions() -> None:
    per_question = [
        {"hit@1": 1.0, "hit@3": 1.0, "hit@5": 1.0, "rr": 1.0},
        {"hit@1": 0.0, "hit@3": 1.0, "hit@5": 1.0, "rr": 0.5},
        {"hit@1": 0.0, "hit@3": 0.0, "hit@5": 1.0, "rr": 0.25},
        {"hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "rr": 0.0},
    ]
    summary = summarize(per_question)
    assert summary["n"] == 4
    assert summary["hit@1"] == pytest.approx(0.25)
    assert summary["hit@3"] == pytest.approx(0.5)
    assert summary["hit@5"] == pytest.approx(0.75)
    assert summary["mrr"] == pytest.approx((1.0 + 0.5 + 0.25 + 0.0) / 4)


def test_summarize_empty_list_returns_zeros() -> None:
    assert summarize([]) == {"n": 0, "hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "mrr": 0.0}


def test_summarize_single_question() -> None:
    summary = summarize([{"hit@1": 1.0, "hit@3": 1.0, "hit@5": 1.0, "rr": 1.0}])
    assert summary == {"n": 1, "hit@1": 1.0, "hit@3": 1.0, "hit@5": 1.0, "mrr": 1.0}

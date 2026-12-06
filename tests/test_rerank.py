"""Tests for newsrag.retrieve.rerank: rerank() ordering, scoring, top_n, and get_cross_encoder caching.

Every test passes a fake model object, so the real cross-encoder is never loaded.
The cache test replaces the sentence_transformers module with a counting fake.
"""

import sys
import types
from dataclasses import replace

import numpy as np
import pytest

from newsrag.models import RetrievedChunk
from newsrag.retrieve import rerank as rerank_mod
from newsrag.retrieve.rerank import get_cross_encoder, rerank


class FakeModel:
    """Stand-in for a CrossEncoder: returns preset scores and records each predict call."""

    def __init__(self, scores: list) -> None:
        self._scores = scores
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs):
        self.calls.append(list(pairs))
        return self._scores


class ExplodingModel:
    """Fails the test if predict is called at all."""

    def predict(self, pairs):
        raise AssertionError("predict should not be called")


class FloatLike:
    """Score object that only supports float() conversion, like a numpy scalar."""

    def __init__(self, value: float) -> None:
        self._value = value

    def __float__(self) -> float:
        return self._value


def make_chunk(idx: int, text: str | None = None, score: float = 0.5) -> RetrievedChunk:
    """Build a RetrievedChunk with distinct metadata per index."""
    return RetrievedChunk(
        id=f"id-{idx}",
        text=text if text is not None else f"passage {idx}",
        url=f"https://www.example.com/{idx}",
        title=f"Title {idx}",
        published="2026-12-01T00:00:00Z",
        source="www.example.com",
        chunk_index=idx,
        score=score,
    )


# --- empty and blank input --------------------------------------------------


def test_empty_chunks_returns_empty_list_without_calling_model():
    assert rerank("any query", [], model=ExplodingModel()) == []


@pytest.mark.parametrize("query", ["", "   ", "\t\n"])
def test_blank_query_returns_chunks_unchanged(query):
    chunks = [make_chunk(0, score=0.9), make_chunk(1, score=0.1)]
    result = rerank(query, chunks, model=ExplodingModel())
    assert result == chunks
    assert [c.score for c in result] == [0.9, 0.1]


def test_blank_query_returns_new_list_not_input_object():
    chunks = [make_chunk(0)]
    result = rerank("  ", chunks, model=ExplodingModel())
    assert result is not chunks


def test_blank_query_respects_no_top_n_cut():
    # Blank query short-circuits before top_n is applied (documented source behavior).
    chunks = [make_chunk(0), make_chunk(1), make_chunk(2)]
    assert len(rerank("", chunks, top_n=1, model=ExplodingModel())) == 3


# --- ordering ----------------------------------------------------------------


def test_order_follows_model_scores_descending():
    chunks = [make_chunk(0), make_chunk(1), make_chunk(2)]
    model = FakeModel([0.2, 0.9, 0.5])
    result = rerank("q", chunks, model=model)
    assert [c.chunk_index for c in result] == [1, 2, 0]


def test_ties_keep_original_order():
    chunks = [make_chunk(0), make_chunk(1), make_chunk(2), make_chunk(3)]
    model = FakeModel([0.5, 0.7, 0.5, 0.7])
    result = rerank("q", chunks, model=model)
    # 0.7 ties: indices 1 then 3; 0.5 ties: indices 0 then 2
    assert [c.chunk_index for c in result] == [1, 3, 0, 2]


def test_all_equal_scores_keep_input_order():
    chunks = [make_chunk(i) for i in range(5)]
    result = rerank("q", chunks, model=FakeModel([1.0] * 5))
    assert [c.chunk_index for c in result] == [0, 1, 2, 3, 4]


def test_single_chunk_is_returned_with_model_score():
    result = rerank("q", [make_chunk(7)], model=FakeModel([0.42]))
    assert len(result) == 1
    assert result[0].chunk_index == 7
    assert result[0].score == 0.42


# --- field handling ----------------------------------------------------------


def test_score_replaced_and_other_fields_unchanged():
    original = make_chunk(3, text="hello world", score=0.01)
    result = rerank("q", [original], model=FakeModel([0.87]))[0]

    assert isinstance(result.score, float)
    assert result.score == pytest.approx(0.87)
    assert result.id == original.id
    assert result.text == original.text
    assert result.url == original.url
    assert result.title == original.title
    assert result.published == original.published
    assert result.source == original.source
    assert result.chunk_index == original.chunk_index


def test_result_items_are_retrieved_chunks():
    result = rerank("q", [make_chunk(0), make_chunk(1)], model=FakeModel([0.1, 0.2]))
    assert all(isinstance(c, RetrievedChunk) for c in result)


# --- immutability ------------------------------------------------------------


def test_input_list_and_chunks_not_mutated():
    chunks = [make_chunk(0, score=0.3), make_chunk(1, score=0.6), make_chunk(2, score=0.1)]
    snapshot_order = [c.id for c in chunks]
    snapshot_scores = [c.score for c in chunks]

    rerank("q", chunks, model=FakeModel([0.1, 0.9, 0.5]))

    assert [c.id for c in chunks] == snapshot_order
    assert [c.score for c in chunks] == snapshot_scores


def test_input_list_object_not_reordered_in_place():
    chunks = [make_chunk(0), make_chunk(1)]
    rerank("q", chunks, model=FakeModel([0.1, 0.9]))
    assert [c.chunk_index for c in chunks] == [0, 1]


# --- top_n -------------------------------------------------------------------


def test_top_n_cuts_list_to_best_n():
    chunks = [make_chunk(i) for i in range(5)]
    model = FakeModel([0.1, 0.5, 0.9, 0.3, 0.7])
    result = rerank("q", chunks, top_n=2, model=model)
    assert [c.chunk_index for c in result] == [2, 4]


def test_top_n_larger_than_length_returns_all():
    chunks = [make_chunk(0), make_chunk(1)]
    result = rerank("q", chunks, top_n=10, model=FakeModel([0.2, 0.8]))
    assert [c.chunk_index for c in result] == [1, 0]


def test_top_n_equal_to_length_returns_all():
    chunks = [make_chunk(0), make_chunk(1)]
    result = rerank("q", chunks, top_n=2, model=FakeModel([0.2, 0.8]))
    assert len(result) == 2


def test_top_n_none_returns_all():
    chunks = [make_chunk(i) for i in range(3)]
    result = rerank("q", chunks, top_n=None, model=FakeModel([0.1, 0.2, 0.3]))
    assert len(result) == 3


def test_top_n_zero_returns_empty_list():
    # Source behavior: reranked[:0] -> []. Documented and asserted here.
    chunks = [make_chunk(0), make_chunk(1)]
    result = rerank("q", chunks, top_n=0, model=FakeModel([0.2, 0.8]))
    assert result == []


# --- model call contract -----------------------------------------------------


def test_predict_called_once_with_query_text_pairs_in_input_order():
    chunks = [
        make_chunk(0, text="alpha"),
        make_chunk(1, text="beta"),
        make_chunk(2, text="gamma"),
    ]
    model = FakeModel([0.1, 0.2, 0.3])
    rerank("what happened?", chunks, model=model)

    assert len(model.calls) == 1
    assert model.calls[0] == [
        ("what happened?", "alpha"),
        ("what happened?", "beta"),
        ("what happened?", "gamma"),
    ]


def test_query_is_passed_unstripped_to_model():
    # Only blank detection strips; the pair keeps the caller's query string as given.
    chunks = [make_chunk(0, text="x")]
    model = FakeModel([0.5])
    rerank("  spaced query  ", chunks, model=model)
    assert model.calls[0] == [("  spaced query  ", "x")]


# --- score conversion --------------------------------------------------------


def test_numpy_float32_scores_converted_to_python_float():
    chunks = [make_chunk(0), make_chunk(1)]
    model = FakeModel([np.float32(0.25), np.float32(0.75)])
    result = rerank("q", chunks, model=model)

    assert [c.chunk_index for c in result] == [1, 0]
    for c in result:
        assert type(c.score) is float
    assert result[0].score == pytest.approx(0.75)
    assert result[1].score == pytest.approx(0.25)


def test_numpy_array_scores_converted_to_python_float():
    chunks = [make_chunk(0), make_chunk(1)]
    model = FakeModel(np.array([0.4, 0.6], dtype=np.float32))
    result = rerank("q", chunks, model=model)
    assert all(type(c.score) is float for c in result)
    assert [c.chunk_index for c in result] == [1, 0]


def test_float_like_objects_converted_to_python_float():
    chunks = [make_chunk(0), make_chunk(1)]
    model = FakeModel([FloatLike(0.1), FloatLike(0.9)])
    result = rerank("q", chunks, model=model)
    assert [c.chunk_index for c in result] == [1, 0]
    assert type(result[0].score) is float
    assert result[0].score == pytest.approx(0.9)


# --- bad input ---------------------------------------------------------------


def test_score_count_mismatch_does_not_silently_succeed():
    # Fewer scores than chunks: the source zips nothing explicitly, so indexing must fail.
    chunks = [make_chunk(0), make_chunk(1), make_chunk(2)]
    with pytest.raises(IndexError):
        rerank("q", chunks, model=FakeModel([0.1, 0.2]))


def test_non_numeric_score_raises_type_error():
    chunks = [make_chunk(0)]
    with pytest.raises((TypeError, ValueError)):
        rerank("q", chunks, model=FakeModel(["not-a-number"]))


# --- get_cross_encoder caching -----------------------------------------------


@pytest.fixture
def counting_cross_encoder(monkeypatch):
    """Install a fake sentence_transformers module whose CrossEncoder counts constructions."""
    built: list[str] = []

    class CountingCrossEncoder:
        def __init__(self, model_name: str) -> None:
            built.append(model_name)
            self.model_name = model_name

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.CrossEncoder = CountingCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    get_cross_encoder.cache_clear()
    yield built
    get_cross_encoder.cache_clear()


def test_get_cross_encoder_constructs_once_for_repeated_calls(counting_cross_encoder):
    first = get_cross_encoder("model-a")
    second = get_cross_encoder("model-a")

    assert first is second
    assert counting_cross_encoder == ["model-a"]


def test_get_cross_encoder_default_name_is_cached(counting_cross_encoder):
    a = get_cross_encoder()
    b = get_cross_encoder(rerank_mod.DEFAULT_RERANK_MODEL)
    assert a is b
    assert counting_cross_encoder == [rerank_mod.DEFAULT_RERANK_MODEL]


def test_get_cross_encoder_cache_clear_resets(counting_cross_encoder):
    first = get_cross_encoder("model-a")
    get_cross_encoder.cache_clear()
    second = get_cross_encoder("model-a")

    assert first is not second
    assert counting_cross_encoder == ["model-a", "model-a"]


def test_rerank_without_model_uses_cached_encoder(counting_cross_encoder, monkeypatch):
    """rerank(model=None) goes through get_cross_encoder; repeated calls reuse one instance."""
    calls: list[list[tuple[str, str]]] = []

    def fake_predict(self, pairs):
        calls.append(list(pairs))
        return [0.1 * (i + 1) for i in range(len(pairs))]

    sys.modules["sentence_transformers"].CrossEncoder.predict = fake_predict

    chunks = [make_chunk(0), make_chunk(1)]
    rerank("q", chunks)
    rerank("q", chunks)

    assert len(counting_cross_encoder) == 1
    assert len(calls) == 2

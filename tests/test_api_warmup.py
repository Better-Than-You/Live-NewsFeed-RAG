"""Tests for the API start-up warm-up."""

from dataclasses import replace

import newsrag.api.app as app_module
from newsrag.config import Settings


class FakeCollection:
    def __init__(self, count: int) -> None:
        self._count = count

    def count(self) -> int:
        return self._count


def record_calls(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(app_module, "get_bm25_index", lambda c: calls.append("bm25"))
    monkeypatch.setattr(app_module, "get_cross_encoder", lambda: calls.append("rerank"))
    return calls


def test_hybrid_rerank_warms_bm25_and_reranker(monkeypatch) -> None:
    calls = record_calls(monkeypatch)
    app_module.warm_up(FakeCollection(5), replace(Settings(), retriever="hybrid_rerank"))
    assert calls == ["bm25", "rerank"]


def test_hybrid_warms_only_bm25(monkeypatch) -> None:
    calls = record_calls(monkeypatch)
    app_module.warm_up(FakeCollection(5), replace(Settings(), retriever="hybrid"))
    assert calls == ["bm25"]


def test_vector_or_empty_collection_warms_nothing(monkeypatch) -> None:
    calls = record_calls(monkeypatch)
    app_module.warm_up(FakeCollection(5), replace(Settings(), retriever="vector"))
    app_module.warm_up(FakeCollection(0), replace(Settings(), retriever="hybrid_rerank"))
    assert calls == []

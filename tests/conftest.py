"""Shared pytest fixtures: a deterministic fake embedding function and a temp Chroma collection."""

from typing import Any

import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings
from newsrag.index.store import get_collection


class FakeEmbedding(EmbeddingFunction):
    """Deterministic embedding based on text length. No model download, no network."""

    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        return [[float(len(t) % 7), float(len(t) % 11), 1.0] for t in input]

    @staticmethod
    def name() -> str:
        return "fake"

    def get_config(self) -> dict[str, Any]:
        return {}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "FakeEmbedding":
        return FakeEmbedding()


@pytest.fixture
def fake_embedding() -> FakeEmbedding:
    """Return a fresh deterministic fake embedding function."""
    return FakeEmbedding()


@pytest.fixture
def collection(tmp_path, fake_embedding):
    """Return a Chroma collection persisted under this test's tmp_path (no cross-test sharing)."""
    return get_collection(str(tmp_path / "db"), "test", embedding_fn=fake_embedding)

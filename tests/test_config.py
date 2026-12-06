"""Tests for newsrag.config.get_settings: defaults and env var overrides."""

import os

import pytest

from newsrag.config import Settings, get_settings


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Remove every NEWSRAG_* and LLM_* variable plus OPENROUTER_API_KEY."""
    for key in list(os.environ):
        if key.startswith(("NEWSRAG_", "LLM_")) or key == "OPENROUTER_API_KEY":
            monkeypatch.delenv(key, raising=False)
    return monkeypatch


def test_defaults_when_env_cleared(clean_env: pytest.MonkeyPatch) -> None:
    settings = get_settings()
    assert settings == Settings()
    assert settings.feeds_path == "data/feeds.txt"
    assert settings.articles_path == "data/articles.jsonl"
    assert settings.chroma_path == "vector_db"
    assert settings.collection == "news_feed"
    assert settings.embed_model == "all-MiniLM-L6-v2"
    assert settings.chunk_size == 1000
    assert settings.chunk_overlap == 200
    assert settings.top_k == 5
    assert settings.llm_base_url == "https://openrouter.ai/api/v1"
    assert settings.llm_model == "meta-llama/llama-3.3-70b-instruct:free"
    assert settings.llm_api_key == ""


def test_top_k_int_override(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("NEWSRAG_TOP_K", "12")
    settings = get_settings()
    assert settings.top_k == 12
    assert isinstance(settings.top_k, int)


def test_chunk_size_and_overlap_int_override(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("NEWSRAG_CHUNK_SIZE", "500")
    clean_env.setenv("NEWSRAG_CHUNK_OVERLAP", "50")
    settings = get_settings()
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 50


def test_non_integer_top_k_raises(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("NEWSRAG_TOP_K", "five")
    with pytest.raises(ValueError):
        get_settings()


def test_llm_api_key_wins_over_openrouter(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("LLM_API_KEY", "llm-key")
    clean_env.setenv("OPENROUTER_API_KEY", "openrouter-key")
    assert get_settings().llm_api_key == "llm-key"


def test_openrouter_key_used_when_llm_key_unset(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("OPENROUTER_API_KEY", "openrouter-key")
    assert get_settings().llm_api_key == "openrouter-key"


def test_empty_llm_api_key_falls_back_to_openrouter(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("LLM_API_KEY", "")
    clean_env.setenv("OPENROUTER_API_KEY", "openrouter-key")
    assert get_settings().llm_api_key == "openrouter-key"

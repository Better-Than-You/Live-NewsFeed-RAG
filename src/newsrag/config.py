"""Runtime settings loaded from environment variables."""

import os
from dataclasses import dataclass


def _parse_model_list(raw: str) -> tuple[str, ...]:
    """Split a comma-separated model list, strip whitespace, drop empty items."""
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Immutable application settings. Defaults apply when an env var is unset."""

    feeds_path: str = "data/feeds.txt"
    articles_path: str = "data/articles.jsonl"
    chroma_path: str = "vector_db"
    collection: str = "news_feed"
    embed_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    refresh_minutes: int = 60  # live refresh interval for the demo app; 0 disables
    refresh_per_feed: int = 3  # entries read per feed on each refresh
    retriever: str = "hybrid_rerank"
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_model: str = "google/gemma-4-26b-a4b-it:free"
    llm_fallback_models: tuple[str, ...] = (
        "nvidia/nemotron-3.5-super-vl:free",
        "nvidia/nemotron-3.5-lightning:free",
    )
    llm_max_retries: int = 2
    llm_max_tokens: int = 1500  # output cap; reasoning models also spend it on hidden reasoning
    llm_api_key: str = ""


def get_settings() -> Settings:
    """Build Settings from the current environment (read at call time)."""
    env = os.environ
    d = Settings()  # single source of defaults
    return Settings(
        feeds_path=env.get("NEWSRAG_FEEDS_PATH", d.feeds_path),
        articles_path=env.get("NEWSRAG_ARTICLES_PATH", d.articles_path),
        chroma_path=env.get("NEWSRAG_CHROMA_PATH", d.chroma_path),
        collection=env.get("NEWSRAG_COLLECTION", d.collection),
        embed_model=env.get("NEWSRAG_EMBED_MODEL", d.embed_model),
        chunk_size=int(env.get("NEWSRAG_CHUNK_SIZE", d.chunk_size)),
        chunk_overlap=int(env.get("NEWSRAG_CHUNK_OVERLAP", d.chunk_overlap)),
        top_k=int(env.get("NEWSRAG_TOP_K", d.top_k)),
        refresh_minutes=int(env.get("NEWSRAG_REFRESH_MINUTES", d.refresh_minutes)),
        refresh_per_feed=int(env.get("NEWSRAG_REFRESH_PER_FEED", d.refresh_per_feed)),
        retriever=env.get("NEWSRAG_RETRIEVER", d.retriever),
        llm_base_url=env.get("LLM_BASE_URL", d.llm_base_url),
        llm_model=env.get("LLM_MODEL", d.llm_model),
        # An env var set to "" means no fallback models, so test membership, not truthiness
        llm_fallback_models=(
            _parse_model_list(env["LLM_FALLBACK_MODELS"])
            if "LLM_FALLBACK_MODELS" in env
            else d.llm_fallback_models
        ),
        llm_max_retries=int(env.get("LLM_MAX_RETRIES", d.llm_max_retries)),
        llm_max_tokens=int(env.get("LLM_MAX_TOKENS", d.llm_max_tokens)),
        llm_api_key=env.get("LLM_API_KEY") or env.get("OPENROUTER_API_KEY") or d.llm_api_key,
    )

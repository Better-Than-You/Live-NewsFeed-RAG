"""Streamlit front end for the news RAG demo (for Streamlit Community Cloud).

It builds a demo index from the frozen corpus on first start, then pulls new articles from
the live RSS feeds every `NEWSRAG_REFRESH_MINUTES` while the app is awake (0 disables this).
Questions are answered with the same `ask()` function the API uses. No LLM key is needed:
without one it answers extractively. Set `LLM_API_KEY` in the app's secrets to use a real model.
"""

import dataclasses
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

# Streamlit secrets become env vars before settings are read
for _name in (
    "LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL", "NEWSRAG_RETRIEVER",
    "NEWSRAG_REFRESH_MINUTES", "NEWSRAG_REFRESH_PER_FEED",
    "LLM_FALLBACK_MODELS", "LLM_MAX_RETRIES", "LLM_MAX_TOKENS",
):
    try:
        if _name in st.secrets:
            os.environ[_name] = str(st.secrets[_name])
    except Exception:  # noqa: BLE001  (no secrets file is fine)
        pass

from newsrag.ask import ask  # noqa: E402
from newsrag.config import get_settings  # noqa: E402
from newsrag.index.pipeline import index_articles, load_articles  # noqa: E402
from newsrag.index.store import get_collection, indexed_urls  # noqa: E402
from newsrag.ingest import load_feed_urls  # noqa: E402
from newsrag.refresh import Refresher  # noqa: E402

CORPUS = ROOT / "eval" / "corpus.jsonl"
FEEDS = ROOT / "data" / "feeds.txt"

st.set_page_config(page_title="Live News RAG", page_icon="📰")


def _utc_hhmm(ts: float) -> str:
    """Format an epoch time as HH:MM UTC."""
    return time.strftime("%H:%M UTC", time.gmtime(ts))


@st.cache_resource(show_spinner="Building the demo index (first start only, about a minute)...")
def load_index():
    """Index the frozen corpus into a temp Chroma directory and start the live refresh.

    Returns (settings, collection, refresher).
    """
    settings = dataclasses.replace(
        get_settings(), chroma_path=tempfile.mkdtemp(prefix="newsrag_"), feeds_path=str(FEEDS)
    )
    collection = get_collection(
        settings.chroma_path, settings.collection, model_name=settings.embed_model
    )
    index_articles(
        load_articles(str(CORPUS)), collection, settings.chunk_size, settings.chunk_overlap
    )
    refresher = Refresher(collection, settings, settings.refresh_minutes)
    refresher.start()
    return settings, collection, refresher


st.title("Live News RAG")

settings, collection, refresher = load_index()

if settings.refresh_minutes > 0:
    st.caption(
        "Ask a news question. The answer cites its sources. "
        "The index starts from a snapshot of 846 articles and pulls new articles from "
        f"{len(load_feed_urls(settings.feeds_path))} RSS feeds every {settings.refresh_minutes} minutes while the app is awake."
    )
else:
    st.caption(
        "Ask a news question. The answer cites its sources. "
        "This demo uses a frozen snapshot of 846 articles only; live refresh is off."
    )

last = refresher.last_result
last_text = "not yet" if last is None else f"{_utc_hhmm(last.finished_at)} (+{last.new_articles} new)"
if last is not None and last.error:
    last_text += " · last refresh failed"
next_at = refresher.next_run_at
next_text = _utc_hhmm(next_at) if next_at is not None else "off"
st.caption(
    f"Index: {len(indexed_urls(collection))} articles ({collection.count()} chunks) · "
    f"last refresh: {last_text} · next: {next_text}"
)

question = st.text_input("Question", placeholder="Why did Nvidia miss its quarterly filing deadline?")

if question.strip():
    with st.spinner("Searching..."):
        result = ask(question.strip(), settings=settings, collection=collection)
    st.markdown(result.text)
    details = [f"mode: {result.mode}"]
    if result.model:
        details.append(f"model: {result.model}")
    details.append(f"retrieval {result.retrieval_ms:.0f} ms · generation {result.generation_ms:.0f} ms")
    st.caption(" · ".join(details))
    if result.sources:
        st.subheader("Sources")
        for src in result.sources:
            st.markdown(f"[{src.index}] [{src.title}]({src.url}) · {src.source} · {src.published}")

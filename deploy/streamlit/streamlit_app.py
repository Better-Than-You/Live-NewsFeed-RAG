"""Streamlit front end for the news RAG demo (for Streamlit Community Cloud).

It builds a demo index from the frozen corpus on first start, then answers questions with
the same `ask()` function the API uses. No LLM key is needed: without one it answers
extractively. Set `LLM_API_KEY` in the app's secrets to use a real model.
"""

import dataclasses
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

# Streamlit secrets become env vars before settings are read
for _name in ("LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL", "NEWSRAG_RETRIEVER"):
    try:
        if _name in st.secrets:
            os.environ[_name] = str(st.secrets[_name])
    except Exception:  # noqa: BLE001  (no secrets file is fine)
        pass

from newsrag.ask import ask  # noqa: E402
from newsrag.config import get_settings  # noqa: E402
from newsrag.index.pipeline import index_articles, load_articles  # noqa: E402
from newsrag.index.store import get_collection  # noqa: E402

CORPUS = ROOT / "eval" / "corpus.jsonl"

st.set_page_config(page_title="Live News RAG", page_icon="📰")


@st.cache_resource(show_spinner="Building the demo index (first start only, about a minute)...")
def load_index():
    """Index the frozen corpus into a temp Chroma directory; return (settings, collection)."""
    settings = dataclasses.replace(
        get_settings(), chroma_path=tempfile.mkdtemp(prefix="newsrag_")
    )
    collection = get_collection(
        settings.chroma_path, settings.collection, model_name=settings.embed_model
    )
    index_articles(
        load_articles(str(CORPUS)), collection, settings.chunk_size, settings.chunk_overlap
    )
    return settings, collection


st.title("Live News RAG")
st.caption(
    "Ask a news question. The answer cites its sources. "
    "This demo searches a frozen snapshot of 846 articles, not live feeds."
)

settings, collection = load_index()
question = st.text_input("Question", placeholder="Why did Nvidia miss its quarterly filing deadline?")

if question.strip():
    with st.spinner("Searching..."):
        result = ask(question.strip(), settings=settings, collection=collection)
    st.markdown(result.text)
    st.caption(f"mode: {result.mode}")
    if result.sources:
        st.subheader("Sources")
        for src in result.sources:
            st.markdown(f"[{src.index}] [{src.title}]({src.url}) · {src.source} · {src.published}")

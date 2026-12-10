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
import streamlit.components.v1 as components  # noqa: E402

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

PAGE = ROOT / "src" / "newsrag" / "api" / "static" / "index.html"
BRIDGE = Path(__file__).with_name("bridge.js")
MAX_QUESTION = 500  # same limit as the API

st.set_page_config(page_title="Live News RAG", page_icon="📰", layout="wide")
# Let the chat page fill the window instead of sitting in Streamlit's padded column
st.markdown(
    """<style>
    header[data-testid="stHeader"] { display: none; }
    .stMain { overflow: hidden; }
    .block-container { padding: 0; max-width: 100%; }
    .stMainBlockContainer [data-testid="stVerticalBlock"] { gap: 0; }
    iframe[title$="newsrag_chat"] { width: 100% !important; height: calc(100dvh - 4px) !important; }
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def chat_component():
    """The API's chat page as a Streamlit component, so both front ends share one UI."""
    page = PAGE.read_text(encoding="utf-8")
    page = page.replace(
        "Answers are built from indexed articles and cite their sources.",
        "Answers cite their sources. This demo searches a frozen snapshot of 846 articles, "
        "not live feeds.",
    )
    # The date filter is hidden: on a frozen snapshot, "last day" soon matches nothing
    extra = "<style>#days { display: none; }</style>"
    extra += f"<script>{BRIDGE.read_text(encoding='utf-8')}</script>"
    folder = Path(tempfile.mkdtemp(prefix="newsrag_ui_"))
    (folder / "index.html").write_text(page.replace("</head>", extra + "</head>"), encoding="utf-8")
    return components.declare_component("newsrag_chat", path=str(folder))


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


settings, collection = load_index()
chat = chat_component()
asked = chat(
    chunks=collection.count(),
    reply=st.session_state.get("reply"),
    key="chat",
    default=None,
)

# A new question: answer it, then rerun so the page receives the reply
if asked and asked["id"] != st.session_state.get("reply", {}).get("id"):
    question = str(asked["question"]).strip()[:MAX_QUESTION]
    try:
        result = ask(question, settings=settings, collection=collection)
        data = dataclasses.asdict(result)
        data["answer"] = data.pop("text")
        st.session_state.reply = {"id": asked["id"], "data": data}
    except Exception as exc:  # noqa: BLE001  (show the failure in the chat, not a traceback)
        print(f"ask failed: {exc}")
        st.session_state.reply = {"id": asked["id"], "error": "the search failed"}
    st.rerun()

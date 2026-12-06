"""Tests for the FastAPI app: GET /health, POST /ask validation and behavior, and GET /.

The collection dependency is overridden with the temp Chroma fixture, and newsrag.ask's
get_settings is patched to a no-key, vector-retriever config so no LLM call and no
sentence-transformer or cross-encoder model is ever loaded.
"""

import importlib
import time as _real_time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from newsrag.api.app import app, collection_dep
from newsrag.config import Settings
from newsrag.dates import parse_published_ts
from newsrag.index.store import upsert_chunks
from newsrag.models import Chunk

ask_module = importlib.import_module("newsrag.ask")
app_module = importlib.import_module("newsrag.api.app")

CBC = "www.cbc.ca"
BBC = "www.bbc.com"
URL_CBC = "https://www.cbc.ca/news/election"
URL_BBC = "https://www.bbc.com/news/weather"
NOT_FOUND_TEXT = "I could not find anything relevant in the indexed news."
SOURCE_KEYS = {"index", "title", "url", "source", "published"}


def make_chunk(
    chunk_id: str,
    text: str,
    url: str,
    source: str,
    published: str = "2026-12-05T10:00:00Z",
    chunk_index: int = 0,
) -> Chunk:
    """Build a Chunk with explicit metadata."""
    return Chunk(
        id=chunk_id,
        text=text,
        url=url,
        title=f"Title for {chunk_id}",
        published=published,
        source=source,
        chunk_index=chunk_index,
    )


def populate(collection) -> None:
    """Two articles: a CBC election story and a BBC weather story."""
    upsert_chunks(
        collection,
        [
            make_chunk("cbc-1", "Election results were announced across the country.", URL_CBC, CBC),
            make_chunk("bbc-1", "Weather forecasts predict storms for the coming week.", URL_BBC, BBC),
        ],
    )


@pytest.fixture
def no_key_settings(monkeypatch) -> Settings:
    """Patch newsrag.ask.get_settings to vector search with no LLM key (extractive mode only)."""
    settings = replace(Settings(), retriever="vector", llm_api_key="")
    monkeypatch.setattr(ask_module, "get_settings", lambda: settings)
    return settings


@pytest.fixture
def client(collection, no_key_settings):
    """TestClient whose collection dependency returns this test's temp Chroma collection."""
    app.dependency_overrides[collection_dep] = lambda: collection
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


# --- GET /health ---------------------------------------------------------------


def test_health_reports_ok_and_chunk_count(client, collection) -> None:
    populate(collection)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["chunks"] == collection.count() == 2


def test_health_on_empty_collection_reports_zero(client, collection) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "chunks": 0}


# --- POST /ask: normal case ----------------------------------------------------


def test_ask_returns_answer_mode_and_sources(client, collection) -> None:
    populate(collection)
    resp = client.post("/ask", json={"question": "election results", "k": 2})
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body["answer"], str)
    assert body["answer"].strip() != ""
    assert body["mode"] == "extractive"
    assert isinstance(body["sources"], list)
    assert body["sources"], "expected at least one cited source"
    for src in body["sources"]:
        assert isinstance(src, dict)
        assert set(src) == SOURCE_KEYS
        assert isinstance(src["index"], int)
        assert isinstance(src["title"], str)
        assert isinstance(src["url"], str)
        assert isinstance(src["source"], str)
        assert isinstance(src["published"], str)


def test_ask_source_metadata_matches_stored_article(client, collection) -> None:
    populate(collection)
    resp = client.post("/ask", json={"question": "election results", "k": 1})
    (src,) = resp.json()["sources"]
    expected = {
        URL_CBC: ("Title for cbc-1", CBC, "2026-12-05T10:00:00Z"),
        URL_BBC: ("Title for bbc-1", BBC, "2026-12-05T10:00:00Z"),
    }
    assert src["url"] in expected
    assert (src["title"], src["source"], src["published"]) == expected[src["url"]]


def test_ask_optional_fields_accepted(client, collection) -> None:
    populate(collection)
    resp = client.post(
        "/ask",
        json={"question": "election", "source": CBC, "days": 365, "k": 5},
    )
    assert resp.status_code == 200


# --- POST /ask: empty input ----------------------------------------------------


def test_ask_on_empty_collection_returns_none_mode(client) -> None:
    resp = client.post("/ask", json={"question": "anything at all"})
    assert resp.status_code == 200
    body = resp.json()
    assert body == {
        "answer": NOT_FOUND_TEXT,
        "mode": "none",
        "sources": [],
        "model": "",
        "retrieval_ms": body["retrieval_ms"],
        "generation_ms": body["generation_ms"],
    }
    assert body["retrieval_ms"] >= 0.0
    assert body["generation_ms"] >= 0.0


def test_ask_empty_question_is_422(client, collection) -> None:
    populate(collection)
    resp = client.post("/ask", json={"question": ""})
    assert resp.status_code == 422


def test_ask_whitespace_only_question_currently_returns_200(client, collection) -> None:
    # Documents actual behavior: min_length=1 counts whitespace, so "   " passes validation
    # and ask() returns the "none" answer. A stricter API could reject it with 422.
    populate(collection)
    resp = client.post("/ask", json={"question": "   "})
    assert resp.status_code == 200
    assert resp.json()["mode"] == "none"


def test_ask_missing_question_is_422(client) -> None:
    resp = client.post("/ask", json={"k": 3})
    assert resp.status_code == 422


# --- POST /ask: bad input and bounds -------------------------------------------


def test_ask_question_longer_than_500_chars_is_422(client, collection) -> None:
    populate(collection)
    resp = client.post("/ask", json={"question": "a" * 501})
    assert resp.status_code == 422


def test_ask_question_exactly_500_chars_is_accepted(client, collection) -> None:
    populate(collection)
    resp = client.post("/ask", json={"question": "election " + "a" * 491})
    assert resp.status_code == 200


@pytest.mark.parametrize("days", [0, -1, 366])
def test_ask_days_out_of_range_is_422(client, collection, days: int) -> None:
    populate(collection)
    resp = client.post("/ask", json={"question": "election", "days": days})
    assert resp.status_code == 422


@pytest.mark.parametrize("days", [1, 365])
def test_ask_days_bounds_are_accepted(client, collection, days: int) -> None:
    populate(collection)
    resp = client.post("/ask", json={"question": "election", "days": days})
    assert resp.status_code == 200


@pytest.mark.parametrize("k", [0, -3, 21])
def test_ask_k_out_of_range_is_422(client, collection, k: int) -> None:
    populate(collection)
    resp = client.post("/ask", json={"question": "election", "k": k})
    assert resp.status_code == 422


@pytest.mark.parametrize("k", [1, 20])
def test_ask_k_bounds_are_accepted(client, collection, k: int) -> None:
    populate(collection)
    resp = client.post("/ask", json={"question": "election", "k": k})
    assert resp.status_code == 200


def test_ask_question_wrong_type_is_422(client) -> None:
    resp = client.post("/ask", json={"question": 12345})
    assert resp.status_code == 422


def test_ask_malformed_json_is_422(client) -> None:
    resp = client.post("/ask", content=b"{not json", headers={"content-type": "application/json"})
    assert resp.status_code == 422


# --- POST /ask: unknown fields -------------------------------------------------


def test_ask_unknown_fields_are_ignored(client, collection) -> None:
    # Documents actual behavior: pydantic's default extra="ignore" drops unknown keys, so the
    # request succeeds and the extra field has no effect.
    populate(collection)
    resp = client.post("/ask", json={"question": "election results", "k": 1, "bogus": "x"})
    assert resp.status_code == 200
    assert "bogus" not in resp.json()


# --- POST /ask: filters and duplicates -----------------------------------------


def test_ask_source_filter_restricts_sources(client, collection) -> None:
    populate(collection)
    resp = client.post("/ask", json={"question": "news", "source": BBC, "k": 10})
    assert resp.status_code == 200
    sources = resp.json()["sources"]
    assert sources, "expected at least one BBC source"
    assert all(s["source"] == BBC for s in sources)
    assert {s["url"] for s in sources} == {URL_BBC}


def test_ask_source_filter_matching_nothing_returns_none_mode(client, collection) -> None:
    populate(collection)
    resp = client.post("/ask", json={"question": "news", "source": "www.nowhere.example"})
    assert resp.status_code == 200
    assert resp.json()["mode"] == "none"
    assert resp.json()["sources"] == []


def test_ask_days_filter_excludes_old_articles(client, collection, monkeypatch) -> None:
    upsert_chunks(
        collection,
        [
            make_chunk("old", "Election story from long ago.", URL_CBC, CBC, "2020-01-01T00:00:00Z"),
        ],
    )
    # Pin the clock so the 1-day window is deterministic
    now = parse_published_ts("2026-12-06T00:00:00Z")
    monkeypatch.setattr(ask_module, "time", _FrozenTime(now))
    resp = client.post("/ask", json={"question": "election", "days": 1, "k": 5})
    assert resp.status_code == 200
    assert resp.json()["mode"] == "none"


def test_ask_duplicate_chunks_of_one_article_give_one_source(client, collection) -> None:
    upsert_chunks(
        collection,
        [
            make_chunk("dup-0", "Election results were announced today.", URL_CBC, CBC, chunk_index=0),
            make_chunk("dup-1", "Election turnout was high in every province.", URL_CBC, CBC, chunk_index=1),
        ],
    )
    resp = client.post("/ask", json={"question": "election", "k": 5})
    assert resp.status_code == 200
    sources = resp.json()["sources"]
    assert len(sources) == 1
    assert sources[0]["url"] == URL_CBC


# --- GET / ---------------------------------------------------------------------


def test_root_serves_chat_page(client) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert "Live News RAG" in resp.text


def test_root_falls_back_to_json_pointer_without_chat_page(client, monkeypatch) -> None:
    missing = Path("/nonexistent/newsrag/static/index.html")
    monkeypatch.setattr(app_module, "STATIC_INDEX", missing)
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json() == {"service": "Live News RAG", "docs": "/docs"}


class _FrozenTime:
    """Stand-in for the time module: time() is pinned, perf_counter() stays real (used for timings)."""

    def __init__(self, now: int) -> None:
        self._now = now

    def time(self) -> float:
        return float(self._now)

    def perf_counter(self) -> float:
        return _real_time.perf_counter()


def test_ask_response_includes_model_and_latency(client, collection) -> None:
    populate(collection)
    resp = client.post("/ask", json={"question": "election results", "k": 2})
    body = resp.json()
    assert body["model"] == ""  # extractive answer: no model
    assert isinstance(body["retrieval_ms"], float)
    assert isinstance(body["generation_ms"], float)
    assert body["retrieval_ms"] >= 0.0
    assert body["generation_ms"] >= 0.0

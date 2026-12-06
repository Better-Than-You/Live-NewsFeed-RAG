"""Tests for newsrag.ask: ask() filters and wiring, and format_answer() rendering."""

import time as _real_time
from dataclasses import replace

import newsrag.ask as ask_module
from newsrag.ask import ask, format_answer
from newsrag.config import Settings
from newsrag.dates import parse_published_ts
from newsrag.index.store import upsert_chunks
from newsrag.models import Answer, Chunk, Source

CBC = "www.cbc.ca"
BBC = "www.bbc.com"

URL_CBC_NEW = "https://www.cbc.ca/news/election-new"
URL_BBC = "https://www.bbc.com/news/weather"
URL_CBC_OLD = "https://www.cbc.ca/news/election-old"

NOW_TEXT = "2026-12-06T00:00:00Z"


def no_key_settings() -> Settings:
    """Settings with no API key (ask() never reaches an LLM) and plain vector search."""
    return replace(Settings(), retriever="vector")


def make_chunk(
    chunk_id: str,
    text: str,
    url: str,
    source: str,
    published: str,
    title: str,
    chunk_index: int = 0,
) -> Chunk:
    """Build a Chunk with explicit metadata."""
    return Chunk(
        id=chunk_id,
        text=text,
        url=url,
        title=title,
        published=published,
        source=source,
        chunk_index=chunk_index,
    )


def populate(collection) -> None:
    """Insert three chunks: two CBC (new and old) and one BBC (mid-date)."""
    upsert_chunks(
        collection,
        [
            make_chunk(
                "cbc-new",
                "Election results were announced across the country today.",
                URL_CBC_NEW,
                CBC,
                "2026-12-05T10:00:00Z",
                "Election results today",
            ),
            make_chunk(
                "bbc-mid",
                "Weather forecasts predict storms for the coming week.",
                URL_BBC,
                BBC,
                "2026-12-03T10:00:00Z",
                "Weather outlook",
            ),
            make_chunk(
                "cbc-old",
                "Archived election story from November covering the vote.",
                URL_CBC_OLD,
                CBC,
                "2026-11-01T00:00:00Z",
                "Old election story",
            ),
        ],
    )


class FakeTime:
    """Stand-in for the time module: time() is pinned, perf_counter() stays real (used for timings)."""

    def __init__(self, now: int) -> None:
        self._now = now

    def time(self) -> float:
        return float(self._now)

    def perf_counter(self) -> float:
        return _real_time.perf_counter()


def freeze_now(monkeypatch) -> int:
    """Pin newsrag.ask's clock to NOW_TEXT and return that epoch second."""
    now = parse_published_ts(NOW_TEXT)
    monkeypatch.setattr(ask_module, "time", FakeTime(now))
    return now


def urls_of(ans: Answer) -> set[str]:
    return {s.url for s in ans.sources}


# --- normal case ---------------------------------------------------------------


def test_ask_returns_answer_with_sources(collection) -> None:
    populate(collection)
    ans = ask("election results", settings=no_key_settings(), collection=collection)
    assert isinstance(ans, Answer)
    assert ans.mode == "extractive"
    assert len(ans.sources) >= 1
    assert all(isinstance(s, Source) for s in ans.sources)
    # sources keep their original [n] numbers, so they may skip numbers when uncited
    assert len({s.index for s in ans.sources}) == len(ans.sources)
    assert all(s.index >= 1 for s in ans.sources)
    assert ans.text.strip() != ""


def test_ask_sources_carry_article_metadata(collection) -> None:
    populate(collection)
    ans = ask("election results", settings=no_key_settings(), collection=collection, k=1)
    (src,) = ans.sources
    # The fake embedding is length-based, so any stored article may be top-1; check its metadata.
    expected = {
        URL_CBC_NEW: ("Election results today", CBC, "2026-12-05T10:00:00Z"),
        URL_BBC: ("Weather outlook", BBC, "2026-12-03T10:00:00Z"),
        URL_CBC_OLD: ("Old election story", CBC, "2026-11-01T00:00:00Z"),
    }
    assert src.url in expected
    assert (src.title, src.source, src.published) == expected[src.url]


# --- empty input / bad input ---------------------------------------------------


def test_ask_on_empty_collection_returns_none_mode(collection) -> None:
    ans = ask("election results", settings=no_key_settings(), collection=collection)
    assert ans.mode == "none"
    assert ans.sources == []


def test_ask_blank_question_returns_none_mode(collection) -> None:
    populate(collection)
    ans = ask("   ", settings=no_key_settings(), collection=collection)
    assert ans.mode == "none"
    assert ans.sources == []


def test_ask_with_source_matching_nothing_returns_none_mode(collection) -> None:
    populate(collection)
    ans = ask(
        "election results",
        settings=no_key_settings(),
        collection=collection,
        source="www.nonexistent.example",
    )
    assert ans.mode == "none"
    assert ans.sources == []


# --- duplicate input -----------------------------------------------------------


def test_ask_duplicate_chunks_of_one_article_give_one_source(collection) -> None:
    upsert_chunks(
        collection,
        [
            make_chunk(
                "dup-0",
                "Election results were announced today.",
                URL_CBC_NEW,
                CBC,
                "2026-12-05T10:00:00Z",
                "Election results today",
                chunk_index=0,
            ),
            make_chunk(
                "dup-1",
                "Election turnout was high in every province.",
                URL_CBC_NEW,
                CBC,
                "2026-12-05T10:00:00Z",
                "Election results today",
                chunk_index=1,
            ),
        ],
    )
    ans = ask("election", settings=no_key_settings(), collection=collection, k=5)
    assert len(ans.sources) == 1
    assert ans.sources[0].url == URL_CBC_NEW


# --- source filter -------------------------------------------------------------


def test_source_filter_restricts_sources(collection) -> None:
    populate(collection)
    ans = ask(
        "news",
        settings=no_key_settings(),
        collection=collection,
        source=BBC,
        k=10,
    )
    assert ans.sources, "expected at least one BBC source"
    assert all(s.source == BBC for s in ans.sources)
    assert urls_of(ans) == {URL_BBC}


def test_source_filter_keeps_all_matching_articles(collection) -> None:
    populate(collection)
    ans = ask("election", settings=no_key_settings(), collection=collection, source=CBC, k=10)
    assert urls_of(ans) == {URL_CBC_NEW, URL_CBC_OLD}
    assert all(s.source == CBC for s in ans.sources)


# --- days filter ---------------------------------------------------------------


def test_days_filter_excludes_old_chunks(collection, monkeypatch) -> None:
    populate(collection)
    freeze_now(monkeypatch)
    # Window: 2026-12-04 00:00 onward. Keeps cbc-new (12-05), drops bbc-mid (12-03) and cbc-old (11-01).
    ans = ask("news election", settings=no_key_settings(), collection=collection, days=2, k=10)
    assert urls_of(ans) == {URL_CBC_NEW}


def test_days_filter_wider_window_keeps_mid_but_not_oldest(collection, monkeypatch) -> None:
    populate(collection)
    freeze_now(monkeypatch)
    # Window: 2026-11-06 00:00 onward. Keeps cbc-new and bbc-mid, drops cbc-old (11-01).
    ans = ask("news election", settings=no_key_settings(), collection=collection, days=30, k=10)
    assert urls_of(ans) <= {URL_CBC_NEW, URL_BBC}
    assert URL_CBC_OLD not in urls_of(ans)


def test_days_filter_combines_with_source_filter(collection, monkeypatch) -> None:
    populate(collection)
    freeze_now(monkeypatch)
    ans = ask(
        "news election",
        settings=no_key_settings(),
        collection=collection,
        source=BBC,
        days=2,
        k=10,
    )
    assert ans.mode == "none"
    assert ans.sources == []


def test_no_days_filter_keeps_old_chunks(collection, monkeypatch) -> None:
    populate(collection)
    freeze_now(monkeypatch)
    ans = ask("news election", settings=no_key_settings(), collection=collection, k=10)
    assert URL_CBC_OLD in urls_of(ans)


# --- k limit -------------------------------------------------------------------


def test_k_one_limits_retrieved_chunks(collection) -> None:
    populate(collection)
    ans = ask("election results", settings=no_key_settings(), collection=collection, k=1)
    assert len(ans.sources) == 1


def test_k_larger_than_corpus_returns_all_articles(collection) -> None:
    populate(collection)
    from newsrag.retrieve.retriever import retrieve

    chunks = retrieve(collection, "election results", k=50)  # ask() lists only cited sources
    assert {c.url for c in chunks} == {URL_CBC_NEW, URL_BBC, URL_CBC_OLD}


# --- format_answer -------------------------------------------------------------


def make_answer(mode: str = "extractive") -> Answer:
    sources = [
        Source(
            index=1,
            title="Election results today",
            url=URL_CBC_NEW,
            source=CBC,
            published="2026-12-05T10:00:00Z",
        ),
        Source(
            index=2,
            title="Weather outlook",
            url=URL_BBC,
            source=BBC,
            published="2026-12-03T10:00:00Z",
        ),
    ]
    return Answer(text="Results were announced [1].", sources=sources, mode=mode)


def test_format_answer_contains_body_sources_and_mode() -> None:
    out = format_answer(make_answer(mode="llm"))
    assert "Results were announced [1]." in out
    assert "Sources:" in out
    assert "(mode: llm, retrieval 0 ms, generation 0 ms)" in out


def test_format_answer_source_lines_use_expected_layout() -> None:
    lines = format_answer(make_answer()).splitlines()
    assert f"[1] Election results today - {CBC} (2026-12-05T10:00:00Z) {URL_CBC_NEW}" in lines
    assert f"[2] Weather outlook - {BBC} (2026-12-03T10:00:00Z) {URL_BBC}" in lines


def test_format_answer_body_comes_first_and_mode_last() -> None:
    lines = format_answer(make_answer()).splitlines()
    assert lines[0] == "Results were announced [1]."
    assert lines[-1] == "(mode: extractive, retrieval 0 ms, generation 0 ms)"


def test_format_answer_without_sources_has_no_sources_header() -> None:
    ans = Answer(text="I could not find anything relevant in the indexed news.", sources=[], mode="none")
    out = format_answer(ans)
    assert "Sources:" not in out
    assert "[1]" not in out
    assert out.splitlines() == [
        "I could not find anything relevant in the indexed news.",
        "(mode: none, retrieval 0 ms, generation 0 ms)",
    ]


def test_format_answer_empty_text_still_renders_mode() -> None:
    out = format_answer(Answer(text="", sources=[], mode="none"))
    assert out.endswith("(mode: none, retrieval 0 ms, generation 0 ms)")
    assert "Sources:" not in out


# --- latency fields ------------------------------------------------------------


def test_ask_returns_non_negative_retrieval_and_generation_ms(collection, monkeypatch) -> None:
    populate(collection)
    seen: dict = {}

    def fake_search(coll, question, k, source, since_ts, strategy):
        seen["strategy"] = strategy
        return []

    def fake_answer(question, chunks, settings):
        return Answer(text="none", sources=[], mode="none")

    monkeypatch.setattr(ask_module, "search", fake_search)
    monkeypatch.setattr(ask_module, "answer", fake_answer)
    ans = ask("election", settings=no_key_settings(), collection=collection)
    assert seen["strategy"] == "vector"
    assert isinstance(ans.retrieval_ms, float)
    assert isinstance(ans.generation_ms, float)
    assert ans.retrieval_ms >= 0.0
    assert ans.generation_ms >= 0.0


def test_ask_keeps_model_from_answer(collection, monkeypatch) -> None:
    populate(collection)
    monkeypatch.setattr(
        ask_module,
        "answer",
        lambda q, chunks, settings: Answer(text="x [1]", sources=[], mode="llm", model="m/x:free"),
    )
    ans = ask("election", settings=no_key_settings(), collection=collection)
    assert ans.model == "m/x:free"


def test_format_answer_shows_model_only_when_set() -> None:
    with_model = Answer(text="Body.", sources=[], mode="llm", model="m/x:free", retrieval_ms=12.4, generation_ms=980.6)
    assert format_answer(with_model).splitlines()[-1] == (
        "(mode: llm, model: m/x:free, retrieval 12 ms, generation 981 ms)"
    )
    without_model = Answer(text="Body.", sources=[], mode="extractive", retrieval_ms=3.0, generation_ms=1.0)
    assert format_answer(without_model).splitlines()[-1] == (
        "(mode: extractive, retrieval 3 ms, generation 1 ms)"
    )

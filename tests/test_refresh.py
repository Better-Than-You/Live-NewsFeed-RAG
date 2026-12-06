"""Tests for newsrag.refresh: one-shot refresh, the timer class, and error handling. No network."""

import threading
import time
from typing import Any

from newsrag.config import Settings
from newsrag.index.store import indexed_urls
from newsrag.models import Article
from newsrag.refresh import Refresher, RefreshResult, refresh_once

LONG = "Markets moved sharply today as analysts weighed new data on inflation. " * 6  # > 200 chars
FEED = "https://www.cbc.ca/rss/world.xml"
URL_1 = "https://www.cbc.ca/news/refresh-1"
URL_2 = "https://www.cbc.ca/news/refresh-2"


def make_articles() -> list[Article]:
    return [
        Article(url=URL_1, title="First story", published="2026-12-01T10:00:00Z",
                source="www.cbc.ca", text=LONG),
        Article(url=URL_2, title="Second story", published="2026-12-01T11:00:00Z",
                source="www.cbc.ca", text=LONG + " More detail."),
    ]


def fake_ingest_factory(articles: list[Article], calls: list[dict[str, Any]]):
    """Return an ingest_fn that records its keyword arguments and returns `articles`."""

    def fake_ingest(feed_urls: list[str], per_feed: int = 5, workers: int = 8,
                    skip_urls: set[str] | None = None) -> list[Article]:
        calls.append({"feed_urls": feed_urls, "per_feed": per_feed, "skip_urls": skip_urls})
        return list(articles)

    return fake_ingest


def test_refresh_once_indexes_new_articles(collection: Any) -> None:
    calls: list[dict[str, Any]] = []
    fake = fake_ingest_factory(make_articles(), calls)
    settings = Settings()
    before = collection.count()

    result = refresh_once(collection, settings, ingest_fn=fake, feed_urls=[FEED])

    assert result.error == ""
    assert result.new_articles == 2
    assert result.new_chunks > 0
    assert result.scraped == 2
    assert result.duration_s >= 0
    assert collection.count() > before
    assert indexed_urls(collection) == {URL_1, URL_2}
    assert calls[0]["feed_urls"] == [FEED]
    assert calls[0]["per_feed"] == settings.refresh_per_feed


def test_repeat_refresh_adds_nothing(collection: Any) -> None:
    fake = fake_ingest_factory(make_articles(), [])
    refresh_once(collection, Settings(), ingest_fn=fake, feed_urls=[FEED])
    count_after_first = collection.count()

    result = refresh_once(collection, Settings(), ingest_fn=fake, feed_urls=[FEED])

    assert result.error == ""
    assert result.new_articles == 0
    assert result.new_chunks == 0
    assert collection.count() == count_after_first


def test_ingest_receives_already_indexed_urls_as_skip(collection: Any) -> None:
    fake = fake_ingest_factory(make_articles(), [])
    refresh_once(collection, Settings(), ingest_fn=fake, feed_urls=[FEED])

    calls: list[dict[str, Any]] = []
    refresh_once(collection, Settings(), ingest_fn=fake_ingest_factory([], calls),
                 feed_urls=[FEED])

    assert calls[0]["skip_urls"] == {URL_1, URL_2}


def test_ingest_exception_sets_error_and_does_not_raise(collection: Any) -> None:
    def boom(feed_urls: list[str], **kwargs: Any) -> list[Article]:
        raise RuntimeError("feed server down")

    result = refresh_once(collection, Settings(), ingest_fn=boom, feed_urls=[FEED])

    assert result.error == "RuntimeError: feed server down"
    assert result.new_articles == 0
    assert result.new_chunks == 0
    assert collection.count() == 0


def make_result(**overrides: Any) -> RefreshResult:
    base = dict(new_articles=1, new_chunks=2, scraped=1, duration_s=0.0, finished_at=0.0)
    base.update(overrides)
    return RefreshResult(**base)


def test_run_now_stores_last_result(collection: Any) -> None:
    fake = fake_ingest_factory(make_articles(), [])
    refresher = Refresher(
        collection, Settings(), interval_min=0,
        refresh_fn=lambda coll, s: refresh_once(coll, s, ingest_fn=fake, feed_urls=[FEED]),
    )
    assert refresher.last_result is None

    result = refresher.run_now()

    assert refresher.last_result is result
    assert result.new_articles == 2
    assert refresher.next_run_at is None


def test_run_now_turns_refresh_fn_exception_into_error(collection: Any) -> None:
    def broken(coll: Any, s: Settings) -> RefreshResult:
        raise ValueError("bad feed list")

    refresher = Refresher(collection, Settings(), interval_min=0, refresh_fn=broken)
    result = refresher.run_now()

    assert result.error == "ValueError: bad feed list"
    assert refresher.last_result is result


def test_zero_interval_starts_no_thread(collection: Any) -> None:
    calls: list[int] = []
    refresher = Refresher(collection, Settings(), interval_min=0,
                          refresh_fn=lambda coll, s: calls.append(1) or make_result())
    refresher.start()

    assert refresher._thread is None
    assert refresher.next_run_at is None
    assert calls == []


def test_timer_runs_refresh_fn_and_stops_promptly(collection: Any) -> None:
    ran = threading.Event()

    def fake_refresh(coll: Any, s: Settings) -> RefreshResult:
        ran.set()
        return make_result()

    refresher = Refresher(collection, Settings(), interval_min=1, refresh_fn=fake_refresh)
    refresher._interval_s = 0.01
    refresher.start()
    try:
        assert ran.wait(timeout=2), "timer never ran the refresh function"
        assert refresher.last_result is not None
    finally:
        began = time.monotonic()
        refresher.stop()
        elapsed = time.monotonic() - began
    assert elapsed < 1.0, "stop() did not return within 1s"
    assert refresher._thread is not None and not refresher._thread.is_alive()
    assert refresher.next_run_at is None


def test_start_is_idempotent(collection: Any) -> None:
    refresher = Refresher(collection, Settings(), interval_min=1,
                          refresh_fn=lambda coll, s: make_result())
    refresher._interval_s = 60  # long wait: the thread just sits until stop()
    refresher.start()
    first = refresher._thread
    try:
        refresher.start()
        assert refresher._thread is first
        assert refresher.next_run_at is not None
    finally:
        refresher.stop()

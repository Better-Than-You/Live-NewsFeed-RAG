"""Live refresh: pull new RSS articles into an existing collection, once or on a timer."""

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from newsrag.config import Settings
from newsrag.index.pipeline import index_articles
from newsrag.index.store import indexed_urls
from newsrag.ingest import ingest, load_feed_urls


@dataclass(frozen=True)
class RefreshResult:
    """Outcome of one refresh pass."""

    new_articles: int
    new_chunks: int
    scraped: int  # articles returned by ingest
    duration_s: float
    finished_at: float  # time.time() when done
    error: str = ""  # "ExcType: message" if the pass failed


def refresh_once(
    collection: Any,
    settings: Settings,
    ingest_fn: Callable[..., list] = ingest,
    feed_urls: list[str] | None = None,
) -> RefreshResult:
    """Fetch feeds, skip already-indexed URLs, scrape, and index. Never raises."""
    started = time.time()
    try:
        urls = feed_urls if feed_urls is not None else load_feed_urls(settings.feeds_path)
        articles = ingest_fn(
            urls,
            per_feed=settings.refresh_per_feed,
            skip_urls=indexed_urls(collection),
        )
        new_articles, new_chunks = index_articles(
            articles, collection, settings.chunk_size, settings.chunk_overlap
        )
        finished = time.time()
        return RefreshResult(
            new_articles=new_articles,
            new_chunks=new_chunks,
            scraped=len(articles),
            duration_s=finished - started,
            finished_at=finished,
        )
    except Exception as exc:  # noqa: BLE001  (a failed pass must not kill the timer)
        finished = time.time()
        return RefreshResult(
            new_articles=0,
            new_chunks=0,
            scraped=0,
            duration_s=finished - started,
            finished_at=finished,
            error=f"{type(exc).__name__}: {exc}",
        )


def _log(result: RefreshResult) -> None:
    """Print one summary line for a refresh pass."""
    if result.error:
        print(f"[refresh] failed: {result.error}", flush=True)
    else:
        print(
            f"[refresh] +{result.new_articles} articles, +{result.new_chunks} chunks "
            f"in {result.duration_s:.1f}s",
            flush=True,
        )


class Refresher:
    """Runs refresh_fn every interval_min minutes on a daemon thread; keeps the last result."""

    def __init__(
        self,
        collection: Any,
        settings: Settings,
        interval_min: int,
        refresh_fn: Callable[[Any, Settings], RefreshResult] = refresh_once,
    ) -> None:
        self._collection = collection
        self._settings = settings
        self._refresh_fn = refresh_fn
        self._interval_s = interval_min * 60  # tests override this
        self._run_lock = threading.Lock()  # passes never overlap
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_result: RefreshResult | None = None
        self._next_run_at: float | None = None

    def start(self) -> None:
        """Start the background timer. Idempotent; starts no thread when the interval is 0."""
        if self._interval_s <= 0:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="newsrag-refresh", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Ask the timer thread to exit and wait briefly for it."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._next_run_at = None

    def run_now(self) -> RefreshResult:
        """Run one refresh pass now (serialised with timer passes) and store it as last_result."""
        with self._run_lock:
            try:
                result = self._refresh_fn(self._collection, self._settings)
            except Exception as exc:  # noqa: BLE001  (refresh_fn is injectable)
                now = time.time()
                result = RefreshResult(0, 0, 0, 0.0, now, error=f"{type(exc).__name__}: {exc}")
            self._last_result = result
        _log(result)
        return result

    @property
    def last_result(self) -> RefreshResult | None:
        """Result of the most recent pass, or None if no pass has finished."""
        return self._last_result

    @property
    def next_run_at(self) -> float | None:
        """time.time() of the next timer pass, or None when the timer is not running."""
        if self._thread is None or not self._thread.is_alive():
            return None
        return self._next_run_at

    def _loop(self) -> None:
        """Wait one interval, run a pass, repeat until stopped."""
        while True:
            self._next_run_at = time.time() + self._interval_s
            if self._stop.wait(self._interval_s):
                break
            self.run_now()

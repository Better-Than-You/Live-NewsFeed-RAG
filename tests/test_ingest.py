"""Tests for newsrag.ingest.ingest: skip_urls, default behaviour, and content dedup. No network."""

import pytest

import newsrag.ingest as ingest_mod

FEED_A = "https://www.cbc.ca/rss/a.xml"
FEED_B = "https://www.bbc.co.uk/rss/b.xml"
LONG = "word " * 60  # well over MIN_TEXT_CHARS


@pytest.fixture
def fake_net(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """Replace feed fetching and scraping with fakes; record every scraped URL."""
    feeds = {
        FEED_A: [
            {"url": "https://www.cbc.ca/news/1", "title": "One", "published": "p1"},
            {"url": "https://www.cbc.ca/news/2", "title": "Two", "published": "p2"},
        ],
        FEED_B: [
            {"url": "https://www.bbc.co.uk/news/3", "title": "Three", "published": "p3"},
        ],
    }
    scraped: list[str] = []

    def fake_fetch(feed_url: str, limit: int = 5) -> list[dict]:
        return list(feeds[feed_url])[:limit]

    def fake_scrape(url: str) -> str:
        scraped.append(url)
        return LONG + url  # distinct text per URL

    monkeypatch.setattr(ingest_mod, "fetch_entries", fake_fetch)
    monkeypatch.setattr(ingest_mod, "scrape_article", fake_scrape)
    return {"scraped": scraped}


def test_no_skip_keeps_old_behaviour(fake_net: dict[str, list[str]]) -> None:
    articles = ingest_mod.ingest([FEED_A, FEED_B], per_feed=5)
    assert [a.url for a in articles] == [
        "https://www.cbc.ca/news/1",
        "https://www.cbc.ca/news/2",
        "https://www.bbc.co.uk/news/3",
    ]
    assert sorted(fake_net["scraped"]) == sorted(a.url for a in articles)


def test_explicit_none_skip_keeps_old_behaviour(fake_net: dict[str, list[str]]) -> None:
    articles = ingest_mod.ingest([FEED_A], per_feed=5, skip_urls=None)
    assert len(articles) == 2


def test_skip_urls_are_never_scraped_or_returned(fake_net: dict[str, list[str]]) -> None:
    skip = {"https://www.cbc.ca/news/1", "https://www.bbc.co.uk/news/3"}
    articles = ingest_mod.ingest([FEED_A, FEED_B], per_feed=5, skip_urls=skip)
    assert [a.url for a in articles] == ["https://www.cbc.ca/news/2"]
    assert fake_net["scraped"] == ["https://www.cbc.ca/news/2"]


def test_empty_skip_set_changes_nothing(fake_net: dict[str, list[str]]) -> None:
    articles = ingest_mod.ingest([FEED_A], per_feed=5, skip_urls=set())
    assert len(articles) == 2


def test_same_title_and_text_under_two_urls_kept_once(monkeypatch: pytest.MonkeyPatch) -> None:
    feeds = {
        FEED_A: [{"url": "https://www.cbc.ca/news/x", "title": "Same Story", "published": "p"}],
        FEED_B: [{"url": "https://www.bbc.co.uk/news/y", "title": "same story!", "published": "p"}],
    }
    monkeypatch.setattr(ingest_mod, "fetch_entries", lambda u, limit=5: feeds[u])
    monkeypatch.setattr(ingest_mod, "scrape_article", lambda url: LONG)  # identical text
    articles = ingest_mod.ingest([FEED_A, FEED_B], per_feed=5)
    assert len(articles) == 1
    assert articles[0].url == "https://www.cbc.ca/news/x"  # first wins

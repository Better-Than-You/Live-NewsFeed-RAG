"""Demo RSS ingestion: read feed list, fetch entries, scrape articles, save JSONL."""

import json
import os
from dataclasses import asdict
from urllib.parse import urlparse

import feedparser
import requests
from newspaper import Article as NewsArticle

from newsrag.models import Article

MAX_FEEDS = 5  # demo: only use the first N feeds from the list
MIN_TEXT_CHARS = 200  # skip articles shorter than this (paywalls, stubs)


def load_feed_urls(path: str = "data/feeds.txt") -> list[str]:
    """Read feed URLs from a text file, one per line, skipping blanks and '#' comments."""
    urls: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            # skip blank lines and comment lines
            if not line or line.startswith("#"):
                continue
            urls.append(line)
    return urls


def fetch_entries(feed_url: str, limit: int = 5) -> list[dict]:
    """Download an RSS feed and return up to `limit` entries as dicts with url, title, published."""
    try:
        # download the feed XML over HTTP (with a timeout so we never hang)
        response = requests.get(feed_url, timeout=10)
        response.raise_for_status()
        # parse the XML into entries
        parsed = feedparser.parse(response.text)
        entries = []
        for entry in parsed.entries[:limit]:
            entries.append({
                "url": entry.get("link", ""),
                "title": entry.get("title", ""),
                "published": entry.get("published", ""),
            })
        return entries
    except Exception as exc:
        print(f"  [feed error] {feed_url}: {exc}")
        return []


def scrape_article(url: str) -> str:
    """Download a web page and return the main article text, or "" on failure."""
    try:
        # newspaper strips menus, ads, and boilerplate and keeps the article body
        article = NewsArticle(url)
        article.download()
        article.parse()
        return article.text
    except Exception as exc:
        print(f"  [scrape error] {url}: {exc}")
        return ""


def ingest(feed_urls: list[str], per_feed: int = 5) -> list[Article]:
    """Fetch entries from each feed, scrape their text, and return the articles kept."""
    articles: list[Article] = []
    seen_urls: set[str] = set()  # dedupe across all feeds in this run

    for feed_url in feed_urls:
        entries = fetch_entries(feed_url, limit=per_feed)
        kept = 0
        for entry in entries:
            url = entry["url"]
            # skip URLs we already processed in this run
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)

            text = scrape_article(url)
            # too short means a stub, a paywall, or a failed scrape
            if len(text) < MIN_TEXT_CHARS:
                continue

            # source = the feed's domain, e.g. "www.cbc.ca"
            source = urlparse(feed_url).netloc
            articles.append(Article(
                url=url,
                title=entry["title"],
                published=entry["published"],
                source=source,
                text=text,
            ))
            kept += 1

        print(f"[{feed_url}] {len(entries)} entries, {kept} articles kept")

    return articles


def save_jsonl(articles: list[Article], path: str = "data/articles.jsonl") -> None:
    """Write articles to a JSONL file, one JSON object per line."""
    # make sure the output folder exists
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for article in articles:
            # ensure_ascii=False keeps non-English text readable in the file
            f.write(json.dumps(asdict(article), ensure_ascii=False) + "\n")


def main() -> None:
    """Run the demo: load feeds, ingest the first MAX_FEEDS, save to JSONL, print a summary."""
    out_path = "data/articles.jsonl"
    feed_urls = load_feed_urls()[:MAX_FEEDS]
    articles = ingest(feed_urls)
    save_jsonl(articles, out_path)
    print(f"{len(articles)} articles from {len(feed_urls)} feeds saved to {out_path}")


if __name__ == "__main__":
    main()

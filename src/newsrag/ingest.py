"""RSS ingestion: read feed list, fetch entries, scrape articles in parallel, save JSONL."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from urllib.parse import urlparse

import feedparser
import requests
from newspaper import Article as NewsArticle

from newsrag.config import get_settings
from newsrag.dedup import dedupe_articles
from newsrag.models import Article

MIN_TEXT_CHARS = 200  # skip articles shorter than this (paywalls, stubs)
SCRAPE_TIMEOUT_S = 15  # per-request timeout for article downloads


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
        article = NewsArticle(url, request_timeout=SCRAPE_TIMEOUT_S)
        article.download()
        article.parse()
        return article.text
    except Exception as exc:
        print(f"  [scrape error] {url}: {exc}")
        return ""


def ingest(
    feed_urls: list[str],
    per_feed: int = 5,
    workers: int = 8,
    skip_urls: set[str] | None = None,
) -> list[Article]:
    """Fetch entries from all feeds and scrape their text in parallel; return the articles kept.

    Output order follows feed order, then entry order. A URL seen in several feeds
    is scraped once and attributed to the first feed that listed it.
    Articles with the same normalised title and text are kept once (first wins).
    URLs in `skip_urls` (e.g. already indexed) are never scraped or returned.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # 1. fetch all feeds in parallel (pool.map keeps feed order)
        feed_entries = list(pool.map(lambda u: fetch_entries(u, limit=per_feed), feed_urls))

        # 2. dedupe URLs across feeds before scraping; first occurrence wins
        candidates: list[tuple[int, dict]] = []  # (feed index, entry)
        seen_urls: set[str] = set()
        skip = skip_urls or set()
        for i, entries in enumerate(feed_entries):
            for entry in entries:
                url = entry["url"]
                if not url or url in seen_urls or url in skip:
                    continue
                seen_urls.add(url)
                candidates.append((i, entry))

        # 3. scrape all unique URLs in parallel (results keep candidate order)
        texts = list(pool.map(scrape_article, [entry["url"] for _, entry in candidates]))

    # 4. keep long-enough texts and build records, in deterministic order
    articles: list[Article] = []
    kept = [0] * len(feed_urls)
    for (i, entry), text in zip(candidates, texts):
        # too short means a stub, a paywall, or a failed scrape
        if len(text) < MIN_TEXT_CHARS:
            continue
        # source = the feed's domain, e.g. "www.cbc.ca"
        articles.append(Article(
            url=entry["url"],
            title=entry["title"],
            published=entry["published"],
            source=urlparse(feed_urls[i]).netloc,
            text=text,
        ))
        kept[i] += 1

    # dedupe by content before printing, so the summary reflects what is returned
    articles, dropped = dedupe_articles(articles)

    # 5. per-feed progress, printed once all results are gathered (no interleaving)
    for i, feed_url in enumerate(feed_urls):
        print(f"[{feed_url}] {len(feed_entries[i])} entries, {kept[i]} articles kept")
    if dropped > 0:
        print(f"{dropped} duplicate articles dropped (same title and text)")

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
    """CLI: load feeds, ingest them, save to JSONL, print a summary."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Fetch RSS feeds, scrape articles, save JSONL.")
    parser.add_argument("--max-feeds", type=int, default=0,
                        help="use only the first N feeds (0 = all feeds)")
    parser.add_argument("--per-feed", type=int, default=5,
                        help="max entries to read from each feed")
    parser.add_argument("--out", default=settings.articles_path,
                        help="output JSONL path")
    parser.add_argument("--feeds", default=settings.feeds_path,
                        help="feed list file, one URL per line")
    args = parser.parse_args()

    feed_urls = load_feed_urls(args.feeds)
    if args.max_feeds > 0:
        feed_urls = feed_urls[:args.max_feeds]
    articles = ingest(feed_urls, per_feed=args.per_feed)
    save_jsonl(articles, args.out)
    print(f"{len(articles)} articles from {len(feed_urls)} feeds saved to {args.out}")


if __name__ == "__main__":
    main()

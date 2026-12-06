"""Content dedup: a stable hash of an article's normalised title and body."""

import hashlib
import re

from newsrag.models import Article

_TOKEN_RE = re.compile(r"[^\W_]+")  # runs of unicode letters and digits


def normalise(text: str) -> str:
    """Lowercase, keep only alphanumeric tokens, join with single spaces."""
    return " ".join(_TOKEN_RE.findall(text.lower()))


def content_hash(title: str, text: str) -> str:
    """Return sha256 hex of the normalised title and text, joined by a newline."""
    payload = normalise(title) + "\n" + normalise(text)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def dedupe_articles(articles: list[Article]) -> tuple[list[Article], int]:
    """Keep the first article per content hash, preserving order; return (kept, number_dropped)."""
    seen: set[str] = set()
    kept: list[Article] = []
    for article in articles:
        h = content_hash(article.title, article.text)
        if h in seen:
            continue
        seen.add(h)
        kept.append(article)
    return kept, len(articles) - len(kept)

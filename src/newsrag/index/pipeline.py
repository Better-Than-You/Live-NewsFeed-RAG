"""Index pipeline: read articles from JSONL, chunk them, and upsert into Chroma."""

import json
from typing import Any

from newsrag.config import get_settings
from newsrag.dedup import content_hash
from newsrag.index.chunker import chunk_article
from newsrag.index.store import get_collection, indexed_hashes, indexed_urls, upsert_chunks
from newsrag.models import Article, Chunk


def load_articles(path: str) -> list[Article]:
    """Read a JSONL file (one Article object per line), skipping blank lines."""
    articles: list[Article] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            articles.append(Article(**json.loads(line)))
    return articles


def index_articles(
    articles: list[Article], collection: Any, size: int, overlap: int
) -> tuple[int, int]:
    """Chunk and upsert articles not already indexed (by URL or by content hash); return (articles, chunks)."""
    existing = indexed_urls(collection)  # read once, before the loop
    existing_hashes = indexed_hashes(collection)
    seen: set[str] = set()  # dedupe URLs within this batch
    seen_hashes: set[str] = set()  # dedupe content within this batch
    new_chunks: list[Chunk] = []
    articles_indexed = 0

    for article in articles:
        h = content_hash(article.title, article.text)
        if (
            article.url in existing or article.url in seen
            or h in existing_hashes or h in seen_hashes
        ):
            continue
        seen.add(article.url)
        seen_hashes.add(h)
        chunks = chunk_article(article, size, overlap)
        if not chunks:
            continue  # empty text produces no chunks; not counted as indexed
        new_chunks.extend(chunks)
        articles_indexed += 1

    chunks_upserted = upsert_chunks(collection, new_chunks)
    return articles_indexed, chunks_upserted


def main() -> None:
    """Index the configured articles file into the configured Chroma collection."""
    settings = get_settings()
    collection = get_collection(
        settings.chroma_path, settings.collection, model_name=settings.embed_model
    )
    articles = load_articles(settings.articles_path)
    articles_indexed, chunks_upserted = index_articles(
        articles, collection, settings.chunk_size, settings.chunk_overlap
    )
    print(
        f"Indexed {articles_indexed} new articles ({chunks_upserted} chunks). "
        f"Collection now has {collection.count()} chunks."
    )


if __name__ == "__main__":
    main()

"""Split articles into overlapping text chunks with stable IDs."""

import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter

from newsrag.dedup import content_hash
from newsrag.models import Article, Chunk


def chunk_id(url: str, index: int) -> str:
    """Return a stable chunk ID: first 16 hex chars of sha1(url) plus the chunk index."""
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
    return f"{digest}-{index}"


def chunk_article(article: Article, size: int = 1000, overlap: int = 200) -> list[Chunk]:
    """Split an article's text into Chunk objects carrying the article's metadata."""
    if not article.text:
        return []
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    pieces = splitter.split_text(article.text)
    h = content_hash(article.title, article.text)
    return [
        Chunk(
            id=chunk_id(article.url, i),
            text=piece,
            url=article.url,
            title=article.title,
            published=article.published,
            source=article.source,
            chunk_index=i,
            content_hash=h,
        )
        for i, piece in enumerate(pieces)
    ]

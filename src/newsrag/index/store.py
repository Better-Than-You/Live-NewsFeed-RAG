"""Chroma vector store: open a collection, upsert chunks, list indexed URLs and content hashes."""

from typing import Any

import chromadb

from newsrag.dates import parse_published_ts
from newsrag.models import Chunk


def get_collection(
    path: str,
    name: str,
    embedding_fn: Any = None,
    model_name: str = "all-MiniLM-L6-v2",
) -> Any:
    """Open or create a persistent cosine-space Chroma collection."""
    if embedding_fn is None:
        # Lazy import: loading the sentence-transformer model is slow and
        # tests pass a fake embedding function instead.
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

        embedding_fn = SentenceTransformerEmbeddingFunction(model_name=model_name)
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(
        name=name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_chunks(collection: Any, chunks: list[Chunk], batch_size: int = 64) -> int:
    """Upsert chunks into the collection in batches; return the number upserted."""
    if not chunks:
        return 0
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    # Chroma rejects duplicate IDs in one call; keep the last chunk per ID
    chunks = list({c.id: c for c in chunks}.values())
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.upsert(
            ids=[c.id for c in batch],
            documents=[c.text for c in batch],
            metadatas=[
                {
                    "title": c.title,
                    "url": c.url,
                    "source": c.source,
                    "published": c.published,
                    "published_ts": parse_published_ts(c.published),
                    "chunk_index": c.chunk_index,
                    "content_hash": c.content_hash,
                }
                for c in batch
            ],
        )
    return len(chunks)


def indexed_urls(collection: Any) -> set[str]:
    """Return the distinct article URLs currently stored in the collection."""
    data = collection.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []
    return {m["url"] for m in metadatas if m and "url" in m}


def indexed_hashes(collection: Any) -> set[str]:
    """Return the distinct article content hashes currently stored in the collection."""
    data = collection.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []
    return {m["content_hash"] for m in metadatas if m and "content_hash" in m}

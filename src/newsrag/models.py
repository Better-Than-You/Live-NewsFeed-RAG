from dataclasses import dataclass


@dataclass(frozen=True)
class Article:
    """One news article: where it came from and its full text."""

    url: str
    title: str
    published: str
    source: str  # feed domain, e.g. "www.cbc.ca"
    text: str


@dataclass(frozen=True)
class Chunk:
    """One retrieval unit: a piece of an article plus its source metadata."""

    id: str
    text: str
    url: str
    title: str
    published: str
    source: str
    chunk_index: int

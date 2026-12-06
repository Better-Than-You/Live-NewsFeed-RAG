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
    content_hash: str = ""  # hash of the parent article's normalised title + text (dedup)


@dataclass(frozen=True)
class RetrievedChunk:
    """One retrieval hit: a stored chunk plus its similarity score."""

    id: str
    text: str
    url: str
    title: str
    published: str
    source: str
    chunk_index: int
    score: float  # 1 - cosine distance; higher is better


@dataclass(frozen=True)
class Source:
    """One cited article, numbered for inline citations like [1]."""

    index: int
    title: str
    url: str
    source: str
    published: str


@dataclass(frozen=True)
class Answer:
    """A generated or extracted answer plus the sources it cites."""

    text: str
    sources: list[Source]
    mode: str  # "llm", "extractive" or "none"
    model: str = ""  # LLM model that produced the text; "" for extractive/none
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0

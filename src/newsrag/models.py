from dataclasses import dataclass


@dataclass(frozen=True)
class Article:
    """One news article: where it came from and its full text."""

    url: str
    title: str
    published: str
    source: str  # feed domain, e.g. "www.cbc.ca"
    text: str

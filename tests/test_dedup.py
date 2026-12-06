"""Tests for newsrag.dedup: normalisation, content hashing and article dedupe."""

from newsrag.dedup import content_hash, dedupe_articles, normalise
from newsrag.models import Article


def make_article(url: str, title: str = "Flood hits town", text: str = "Water rose overnight.") -> Article:
    return Article(
        url=url,
        title=title,
        published="2026-12-01T10:00:00Z",
        source="www.example.com",
        text=text,
    )


# --- normalise --------------------------------------------------------------


def test_normalise_lowercases() -> None:
    assert normalise("Flood HIT Town") == "flood hit town"


def test_normalise_strips_punctuation() -> None:
    assert normalise("Hello, world! (Breaking)") == "hello world breaking"


def test_normalise_collapses_whitespace() -> None:
    assert normalise("  one \n\t two   three ") == "one two three"


def test_normalise_keeps_unicode_letters() -> None:
    assert normalise("Café Ünïcode") == "café ünïcode"


def test_normalise_empty_string() -> None:
    assert normalise("") == ""
    assert normalise(" ... ") == ""


# --- content_hash -----------------------------------------------------------


def test_content_hash_is_stable_sha256_hex() -> None:
    h = content_hash("Title", "Body text")
    assert h == content_hash("Title", "Body text")
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


def test_content_hash_ignores_case_punctuation_and_spacing() -> None:
    a = content_hash("Flood hits town", "Water rose overnight.")
    b = content_hash("FLOOD HITS TOWN!", "water   rose,  overnight")
    assert a == b


def test_content_hash_differs_for_different_body() -> None:
    a = content_hash("Flood hits town", "Water rose overnight.")
    b = content_hash("Flood hits town", "Water rose on Tuesday.")
    assert a != b


def test_content_hash_differs_for_different_title() -> None:
    a = content_hash("Flood hits town", "Same body")
    b = content_hash("Storm hits town", "Same body")
    assert a != b


# --- dedupe_articles --------------------------------------------------------


def test_dedupe_keeps_first_and_counts_dropped() -> None:
    first = make_article("https://www.smh.com.au/story")
    mirror = make_article("https://www.theage.com.au/story", title="FLOOD HITS TOWN")
    other = make_article("https://www.smh.com.au/other", text="A different story entirely.")

    kept, dropped = dedupe_articles([first, mirror, other])

    assert kept == [first, other]
    assert dropped == 1


def test_dedupe_preserves_order() -> None:
    a = make_article("https://x.test/a", text="alpha story body")
    b = make_article("https://x.test/b", text="bravo story body")
    c = make_article("https://x.test/c", text="charlie story body")
    a_copy = make_article("https://y.test/a", text="alpha story body")

    kept, dropped = dedupe_articles([c, a, b, a_copy])

    assert kept == [c, a, b]
    assert dropped == 1


def test_dedupe_no_duplicates_drops_nothing() -> None:
    articles = [make_article("https://x.test/1", text="one"), make_article("https://x.test/2", text="two")]
    kept, dropped = dedupe_articles(articles)
    assert kept == articles
    assert dropped == 0


def test_dedupe_empty_list() -> None:
    assert dedupe_articles([]) == ([], 0)

"""Tests for newsrag.dates.parse_published_ts: RFC 822, ISO 8601, naive input, bad input."""

import pytest

from newsrag.dates import parse_published_ts

# --- RFC 822 ----------------------------------------------------------------


def test_rfc822_with_positive_offset_converts_to_utc() -> None:
    # 01:00:57 at +05:30 is 19:30:57 UTC on the previous day.
    assert parse_published_ts("Sun, 06 Dec 2026 01:00:57 +0530") == 1796499057


def test_rfc822_with_zero_offset() -> None:
    # 2026-12-06 01:00:57 UTC is 19800 seconds (5.5 h) later than the +0530 case.
    assert parse_published_ts("Sun, 06 Dec 2026 01:00:57 +0000") == 1796518857


def test_rfc822_offsets_describe_same_instant() -> None:
    a = parse_published_ts("Sun, 06 Dec 2026 01:00:57 +0530")
    b = parse_published_ts("Sat, 05 Dec 2026 19:30:57 +0000")
    assert a == b == 1796499057


def test_rfc822_surrounding_whitespace_is_ignored() -> None:
    assert parse_published_ts("  Sun, 06 Dec 2026 01:00:57 +0530  ") == 1796499057


# --- ISO 8601 ----------------------------------------------------------------


def test_iso_with_z_suffix() -> None:
    # 2026-12-01T10:00:00Z
    assert parse_published_ts("2026-12-01T10:00:00Z") == 1796119200


def test_iso_with_explicit_offset_converts_to_utc() -> None:
    assert parse_published_ts("2026-12-01T15:30:00+05:30") == 1796119200


def test_iso_date_only_is_utc_midnight() -> None:
    # 2026-12-06T00:00:00Z
    assert parse_published_ts("2026-12-06") == 1796515200


def test_naive_iso_datetime_is_treated_as_utc() -> None:
    assert parse_published_ts("2026-12-01T10:00:00") == parse_published_ts(
        "2026-12-01T10:00:00Z"
    )
    assert parse_published_ts("2026-12-01T10:00:00") == 1796119200


# --- empty / whitespace / bad input -> 0 --------------------------------------


@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_empty_or_whitespace_returns_zero(value: str) -> None:
    assert parse_published_ts(value) == 0


@pytest.mark.parametrize(
    "value",
    [
        "not a date",
        "garbage 123",
        "2026-13-45",
        "Sun, 99 Foo 2026 99:99:99 +0530",
        "2026-12-01T10:00:00+99:00",
        "\x00\x01",
        "x" * 10_000,
    ],
)
def test_garbage_returns_zero(value: str) -> None:
    assert parse_published_ts(value) == 0


def test_never_raises_on_odd_strings() -> None:
    odd_values = [
        "0",
        "-1",
        "9999-12-31T23:59:59-23:59",
        "0001-01-01T00:00:00+14:00",
        "Mon, 31 Feb 2026 25:61:61 +9999",
        "T",
        "Z",
        "+",
        "%s",
        "null",
        "None",
    ]
    for value in odd_values:
        result = parse_published_ts(value)
        assert isinstance(result, int)

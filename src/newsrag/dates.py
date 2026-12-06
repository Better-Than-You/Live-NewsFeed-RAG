"""Date parsing helpers: convert RSS/ISO date strings to UTC epoch seconds."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime


def parse_published_ts(published: str) -> int:
    """Convert an RSS/ISO date string to a UTC epoch int; return 0 if empty or unparseable.

    Tries RFC 822 first (e.g. 'Sun, 06 Dec 2026 01:00:57 +0530'), then ISO 8601
    (a trailing 'Z' is accepted). Naive datetimes are treated as UTC. Never raises.
    """
    if not published or not published.strip():
        return 0
    text = published.strip()
    try:
        dt: datetime | None = parsedate_to_datetime(text)
    except Exception:
        dt = None
    if dt is None:
        iso = text[:-1] + "+00:00" if text.endswith("Z") else text
        try:
            dt = datetime.fromisoformat(iso)
        except Exception:
            return 0
    try:
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except Exception:
        return 0

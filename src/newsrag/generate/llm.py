"""Chat-completion client for an OpenAI-compatible endpoint, plus an offline extractive fallback."""

import math
import re
import time
from collections.abc import Callable

import requests

from newsrag.generate.prompt import number_sources
from newsrag.models import RetrievedChunk

NO_ANSWER = "I could not find that in the retrieved news."
MAX_SENTENCES = 3
RETRY_STATUSES = frozenset({429, 502, 503})  # transient upstream errors worth retrying
MAX_RETRY_WAIT_S = 10.0
TRUNCATED_SUFFIX = " …"  # appended when the reply hit max_tokens

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "about", "after", "again", "also", "been", "before", "between", "could",
        "does", "from", "have", "into", "more", "most", "over", "said", "some",
        "such", "than", "that", "their", "them", "then", "there", "these", "they",
        "this", "those", "through", "under", "very", "were", "what", "when",
        "where", "which", "while", "will", "with", "would", "your",
    }
)


class LLMError(Exception):
    """Raised when the LLM call fails or returns no usable content."""


def _retry_wait_s(resp: object, attempt: int) -> float:
    """Seconds to wait before retry `attempt` (1-based): Retry-After if numeric, else 2 ** attempt; capped."""
    headers = getattr(resp, "headers", None) or {}
    raw = headers.get("Retry-After")
    if raw is not None:
        try:
            seconds = float(raw)
        except (TypeError, ValueError):
            seconds = math.nan  # HTTP-date form is not parsed; use backoff instead
        if math.isfinite(seconds) and seconds >= 0:
            return min(seconds, MAX_RETRY_WAIT_S)
    return min(float(2**attempt), MAX_RETRY_WAIT_S)


def complete(
    messages: list[dict],
    base_url: str,
    model: str,
    api_key: str,
    timeout: int = 60,
    max_retries: int = 2,
    sleep: Callable[[float], None] = time.sleep,
    max_tokens: int = 1500,
) -> str:
    """Call a chat-completions endpoint and return the stripped reply text.

    `max_tokens` caps the completion length sent in the payload. Reasoning models
    count their hidden reasoning tokens against it, so keep it generous.
    Retries up to `max_retries` times on HTTP 429/502/503, waiting for the
    Retry-After header (capped at MAX_RETRY_WAIT_S) or 2 ** n seconds otherwise.
    Network exceptions and other HTTP errors are raised without retry.
    If the reply stopped at the token cap (finish_reason "length"), the text is
    returned with TRUNCATED_SUFFIX appended so readers can see it was cut.
    Errors never include the request URL, payload, or API key.
    """
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    attempt = 0
    while True:
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.RequestException as exc:
            # Report only the exception type; the message may echo request details
            raise LLMError(f"LLM request failed ({type(exc).__name__})") from None

        if resp.status_code in RETRY_STATUSES and attempt < max_retries:
            attempt += 1
            sleep(_retry_wait_s(resp, attempt))
            continue
        break

    if not 200 <= resp.status_code < 300:
        raise LLMError(f"LLM request returned HTTP {resp.status_code}")

    try:
        data = resp.json()
        choice = data["choices"][0]
        content = choice["message"]["content"]
        finish_reason = choice.get("finish_reason")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise LLMError("LLM response was not valid chat-completion JSON") from None

    text = (content or "").strip() if isinstance(content, str) else ""
    if not text:
        raise LLMError("LLM response had empty content")
    if finish_reason == "length":
        text += TRUNCATED_SUFFIX
    return text


def _tokens(text: str) -> set[str]:
    """Return lowercase word tokens of length >= 4, minus stopwords."""
    return {t for t in _TOKEN.findall(text.lower()) if len(t) >= 4 and t not in _STOPWORDS}


def extractive_answer(question: str, chunks: list[RetrievedChunk]) -> str:
    """Pick the best-matching sentences from the chunks, without any model."""
    question_tokens = _tokens(question)
    if not question_tokens:
        return NO_ANSWER

    number_by_url = {s.url: s.index for s in number_sources(chunks)}
    # (score, original position, sentence, article number); position keeps rank order on ties
    scored: list[tuple[int, int, str, int]] = []
    position = 0
    seen: set[str] = set()  # chunk overlap repeats sentences; keep each once
    for chunk in chunks:
        for sentence in _SENTENCE_SPLIT.split(chunk.text.strip()):
            sentence = " ".join(sentence.split())  # collapse newlines and extra spaces
            if not sentence or sentence in seen:
                continue
            seen.add(sentence)
            overlap = len(_tokens(sentence) & question_tokens)
            if overlap > 0:
                scored.append((overlap, position, sentence, number_by_url[chunk.url]))
            position += 1

    if not scored:
        return NO_ANSWER

    # Highest score first; sorted() is stable on the position key for ties
    scored.sort(key=lambda item: (-item[0], item[1]))
    lines = [f"- {sentence} [{n}]" for _, _, sentence, n in scored[:MAX_SENTENCES]]
    return "\n".join(lines)

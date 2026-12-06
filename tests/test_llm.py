"""Tests for newsrag.generate.llm: chat-completion client and extractive fallback."""

import json

import pytest
import requests

from newsrag.generate import llm
from newsrag.generate.llm import (
    MAX_SENTENCES,
    NO_ANSWER,
    LLMError,
    complete,
    extractive_answer,
)
from newsrag.models import RetrievedChunk

BASE_URL = "https://api.example.test/v1"
API_KEY = "sk-test-SECRET-123"
MESSAGES = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "Question: hi"},
]


class FakeResponse:
    """Minimal stand-in for requests.Response."""

    def __init__(self, status_code=200, body=None, json_error=None, text=None, headers=None):
        self.status_code = status_code
        self._body = body
        self._json_error = json_error
        self.headers = headers or {}
        self.text = text if text is not None else (json.dumps(body) if body is not None else "")

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._body


def ok_body(content="Hello there."):
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


@pytest.fixture
def fake_post(monkeypatch):
    """Replace requests.post with a recorder; set .response or .raises per test."""

    class Recorder:
        response = None
        raises = None
        calls: list[dict] = []

        def __call__(self, url, **kwargs):
            self.calls.append({"url": url, **kwargs})
            if self.raises is not None:
                raise self.raises
            return self.response

    rec = Recorder()
    rec.calls = []
    monkeypatch.setattr(llm.requests, "post", rec)
    return rec


@pytest.fixture
def seq_post(monkeypatch):
    """Replace requests.post with a sequence: each call pops the next response or exception."""

    class Sequence:
        def __init__(self):
            self.items: list = []
            self.calls: list[dict] = []

        def __call__(self, url, **kwargs):
            self.calls.append({"url": url, **kwargs})
            item = self.items.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

    seq = Sequence()
    monkeypatch.setattr(llm.requests, "post", seq)
    return seq


def make_chunk(text, url="https://news.example/a", title="Title", chunk_index=0):
    return RetrievedChunk(
        id=f"{url}#{chunk_index}",
        text=text,
        url=url,
        title=title,
        published="2026-01-01",
        source="news.example",
        chunk_index=chunk_index,
        score=0.8,
    )


# --- complete(): success -----------------------------------------------------


def test_complete_success_returns_stripped_text(fake_post):
    fake_post.response = FakeResponse(200, ok_body("  The answer is 42.  \n"))

    assert complete(MESSAGES, BASE_URL, "model-x", API_KEY) == "The answer is 42."


def test_complete_posts_to_base_url_chat_completions(fake_post):
    fake_post.response = FakeResponse(200, ok_body())

    complete(MESSAGES, BASE_URL, "model-x", API_KEY)

    assert fake_post.calls[0]["url"] == BASE_URL + "/chat/completions"


def test_complete_strips_trailing_slash_from_base_url(fake_post):
    fake_post.response = FakeResponse(200, ok_body())

    complete(MESSAGES, BASE_URL + "/", "model-x", API_KEY)

    assert fake_post.calls[0]["url"] == BASE_URL + "/chat/completions"


def test_complete_sends_bearer_authorization_header(fake_post):
    fake_post.response = FakeResponse(200, ok_body())

    complete(MESSAGES, BASE_URL, "model-x", API_KEY)

    assert fake_post.calls[0]["headers"]["Authorization"] == f"Bearer {API_KEY}"


def test_complete_body_has_model_messages_temperature_max_tokens(fake_post):
    fake_post.response = FakeResponse(200, ok_body())

    complete(MESSAGES, BASE_URL, "model-x", API_KEY)

    body = fake_post.calls[0]["json"]
    assert body["model"] == "model-x"
    assert body["messages"] == MESSAGES
    assert "temperature" in body
    assert "max_tokens" in body
    assert isinstance(body["max_tokens"], int) and body["max_tokens"] > 0


def test_complete_default_max_tokens_is_1500(fake_post):
    fake_post.response = FakeResponse(200, ok_body())

    complete(MESSAGES, BASE_URL, "model-x", API_KEY)

    assert fake_post.calls[0]["json"]["max_tokens"] == 1500


def test_complete_sends_given_max_tokens_in_payload(fake_post):
    fake_post.response = FakeResponse(200, ok_body())

    complete(MESSAGES, BASE_URL, "model-x", API_KEY, max_tokens=2048)

    assert fake_post.calls[0]["json"]["max_tokens"] == 2048


def test_finish_reason_length_appends_ellipsis(fake_post):
    body = ok_body("The council voted to approve the budget [1]")
    body["choices"][0]["finish_reason"] = "length"
    fake_post.response = FakeResponse(200, body)

    result = complete(MESSAGES, BASE_URL, "model-x", API_KEY)

    assert result == "The council voted to approve the budget [1] …"
    assert result.endswith(" …")


def test_finish_reason_stop_leaves_text_unchanged(fake_post):
    body = ok_body("The council voted to approve the budget [1].")
    body["choices"][0]["finish_reason"] = "stop"
    fake_post.response = FakeResponse(200, body)

    assert complete(MESSAGES, BASE_URL, "model-x", API_KEY) == (
        "The council voted to approve the budget [1]."
    )


def test_missing_finish_reason_leaves_text_unchanged(fake_post):
    fake_post.response = FakeResponse(200, ok_body("Done."))

    assert complete(MESSAGES, BASE_URL, "model-x", API_KEY) == "Done."


def test_finish_reason_length_with_empty_content_still_raises(fake_post):
    body = ok_body("")
    body["choices"][0]["finish_reason"] = "length"
    fake_post.response = FakeResponse(200, body)

    with pytest.raises(LLMError, match="empty"):
        complete(MESSAGES, BASE_URL, "model-x", API_KEY)


def test_complete_passes_timeout(fake_post):
    fake_post.response = FakeResponse(200, ok_body())

    complete(MESSAGES, BASE_URL, "model-x", API_KEY, timeout=7)

    assert fake_post.calls[0]["timeout"] == 7


# --- complete(): retry on 429 / 502 / 503 -------------------------------------


def test_429_then_200_returns_text_after_one_sleep(seq_post):
    sleeps: list[float] = []
    seq_post.items = [FakeResponse(429, text="busy"), FakeResponse(200, ok_body("Done."))]

    result = complete(MESSAGES, BASE_URL, "model-x", API_KEY, sleep=sleeps.append)

    assert result == "Done."
    assert len(seq_post.calls) == 2
    assert sleeps == [2]


def test_429_three_times_with_two_retries_raises_after_two_sleeps(seq_post):
    sleeps: list[float] = []
    seq_post.items = [FakeResponse(429), FakeResponse(429), FakeResponse(429)]

    with pytest.raises(LLMError, match="HTTP 429"):
        complete(MESSAGES, BASE_URL, "model-x", API_KEY, max_retries=2, sleep=sleeps.append)

    assert len(seq_post.calls) == 3
    assert sleeps == [2, 4]


def test_retry_after_header_seconds_is_used(seq_post):
    sleeps: list[float] = []
    seq_post.items = [
        FakeResponse(429, headers={"Retry-After": "3"}),
        FakeResponse(200, ok_body("Done.")),
    ]

    complete(MESSAGES, BASE_URL, "model-x", API_KEY, sleep=sleeps.append)

    assert sleeps == [3]


def test_retry_after_header_is_capped_at_max_wait(seq_post):
    sleeps: list[float] = []
    seq_post.items = [
        FakeResponse(429, headers={"Retry-After": "100"}),
        FakeResponse(200, ok_body("Done.")),
    ]

    complete(MESSAGES, BASE_URL, "model-x", API_KEY, sleep=sleeps.append)

    assert sleeps == [llm.MAX_RETRY_WAIT_S] == [10]


def test_unparseable_retry_after_uses_backoff(seq_post):
    sleeps: list[float] = []
    seq_post.items = [
        FakeResponse(503, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}),
        FakeResponse(200, ok_body("Done.")),
    ]

    complete(MESSAGES, BASE_URL, "model-x", API_KEY, sleep=sleeps.append)

    assert sleeps == [2]


@pytest.mark.parametrize("status", [502, 503])
def test_502_and_503_are_retried(seq_post, status):
    sleeps: list[float] = []
    seq_post.items = [FakeResponse(status), FakeResponse(200, ok_body("Done."))]

    assert complete(MESSAGES, BASE_URL, "model-x", API_KEY, sleep=sleeps.append) == "Done."
    assert sleeps == [2]


def test_500_is_not_retried(seq_post):
    sleeps: list[float] = []
    seq_post.items = [FakeResponse(500, text="boom"), FakeResponse(200, ok_body("Done."))]

    with pytest.raises(LLMError, match="HTTP 500"):
        complete(MESSAGES, BASE_URL, "model-x", API_KEY, sleep=sleeps.append)

    assert len(seq_post.calls) == 1
    assert sleeps == []


def test_network_exception_is_not_retried(seq_post):
    sleeps: list[float] = []
    seq_post.items = [requests.ConnectionError("refused"), FakeResponse(200, ok_body("Done."))]

    with pytest.raises(LLMError):
        complete(MESSAGES, BASE_URL, "model-x", API_KEY, sleep=sleeps.append)

    assert len(seq_post.calls) == 1
    assert sleeps == []


def test_max_retries_zero_does_not_retry(seq_post):
    sleeps: list[float] = []
    seq_post.items = [FakeResponse(429), FakeResponse(200, ok_body("Done."))]

    with pytest.raises(LLMError, match="HTTP 429"):
        complete(MESSAGES, BASE_URL, "model-x", API_KEY, max_retries=0, sleep=sleeps.append)

    assert len(seq_post.calls) == 1
    assert sleeps == []


# --- complete(): errors ------------------------------------------------------


def test_complete_http_500_raises_llm_error(fake_post):
    fake_post.response = FakeResponse(500, text="internal boom")

    with pytest.raises(LLMError, match="500"):
        complete(MESSAGES, BASE_URL, "model-x", API_KEY)


def test_complete_invalid_json_raises_llm_error(fake_post):
    fake_post.response = FakeResponse(
        200, json_error=ValueError("Expecting value"), text="<html>oops</html>"
    )

    with pytest.raises(LLMError):
        complete(MESSAGES, BASE_URL, "model-x", API_KEY)


def test_complete_missing_choices_raises_llm_error(fake_post):
    fake_post.response = FakeResponse(200, {"id": "x", "object": "chat.completion"})

    with pytest.raises(LLMError):
        complete(MESSAGES, BASE_URL, "model-x", API_KEY)


def test_complete_empty_choices_list_raises_llm_error(fake_post):
    fake_post.response = FakeResponse(200, {"choices": []})

    with pytest.raises(LLMError):
        complete(MESSAGES, BASE_URL, "model-x", API_KEY)


def test_complete_empty_content_raises_llm_error(fake_post):
    fake_post.response = FakeResponse(200, ok_body(""))

    with pytest.raises(LLMError, match="empty"):
        complete(MESSAGES, BASE_URL, "model-x", API_KEY)


def test_complete_whitespace_only_content_raises_llm_error(fake_post):
    fake_post.response = FakeResponse(200, ok_body("   \n\t "))

    with pytest.raises(LLMError, match="empty"):
        complete(MESSAGES, BASE_URL, "model-x", API_KEY)


def test_complete_null_content_raises_llm_error(fake_post):
    fake_post.response = FakeResponse(200, ok_body(None))

    with pytest.raises(LLMError):
        complete(MESSAGES, BASE_URL, "model-x", API_KEY)


def test_complete_timeout_raises_llm_error(fake_post):
    fake_post.raises = requests.Timeout("read timed out")

    with pytest.raises(LLMError):
        complete(MESSAGES, BASE_URL, "model-x", API_KEY)


def test_complete_connection_error_raises_llm_error(fake_post):
    fake_post.raises = requests.ConnectionError("refused")

    with pytest.raises(LLMError):
        complete(MESSAGES, BASE_URL, "model-x", API_KEY)


def test_api_key_never_appears_in_error_from_exception(fake_post):
    fake_post.raises = requests.ConnectionError(f"failed for url with key {API_KEY}")

    with pytest.raises(LLMError) as excinfo:
        complete(MESSAGES, BASE_URL, "model-x", API_KEY)

    assert API_KEY not in str(excinfo.value)


def test_api_key_never_appears_in_error_from_timeout(fake_post):
    fake_post.raises = requests.Timeout(f"timeout Bearer {API_KEY}")

    with pytest.raises(LLMError) as excinfo:
        complete(MESSAGES, BASE_URL, "model-x", API_KEY)

    assert API_KEY not in str(excinfo.value)


def test_api_key_never_appears_when_http_error_body_echoes_key(fake_post):
    fake_post.response = FakeResponse(
        401, text=f"invalid key {API_KEY}", body={"error": API_KEY}
    )

    with pytest.raises(LLMError) as excinfo:
        complete(MESSAGES, BASE_URL, "model-x", API_KEY)

    assert API_KEY not in str(excinfo.value)


def test_api_key_never_appears_when_invalid_json_body_echoes_key(fake_post):
    fake_post.response = FakeResponse(
        200, json_error=ValueError(f"bad {API_KEY}"), text=f"garbage {API_KEY}"
    )

    with pytest.raises(LLMError) as excinfo:
        complete(MESSAGES, BASE_URL, "model-x", API_KEY)

    assert API_KEY not in str(excinfo.value)


def test_api_key_never_appears_when_success_shape_is_wrong(fake_post):
    fake_post.response = FakeResponse(200, {"error": {"message": API_KEY}})

    with pytest.raises(LLMError) as excinfo:
        complete(MESSAGES, BASE_URL, "model-x", API_KEY)

    assert API_KEY not in str(excinfo.value)


# --- extractive_answer() -----------------------------------------------------


def test_extractive_picks_matching_sentence_with_citation():
    chunks = [
        make_chunk(
            "The mayor announced a new bridge plan on Monday. Weather looks mild.",
            url="https://news.example/a",
            title="A",
        )
    ]
    answer = extractive_answer("mayor bridge plan?", chunks)

    assert "The mayor announced a new bridge plan on Monday." in answer
    assert answer.startswith("- ")
    assert answer.endswith("[1]")
    assert "Weather" not in answer


def test_extractive_citation_uses_article_number_of_matching_chunk():
    chunks = [
        make_chunk("Stock markets rose sharply today.", url="https://news.example/a"),
        make_chunk("The ferry service resumed after storms.", url="https://news.example/b"),
    ]
    answer = extractive_answer("ferry service storms", chunks)

    assert "The ferry service resumed after storms. [2]" in answer
    assert "[1]" not in answer


def test_extractive_returns_at_most_max_sentences():
    sentences = [f"Council vote number {i} approved the budget plan." for i in range(6)]
    chunks = [make_chunk(" ".join(sentences))]
    answer = extractive_answer("council budget plan vote", chunks)

    lines = answer.splitlines()
    assert 1 <= len(lines) <= MAX_SENTENCES
    assert len(lines) == MAX_SENTENCES


def test_extractive_ranks_higher_overlap_first():
    chunks = [
        make_chunk(
            "Flooding closed the river road. Flooding and rain closed the river road again.",
        )
    ]
    answer = extractive_answer("flooding rain river road", chunks)

    first_line = answer.splitlines()[0]
    assert "rain" in first_line


def test_extractive_no_duplicate_sentences_when_chunks_overlap():
    shared = "The transit strike ends on Friday."
    chunks = [
        make_chunk(f"Background text here. {shared}", url="https://news.example/a", chunk_index=0),
        make_chunk(f"{shared} Commuters should plan ahead.", url="https://news.example/a", chunk_index=1),
    ]
    answer = extractive_answer("transit strike friday", chunks)

    assert answer.count(shared) == 1


def test_extractive_no_duplicate_sentences_across_different_articles():
    shared = "The transit strike ends on Friday."
    chunks = [
        make_chunk(shared, url="https://news.example/a", chunk_index=0),
        make_chunk(shared, url="https://news.example/b", chunk_index=0),
    ]
    answer = extractive_answer("transit strike friday", chunks)

    assert answer.count(shared) == 1
    assert len(answer.splitlines()) == 1


def test_extractive_returns_no_answer_when_nothing_matches():
    chunks = [make_chunk("Stock markets rose sharply today.")]

    assert extractive_answer("volcano eruption iceland", chunks) == NO_ANSWER


def test_extractive_returns_no_answer_when_question_has_no_usable_tokens():
    chunks = [make_chunk("The mayor announced a new bridge plan.")]

    assert extractive_answer("What is it?", chunks) == NO_ANSWER


def test_extractive_returns_no_answer_for_empty_question():
    chunks = [make_chunk("The mayor announced a new bridge plan.")]

    assert extractive_answer("", chunks) == NO_ANSWER


def test_extractive_returns_no_answer_for_empty_chunks():
    assert extractive_answer("mayor bridge plan", []) == NO_ANSWER


def test_extractive_returns_no_answer_for_chunks_with_empty_text():
    chunks = [make_chunk(""), make_chunk("   ", chunk_index=1)]

    assert extractive_answer("mayor bridge plan", chunks) == NO_ANSWER

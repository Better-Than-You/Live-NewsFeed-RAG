"""Tests for newsrag.generate.answerer.answer: mode selection, source numbering, LLM fallback, key secrecy."""

from dataclasses import replace

from newsrag.config import Settings
from newsrag.generate import answerer
from newsrag.generate.answerer import NO_CONTEXT_TEXT, answer
from newsrag.generate.llm import LLMError
from newsrag.models import RetrievedChunk

API_KEY = "sk-test-SECRET-123456"
URL_A = "https://www.cbc.ca/news/story-a"
URL_B = "https://www.bbc.com/news/story-b"


def make_hit(
    chunk_id: str,
    text: str,
    url: str = URL_A,
    title: str = "Story",
    source: str = "www.cbc.ca",
    published: str = "2026-12-05T10:00:00Z",
    chunk_index: int = 0,
) -> RetrievedChunk:
    """Build a RetrievedChunk with sensible defaults for answerer tests."""
    return RetrievedChunk(
        id=chunk_id,
        text=text,
        url=url,
        title=title,
        published=published,
        source=source,
        chunk_index=chunk_index,
        score=0.9,
    )


def no_key_settings() -> Settings:
    """Settings with the default empty API key (offline mode)."""
    return replace(Settings(), llm_api_key="")


def keyed_settings(key: str = API_KEY) -> Settings:
    """Settings with an API key set."""
    return replace(Settings(), llm_api_key=key)


class RecordingLLM:
    """Fake llm_fn that records its arguments and returns a canned reply."""

    def __init__(self, reply: str = "Election results were announced [1].") -> None:
        self.reply = reply
        self.calls: list[tuple] = []

    def __call__(self, messages, base_url, model, api_key) -> str:
        self.calls.append((messages, base_url, model, api_key))
        return self.reply


class FailingLLM:
    """Fake llm_fn that always raises LLMError with a message."""

    def __init__(self, message: str = "LLM request failed (ConnectionError)") -> None:
        self.message = message
        self.calls = 0

    def __call__(self, messages, base_url, model, api_key) -> str:
        self.calls += 1
        raise LLMError(self.message)


# --- empty input -> mode 'none' -----------------------------------------------


def test_no_chunks_returns_none_mode() -> None:
    result = answer("who won the election?", [], no_key_settings())
    assert result.mode == "none"
    assert result.text == NO_CONTEXT_TEXT
    assert result.sources == []


def test_no_chunks_does_not_call_llm_even_with_key() -> None:
    llm = RecordingLLM()
    result = answer("who won the election?", [], keyed_settings(), llm_fn=llm)
    assert result.mode == "none"
    assert result.text == NO_CONTEXT_TEXT
    assert llm.calls == []


# --- no API key -> extractive ---------------------------------------------------


def test_no_key_uses_extractive_mode_and_numbers_sources() -> None:
    chunks = [
        make_hit("a1", "The election results were announced on Sunday.", url=URL_A, title="Election A"),
        make_hit(
            "b1",
            "Storms are expected across the region this week.",
            url=URL_B,
            title="Weather B",
            source="www.bbc.com",
        ),
    ]
    result = answer("election results", chunks, no_key_settings())
    assert result.mode == "extractive"
    # only the article the extractive answer actually cites is listed
    assert [s.index for s in result.sources] == [1]
    assert [s.url for s in result.sources] == [URL_A]
    assert result.sources[0].title == "Election A"
    assert result.sources[0].source == "www.cbc.ca"
    assert "[1]" in result.text


def test_no_key_never_calls_llm_fn() -> None:
    llm = RecordingLLM()
    chunks = [make_hit("a1", "Election results were announced on Sunday.")]
    result = answer("election results", chunks, no_key_settings(), llm_fn=llm)
    assert result.mode == "extractive"
    assert llm.calls == []


def test_duplicate_urls_produce_one_source() -> None:
    chunks = [
        make_hit("a1", "Election results were announced.", url=URL_A, chunk_index=0),
        make_hit("a2", "Election turnout was high across provinces.", url=URL_A, chunk_index=1),
    ]
    result = answer("election", chunks, no_key_settings())
    assert len(result.sources) == 1
    assert result.sources[0].index == 1


def test_question_without_content_words_gives_no_answer_text() -> None:
    chunks = [make_hit("a1", "Election results were announced on Sunday.")]
    result = answer("the of and", chunks, no_key_settings())
    assert result.mode == "extractive"
    assert "could not find" in result.text.lower()
    assert len(result.sources) == 1


# --- API key set, LLM succeeds --------------------------------------------------


def test_key_with_fake_llm_returns_llm_mode_and_fn_text() -> None:
    llm = RecordingLLM(reply="Results were announced on Sunday [1].")
    chunks = [make_hit("a1", "Election results were announced on Sunday.")]
    result = answer("election results", chunks, keyed_settings(), llm_fn=llm)
    assert result.mode == "llm"
    assert result.text == "Results were announced on Sunday [1]."
    assert len(llm.calls) == 1
    assert [s.index for s in result.sources] == [1]


def test_llm_fn_receives_system_and_user_messages() -> None:
    llm = RecordingLLM()
    chunks = [make_hit("a1", "Election results were announced on Sunday.", title="Election A")]
    answer("election results", chunks, keyed_settings(), llm_fn=llm)
    messages, _, _, _ = llm.calls[0]
    assert [m["role"] for m in messages] == ["system", "user"]
    user = messages[1]["content"]
    assert "election results" in user
    assert "Election A" in user
    assert "Election results were announced on Sunday." in user


def test_llm_fn_receives_base_url_model_and_key_from_settings() -> None:
    settings = replace(
        Settings(),
        llm_api_key=API_KEY,
        llm_base_url="https://example.invalid/v1",
        llm_model="test/model:free",
    )
    llm = RecordingLLM()
    chunks = [make_hit("a1", "Election results were announced.")]
    answer("election", chunks, settings, llm_fn=llm)
    _, base_url, model, api_key = llm.calls[0]
    assert base_url == "https://example.invalid/v1"
    assert model == "test/model:free"
    assert api_key == API_KEY


# --- LLM failure -> fallback -----------------------------------------------------


def test_llm_error_falls_back_to_extractive_without_raising() -> None:
    llm = FailingLLM()
    chunks = [make_hit("a1", "Election results were announced on Sunday.")]
    result = answer("election results", chunks, keyed_settings(), llm_fn=llm)
    # primary and both default fallback models are tried before extractive
    assert llm.calls == 3
    assert result.mode == "extractive"
    assert "[1]" in result.text
    assert [s.index for s in result.sources] == [1]


def test_llm_error_fallback_text_is_not_the_llm_error_message() -> None:
    llm = FailingLLM(message="LLM request returned HTTP 500")
    chunks = [make_hit("a1", "Election results were announced on Sunday.")]
    result = answer("election results", chunks, keyed_settings(), llm_fn=llm)
    assert "HTTP 500" not in result.text


# --- secrecy ---------------------------------------------------------------------


def test_api_key_not_in_llm_answer_text() -> None:
    llm = RecordingLLM(reply="Results were announced on Sunday [1].")
    chunks = [make_hit("a1", "Election results were announced on Sunday.")]
    result = answer("election results", chunks, keyed_settings(), llm_fn=llm)
    assert API_KEY not in result.text
    assert API_KEY not in repr(result)


def test_api_key_not_in_extractive_fallback_text() -> None:
    llm = FailingLLM(message=f"401 Unauthorized for key {API_KEY}")
    chunks = [make_hit("a1", "Election results were announced on Sunday.")]
    result = answer("election results", chunks, keyed_settings(), llm_fn=llm)
    assert result.mode == "extractive"
    assert API_KEY not in result.text
    assert API_KEY not in repr(result)


def test_api_key_not_in_offline_answer_text() -> None:
    chunks = [make_hit("a1", "Election results were announced on Sunday.")]
    result = answer("election results", chunks, no_key_settings())
    assert API_KEY not in result.text


def test_empty_llm_text_falls_back_to_extractive() -> None:
    chunk = RetrievedChunk(
        id="a-0", text="The central bank raised rates on Monday.", url="https://x.example/a",
        title="Rates", published="2026-12-01", source="x.example", chunk_index=0, score=0.9,
    )
    settings = replace(Settings(), llm_api_key="k")
    result = answer("central bank rates", [chunk], settings, llm_fn=lambda *a: "   ")
    assert result.mode == "extractive"


def _chunk(url: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        id=url + "-0", text=text, url=url, title=url, published="2026-12-01",
        source="x.example", chunk_index=0, score=0.9,
    )


def test_only_cited_sources_are_returned() -> None:
    chunks = [_chunk("https://x.example/a", "Alpha text."), _chunk("https://x.example/b", "Beta text.")]
    settings = replace(Settings(), llm_api_key="k")
    result = answer("alpha", chunks, settings, llm_fn=lambda *a: "Alpha happened [2].")
    assert [s.index for s in result.sources] == [2]


def test_all_sources_kept_when_answer_cites_none() -> None:
    chunks = [_chunk("https://x.example/a", "Alpha text."), _chunk("https://x.example/b", "Beta text.")]
    settings = replace(Settings(), llm_api_key="k")
    result = answer("alpha", chunks, settings, llm_fn=lambda *a: "Alpha happened.")
    assert [s.index for s in result.sources] == [1, 2]


# --- model fallback chain ----------------------------------------------------------

PRIMARY = "primary/model:free"
FALLBACK = "fallback/model:free"


class ModelLLM:
    """Fake llm_fn keyed by model: raises LLMError for models in `failing`, else replies."""

    def __init__(self, failing: set[str] | None = None, reply: str = "Alpha happened [1].") -> None:
        self.failing = failing or set()
        self.reply = reply
        self.models: list[str] = []

    def __call__(self, messages, base_url, model, api_key) -> str:
        self.models.append(model)
        if model in self.failing:
            raise LLMError(f"LLM request returned HTTP 429 for {model}")
        return self.reply


def _fallback_settings(fallbacks: tuple[str, ...]) -> Settings:
    return replace(
        Settings(), llm_api_key="k", llm_model=PRIMARY, llm_fallback_models=fallbacks
    )


def test_primary_fails_fallback_succeeds_returns_llm_mode() -> None:
    llm = ModelLLM(failing={PRIMARY})
    chunks = [_chunk("https://x.example/a", "Alpha text.")]
    result = answer("alpha", chunks, _fallback_settings((FALLBACK,)), llm_fn=llm)
    assert result.mode == "llm"
    assert llm.models == [PRIMARY, FALLBACK]


def test_all_models_fail_returns_extractive_mode() -> None:
    llm = ModelLLM(failing={PRIMARY, FALLBACK})
    chunks = [_chunk("https://x.example/a", "Alpha text.")]
    result = answer("alpha", chunks, _fallback_settings((FALLBACK,)), llm_fn=llm)
    assert result.mode == "extractive"
    assert llm.models == [PRIMARY, FALLBACK]


def test_no_fallbacks_and_primary_fails_gives_extractive_with_one_call() -> None:
    llm = ModelLLM(failing={PRIMARY})
    chunks = [_chunk("https://x.example/a", "Alpha text.")]
    result = answer("alpha", chunks, _fallback_settings(()), llm_fn=llm)
    assert result.mode == "extractive"
    assert llm.models == [PRIMARY]


def test_duplicate_fallback_equal_to_primary_is_not_called_twice() -> None:
    llm = ModelLLM(failing={PRIMARY})
    chunks = [_chunk("https://x.example/a", "Alpha text.")]
    result = answer("alpha", chunks, _fallback_settings((PRIMARY,)), llm_fn=llm)
    assert result.mode == "extractive"
    assert llm.models == [PRIMARY]


def test_empty_primary_reply_moves_to_fallback() -> None:
    replies = {PRIMARY: "   ", FALLBACK: "Alpha happened [1]."}
    models: list[str] = []

    def llm(messages, base_url, model, api_key) -> str:
        models.append(model)
        return replies[model]

    chunks = [_chunk("https://x.example/a", "Alpha text.")]
    result = answer("alpha", chunks, _fallback_settings((FALLBACK,)), llm_fn=llm)
    assert result.mode == "llm"
    assert result.text == "Alpha happened [1]."
    assert models == [PRIMARY, FALLBACK]


def test_default_call_passes_settings_max_retries(monkeypatch) -> None:
    seen: dict = {}

    def fake_complete(messages, base_url, model, api_key, **kwargs) -> str:
        seen.update(kwargs)
        return "Alpha happened [1]."

    monkeypatch.setattr(answerer, "complete", fake_complete)
    chunks = [_chunk("https://x.example/a", "Alpha text.")]
    settings = replace(_fallback_settings(()), llm_max_retries=4, llm_max_tokens=900)
    result = answer("alpha", chunks, settings)
    assert result.mode == "llm"
    assert seen == {"max_retries": 4, "max_tokens": 900}


def test_default_call_fails_fast_on_all_but_last_model(monkeypatch) -> None:
    retries_seen: list[int] = []
    models_seen: list[str] = []

    def fake_complete(messages, base_url, model, api_key, **kwargs) -> str:
        models_seen.append(model)
        retries_seen.append(kwargs["max_retries"])
        raise LLMError("LLM request returned HTTP 429")

    monkeypatch.setattr(answerer, "complete", fake_complete)
    chunks = [_chunk("https://x.example/a", "Alpha text.")]
    settings = replace(
        _fallback_settings((FALLBACK, "last/model:free")), llm_max_retries=3
    )
    result = answer("alpha", chunks, settings)
    assert result.mode == "extractive"
    assert models_seen == [PRIMARY, FALLBACK, "last/model:free"]
    assert retries_seen == [0, 0, settings.llm_max_retries]


def test_default_call_single_model_uses_settings_max_retries(monkeypatch) -> None:
    retries_seen: list[int] = []

    def fake_complete(messages, base_url, model, api_key, **kwargs) -> str:
        retries_seen.append(kwargs["max_retries"])
        raise LLMError("LLM request returned HTTP 503")

    monkeypatch.setattr(answerer, "complete", fake_complete)
    chunks = [_chunk("https://x.example/a", "Alpha text.")]
    settings = replace(_fallback_settings(()), llm_max_retries=5)
    result = answer("alpha", chunks, settings)
    assert result.mode == "extractive"
    assert retries_seen == [settings.llm_max_retries]


def test_custom_llm_fn_called_with_four_positional_args_only() -> None:
    calls: list[tuple] = []

    def llm(*args, **kwargs) -> str:
        calls.append((args, kwargs))
        return "Alpha happened [1]."

    chunks = [_chunk("https://x.example/a", "Alpha text.")]
    result = answer("alpha", chunks, _fallback_settings((FALLBACK,)), llm_fn=llm)
    assert result.mode == "llm"
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert len(args) == 4
    assert kwargs == {}
    assert args[2] == PRIMARY


# --- model attribution -------------------------------------------------------------


def test_llm_answer_reports_primary_model() -> None:
    llm = ModelLLM()
    chunks = [_chunk("https://x.example/a", "Alpha text.")]
    result = answer("alpha", chunks, _fallback_settings((FALLBACK,)), llm_fn=llm)
    assert result.mode == "llm"
    assert result.model == PRIMARY


def test_llm_answer_reports_fallback_model_that_answered() -> None:
    llm = ModelLLM(failing={PRIMARY})
    chunks = [_chunk("https://x.example/a", "Alpha text.")]
    result = answer("alpha", chunks, _fallback_settings((FALLBACK,)), llm_fn=llm)
    assert result.mode == "llm"
    assert result.model == FALLBACK


def test_extractive_answer_has_empty_model() -> None:
    chunks = [_chunk("https://x.example/a", "Alpha text.")]
    result = answer("alpha", chunks, no_key_settings())
    assert result.mode == "extractive"
    assert result.model == ""

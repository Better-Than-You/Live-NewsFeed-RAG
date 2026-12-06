"""Produce an Answer from retrieved chunks: LLM when configured, extractive otherwise."""

import re
from collections.abc import Callable
from functools import partial

from newsrag.config import Settings, get_settings
from newsrag.generate.llm import LLMError, complete, extractive_answer
from newsrag.generate.prompt import build_messages, number_sources
from newsrag.models import Answer, RetrievedChunk, Source

NO_CONTEXT_TEXT = "I could not find anything relevant in the indexed news."

# Signature of the chat call: (messages, base_url, model, api_key) -> reply text
LLMFn = Callable[[list[dict], str, str, str], str]


def _model_chain(settings: Settings) -> list[str]:
    """Primary model followed by fallbacks, without empties or duplicates, in order."""
    return list(dict.fromkeys(m for m in (settings.llm_model, *settings.llm_fallback_models) if m))


def cited_sources(text: str, sources: list[Source]) -> list[Source]:
    """Keep only sources the answer cites as [n]; keep all if it cites none."""
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    kept = [s for s in sources if s.index in cited]
    return kept or sources


def answer(
    question: str,
    chunks: list[RetrievedChunk],
    settings: Settings | None = None,
    llm_fn: LLMFn | None = None,
) -> Answer:
    """Answer a question from chunks.

    Tries the primary model, then each fallback model in order (see _model_chain),
    and returns the first non-empty LLM reply with mode "llm". If the key is unset
    or every model fails, returns the offline extractive answer with mode "extractive".
    The default call uses complete() with max_retries=settings.llm_max_retries.
    """
    if not chunks:
        return Answer(NO_CONTEXT_TEXT, [], "none")

    if settings is None:
        settings = get_settings()
    sources = number_sources(chunks)

    # Use the LLM only when a key is configured; never echo the key in output
    if settings.llm_api_key:
        call = llm_fn or partial(complete, max_retries=settings.llm_max_retries)
        messages = build_messages(question, chunks)
        for model in _model_chain(settings):
            try:
                text = call(messages, settings.llm_base_url, model, settings.llm_api_key)
            except LLMError:
                # This model failed (network, API, or rate limit): try the next one
                continue
            if text and text.strip():
                return Answer(text, cited_sources(text, sources), "llm", model=model)

    text = extractive_answer(question, chunks)
    return Answer(text, cited_sources(text, sources), "extractive")

"""Produce an Answer from retrieved chunks: LLM when configured, extractive otherwise."""

import re
from collections.abc import Callable

from newsrag.config import Settings, get_settings
from newsrag.generate.llm import LLMError, complete, extractive_answer
from newsrag.generate.prompt import build_messages, number_sources
from newsrag.models import Answer, RetrievedChunk, Source

NO_CONTEXT_TEXT = "I could not find anything relevant in the indexed news."

# Signature of the chat call: (messages, base_url, model, api_key) -> reply text
LLMFn = Callable[[list[dict], str, str, str], str]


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
    """Answer a question from chunks; fall back to extractive mode if the LLM is unavailable."""
    if not chunks:
        return Answer(NO_CONTEXT_TEXT, [], "none")

    if settings is None:
        settings = get_settings()
    sources = number_sources(chunks)

    # Use the LLM only when a key is configured; never echo the key in output
    if settings.llm_api_key:
        call = llm_fn or complete
        messages = build_messages(question, chunks)
        try:
            text = call(messages, settings.llm_base_url, settings.llm_model, settings.llm_api_key)
            if not text or not text.strip():
                raise LLMError("empty answer")
            return Answer(text, cited_sources(text, sources), "llm")
        except LLMError:
            # Network or API failure: degrade to the offline path instead of raising
            pass

    text = extractive_answer(question, chunks)
    return Answer(text, cited_sources(text, sources), "extractive")

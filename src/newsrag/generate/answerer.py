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

    Tries each model once in order, moving on immediately when one fails; only the
    last model is retried (settings.llm_max_retries) on rate limits. See _model_chain.
    Returns the first non-empty LLM reply with mode "llm". If the key is unset
    or every model fails, returns the offline extractive answer with mode "extractive".
    """
    if not chunks:
        return Answer(NO_CONTEXT_TEXT, [], "none")

    if settings is None:
        settings = get_settings()
    sources = number_sources(chunks)

    # Use the LLM only when a key is configured; never echo the key in output
    if settings.llm_api_key:
        messages = build_messages(question, chunks)
        models = _model_chain(settings)
        for position, model in enumerate(models):
            try:
                if llm_fn is not None:
                    text = llm_fn(messages, settings.llm_base_url, model, settings.llm_api_key)
                else:
                    # Fail fast on every model but the last; retry only the last one
                    is_last = position == len(models) - 1
                    retries = settings.llm_max_retries if is_last else 0
                    text = complete(
                        messages,
                        settings.llm_base_url,
                        model,
                        settings.llm_api_key,
                        max_retries=retries,
                        max_tokens=settings.llm_max_tokens,
                    )
            except LLMError:
                # This model failed (network, API, or rate limit): try the next one
                continue
            if text and text.strip():
                return Answer(text, cited_sources(text, sources), "llm", model=model)

    text = extractive_answer(question, chunks)
    return Answer(text, cited_sources(text, sources), "extractive")

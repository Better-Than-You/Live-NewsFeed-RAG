"""Command-line entry point: retrieve chunks for a question and print a sourced answer."""

import argparse
import time
from typing import Any

from newsrag.config import Settings, get_settings
from newsrag.generate.answerer import answer
from newsrag.index.store import get_collection
from newsrag.models import Answer
from newsrag.retrieve.search import search

SECONDS_PER_DAY = 86400


def ask(
    question: str,
    settings: Settings | None = None,
    collection: Any = None,
    source: str | None = None,
    days: int | None = None,
    k: int | None = None,
) -> Answer:
    """Retrieve relevant chunks for question (optionally filtered) and answer them."""
    if settings is None:
        settings = get_settings()
    if collection is None:
        collection = get_collection(
            settings.chroma_path, settings.collection, model_name=settings.embed_model
        )
    # Only articles published within the last `days` days when a window is given
    since_ts = int(time.time()) - days * SECONDS_PER_DAY if days else None
    chunks = search(
        collection, question, k or settings.top_k, source, since_ts, strategy=settings.retriever
    )
    return answer(question, chunks, settings)


def format_answer(ans: Answer) -> str:
    """Render an Answer as text: body, numbered sources, then the answer mode."""
    lines = [ans.text]
    if ans.sources:  # hide the header when nothing was retrieved
        lines += ["", "Sources:"]
        for src in ans.sources:
            lines.append(f"[{src.index}] {src.title} - {src.source} ({src.published}) {src.url}")
    lines.append(f"(mode: {ans.mode})")
    return "\n".join(lines)


def main() -> None:
    """Parse CLI arguments, run ask(), and print the formatted answer."""
    parser = argparse.ArgumentParser(description="Ask a question over the indexed news.")
    parser.add_argument("question", help="question to answer from the indexed news")
    parser.add_argument("--source", default=None, help="only use articles from this feed domain")
    parser.add_argument("--days", type=int, default=None, help="only use articles from the last N days")
    parser.add_argument("--k", type=int, default=None, help="number of chunks to retrieve")
    args = parser.parse_args()

    result = ask(args.question, source=args.source, days=args.days, k=args.k)
    print(format_answer(result))


if __name__ == "__main__":
    main()

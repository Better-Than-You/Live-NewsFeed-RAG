"""Build the grounded prompt and numbered sources from retrieved chunks."""

from newsrag.models import RetrievedChunk, Source

SYSTEM_PROMPT = (
    "You are a news assistant. Answer ONLY from the numbered context below. "
    "Cite sources inline like [1] or [2][3] after the claims they support. "
    "If the context does not contain the answer, say you could not find it in the retrieved news. "
    "Be concise: at most about 5 sentences. "
    "Note dates when they are relevant to the answer."
)


def number_sources(chunks: list[RetrievedChunk]) -> list[Source]:
    """Return one Source per unique article URL, numbered from 1 by first appearance."""
    seen: dict[str, Source] = {}
    for chunk in chunks:
        if chunk.url not in seen:
            seen[chunk.url] = Source(
                index=len(seen) + 1,
                title=chunk.title,
                url=chunk.url,
                source=chunk.source,
                published=chunk.published,
                passage=chunk.text,
            )
    return list(seen.values())


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Group chunk texts under their article number, articles in number order."""
    sources = number_sources(chunks)
    number_by_url = {s.url: s.index for s in sources}
    # Collect chunk texts per article, preserving rank order within each article
    texts_by_url: dict[str, list[str]] = {s.url: [] for s in sources}
    for chunk in chunks:
        texts_by_url[chunk.url].append(chunk.text)

    blocks: list[str] = []
    for src in sources:
        header = f"[{number_by_url[src.url]}] {src.title} ({src.source}, {src.published})"
        body = "\n".join(texts_by_url[src.url])
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks)


def build_messages(question: str, chunks: list[RetrievedChunk]) -> list[dict]:
    """Return chat messages: the system prompt plus context and question as the user turn."""
    context = build_context(chunks)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]

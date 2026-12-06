# Architecture

## Data flow
```
RSS feeds -> ingest (fetch, scrape, dedupe) -> Article records
Article -> index (chunk, embed, upsert) -> ChromaDB (vectors + text + metadata)
Question -> retrieve (embed query, search, filter, rerank) -> top-k chunks
chunks + question -> generate (prompt, LLM) -> answer + citations
api (FastAPI /ask) exposes the pipeline; ui is a thin client
eval runs fixed Q&A set through retrieve (and generate) and reports metrics
```

## Target layout
```
src/newsrag/
  config.py        settings from env (paths, model names, chunk size, feeds file)
  models.py        dataclasses: Article, Chunk, RetrievedChunk, Answer
  ingest.py        (starts as ONE small module; split into ingest/ later)
  ingest/          feeds.py (read RSS), scraper.py (full text), dedupe.py, pipeline.py
  index/           chunker.py, embedder.py, store.py (Chroma wrapper), pipeline.py
  retrieve/        retriever.py (vector), filters.py, hybrid.py / rerank.py (upgrade)
  generate/        prompt.py, llm.py (LLM client wrapper), answerer.py
  api/             app.py (FastAPI), schemas.py
eval/              dataset.jsonl, run.py, metrics.py
tests/             mirrors src layout
data/feeds.txt     RSS feed list (moved from datagather/rss_feed/xml_feeds.txt)
scripts/           ingest scheduling helpers
```

## Interfaces (keep small and stable)
- `ingest`: `fetch_articles(feed_urls) -> list[Article]`
- `index`: `index_articles(articles) -> int` (chunks upserted, stable IDs)
- `retrieve`: `retrieve(query, k, filters) -> list[RetrievedChunk]`
- `generate`: `answer(query, chunks) -> Answer` (text + citations)
- `api`: `POST /ask` -> `{answer, sources[{title,url,published}]}`

## Design rules
- Stable chunk ID = hash(article URL) + chunk index. Upsert, never blind add.
- Metadata stored on every chunk: `title`, `url`, `source`, `published` (ISO 8601, also epoch for filtering).
- LLM and embedding model sit behind wrappers so they can be swapped and mocked.
- Retrieval returns scores so eval and debugging can see them.

## Decisions log
| Date | Decision | Why |
|---|---|---|
| 2026-12-06 | ChromaDB + all-MiniLM-L6-v2 | already prototyped, local, free |
| 2026-12-06 | Core API first, UI thin | shows RAG usable in other systems |
| 2026-12-06 | LLM via any OpenAI-compatible endpoint (default OpenRouter free model), key from env `LLM_API_KEY` | demo needs no paid key; provider swappable |
| 2026-12-06 | Extractive offline fallback when no LLM key | demo and tests run anywhere |
| 2026-12-06 | Eval corpus is a frozen snapshot (`eval/corpus.jsonl`), questions hand-written from it | reproducible metrics |

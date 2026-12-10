# Architecture

## Data flow
```
RSS feeds -> ingest (fetch, scrape, dedupe) -> articles.jsonl
articles.jsonl -> index (chunk, embed, upsert) -> ChromaDB (vectors + text + metadata)
question -> retrieve (vector + BM25, fuse, rerank) -> top-k chunks
chunks + question -> generate (prompt, LLM or extractive fallback) -> answer + cited sources
api (FastAPI) serves /ask and the chat page; evaluation scores the retrievers
```

## Layout
```
src/newsrag/
  config.py            settings from env vars (paths, models, chunk size, retriever, LLM endpoint)
  models.py            Article, Chunk, RetrievedChunk, Source, Answer
  dates.py             parse RSS/ISO dates to UTC epoch (used for date filters)
  ingest.py            read feed list, fetch entries, scrape full text in parallel, save JSONL
  index/
    chunker.py         split an article into chunks with stable IDs
    store.py           Chroma wrapper: open collection, idempotent upsert, list indexed URLs
    pipeline.py        JSONL -> Chroma, skipping URLs already indexed
  retrieve/
    retriever.py       vector search with source and date filters
    hybrid.py          BM25 index + reciprocal rank fusion with vector results
    rerank.py          cross-encoder reranker
    search.py          one entry point: strategy = vector | hybrid | hybrid_rerank
  generate/
    prompt.py          numbered-source context and chat messages
    llm.py             OpenAI-compatible chat client + offline extractive fallback
    answerer.py        LLM call with fallback, keeps only cited sources
  ask.py               retrieve + answer + CLI (python -m newsrag.ask "question")
  api/
    app.py             FastAPI: POST /ask, GET /health, GET / (chat page)
    static/index.html  single-file chat UI with a sources panel, no external assets
  evaluation/
    metrics.py         Hit@k, MRR
    run.py             build an index from the frozen corpus, compare retrievers
eval/                  corpus.jsonl (846 articles), dataset.jsonl (94 questions), results/
tests/                 pytest suite, network and models mocked
data/feeds.txt         RSS feed list
```

## Interfaces
- `ingest.ingest(feed_urls, per_feed) -> list[Article]`
- `index.pipeline.index_articles(articles, collection, size, overlap) -> (articles, chunks)`
- `retrieve.search.search(collection, query, k, source, since_ts, strategy) -> list[RetrievedChunk]`
- `generate.answerer.answer(question, chunks, settings) -> Answer` (text, cited sources, mode)
- `ask.ask(question, ...) -> Answer`
- HTTP: `POST /ask {question, source?, days?, k?}` -> `{answer, mode, sources[]}`

## Design rules
- Chunk ID = first 16 hex chars of sha1(article URL) + chunk index. Upsert, never blind add.
- Every chunk carries `title`, `url`, `source`, `published`, `published_ts` (epoch int for filtering), `chunk_index`.
- The LLM and the embedding model sit behind small wrappers so they can be swapped and mocked.
- With no LLM key (or an LLM error) the system answers from the best-matching sentences and says so (`mode: extractive`).
- Retrieval returns scores so evaluation and debugging can inspect them.

## Decisions log
| Date | Decision | Why |
|---|---|---|
| 2026-12-06 | ChromaDB + all-MiniLM-L6-v2 | local, free, already prototyped |
| 2026-12-06 | Chatbot only, `/ask` is the boundary between pipeline and UI | keeps the scope small and focused |
| 2026-12-06 | LLM via any OpenAI-compatible endpoint (default OpenRouter free model), key from env `LLM_API_KEY` | demo needs no paid key; provider swappable |
| 2026-12-06 | Extractive fallback when no LLM key | demo and tests run anywhere |
| 2026-12-06 | Eval corpus is a frozen snapshot, questions hand-written | reproducible metrics |
| 2026-12-06 | Default retriever hybrid + rerank | best Hit@1 and MRR in `docs/RESULTS.md`; costs about 0.7 s per query on CPU |
| 2026-12-06 | Answer lists only the sources it cites | uncited retrieved articles confused readers |

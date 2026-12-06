# Architecture

## Data flow
```
RSS feeds -> ingest (fetch, scrape) -> dedupe (content hash, first copy wins) -> articles.jsonl
articles.jsonl -> index (skip known URLs and content hashes, chunk, embed, upsert) -> ChromaDB (vectors + text + metadata)
question -> retrieve (vector | bm25 | hybrid = BM25 + vector via RRF | hybrid_rerank) -> top-k chunks
chunks + question -> generate (prompt; LLM model chain, or extractive fallback) -> answer + cited sources
live refresh (demo app): every NEWSRAG_REFRESH_MINUTES -> refresh_once -> ingest (skip indexed URLs) -> dedupe -> index
api (FastAPI) serves /ask and the chat page; evaluation scores retrievers and times latency
```

## Layout
```
src/newsrag/
  config.py            settings from env vars (paths, models, chunk size, retriever, refresh, LLM endpoint, model chain, token and retry limits)
  models.py            Article, Chunk, RetrievedChunk, Source, Answer
  dates.py             parse RSS/ISO dates to UTC epoch (used for date filters)
  dedup.py             normalise text, content_hash (sha256 of normalised title + body), dedupe_articles
  ingest.py            read feed list, fetch entries, scrape full text in parallel, save JSONL
  refresh.py           refresh_once (never raises) and Refresher (daemon thread, runs every N minutes)
  index/
    chunker.py         split an article into chunks with stable IDs
    store.py           Chroma wrapper: open collection, idempotent upsert, list indexed URLs and content hashes
    pipeline.py        JSONL -> Chroma, skipping URLs and content hashes already indexed
  retrieve/
    retriever.py       vector search with source and date filters
    hybrid.py          BM25 index (build and query) + reciprocal rank fusion with vector results
    rerank.py          cross-encoder reranker
    search.py          one entry point: strategy = vector | bm25 | hybrid | hybrid_rerank
  generate/
    prompt.py          numbered-source context and chat messages
    llm.py             OpenAI-compatible chat client (retry rules for 429, 502, 503) + offline extractive fallback
    answerer.py        model chain: primary, then fallback models; keeps only cited sources
  ask.py               retrieve + answer + CLI (python -m newsrag.ask "question"); reports retrieval and generation times
  api/
    app.py             FastAPI: POST /ask, GET /health, GET / (chat page)
    static/index.html  single-file chat UI, no external assets
  evaluation/
    metrics.py         Hit@k, MRR
    run.py             build an index from the frozen corpus, compare retrievers (vector, bm25, hybrid, hybrid_rerank)
    latency.py         time retrieval and generation per question; p50 and p95; extractive or llm mode
deploy/streamlit/
  streamlit_app.py     demo app: snapshot index at start, Refresher loop, status line
eval/                  corpus.jsonl (846 articles), dataset.jsonl (94 questions), results/ (retrieval, latency, LLM answers, faithfulness verdicts), faithfulness_rubric.md
tests/                 pytest suite, network and models mocked
data/feeds.txt         RSS feed list (165 feeds)
```

## Interfaces
- `ingest.ingest(feed_urls, per_feed) -> list[Article]`
- `dedup.dedupe_articles(articles) -> (kept articles, number dropped)`
- `index.pipeline.index_articles(articles, collection, size, overlap) -> (articles, chunks)`
- `retrieve.search.search(collection, query, k, source, since_ts, strategy) -> list[RetrievedChunk]`
- `refresh.refresh_once(collection, settings, ingest_fn, feed_urls) -> RefreshResult` (never raises)
- `refresh.Refresher(collection, settings, interval_min).start() / stop() / run_now()`
- `generate.answerer.answer(question, chunks, settings) -> Answer` (text, cited sources, mode, model, timings)
- `ask.ask(question, ...) -> Answer`
- `evaluation.latency.time_question(question, collection, settings, k) -> dict` (retrieval and generation times)
- HTTP: `POST /ask {question, source?, days?, k?}` -> `{answer, mode, sources[]}`

## Model chain (generation)
- The primary model is `LLM_MODEL`; fallbacks are `LLM_FALLBACK_MODELS` (comma-separated, empty means none).
- Fail fast: every model except the last is tried once. The last model is retried on 429, 502 and 503, with backoff of 2 s and 4 s and `Retry-After` capped at 10 s, up to `LLM_MAX_RETRIES`.
- If no key is set, or every model fails, the answer is extractive (`mode: extractive`).
- Output is capped at `LLM_MAX_TOKENS` (default 1500). A cut answer is marked with a trailing " …".

## Refresh loop (demo app)
- The app builds an index from the 846-article snapshot at start.
- `Refresher` runs `refresh_once` on a daemon thread every `NEWSRAG_REFRESH_MINUTES` (default 60; 0 turns it off). Each pass reads `NEWSRAG_REFRESH_PER_FEED` entries per feed (default 3).
- Ingest skips URLs already indexed before scraping. A failed feed does not stop the pass.
- The app shows the status (articles, chunks, last refresh, next refresh).
- Streamlit Community Cloud sleeps when idle; no refresh runs while asleep, and on wake the index starts again from the snapshot.

## Design rules
- Chunk ID = first 16 hex chars of sha1(article URL) + chunk index. Upsert, never blind add.
- Content dedup: an article is dropped if its normalised title and body hash to a copy already seen (first copy wins). At index time the content hash is stored in chunk metadata and checked alongside URLs.
- Every chunk carries `title`, `url`, `source`, `published`, `published_ts` (epoch int for filtering), `chunk_index`, and `content_hash`.
- The LLM and the embedding model sit behind small wrappers so they can be swapped and mocked.
- With no LLM key (or when every model fails) the system answers from the best-matching sentences and says so (`mode: extractive`).
- Retrieval returns scores so evaluation and debugging can inspect them.

## Decisions log
| Date | Decision | Why |
|---|---|---|
| 2026-12-06 | ChromaDB + all-MiniLM-L6-v2 | local, free, already prototyped |
| 2026-12-06 | Chatbot only, `/ask` is the boundary between pipeline and UI | keeps the scope small and focused |
| 2026-12-06 | LLM via any OpenAI-compatible endpoint (default OpenRouter, free Gemma primary with two free fallbacks), key from env `LLM_API_KEY` | demo needs no paid key; provider swappable |
| 2026-12-06 | Fail-fast model chain: each model tried once, only the last retried on 429/502/503 | free models are often rate-limited; one failed call per answer is cheaper than long retries |
| 2026-12-06 | Extractive fallback when no LLM key or every model fails | demo and tests run anywhere |
| 2026-12-06 | Content dedup by sha256 of normalised title and body | syndicated copies of one story filled several result slots |
| 2026-12-06 | Eval corpus is a frozen snapshot, questions hand-written | reproducible metrics |
| 2026-12-06 | Default retriever hybrid + rerank | best Hit@1 and MRR in `docs/RESULTS.md`; costs about 0.7 to 1.1 s per query on CPU (run-dependent) |
| 2026-12-06 | Answer lists only the sources it cites | uncited retrieved articles confused readers |
| 2026-12-06 | Demo app refreshes from live feeds while awake | the snapshot alone does not answer about recent news |

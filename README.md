# Live News RAG

A retrieval-augmented question-answering system over live news. It ingests RSS feeds, scrapes full articles, indexes them in a vector database, and answers questions with cited sources. The retriever was chosen by measuring four options on a hand-labelled evaluation set.

![Chat UI answering "Why did Nvidia miss its quarterly filing deadline?" with numbered sources](docs/assets/demo.png)

*The screenshot runs on an index of 846 articles in offline "extractive" mode (no LLM key): the answer is built from the best-matching sentences, each tagged with its source number.*

Live demo (Streamlit Community Cloud): **link: add here** (TODO)

## Results

94 questions, 846 articles, chunk size 1000, after content dedup. Full tables, latency, faithfulness, the pre-dedup chunk-size ablation, and limits are in [docs/RESULTS.md](docs/RESULTS.md).

| Retriever | Hit@1 | Hit@5 | MRR | Retrieval time per query* |
|---|---|---|---|---|
| Vector only (MiniLM) | 0.883 | 0.979 | 0.932 | 0.02 s |
| BM25 only | 0.862 | 0.989 | 0.918 | 0.02 s |
| Hybrid (BM25 + vector, RRF) | 0.883 | 1.000 | 0.936 | 0.04 s |
| **Hybrid + cross-encoder rerank** (default) | **0.957** | 1.000 | **0.979** | 1.07 s |

*CPU only, retrieval only, after the index is built. The machine was shared during this run, so the rerank time is higher than the earlier clean run (0.74 s). Source: `eval/results/cs1000.log`.

- Hybrid + rerank answers 90 of 94 questions with the right article at rank 1. Vector search and hybrid each answer 83.
- BM25 alone is weaker at rank 1 on paraphrase questions but better on detail and keyword questions. Fusing it with vector search gives Hit@5 = 1.000.
- Latency (hybrid + rerank, k = 5, CPU): retrieval p50 964 ms, p95 1,239 ms over 94 questions. With LLM answers, total p50 4,049 ms and p95 6,541 ms over 28 answers (free-tier model).
- Faithfulness: 27 of 28 LLM answers in a 30-question sample were judged faithful to their sources, with one minor issue. One person judged them against a written rubric.
- Honest caveats: the test set is small (one question is 1.1 points), questions were written by the author, and relevance labels come from pooling the top results. Differences of one or two questions are noise. See the limits section in [docs/RESULTS.md](docs/RESULTS.md).

## How it works

```mermaid
flowchart LR
    A[RSS feeds] --> B[Ingest<br/>fetch + scrape, dedupe]
    B --> C[Chunk<br/>1000 chars, 200 overlap]
    C --> D[Embed<br/>all-MiniLM-L6-v2]
    D --> E[(ChromaDB<br/>vectors + metadata)]
    Q[Question] --> F[Vector search]
    Q --> G[BM25 keyword search]
    E --> F
    E --> G
    F --> H[Fuse<br/>reciprocal rank fusion]
    G --> H
    H --> I[Cross-encoder rerank<br/>top 50 to top k]
    I --> J[Prompt with numbered sources]
    J --> K{LLM key set?}
    K -- yes --> L[OpenAI-compatible LLM<br/>primary, then fallback models]
    K -- no or error --> M[Extractive fallback]
    L --> N[Answer + cited sources]
    M --> N
```

- **Ingest** (`src/newsrag/ingest.py`): fetches feeds and scrapes article text in parallel, drops stubs under 200 characters, and de-duplicates by URL.
- **Dedup** (`src/newsrag/dedup.py`): drops copies of the same article under different URLs. The key is a sha256 of the normalised title and body; the first copy wins. It runs at ingest and again at index time. Lightly edited copies are not caught.
- **Index** (`src/newsrag/index/`): chunks with stable IDs (hash of the URL plus chunk number), so re-running never duplicates. It skips URLs and content hashes already indexed. Each chunk stores title, URL, source, published time (also as an epoch number for date filters), and content hash.
- **Retrieve** (`src/newsrag/retrieve/`): vector search, BM25, rank fusion, and a cross-encoder reranker behind one `search()` function with a strategy setting (`vector`, `bm25`, `hybrid`, `hybrid_rerank`). Source and "last N days" filters apply to the vector and BM25 sides.
- **Generate** (`src/newsrag/generate/`): the prompt numbers each source; the answer lists the sources it cites (all retrieved sources if it cites none). Any OpenAI-compatible endpoint works (default: OpenRouter). The primary model is tried first, then the fallback models. Each model is tried once, and only the last one is retried on 429, 502 or 503. With no key, or when every model fails, it falls back to extractive answers instead of failing. Each answer names the model that wrote it and the retrieval and generation times.
- **Live refresh** (`src/newsrag/refresh.py`): the demo app builds its index from the snapshot, then refreshes from the feed list every `NEWSRAG_REFRESH_MINUTES` while it is awake. Already-indexed URLs are skipped before scraping. A failed feed does not stop the pass.
- **API and UI** (`src/newsrag/api/`): FastAPI with `POST /ask` and `GET /health`, plus a single-file chat page with no external assets. The BM25 index and reranker are warmed at startup.
- **Evaluation** (`src/newsrag/evaluation/`): `run.py` builds an index from the frozen corpus and compares retrievers on Hit@k and MRR, broken down by question kind. `latency.py` times retrieval and generation separately and reports p50 and p95.

## Quick start

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: smaller CPU-only torch
pip install -r requirements.txt

export PYTHONPATH=src
python -m newsrag.ingest --per-feed 5          # scrape feeds in data/feeds.txt -> data/articles.jsonl
python -m newsrag.index.pipeline               # embed and store new articles in ./vector_db
python -m newsrag.ask "What happened to the Fort Hood shooter?"
python -m uvicorn newsrag.api.app:app          # chat UI at http://127.0.0.1:8000
```

The first run downloads two small models from Hugging Face (embedding model and reranker). Many news sites block scrapers; in one test run (not kept in the repo) 101 of the 165 listed feeds responded and 79 yielded articles.

### Example queries

These are real questions from the evaluation set (`eval/dataset.jsonl`). The articles they were written from are in the frozen corpus that the demo index is built from. Run one from the command line with:

```bash
python -m newsrag.ask "<question>"
```

- Paraphrase: `Why have disciplinary proceedings stalled against officials suspended after the Goa nightclub fire?`
- Paraphrase: `Which journalist won the highest honour at this year's Walkley Awards?`
- Detail: `Why does Amanda Seyfried refuse to host Saturday Night Live?`
- Detail: `How many items were in the Game Informer vault GameStop listed on eBay?`
- Keyword: `Eärendil-1`
- Keyword: `Fisayo Soyombo`

### Use a real LLM (optional)

```bash
export LLM_API_KEY=...                                  # for example an OpenRouter key
export LLM_MODEL=google/gemma-4-26b-a4b-it:free         # default
export LLM_FALLBACK_MODELS=nvidia/nemotron-3.5-super-vl:free,nvidia/nemotron-3.5-lightning:free   # default
export LLM_BASE_URL=https://openrouter.ai/api/v1        # default; any OpenAI-compatible URL
```

The defaults are free OpenRouter models. Set `LLM_FALLBACK_MODELS` to an empty value to use only the primary model. The LLM path was run live on the free tier: 30 sampled questions, 28 answered by the LLM and 2 by the extractive fallback, because the primary model was rate-limited for the whole run. Details are in [docs/RESULTS.md](docs/RESULTS.md).

### Settings

| Variable | Default | Meaning |
|---|---|---|
| `NEWSRAG_RETRIEVER` | `hybrid_rerank` | `vector`, `bm25`, `hybrid`, or `hybrid_rerank` |
| `NEWSRAG_CHROMA_PATH` | `vector_db` | where the index lives |
| `NEWSRAG_CHUNK_SIZE` / `NEWSRAG_CHUNK_OVERLAP` | `1000` / `200` | chunking |
| `NEWSRAG_TOP_K` | `5` | chunks passed to the answer step |
| `NEWSRAG_EMBED_MODEL` | `all-MiniLM-L6-v2` | embedding model |
| `NEWSRAG_REFRESH_MINUTES` | `60` | live refresh interval for the demo app; `0` turns it off |
| `NEWSRAG_REFRESH_PER_FEED` | `3` | entries read per feed on each refresh |
| `LLM_API_KEY` | unset | enables LLM answers (`OPENROUTER_API_KEY` is also read); without it, answers are extractive |
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` | any OpenAI-compatible endpoint |
| `LLM_MODEL` | `google/gemma-4-26b-a4b-it:free` | primary model |
| `LLM_FALLBACK_MODELS` | `nvidia/nemotron-3.5-super-vl:free,nvidia/nemotron-3.5-lightning:free` | comma-separated; empty means no fallbacks |
| `LLM_MAX_RETRIES` | `2` | retries for the last model in the chain on 429, 502 or 503 |
| `LLM_MAX_TOKENS` | `1500` | output limit; reasoning models also spend it on hidden reasoning |

### Reproduce the evaluation

```bash
PYTHONPATH=src python -m newsrag.evaluation.run \
  --retriever vector bm25 hybrid hybrid_rerank --chunk-size 1000 --chunk-overlap 200
```

Latency commands are in [docs/RESULTS.md](docs/RESULTS.md#reproduce).

### Tests

```bash
pip install -r requirements-dev.txt && python -m pytest -q
```

All tests pass; one is an expected failure that documents a known limit (see below). Network access and models are mocked, so the suite runs offline.

## Operations

- `.github/workflows/ci.yml` runs the tests on every push. It passes on GitHub.
- `.github/workflows/ingest.yml` is a scheduled job (every 6 hours) that ingests and indexes, keeping the index in the Actions cache. It was triggered manually on GitHub once and succeeded.
- `Dockerfile` serves the API with both models and a demo index baked in. It has not been built yet (the build environment had no Docker daemon).
- `deploy/streamlit/` is the Streamlit front end. The owner has deployed it on Streamlit Community Cloud (steps in [docs/DEPLOY.md](docs/DEPLOY.md)). It builds from the 846-article snapshot on start and then refreshes from the feeds in `data/feeds.txt` every 60 minutes while awake. Streamlit Community Cloud sleeps when idle; on wake, the index starts again from the snapshot.

## Design decisions

- **Measured, not assumed.** Four retrievers and three chunk sizes were compared on the same questions. At the default chunk size, hybrid + rerank is best on Hit@1 and MRR. The chunk-size ablation predates dedup and was not re-run; a larger chunk size scored slightly higher in it at higher latency.
- **Hybrid search for news.** Dense embeddings blur rare names and numbers ("Eärendil-1", "Fisayo Soyombo"). BM25 recovers them; fusion brings them into the top 5, and the reranker fixes the ordering.
- **Dedup by content, not only by URL.** Syndicated copies of one story on several outlets are stored once. The check is exact (normalised title and body), so it only catches copies that were not edited.
- **Graceful degradation.** No LLM key, or an API error, never breaks the app. Each model except the last is tried once, so a rate-limited model costs one quick failed call per answer instead of a long retry loop. When every model fails, the app answers extractively and labels the mode.
- **Stable IDs and idempotent upserts.** Re-running ingestion is safe.
- **Cited sources first.** The answer lists the articles it cites rather than everything retrieved (it falls back to all retrieved sources if nothing is cited).

## Limitations and next steps

- The evaluation set is small and single-author; a larger set with independent labels would make the comparison firmer.
- The LLM answer check covers 30 sampled questions with one judge.
- The extractive fallback picks sentences by word overlap and can include loosely related lines (visible in the screenshot's third bullet).
- The BM25 index refreshes when the chunk count changes. Re-indexing an existing chunk with edited text would not refresh it (a documented expected failure in the tests). Ingestion never does this, because indexed URLs are skipped.
- Retrieval quality was measured on whether the right article is retrieved. Answers were checked for faithfulness only on the 30-question sample.
- Not done: near-duplicate detection (lightly edited syndicated copies are not caught), query rewriting, streaming responses.

## Project layout

```
src/newsrag/        ingest, dedup, index, retrieve, generate, api, evaluation, refresh
eval/               frozen corpus (846 articles), 94 questions, raw results and faithfulness verdicts
docs/               PROJECT, ARCHITECTURE, ROADMAP, RESULTS, DECISIONS, DEPLOY
deploy/streamlit/   Streamlit front end for the demo
tests/              pytest suite
```

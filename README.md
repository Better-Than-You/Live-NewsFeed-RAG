# Live News RAG

A retrieval-augmented question-answering system over live news. It ingests RSS feeds, scrapes full articles, indexes them in a vector database, and answers questions with cited sources. The retriever was chosen by measuring three options on a hand-labelled evaluation set.

**Live demo:** [live-newsfeed-rag-sujatro.streamlit.app](https://live-newsfeed-rag-sujatro.streamlit.app/). It searches a frozen snapshot of 846 articles and answers in extractive mode. After a quiet spell the app sleeps, so the first visit can take a few minutes while it wakes up and builds its index.

![Chat UI answering "Why did Nvidia miss its quarterly filing deadline?" with numbered sources](docs/assets/demo.png)

*The screenshot runs on an index of 846 articles in offline "extractive" mode (no LLM key): the answer is built from the best-matching sentences, each tagged with its source number.*

## Results

94 questions, 846 articles, chunk size 1000. Full tables, chunk-size ablation, and limits are in [docs/RESULTS.md](docs/RESULTS.md).

| Retriever | Hit@1 | Hit@5 | MRR | Time per query* |
|---|---|---|---|---|
| Vector only (baseline) | 0.883 | 0.979 | 0.932 | 0.013 s |
| Hybrid (BM25 + vector, RRF) | 0.894 | 1.000 | 0.941 | 0.03 s |
| **Hybrid + cross-encoder rerank** (default) | **0.957** | 1.000 | **0.979** | 0.74 s |

*CPU only, retrieval only, after the index is built. Timings come from the logged run in `eval/results/cs1000.log`.

- Hybrid + rerank answers 90 of 94 questions with the right article at rank 1; vector search alone answers 83.
- BM25 helps most on short keyword queries (Hit@1 0.750 to 0.938, 16 questions).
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
    K -- yes --> L[OpenAI-compatible LLM]
    K -- no or error --> M[Extractive fallback]
    L --> N[Answer + cited sources]
    M --> N
```

- **Ingest** (`src/newsrag/ingest.py`): fetches feeds and scrapes article text in parallel, drops stubs under 200 characters, and de-duplicates by URL.
- **Index** (`src/newsrag/index/`): chunks with stable IDs (hash of the URL plus chunk number), so re-running never duplicates. Each chunk stores title, URL, source, and published time (also as an epoch number for date filters).
- **Retrieve** (`src/newsrag/retrieve/`): vector search, BM25, rank fusion, and a cross-encoder reranker behind one `search()` function with a strategy setting. Source and "last N days" filters apply to both the vector and BM25 sides.
- **Generate** (`src/newsrag/generate/`): the prompt numbers each source; the answer lists the sources it cites (all retrieved sources if it cites none). Any OpenAI-compatible endpoint works (default: OpenRouter). With no key, or on an LLM error, it falls back to extractive answers instead of failing.
- **API and UI** (`src/newsrag/api/`): FastAPI with `POST /ask` and `GET /health`, plus a single-file chat page with no external assets. The BM25 index and reranker are warmed at startup.
- **Evaluation** (`src/newsrag/evaluation/`): builds an index from a frozen corpus and compares retrievers on Hit@k and MRR, broken down by question kind.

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

### Use a real LLM (optional)

```bash
export LLM_API_KEY=...                                  # for example an OpenRouter key
export LLM_MODEL=meta-llama/llama-3.3-70b-instruct:free # default
export LLM_BASE_URL=https://openrouter.ai/api/v1        # default; any OpenAI-compatible URL
```

I have not run the LLM path against a live provider in this repository: it is covered by unit tests with a mocked HTTP client, and all measured results above are retrieval-only.

### Settings

| Variable | Default | Meaning |
|---|---|---|
| `NEWSRAG_RETRIEVER` | `hybrid_rerank` | `vector`, `hybrid`, or `hybrid_rerank` |
| `NEWSRAG_CHROMA_PATH` | `vector_db` | where the index lives |
| `NEWSRAG_CHUNK_SIZE` / `NEWSRAG_CHUNK_OVERLAP` | `1000` / `200` | chunking |
| `NEWSRAG_TOP_K` | `5` | chunks passed to the answer step |
| `NEWSRAG_EMBED_MODEL` | `all-MiniLM-L6-v2` | embedding model |

### Reproduce the evaluation

```bash
PYTHONPATH=src python -m newsrag.evaluation.run \
  --retriever vector hybrid hybrid_rerank --chunk-size 1000 --chunk-overlap 200
```

### Tests

```bash
pip install -r requirements-dev.txt && python -m pytest -q
```

351 tests pass; 1 is an expected failure that documents a known limit (see below). Network access and models are mocked, so the suite runs offline.

## Operations

- `.github/workflows/ci.yml` runs the tests on every push.
- `.github/workflows/ingest.yml` is a scheduled job (every 6 hours) that ingests and indexes, keeping the index in the Actions cache. It has not been run on GitHub yet.
- `Dockerfile` serves the API with both models and a demo index baked in. It has not been built yet.
- `deploy/streamlit/` is a small Streamlit front end for a free demo on Streamlit Community Cloud (steps in [docs/DEPLOY.md](docs/DEPLOY.md)). It is live at https://live-newsfeed-rag-sujatro.streamlit.app/ and uses a frozen snapshot, not live feeds.

## Design decisions

- **Measured, not assumed.** Three retrievers and three chunk sizes were compared on the same questions. At the default chunk size, hybrid + rerank is best on Hit@1 and MRR; a larger chunk size scored slightly higher in the ablation at higher latency, and the docs state the latency cost.
- **Hybrid search for news.** Dense embeddings blur rare names and numbers ("Eärendil-1", "Fisayo Soyombo"). BM25 recovers them; the reranker then fixes the ordering.
- **Graceful degradation.** No LLM key or an API error never breaks the app; it answers extractively and labels the mode.
- **Stable IDs and idempotent upserts.** Re-running ingestion is safe.
- **Cited sources first.** The answer lists the articles it cites rather than everything retrieved (it falls back to all retrieved sources if nothing is cited).

## Limitations and next steps

- The evaluation set is small and single-author; a larger set with independent labels would make the comparison firmer.
- The extractive fallback picks sentences by word overlap and can include loosely related lines (visible in the screenshot's third bullet). An LLM answer step would fix this; it needs a key.
- The BM25 index refreshes when the chunk count changes. Re-indexing an existing chunk with edited text would not refresh it (a documented expected failure in the tests). Ingestion never does this, because indexed URLs are skipped.
- Retrieval quality was not measured on answers, only on whether the right article is retrieved.
- Not done: query rewriting, article-level deduplication across outlets, streaming responses.

## Project layout

```
src/newsrag/        ingest, index, retrieve, generate, api, evaluation
eval/               frozen corpus (846 articles), 94 questions, raw results
docs/               PROJECT, ARCHITECTURE, ROADMAP, RESULTS
tests/              pytest suite
```

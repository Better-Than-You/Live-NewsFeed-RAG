# Roadmap

Status: `[ ]` todo, `[~]` doing, `[x]` done. Orchestrator updates this file. One task = one small commit.

## Step 0 — Scaffold
- [x] AGENTS.md, docs/, `.claude/agents/`, pytest config

## Step 1 — Ingest + index
- [x] Article model, ingest, `config.py`, chunker (stable IDs), Chroma store, index pipeline
- [x] Tests; old prototype removed, `vector_db/` untracked

## Step 2 — Scale ingest
- [x] Ingest CLI args and parallel scraping
- [x] Frozen eval corpus `eval/corpus.jsonl` (846 articles, 75 sources)

## Step 3 — Retrieve + generate
- [x] Vector retriever with source/date filters, prompt, OpenAI-compatible LLM client, extractive fallback, answerer, CLI

## Step 4 — Chat interface
- [x] FastAPI `POST /ask`, `GET /health`, single-page chat UI

## Step 5 — Eval
- [x] 94 hand-written questions, Hit@k and MRR, results in `docs/RESULTS.md`
- [x] Chunk-size ablation 500 / 1000 / 1500 (run before content dedup; not re-run)

## Step 6 — Retrieval upgrade
- [x] Hybrid BM25 + vector (RRF), cross-encoder rerank; default `hybrid_rerank`

## Step 7 — Ship
- [x] `requirements.txt`, CI workflow, scheduled ingest workflow, Dockerfile, README with results
- [ ] Verify: build the Dockerfile (no Docker daemon was available)
- [x] Verify: run both GitHub workflows on GitHub (CI passes on every push; scheduled ingest run manually once and succeeded)
- [x] Verify: run the LLM path against a live provider (OpenRouter free tier, 30 sampled questions)

## Step 8 — Close the gaps
- [x] Content dedup: sha256 of normalised title + body, skipped at ingest and at index time
- [x] BM25-only retriever strategy; re-run eval with all four retrievers
- [x] Regression test for the prototype chunking crash (chunks must carry text and metadata)
- [x] Latency: retrieval and generation timed separately in `ask()`; p50/p95 script and results
- [x] LLM: default to a free Gemma 4 model on OpenRouter, fallback models, retry on 429 for the last model; live smoke test
- [x] Faithfulness: 30 sampled questions answered by the LLM, judged against a written rubric
- [x] Streamlit app refreshes itself from live RSS every 60 minutes while awake
- [~] Docs: example queries and deploy status done; the live demo link is still a TODO in `README.md`

## Later
- [ ] Larger eval set with independent labels
- [ ] Larger faithfulness sample with a second judge
- [ ] Query rewriting, streaming

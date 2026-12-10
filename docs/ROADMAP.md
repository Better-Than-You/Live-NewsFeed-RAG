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
- [x] Chat UI with a sources side panel; each source in `/ask` carries the passage that was retrieved

## Step 5 — Eval
- [x] 94 hand-written questions, Hit@k and MRR, results in `docs/RESULTS.md`
- [x] Chunk-size ablation 500 / 1000 / 1500

## Step 6 — Retrieval upgrade
- [x] Hybrid BM25 + vector (RRF), cross-encoder rerank; default `hybrid_rerank`

## Step 7 — Ship
- [x] `requirements.txt`, CI workflow, scheduled ingest workflow, Dockerfile, README with results
- [ ] Verify: build the Dockerfile (no Docker daemon was available)
- [ ] Verify: run both GitHub workflows on GitHub
- [ ] Verify: run the LLM path against a live provider (no key was available)

## Later
- [ ] Larger eval set with independent labels
- [ ] Answer-level evaluation, query rewriting, streaming

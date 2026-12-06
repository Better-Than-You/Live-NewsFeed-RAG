# Roadmap

Status: `[ ]` todo, `[~]` doing, `[x]` done. Orchestrator updates this file. One task = one small commit.

## Step 0 — Scaffold
- [x] AGENTS.md, docs/, `.claude/agents/`, pytest config

## Step 1 — Ingest + index
- [x] Article model + simple ingest
- [x] `config.py`, `Chunk` model, chunker (stable IDs), Chroma store, index pipeline (skips indexed URLs)
- [x] Tests for config and chunker
- [x] Remove old prototype, untrack `vector_db/`
- [x] Tests for store and index pipeline

## Step 2 — Scale ingest (CURRENT)
- [~] Ingest CLI args (`--max-feeds`, `--per-feed`, `--out`) + parallel scraping
- [ ] Frozen eval corpus `eval/corpus.jsonl` (100+ articles, many sources)

## Step 3 — Retrieve + generate
- [ ] `retrieve/retriever.py` (vector search, date/source filters, scores) + tests
- [ ] `generate/prompt.py` (context + citations) + tests
- [ ] `generate/llm.py` (OpenAI-compatible HTTP client, offline extractive fallback) + tests
- [ ] `generate/answerer.py` + CLI `python -m newsrag.ask "question"`

## Step 4 — Chat interface
- [ ] FastAPI `POST /ask`, `GET /health` + tests
- [ ] Single-page chat UI served by the app

## Step 5 — Eval (metrics for the README)
- [ ] 30 hand-written questions with expected article URL (`eval/dataset.jsonl`)
- [ ] `eval/metrics.py` (Hit@k, MRR) + tests, `eval/run.py`
- [ ] Baseline run recorded in `docs/RESULTS.md`
- [ ] Ablation: chunk size 500 / 1000 / 1500 recorded

## Step 6 — Retrieval upgrade
- [ ] Hybrid BM25 + vector (RRF fusion) + tests
- [ ] Re-run eval, record delta in `docs/RESULTS.md`

## Step 7 — Ship
- [ ] Scheduled ingestion (GitHub Actions)
- [ ] `requirements.txt`, Dockerfile
- [ ] README: architecture diagram, results table, how to run, design decisions

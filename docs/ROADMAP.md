# Roadmap

Status: `[ ]` todo, `[~]` doing, `[x]` done. Orchestrator updates this file. Current step is marked.

## Step 0 — Scaffold
- [x] AGENTS.md, docs/, `.claude/agents/`
- [-] Package skeleton, pyproject, pytest config: SKIPPED for now (user choice)
- [x] Commit scaffold

## Step 1 — Index (CURRENT)
- [x] Article model + simple ingest (`ingest.py`)
- [ ] pytest config
- [ ] `config.py` (settings from env)
- [ ] `Chunk` model + `index/chunker.py` (stable IDs) + tests
- [ ] `index/store.py` (Chroma wrapper, upsert) + tests
- [ ] `index/pipeline.py` + CLI: JSONL -> Chroma, skip already-indexed URLs
- [ ] Remove old prototype (`chunking.py`, `datagather/`, `feed.txt`, `data.json`, committed `vector_db/`)

## Step 2 — Retrieve + generate (core RAG loop)
- [ ] `retrieve/retriever.py` with date/source filters
- [ ] `generate/` prompt with citations, LLM wrapper (Claude API, key from env)
- [ ] CLI: `python -m newsrag.ask "question"`
- [ ] Tests (mock LLM)

## Step 3 — API
- [ ] FastAPI `POST /ask`, `GET /health`
- [ ] Schema tests

## Step 4 — Scheduled live ingestion
- [ ] Cron / GitHub Actions workflow, logging, error handling

## Step 5 — Eval
- [ ] 20–30 Q&A pairs in `eval/dataset.jsonl`
- [ ] Hit@k, MRR; baseline run recorded in README

## Step 6 — Retrieval upgrade
- [ ] ONE of: hybrid BM25, cross-encoder rerank. Re-run eval, record delta
- (Shape decided: chatbot only. No extra differentiator feature.)

## Step 7 — Ship
- [ ] Thin UI, Dockerfile, README (diagram, demo GIF, design decisions)

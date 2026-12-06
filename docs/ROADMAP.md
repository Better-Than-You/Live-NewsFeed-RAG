# Roadmap

Status: `[ ]` todo, `[~]` doing, `[x]` done. Orchestrator updates this file. Current step is marked.

## Step 0 — Scaffold
- [x] AGENTS.md, docs/, `.claude/agents/`
- [-] Package skeleton, pyproject, pytest config: SKIPPED for now (user choice)
- [x] Commit scaffold

## Step 1 — Fix and modularize ingest + index (CURRENT: ingest only, simple demo)
- [~] `src/newsrag/models.py` (Article) + `src/newsrag/ingest.py` (read feeds, scrape, dedupe, save JSONL). Demo-size on purpose.
- [ ] `config.py`, `models.py`
- [ ] `ingest/`: read all feeds from `data/feeds.txt`, scrape, return `Article` (keep metadata)
- [ ] `index/`: chunk per article, embed, upsert to Chroma with stable IDs + metadata
- [ ] Dedupe: skip URLs already indexed
- [ ] Tests (mocked network)
- [ ] Remove old `chunking.py`, `datagather/`, `feed.txt`, `data.json`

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

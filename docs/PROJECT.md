# Project: Live News RAG

## Purpose
Show how a retrieval-augmented generation (RAG) system works end to end, and how to plug one into other systems: ingest live data, index it, retrieve the right passages, and answer with cited sources.

## What it does
A job pulls articles from many RSS feeds, scrapes full text, chunks it, embeds it, and stores it in a vector database with metadata (title, source URL, published date). A question is answered by retrieving the best chunks (vector + keyword search, then a reranker) and generating an answer with citations. With no LLM key it answers from the best-matching sentences.

## Scope (in)
- Multi-feed ingestion with de-duplication
- Chunking, embeddings, ChromaDB
- Retrieval: vector, hybrid (BM25 + vector), hybrid + cross-encoder rerank, with source and date filters
- Answer generation with source citations and an offline fallback
- `POST /ask` API with a single-page chat UI
- Evaluation (Hit@k, MRR) comparing the retrievers
- Docker, CI, scheduled ingestion

## Scope (out)
Fine-tuning, agent frameworks, huge corpora, authentication.

## Shape
Chatbot only: the user asks a current-affairs question and gets a cited answer. `/ask` is the boundary between the pipeline and the chat UI.

## Definition of done (status in `docs/ROADMAP.md`)
- `python -m newsrag.ingest` and `python -m newsrag.index.pipeline` update the index without duplicates
- `POST /ask {"question": ...}` returns an answer and its cited sources
- `python -m newsrag.evaluation.run` prints metrics; `docs/RESULTS.md` records them
- Tests pass; the README has a diagram and a demo screenshot
- Not yet verified: Docker build, GitHub workflows, live LLM run

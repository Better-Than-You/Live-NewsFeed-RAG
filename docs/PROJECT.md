# Project: Live News RAG

## Purpose
Resume showcase. Prove: I understand what RAG is and can build it and embed it in other systems.

## What it does
Scheduled job pulls articles from many RSS feeds, scrapes full text, chunks, embeds, and stores them in a vector DB with metadata (title, source URL, published date). A query pipeline retrieves the best chunks for a question and an LLM answers with citations.

## Scope (in)
- Multi-feed incremental ingestion with dedupe
- Chunking + embeddings + ChromaDB
- Retrieval: vector search, date/source filter, then ONE upgrade (hybrid BM25 or reranker)
- Answer generation with source citations
- `/ask` HTTP API as the core interface, thin UI on top
- Eval harness (Hit@k, MRR) with before/after numbers
- Docker, README with architecture diagram and demo GIF

## Scope (out)
Fine-tuning, agent frameworks, huge corpora, fancy UI, auth.

## Differentiator (pick one after core works — OPEN)
- A) Compare coverage across sources (uses source metadata)
- B) RAG exposed as an API / tool others can call (matches "use RAG in other systems")

## Definition of done
- `python -m newsrag.ingest` updates DB without duplicates
- `POST /ask {"question": ...}` returns answer + cited sources
- `python -m eval.run` prints metrics; README shows baseline vs improved
- Tests pass; Docker build works; README has diagram + demo

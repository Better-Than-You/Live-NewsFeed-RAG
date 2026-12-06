# Hosting the demo

The demo builds its index from a **frozen snapshot of news** (`eval/corpus.jsonl`, 846 articles). While the app is awake it also pulls new articles from the live RSS feeds (see "Live refresh" below).
Without an LLM key it answers in extractive mode.

Status: deployed on Streamlit Community Cloud by the owner. The public link is not recorded in the repo yet (TODO in `README.md`).

## Streamlit Community Cloud (free)

The app is `deploy/streamlit/streamlit_app.py`. On first start it builds the index from the 846-article snapshot (about a minute), then starts the live refresh.

1. Go to share.streamlit.io and sign in with GitHub. Allow access to this repository (it is public).
2. Click "Create app" and fill in:
   - Repository: `Better-Than-You/Live-NewsFeed-RAG`, branch `main`
   - Main file path: `deploy/streamlit/streamlit_app.py`
   - Python version: 3.13 (under Advanced settings)
3. Deploy. The first build installs torch and the models, so it takes several minutes.
4. Set the secrets in the app's Settings, Secrets (see the table below). Without `LLM_API_KEY` the app answers extractively.

### Secrets

The app reads these from Streamlit secrets and copies them into the environment before settings are loaded:

| Secret | Required | Default if unset | Meaning |
|---|---|---|---|
| `LLM_API_KEY` | for LLM answers | none (extractive answers) | key for the OpenAI-compatible endpoint, for example OpenRouter |
| `LLM_MODEL` | no | `google/gemma-4-26b-a4b-it:free` | primary model |
| `LLM_BASE_URL` | no | `https://openrouter.ai/api/v1` | endpoint URL |
| `NEWSRAG_RETRIEVER` | no | `hybrid_rerank` | `vector`, `bm25`, `hybrid`, or `hybrid_rerank` |
| `NEWSRAG_REFRESH_MINUTES` | no | `60` | live refresh interval; `0` turns it off |
| `NEWSRAG_REFRESH_PER_FEED` | no | `3` | entries read per feed on each refresh |

Example, in TOML format:

```toml
LLM_API_KEY = "..."
LLM_MODEL = "google/gemma-4-26b-a4b-it:free"
NEWSRAG_REFRESH_MINUTES = 60
NEWSRAG_REFRESH_PER_FEED = 3
```

The app also copies `LLM_FALLBACK_MODELS` (comma-separated; empty means no fallback), `LLM_MAX_RETRIES` (default 2, last model only) and `LLM_MAX_TOKENS` (default 1500).

### Live refresh

- While the app is awake, it runs a refresh every `NEWSRAG_REFRESH_MINUTES` (default 60). Each pass reads `NEWSRAG_REFRESH_PER_FEED` entries (default 3) from every feed in `data/feeds.txt` (165 feeds).
- Articles that are already indexed are skipped before scraping, and duplicate content is skipped by the content hash.
- A feed that fails (for example a 404 or a timeout) does not stop the pass.
- The app shows a status line with the article count, chunk count, last refresh time, and next refresh time.
- **Sleep limit:** Streamlit Community Cloud sleeps an app that is idle. No refresh runs while it sleeps. On wake, the index starts again from the 846-article snapshot and refresh resumes.

In a check on 3 feeds, the first pass added 3 articles and 15 chunks in 12 s, and the second pass added none.

### Things to watch

The free tier has a memory limit. Torch, two models and the index may come close to it (not measured in the repo). If the app crashes with an out-of-memory error, set `NEWSRAG_RETRIEVER = "hybrid"` in Secrets. This skips the reranker and uses less memory.

## Docker (any host that runs containers)

```bash
docker build -t newsrag .
docker run -p 7860:7860 newsrag
```

The image serves the API and chat page on port 7860 with both models and the demo index baked in. It has not been built yet (the build environment had no Docker daemon).

## Hugging Face Spaces

Docker Spaces on free hardware need a PRO subscription (creation failed without it). With PRO, create a Docker Space, add this header to the top of `README.md`, and push `main` to the Space:

```
---
title: Live News RAG
sdk: docker
app_port: 7860
---
```

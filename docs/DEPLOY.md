# Hosting the demo

The demo answers over a **frozen snapshot of news** (`eval/corpus.jsonl`, 846 articles), not live feeds.
Without an LLM key it answers in extractive mode.

Status: the Streamlit app below is live at https://live-newsfeed-rag-sujatro.streamlit.app/ (checked 2026-12-08). The Docker image and the Spaces route have not been built or deployed.

## Streamlit Community Cloud (free)

The app is `deploy/streamlit/streamlit_app.py`. It builds the index on first start (about a minute), then answers questions. It shows the same chat page as the API (`src/newsrag/api/static/index.html`); `deploy/streamlit/bridge.js` carries questions to Python. It was tested locally with Streamlit's test runner and the real models.

1. Go to share.streamlit.io and sign in with GitHub. Allow access to this repository (it is public).
2. Click "Create app" and fill in:
   - Repository: `Better-Than-You/Live-NewsFeed-RAG`, branch `main`
   - Main file path: `deploy/streamlit/streamlit_app.py`
   - Python version: 3.13 (under Advanced settings)
3. Deploy. The first build installs torch and the models, so it takes several minutes.
4. Optional: in the app's Settings, Secrets, add `LLM_API_KEY = "..."` (and `LLM_MODEL` if you want another model) to get LLM answers.

Things to watch (not verified): the free tier has a memory limit, and torch plus two models plus the index may come close to it. If the app crashes with an out-of-memory error, set `NEWSRAG_RETRIEVER = "hybrid"` in Secrets; this skips the reranker and uses less memory.

## Docker (any host that runs containers)

```bash
docker build -t newsrag .
docker run -p 7860:7860 newsrag
```

The image serves the API and chat page on port 7860 with both models and the demo index baked in. It has not been built yet.

## Hugging Face Spaces

Docker Spaces on free hardware need a PRO subscription (creation failed without it). With PRO, create a Docker Space, add this header to the top of `README.md`, and push `main` to the Space:

```
---
title: Live News RAG
sdk: docker
app_port: 7860
---
```

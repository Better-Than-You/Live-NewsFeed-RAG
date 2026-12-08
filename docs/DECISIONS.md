# Decisions: what went wrong, what we chose, and why

A plain-language diary of the build, in the order it happened.
Each entry has: **the problem**, **what we chose**, **what we rejected and why**.
Numbers come from `docs/RESULTS.md`.

---

## 1. Scope and ground rules

**Problem:** The project should show how RAG works and how to plug it into other systems, and it could grow in many directions.

**Chose:** A chatbot only: current-affairs Q&A over live RSS news, with cited sources.

**Rejected:**
- *Dashboards, summaries, alerts.* More to build, and they do not show RAG any better than a chatbot does.

**Rules set before any code:**
- Docs and agent files first (`AGENTS.md`, `docs/`, `.claude/agents/`).
- A strong model plans and reviews. Cheap Haiku workers write code, tests, and docs from precise specs. This keeps cost low and forces clear task descriptions.
- Small commits, one thing at a time.
- Authorship is always the repo owner. No AI is listed as author or co-author.

---

## 2. The old prototype was broken

**Problem:** The first scripts had three bugs:
1. `chunking.py` crashed because it treated strings as dicts.
2. Articles were flattened into one text file, so title, URL, and date were lost.
3. Chunk IDs were the loop index, so re-running collided with old data.

**Chose:** Rewrite as a package (`src/newsrag/`) with typed models. Chunk ID = first 16 hex characters of the URL hash plus the chunk number. Writes are upserts.

**Why:** A stable ID makes re-running safe (no duplicates). Keeping metadata is what makes citations possible later.

**Rejected:** Patching the scripts. The metadata loss was a design flaw, not a typo.

---

## 3. Embeddings and vector store

**Chose:** `all-MiniLM-L6-v2` embeddings and a local ChromaDB.

**Why:** Free, runs on CPU, no API key, already prototyped, and small enough to bake into a container.

**Rejected:**
- *Paid embedding APIs.* They add a key and a cost for no benefit at this size.
- *A hosted vector database.* More setup and a service to keep alive. Local is enough for a demo.

---

## 4. Ingestion at scale

**Problems:**
- Only one feed was used, though the feed list had many.
- Scraping one article at a time was slow.
- The code printed "saved to data.json" but wrote a different file.
- Many sites block scrapers, and some pages return only a stub.

**Chose:** Parallel scraping (8 threads), a timeout per page, and a minimum text length of 200 characters. Short stubs are dropped. Articles are de-duplicated by URL.

**Why:** Dropping stubs keeps junk out of the index. Parallelism turns minutes into seconds.

**Honest note:** In one test run, 101 of the 165 listed feeds responded and 79 yielded articles. Blocked sites are a fact of life.

---

## 5. A Chroma crash found by a test

**Problem:** A test that upserted the same chunk ID twice in one call crashed with `DuplicateIDError`.

**Chose:** Remove duplicate IDs inside a single upsert call before sending it.

**Why:** Overlapping input is realistic, and a crash there would break ingestion for one bad batch.

---

## 6. Date filtering needed a number

**Problem:** RSS dates are strings in many formats. A "last N days" filter cannot compare strings reliably.

**Chose:** Parse every date to a UTC epoch number (`published_ts`) and store it next to the original text.

**Rejected:** Filtering on the date text. Formats differ by outlet, so it would silently drop articles.

---

## 7. Generation without paying for an LLM

**Problem:** A demo should work for anyone, but a paid API key is a barrier. No LLM key was available during the build.

**Chose:**
- Talk to any OpenAI-compatible endpoint (default OpenRouter, free Llama model). The key comes from an environment variable.
- If there is no key, or the call fails, answer **extractively**: pick the best-matching sentences from the retrieved articles and say the mode is `extractive`.

**Why:** The app never breaks, tests and the demo run anywhere, and the provider can be swapped.

**Rejected:**
- *Hard-wiring one provider.* Locks the project in.
- *Failing when there is no key.* The demo screenshot would have been impossible.

**Honest note:** The LLM path has never run against a live provider. It is only tested with a mocked HTTP client.

---

## 8. Small answer-quality fixes

| Problem we saw | Fix | Why |
|---|---|---|
| Extractive answers had stray line breaks and repeated sentences from overlapping chunks | Collapse whitespace, drop duplicate sentences | Overlap is on purpose, so duplicates must be removed afterwards |
| The source list showed articles the answer never used, which confused readers | List only the sources the answer cites. If it cites none, list all retrieved | Cleaner, but never an empty list |
| An empty LLM reply was accepted as an answer | Treat it as an error and fall back to extractive | A blank answer is worse than a plain one |

---

## 9. The first evaluation was too easy

**Problem:** With 302 articles, Hit@1 was already 0.952. A near-perfect score cannot show that any improvement works.

**Chose:**
1. Add 544 distractor articles (846 total, 75 outlets).
2. Add 52 harder questions (detail and keyword), for 94 in total.
3. Pool the top results to find extra correct articles when several outlets cover one story.

**Why:** A test that everything passes proves nothing. After this, retrievers differed enough to compare.

**Rejected:** Reporting the 0.952 number. It would look good and mean little.

**Cost:** The earlier ablation runs were invalid after the dataset changed, so they were thrown away and the full matrix was re-run.

---

## 10. How to measure retrieval

**Chose:** Score at the article level (collapse chunks to unique URLs). Report Hit@1, Hit@3, Hit@5, and MRR, also split by question type (paraphrase, detail, keyword).

**Why:** The user cares which article was found, not which chunk. Splitting by type shows where each method wins.

**Rejected:** One overall number. It hides the keyword weakness of pure vector search.

---

## 11. Retrieval strategy: vector vs hybrid vs rerank

**Problem:** Embeddings blur rare names and numbers (for example "Fisayo Soyombo" ranked 6th).

**Chose:** Three strategies behind one `search()` function, so they can be compared fairly:
- **vector** (baseline)
- **hybrid**: BM25 keyword search merged with vector results by reciprocal rank fusion
- **hybrid + cross-encoder rerank**: re-score the top 50 candidates

**Result (94 questions):**

| Retriever | Hit@1 | MRR |
|---|---|---|
| Vector | 0.883 | 0.932 |
| Hybrid | 0.894 | 0.941 |
| Hybrid + rerank | 0.957 | 0.979 |

**Default:** hybrid + rerank, because it is best at rank 1.

**Trade-off we state openly:** About 0.74 s per query, against 0.013 s for vector only (CPU). Hybrid alone is the cheap middle choice. Hybrid also lowered paraphrase Hit@1 (0.976 to 0.905), where keyword signal adds noise, so it is not a free win.

**Rejected:** Making rerank optional-only, hiding the latency, or claiming "hybrid is better" from a 1-question difference. One question is 1.1 points, so that gap is noise.

---

## 12. Chunk size

**Chose:** Test 500, 1000, and 1500 characters. Keep **1000 / 200** as the default.

| Chunk size | Hybrid + rerank Hit@1 | Time per query |
|---|---|---|
| 500 | 0.926 | 0.39 s |
| 1000 | 0.957 | 0.74 s |
| 1500 | 0.968 | 1.19 s |

**Why 1000 and not 1500:** 1500 scored slightly higher but is much slower, and the extra gain is about one question. 1000 is the balanced choice. The docs state the cost.

---

## 13. Bugs found while reviewing the retrieval code

| Bug | Fix |
|---|---|
| The reranker could load twice (the default name and an explicit name made two cache entries) | Normalize the model name before caching |
| The keyword index was keyed by collection *name*, so two collections could share a stale index | Key it by collection id and count |
| The keyword tokenizer split accented words | Use a Unicode-aware pattern |
| Unit tests would have downloaded the real reranker | Tests use the `vector` strategy unless they mock the model |

**Known limit we kept:** The keyword index only refreshes when the chunk count changes. Editing a chunk's text without changing the count is not noticed. It is recorded as an expected-failure test. Ingestion never does this, because already-indexed URLs are skipped, so we documented it instead of adding complexity.

---

## 14. Honesty pass on the README

**Problem:** A self-check and a reviewer found claims that were wrong or not backed by a run: a "55x slower" figure (really about 25x), a wrong description of which questions vector search failed, an unverified claim about the remaining misses, and a "slightly hurts" phrase.

**Chose:** Correct each one, commit the timing logs so the numbers can be traced, and list the limits in plain words. The project rule is: no number without a run.

**Why:** Readers will check the numbers. One wrong number costs more than a smaller true one.

---

## 15. Shipping

**Chose:** Pinned `requirements.txt`, a GitHub Actions test workflow, a scheduled ingest workflow (every 6 hours, index kept in the Actions cache), and a Dockerfile with CPU-only torch and the embedding model baked in.

**What is not verified yet:**
- The Dockerfile was never built. The build container had no Docker daemon.
- Neither workflow has run on GitHub.
- The LLM path has not run live.

These are listed as open items in `docs/ROADMAP.md`.

---

## 16. Git and branch hygiene

- **Authorship:** Every commit is by the repo owner. No AI co-author or "generated by" lines, in commits or docs.
- **Branches:** Work was done on `dev/ingestion-setup` and then merged to `main`. An old remote branch from the start of the session still needs to be deleted by hand on GitHub.
- **Commits:** Small and single-purpose, as requested.

---

## 17. Where to host the demo

**Problem:** A link people can click is worth more than a screenshot, but this app is heavy (torch, two models, a vector index).

**Looked at:**
- *GitHub Pages:* static files only, cannot run Python.
- *Vercel:* serverless size limit (about 250 MB) is too small for torch.
- *Render free tier:* 512 MB RAM is too little.
- *Hugging Face Docker Space:* the plan at first, and the repo was prepared for it. Creating it failed: Docker Spaces on free hardware need a PRO subscription, which was a wrong assumption on our side.

**Chose:** Streamlit Community Cloud. It is free, deploys straight from the public GitHub repo, and the app can call the `ask()` function directly, so no API server is needed. The demo builds its index from the frozen corpus on first start.

**Rejected:** Paying for PRO just for a demo link.

**Result:** Deployed at https://live-newsfeed-rag-sujatro.streamlit.app/. Checked on 2026-12-08: it answers test questions from the eval set with cited sources. A cold start (wake-up plus index build) took about 4 minutes, and the first answer about 20 seconds.

**Not verified:** The app's memory use against the free tier's limit, and how the CPU-only torch line in `deploy/streamlit/requirements.txt` resolved there. A local `uv pip install -r` of that file fails, because uv looks for `requests` only on the PyTorch index, which lacks the pinned version.

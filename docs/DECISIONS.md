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

**Problem:** A demo should work for anyone, but a paid API key is a barrier. No LLM key was available during the first build.

**Chose:**
- Talk to any OpenAI-compatible endpoint. The default is OpenRouter with a free primary model (`google/gemma-4-26b-a4b-it:free`) and two free fallback models. The key comes from an environment variable.
- If there is no key, or every model in the chain fails, answer **extractively**: pick the best-matching sentences from the retrieved articles and say the mode is `extractive`.
- The first default model is no longer offered on OpenRouter, so the default was changed. Section 18 covers the fallback chain.

**Why:** The app never breaks, tests and the demo run anywhere, and the provider can be swapped.

**Rejected:**
- *Hard-wiring one provider.* Locks the project in.
- *Failing when there is no key.* The demo screenshot would have been impossible.

**Live run:** The LLM path has now run against OpenRouter's free tier. Of 30 sampled questions, 28 were answered by the LLM and 2 fell back to extractive. The primary model returned HTTP 429 for the whole run, and the first fallback answered all 28 LLM answers. Faithfulness results are in `docs/RESULTS.md` and section 18.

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

**Result (94 questions, before dedup; the re-run with BM25 is in section 18):**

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

**Chose:** Test 500, 1000, and 1500 characters. Keep **1000 / 200** as the default. This was run before content dedup and has not been re-run.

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

**Verified on GitHub:**
- The CI workflow passes on every push.
- The scheduled ingest workflow was triggered manually once and succeeded.

**What is not verified yet:**
- The Dockerfile was never built. The build container had no Docker daemon.

This is the open item in `docs/ROADMAP.md`.

---

## 16. Git and branch hygiene

- **Authorship:** Every commit is by the repo owner. No AI co-author or "generated by" lines, in commits or docs.
- **Branches:** The work for closing the gaps is on `step8-close-gaps`. The old merged branch was renamed `rss-ingest-demo`. Two old remote branches with the assistant's name in them still need to be deleted by hand on GitHub, because the build container may not be able to delete remote branches.
- **Commits:** Small and single-purpose, as requested.

---

## 17. Where to host the demo

**Problem:** A link people can click is worth more than a screenshot, but this app is heavy (torch, two models, a vector index).

**Looked at:**
- *GitHub Pages:* static files only, cannot run Python.
- *Vercel:* serverless size limit (about 250 MB) is too small for torch.
- *Render free tier:* 512 MB RAM is too little.
- *Hugging Face Docker Space:* the plan at first, and the repo was prepared for it. Creating it failed: Docker Spaces on free hardware need a PRO subscription, which was a wrong assumption on our side.

**Chose:** Streamlit Community Cloud. It is free, deploys straight from the public GitHub repo, and the app can call the `ask()` function directly, so no API server is needed. The demo builds its index from the frozen corpus on first start, then refreshes it from the live feeds while awake (section 18).

**Rejected:** Paying for PRO just for a demo link.

**Status:** The owner has deployed the app on Streamlit Community Cloud. The repo does not yet record the public URL (a TODO in `README.md`). Deployment steps and secrets are in `docs/DEPLOY.md`.

---

## 18. Closing the gaps

After the first working version, a set of known gaps was closed. Each item uses the same format.

### Content dedup

**Problem:** The same story came from several outlets under different URLs (mostly one Nine-network story on three Australian sites). It filled several result slots and was stored several times.

**Chose:** Key each article by a sha256 of its normalised title and body (lowercase, unicode alphanumeric tokens, single spaces). The first copy wins. It runs at ingest (`dedupe_articles`) and at index time (the `content_hash` is stored in chunk metadata, and indexing skips known URLs and hashes).

**Rejected for now:** Near-duplicate matching, for example by similarity score. It is more work than this step needed. Lightly edited syndicated copies are therefore not caught.

**Result:** The 846-article eval corpus has 18 duplicate groups and 22 extra copies (2.6%). The index at 1000 / 200 is 5,249 chunks (was 5,399). The labels list every copy, so scoring is not affected.

### BM25-only baseline

**Problem:** Hybrid search was the main claim, but there was no keyword-only baseline. It was unclear what the fusion added on its own.

**Chose:** Add `bm25` as a strategy and re-run the evaluation with all four retrievers.

**Result:** BM25 alone has Hit@5 0.989 but Hit@1 0.862. It is weaker than vector search at rank 1 on paraphrase questions (0.833 vs 0.976) and better on detail (0.889 vs 0.833) and keyword questions (0.875 vs 0.750). Fusing it with vector search gives Hit@5 1.000. After dedup, hybrid and vector tie at rank 1 (83 of 94 each). The earlier hybrid lead (84 of 94) was one question, which is noise. The reranker is still what moves rank 1 (83 to 90).

### Free-model availability and the fail-fast chain

**Problem:** The primary free model returned HTTP 429 (rate-limited upstream) for the whole LLM run. The first default model is no longer offered on OpenRouter. With one model, the LLM path would fail and every answer would be extractive.

**Chose:** A primary model plus fallbacks (`LLM_FALLBACK_MODELS`). The chain fails fast: each model except the last is tried once. Only the last model is retried, on 429, 502 or 503 (backoff of 2 s and 4 s, `Retry-After` capped at 10 s). If every model fails, the answer is extractive.

**Rejected:** Dropping the owner's chosen Gemma model because it was rate-limited. It stays first, and the chain falls through to models that answer. Also rejected: retrying every model, which means long waits on a free tier.

**Result:** In the 30-question run, 28 answers came from the LLM, all from the first fallback model. Each generation includes one fast-failing Gemma call. Answers now name the model that wrote them and show retrieval and generation times.

### Latency measurement

**Problem:** The answer step had no timing, so the cost of the reranker and of the LLM was not known.

**Chose:** Time retrieval and generation separately in `ask()`. `evaluation/latency.py` reports p50 and p95 for both: extractive mode over all 94 questions, and LLM mode over 30 sampled questions with a 5 s pause between calls.

**Rejected:** Quoting one timing as the figure. The machine was shared during the re-run (1.07 s per query for the reranker, against 0.74 s in the earlier clean run), so `docs/RESULTS.md` states the conditions of each run.

**Result:** Retrieval p50 964 ms, p95 1,239 ms over 94 questions. LLM answers: total p50 4,049 ms, p95 6,541 ms over 28 answers, on the free tier.

### Faithfulness and the truncation bug

**Problem:** Retrieval metrics do not show whether a generated answer is supported by its sources.

**Chose:** Judge 30 sampled LLM answers against a written rubric (`eval/faithfulness_rubric.md`). Verdicts are in `eval/results/faithfulness.jsonl`.

**Result:** 27 of 28 LLM answers were judged faithful. One had a minor issue (a stretched date), and none were unfaithful. The check also found a bug: four answers were cut off mid-sentence. Reasoning models spent the 600-token output limit on hidden reasoning. The fix makes the limit configurable (`LLM_MAX_TOKENS`, default 1500), and a cut answer is marked with a trailing " …".

**Rejected:** Presenting the verdicts as a general quality score. It is one judge on 30 answers, and the docs say so.

**Why:** The truncation only showed up on reading the answers, not in any metric.

### Live refresh

**Problem:** The hosted demo was a frozen snapshot, so it could not answer about recent news.

**Chose:** `refresh.py`. `refresh_once()` never raises. `Refresher` runs it on a daemon thread every `NEWSRAG_REFRESH_MINUTES` (default 60; 0 turns it off), reading `NEWSRAG_REFRESH_PER_FEED` entries (default 3) from each feed in `data/feeds.txt`. Ingest skips already-indexed URLs before scraping. The app shows a status line: articles, chunks, last refresh, and next refresh.

**Rejected:** A separate rebuild job for the hosted app. The app can refresh its own index while it runs.

**Result:** On a check of 3 feeds, the first pass added 3 articles and 15 chunks in 12 s. The second pass added 0 (dedup). A feed that returned 404 and a feed that timed out did not break the pass.

**Limit:** Streamlit Community Cloud sleeps when idle. On wake, the index starts again from the snapshot.

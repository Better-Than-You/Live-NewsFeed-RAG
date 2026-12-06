# Results

All numbers below are measured in this repository. Retrieval numbers come from `python -m newsrag.evaluation.run` on 2026-12-06, CPU only, one run each. Latency and faithfulness numbers come from the runs described in their sections.

Raw output:
- Retrieval: `eval/results/cs1000.json` (per question), `eval/results/cs1000.log` (console log with timings). The chunk-size runs `cs500` and `cs1500` are from before content dedup (see the ablation section).
- Latency: `eval/results/latency_extractive.json` (retrieval only, 94 questions) and `eval/results/answers_llm.json` (LLM answers, 30 questions).
- Faithfulness: `eval/results/faithfulness.jsonl`, rubric in `eval/faithfulness_rubric.md`.

## Setup

| Item | Value |
|---|---|
| Corpus | 846 news articles from 75 outlets (frozen snapshot, `eval/corpus.jsonl`) |
| Content dedup | sha256 of normalised title and body; first copy wins. The corpus has 18 duplicate groups: 22 extra copies (2.6%), mostly one Nine-network story on smh.com.au, theage.com.au and brisbanetimes.com.au. Labels list every copy, so scoring is not affected. |
| Questions | 94 hand-written (`eval/dataset.jsonl`): 42 paraphrase, 36 detail, 16 keyword |
| Relevance label | article URL; stories covered by several outlets list every matching URL |
| Embedding model | `all-MiniLM-L6-v2` (384-dim, cosine) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2`, re-scores the top 50 fused chunks |
| Ranking unit | chunks are collapsed to articles (best chunk per article) before scoring |
| Chunking (default) | 1000 chars, 200 overlap, 5,249 chunks (5,399 before dedup) |
| Retrievers | `vector`, `bm25`, `hybrid` (BM25 + vector, RRF), `hybrid_rerank` |

Question kinds:
- **paraphrase**: natural question that does not reuse the headline wording.
- **detail**: asks for a fact that sits inside the article body.
- **keyword**: short search-style query (a rare name, a code name, a number).

Metrics: **Hit@k** = share of questions with a relevant article in the top k; **MRR** = mean of 1/rank of the first relevant article.

## Main result (chunk size 1000, after dedup)

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR | Questions right at rank 1 | Retrieval time per query* |
|---|---|---|---|---|---|---|
| Vector only (MiniLM) | 0.883 | 0.968 | 0.979 | 0.932 | 83 / 94 | 0.02 s |
| BM25 only | 0.862 | 0.968 | 0.989 | 0.918 | 81 / 94 | 0.02 s |
| Hybrid (BM25 + vector, RRF) | 0.883 | 1.000 | 1.000 | 0.936 | 83 / 94 | 0.04 s |
| **Hybrid + cross-encoder rerank** (default) | **0.957** | 1.000 | 1.000 | **0.979** | **90 / 94** | 1.07 s |

*Retrieval only, after the index is built, CPU only. Each time is the 94-question total in `eval/results/cs1000.log` divided by 94. That machine was shared with other jobs during this run, so the rerank figure is higher than the earlier clean run (0.74 s, measured before dedup).

By question kind (Hit@1):

| Retriever | paraphrase (42) | detail (36) | keyword (16) |
|---|---|---|---|
| Vector only | 0.976 | 0.833 | 0.750 |
| BM25 only | 0.833 | 0.889 | 0.875 |
| Hybrid | 0.881 | 0.861 | 0.938 |
| Hybrid + rerank | 0.952 | 0.972 | 0.938 |

What the numbers say:
- Vector search alone finds a relevant article in the top 5 for 97.9% of questions. BM25 alone reaches 98.9%, and fusing the two reaches 100%.
- BM25 alone is weaker than vector search at rank 1, mostly on paraphrase questions (0.833 vs 0.976). It is better on detail and keyword questions (0.889 vs 0.833 and 0.875 vs 0.750).
- Hybrid fusion lifts keyword Hit@1 from 0.750 (vector) to 0.938, but at rank 1 it ties vector overall (83 of 94 each). The earlier pre-dedup run showed hybrid at 84 of 94; that one-question gap is noise.
- The reranker gives the largest gain at rank 1: 83 to 90 of 94 questions answered by the top result, MRR 0.936 to 0.979. In this run it took 1.07 s per query against 0.04 s for hybrid.

## Latency

Measured with `python -m newsrag.evaluation.latency`: default retriever `hybrid_rerank`, k = 5, warm models, one warm-up query excluded. Times are wall-clock on a shared CPU container.

Retrieval only, all 94 questions (`eval/results/latency_extractive.json`):

| Stage | p50 | p95 | max |
|---|---|---|---|
| Retrieval | 964 ms | 1,239 ms | 1,943 ms |

LLM answers, 30 questions sampled with seed 42, 5 s pause between calls (`eval/results/answers_llm.json`). 28 were answered by the LLM; 2 fell back to extractive answers (see below). Figures below are for the 28 LLM answers only.

| Stage | p50 | p95 | max |
|---|---|---|---|
| Retrieval | 1,028 ms | 1,301 ms | – |
| Generation | 3,033 ms | 5,499 ms | 19,325 ms |
| Total | 4,049 ms | 6,541 ms | – |

Notes on the LLM run:
- All 28 LLM answers came from `nvidia/nemotron-3.5-super-vl:free`. The primary model, `google/gemma-4-26b-a4b-it:free`, returned HTTP 429 (rate-limited upstream) for the whole run. Each generation time therefore includes one fast-failing Gemma call.
- The two extractive fallbacks (ids 21 and 92) happened because every model in the chain failed. Their generation times (7,650 ms and 8,508 ms) include the failed calls, so the summary block in `answers_llm.json`, which covers all 30 records, shows higher generation p95 (8,122 ms) and total p95 (9,063 ms) than the 28-answer figures above.
- Generation time depends on the free model that answers. These numbers describe one afternoon on the free tier, not a service level.

## Answer faithfulness

Method: each answer was checked by hand against the cited passages using `eval/faithfulness_rubric.md`. Verdicts are in `eval/results/faithfulness.jsonl`. The judge was one person (the author, with an AI assistant applying the rubric). This is a single judge on a small sample.

| Result (30 answers) | Count |
|---|---|
| LLM answers judged faithful | 27 of 28 (96%) |
| LLM answers with a minor issue | 1 (id 54) |
| LLM answers judged unfaithful | 0 |
| Extractive fallbacks | 2 (ids 21, 92) |

- Id 54 stretched a date: the answer said the arrest was in early December 2026, but the passage only says the board spoke on Tuesday.
- The two extractive fallbacks are verbatim sentences with correct citations. One answer only partly answers its question, and the other is weak because one sentence is a page fragment.
- **Truncation bug (found by this run).** Four answers (ids 15, 30, 81, 83) were cut off mid-sentence. The reasoning models spent hidden tokens against the 600-token output limit. Each cut answer was still judged faithful up to the cut. Fix in code: the output limit is now `LLM_MAX_TOKENS` (default 1500), and a cut answer is marked with a trailing " …". The truncation fix is not re-measured in this run.

## Failure analysis

Chunk size 1000, ids as in `eval/results/cs1000.json`:

- **Vector only** misses rank 1 on 11 of 94 questions. Two of them fall outside the top 5, both at rank 6: id 26 "How was a trapped wild dog puppy saved in central Australia?" (the article says "dingo pup") and id 91, the keyword query "Fisayo Soyombo" (a name the embedding model does not represent well).
- **BM25 only** misses rank 1 on 13 questions. One miss is outside the top 5 (id 78, rank 6).
- **Hybrid** misses rank 1 on 11 questions. Its Hit@5 is 1.000: the two vector misses outside the top 5 are recovered.
- **Hybrid + rerank** misses rank 1 on 4 questions (ids 9, 11, 78, 90). In all four the relevant article is at rank 2. Which article outranks it has not been inspected.

## Chunk-size ablation (pre-dedup, not re-run)

This table is from the run before content dedup (5,399 chunks at 1000 / 200). The 500 and 1500 rows have not been re-run. The 1000 row therefore differs from the main table for hybrid (0.894 here, 0.883 after dedup). Raw output: `eval/results/cs500.json`, `cs1500.json` and the matching logs.

| Chunk size / overlap | Chunks | Vector Hit@1 | Hybrid Hit@1 | Hybrid + rerank Hit@1 | Hybrid + rerank MRR | Rerank time per query |
|---|---|---|---|---|---|---|
| 500 / 100 | 11,386 | 0.894 | 0.936 | 0.926 | 0.961 | 0.39 s |
| 1000 / 200 | 5,399 | 0.883 | 0.894 | 0.957 | 0.979 | 0.74 s |
| 1500 / 300 | 3,578 | 0.883 | 0.904 | 0.968 | 0.984 | 1.19 s |

Chunk size barely moves vector-only results. The reranker prefers larger chunks (more context per passage), but each query costs more, because the cross-encoder reads longer text.

## Limits of this evaluation (read before quoting the numbers)

- **Small test set.** 94 questions, one run each. One question is 1.1 points of Hit@1, so differences of 1 or 2 questions are noise. The rerank gain (7 questions at rank 1) is the only difference of that size, and it is still a small sample.
- **Labels were written by one person** (the author, with an AI assistant) from the ingested articles. Stories covered by many outlets list every matching article found by pooling the top results of the vector retriever. Pooling is biased toward what that retriever found: an unlabeled relevant article that no retriever ranked highly would count as a miss for everyone.
- **Dedup is exact-match only.** Lightly edited syndicated copies are not caught, so some near-duplicates remain in the index and can take up result slots.
- **Faithfulness is a 30-question sample with one judge.** It shows that the sampled answers were supported by their sources. It does not measure faithfulness across the whole set, and a second judge has not checked the verdicts.
- **Free-tier model availability shapes latency.** The primary model was rate-limited for the whole LLM run, and two answers fell back to extractive. Latency figures from other days or other models will differ.
- **Latency is from one shared CPU container.** Use it to compare steps in this repository, not as a service benchmark.
- **Frozen corpus of one day of news.** Results on a larger or older corpus may differ.
- **Article-level relevance, not answer correctness.** Retrieval metrics check that a relevant article was retrieved. Answer quality is covered only by the 30-question faithfulness check above.

## Reproduce

Retrieval (four retrievers, chunk 1000 / 200):

```bash
pip install -r requirements-dev.txt
PYTHONPATH=src python -m newsrag.evaluation.run \
  --retriever vector bm25 hybrid hybrid_rerank \
  --chunk-size 1000 --chunk-overlap 200 \
  --out eval/results/cs1000.json
```

Latency, retrieval only (all 94 questions, no API calls):

```bash
PYTHONPATH=src python -m newsrag.evaluation.latency \
  --mode extractive --out eval/results/latency_extractive.json
```

Latency with LLM answers (needs a key; the run uses the free tier and takes several minutes because of the 5 s pause):

```bash
PYTHONPATH=src LLM_API_KEY=... python -m newsrag.evaluation.latency \
  --mode llm --n 30 --sample-seed 42 --pause 5 \
  --out eval/results/answers_llm.json
```

The first run downloads the two models from Hugging Face. Indexing the corpus took 133 seconds on CPU in the 1000 / 200 run (see `eval/results/cs1000.log`).

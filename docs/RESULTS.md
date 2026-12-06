# Retrieval results

All numbers below come from `python -m newsrag.evaluation.run` on 2026-12-06, CPU only, one run each.
Raw per-question output: `eval/results/cs{500,1000,1500}.json`; console logs with timings: `eval/results/cs{500,1000,1500}.log`.

## Setup

| Item | Value |
|---|---|
| Corpus | 846 news articles from 75 outlets (frozen snapshot, `eval/corpus.jsonl`) |
| Questions | 94 hand-written (`eval/dataset.jsonl`): 42 paraphrase, 36 detail, 16 keyword |
| Relevance label | article URL; stories covered by several outlets list every matching URL |
| Embedding model | `all-MiniLM-L6-v2` (384-dim, cosine) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2`, re-scores the top 50 fused chunks |
| Ranking unit | chunks are collapsed to articles (best chunk per article) before scoring |
| Chunking (default) | 1000 chars, 200 overlap, 5,399 chunks |

Question kinds:
- **paraphrase**: natural question that does not reuse the headline wording.
- **detail**: asks for a fact that sits inside the article body.
- **keyword**: short search-style query (a rare name, a code name, a number).

Metrics: **Hit@k** = share of questions with a relevant article in the top k; **MRR** = mean of 1/rank of the first relevant article.

## Main result (chunk size 1000)

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR | Questions right at rank 1 | Time per query* |
|---|---|---|---|---|---|---|
| Vector only (baseline) | 0.883 | 0.968 | 0.979 | 0.932 | 83 / 94 | 0.013 s |
| Hybrid (BM25 + vector, RRF) | 0.894 | 1.000 | 1.000 | 0.941 | 84 / 94 | 0.03 s |
| Hybrid + cross-encoder rerank | **0.957** | 1.000 | 1.000 | **0.979** | **90 / 94** | 0.74 s |

*Retrieval only, after the index is built, measured on a shared CPU (seconds for 94 questions in `eval/results/cs1000.log`, divided by 94). The reranker dominates the cost.

By question kind (Hit@1):

| Retriever | paraphrase (42) | detail (36) | keyword (16) |
|---|---|---|---|
| Vector only | 0.976 | 0.833 | 0.750 |
| Hybrid | 0.905 | 0.861 | 0.938 |
| Hybrid + rerank | 0.952 | 0.972 | 0.938 |

What the numbers say:
- Vector search alone already finds a relevant article in the top 5 for 97.9% of questions.
- BM25 helps most on keyword queries (Hit@1 0.750 to 0.938): rare names and numbers that embeddings blur. It lowers paraphrase Hit@1 by 3 questions (0.976 to 0.905), where the keyword signal adds noise.
- The reranker gives the largest gain at rank 1: 83 to 90 of 94 questions answered by the top result, MRR 0.932 to 0.979. It is about 25x slower per query than hybrid.

## Chunk-size ablation

| Chunk size / overlap | Chunks | Vector Hit@1 | Hybrid Hit@1 | Hybrid + rerank Hit@1 | Hybrid + rerank MRR | Rerank time per query |
|---|---|---|---|---|---|---|
| 500 / 100 | 11,386 | 0.894 | 0.936 | 0.926 | 0.961 | 0.39 s |
| 1000 / 200 | 5,399 | 0.883 | 0.894 | 0.957 | 0.979 | 0.74 s |
| 1500 / 300 | 3,578 | 0.883 | 0.904 | 0.968 | 0.984 | 1.19 s |

Chunk size barely moves vector-only results. The reranker prefers larger chunks (more context per passage) but each query costs more, because the cross-encoder reads longer text.

## Failure analysis

Chunk size 1000, ids as in `eval/results/cs1000.json`:

- **Vector only** misses rank 1 on 11 of 94 questions. Two of them fall outside the top 5, both at rank 6: "How was a trapped wild dog puppy saved in central Australia?" (the article says "dingo pup", and the corpus has many Australian wildlife stories) and the keyword query "Fisayo Soyombo" (a name the embedding model does not represent well).
- **Hybrid** recovers both into the top 5 (Hit@5 = 1.000) but still misses rank 1 on 10 questions.
- **Hybrid + rerank** misses rank 1 on 4 questions (ids 9, 11, 78, 90). In all four the relevant article is at rank 2. I have not yet inspected which articles outrank the relevant one for these four.

## Limits of this evaluation (read before quoting the numbers)

- **Small test set.** 94 questions, one run each. One question is 1.1 points of Hit@1, so differences of 1 to 2 questions (for example vector 0.883 vs hybrid 0.894) are noise. The rerank gain (7 questions at rank 1) is the only difference I would call real, and it is still a small sample.
- **Labels were written by one person** (the author, with an AI assistant) from the ingested articles. Stories covered by many outlets list every matching article found by pooling the top results of the vector retriever. Pooling is biased toward what that retriever found: an unlabeled relevant article that no retriever ranked highly would count as a miss for everyone.
- **Article-level relevance, not answer correctness.** The metrics check that a relevant article was retrieved. They do not check generated answers.
- **No LLM was used in these runs.** Retrieval is independent of the answer model, so these numbers do not depend on the LLM choice.
- **Frozen corpus of one day of news.** Results on a larger or older corpus may differ.
- **Time per query** is wall time on a shared CPU container and is only good for comparing the three retrievers with each other.

## Reproduce

```bash
pip install -r requirements-dev.txt
PYTHONPATH=src python -m newsrag.evaluation.run \
  --retriever vector hybrid hybrid_rerank \
  --chunk-size 1000 --chunk-overlap 200 \
  --out eval/results/cs1000.json
```

The first run downloads the two models from Hugging Face. Indexing the corpus took 69 to 88 seconds on CPU in these runs (see the logs).

# Faithfulness rubric

Used to judge the 30 sampled LLM answers in `eval/results/answers_llm.json`.
The question asked: **is every claim in the answer supported by the passages the model was given, and do the citations point at the right passage?**
It does not ask whether the answer is complete or whether the right article was retrieved (retrieval has its own metrics).

## Procedure

1. Sample: 30 questions from `eval/dataset.jsonl`, `random.Random(42).sample`, kept in dataset order.
2. Generate: `python -m newsrag.evaluation.latency --mode llm --n 30 --sample-seed 42` with the default retriever (`hybrid_rerank`, k = 5) and the default model chain. Each record stores the answer, the numbered sources and the exact passages the model saw.
3. Judge: split the answer into claims (one factual statement each). For each claim, read the passages of the sources it cites.
   - **supported**: the cited passage states it, or it follows directly (a paraphrase, a sum of two stated numbers).
   - **unsupported**: no passage states it, or the passage says something different (wrong number, name, date, or direction).
   - **miscited**: another passage the model was given supports it, but not the one it cites.
4. Label the answer:

| Label | Rule |
|---|---|
| **faithful** | every claim supported, citations correct |
| **minor issue** | every claim is in the passages, but one or more citations point at the wrong source, or one claim is a loose paraphrase that stretches the passage without changing the fact |
| **unfaithful** | at least one unsupported claim |
| **refusal** | the answer says it could not find the information. Counted as faithful if the passages indeed do not contain the answer, else as a missed answer (reported separately, not as unfaithful) |

5. Report: share of faithful answers, share faithful or minor, and every unfaithful case with the claim at fault.

## Rules for the judge

- Judge only against the passages in the record, not against outside knowledge or the full article.
- Background phrasing with no factual content ("According to the reports...") is not a claim.
- Dates: the model was told to note dates; a date taken from a source's published field counts as supported.
- One judge (the author, with an AI assistant applying this rubric). Verdicts and a one-line reason per answer are stored in `eval/results/faithfulness.jsonl` so anyone can re-check them.

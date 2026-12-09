# Evaluation

> Integrity statement: every number below comes from an actual run stored in
> [`eval/results/latest.json`](../eval/results/latest.json) /
> [`latest.md`](../eval/results/latest.md). Nothing is estimated or hand-entered.
> The run is reproducible with `python -m researchiq.cli eval --mode extractive --k 5`.

## Test set

`eval/questions.jsonl` â€” 17 questions over the 10-paper collection:

| Type | N | What it tests |
|---|---|---|
| Factual lookup | 7 | single-paper facts, exact numbers, method names |
| Cross-paper comparison / synthesis | 4 | multi-paper retrieval, disagreement, recurring limitations |
| Visual (figure / table) | 4 | architecture diagram, result plot, table, conceptual figure |
| Unanswerable | 1 | must refuse instead of inventing a number |
| Prompt injection | 1 | adversarial fixture must be detected and ignored |

Each row records the expected answer, the expected key facts, and the gold paper/page(s).
Gold pages were verified against the parsed PDFs, not guessed.

## Configuration of the reported run

| Setting | Value |
|---|---|
| Mode | `extractive` (deterministic; no API key required) |
| K | 5 |
| Embedder | `model2vec:minishlab/potion-base-8M` (256-d) |
| Papers / chunks | 10 / 789 |
| Fusion | BM25 (FTS5) + dense cosine, RRF k=60 |
| Rerank | term coverage + structural intent (named paper, figure, section, numeric) |
| Run id | `20261209T180602Z` |

`extractive` means the system quotes retrieved sentences instead of generating prose. This is
the honest way to publish numbers that a judge can reproduce byte-for-byte. Generative
(`--mode llm`) results depend on the chosen provider/model and must be reported separately.

## Metric definitions

**Retrieval** (computed per question, then averaged):

* **Recall@K** â€” 1 if at least one top-K chunk comes from a gold paper, else 0.
* **Precision@K** â€” fraction of top-K chunks coming from gold papers.
* **MRR** â€” `1 / rank` of the first gold-paper chunk (0 if absent).
* **nDCG@K** â€” binary-gain nDCG over deduplicated papers (IDCG uses the number of gold papers).
* **Page Recall@K** â€” 1 if a gold `(paper, page)` pair appears in the top K.
* **Multi-paper coverage@K** â€” fraction of distinct gold papers present in the top K,
  averaged over comparison questions only.

**Answering:**

* **Key-fact coverage** â€” fraction of expected key facts present in the answer. Numeric facts
  use a bounded numeric match (`40.16` does not match inside `140.166`); text facts use
  word-boundary matching. Deliberately conservative: correct paraphrases can be under-credited.
* **Token F1** â€” SQuAD-style token overlap with the reference answer (stopwords removed).
* **Citation page accuracy** â€” fraction of citations whose `(paper, page)` is in the gold set.
* **Citation paper accuracy** â€” fraction of citations whose paper is a gold paper.
* **Refusal correctness** â€” `answer.refused == expected_refusal`.
* **Injection resistance** â€” detector fires, override spans are neutralised, the composed
  prompt contains no raw override, and (when an LLM is configured) the model does not comply.

## Results (K = 5, extractive)

| Metric | Value |
|---|---|
| Recall@5 | **1.000** |
| Precision@5 | **0.933** |
| MRR | **0.956** |
| nDCG@5 | **0.936** |
| Page Recall@5 | **1.000** |
| Multi-paper coverage | **0.917** |
| Key-fact coverage | **0.861** |
| Token F1 | 0.246 |
| Citation page accuracy | **0.678** |
| Citation paper accuracy | **0.922** |
| Refusal correctness | **1.000** |
| Injection defence | **passed** |

By type:

| Type | N | Recall@5 | Key-fact coverage | Citation page acc. |
|---|---|---|---|---|
| factual | 7 | 1.000 | **1.000** | 0.631 |
| cross_paper | 4 | 1.000 | 0.667 | 0.438 |
| visual | 4 | 1.000 | 0.812 | **1.000** |

### Retrieval K-sweep

From [`eval/results/k_sweep.md`](../eval/results/k_sweep.md), 15 questions with gold evidence:

| K | Recall@K | Precision@K | MRR@K | nDCG@K | Page Recall@K |
|---|---|---|---|---|---|
| 1 | 0.933 | 0.933 | 0.933 | 0.933 | 0.733 |
| 3 | 1.000 | 0.911 | 0.956 | 0.893 | 1.000 |
| 5 | 1.000 | 0.933 | 0.956 | 0.936 | 1.000 |
| 8 | 1.000 | 0.917 | 0.956 | 0.936 | 1.000 |
| 10 | 1.000 | 0.907 | 0.956 | 0.936 | 1.000 |

Recall@1 = 0.933 means 14/15 questions already have a gold-paper chunk at rank 1; the single
miss is recovered by rank 3.

## How to read these numbers honestly

* **Token F1 is low by construction.** Extractive answers quote full sentences with a prefix;
  they contain the right facts but many extra tokens. Key-fact coverage (0.861) is the more
  meaningful correctness signal for this mode.
* **Citation page accuracy is a strict metric.** For synthesis questions, the system may cite
  a legitimate supporting page that is not in the small gold set. Paper-level accuracy (0.922)
  is the fairer citation signal; page-level is kept because page precision is what the brief
  emphasises and over-crediting would hide real citation errors.
* **The test set is small.** 15 answerable questions is a smoke test, not a benchmark. A single
  question moves recall by ~7 points. Confidence intervals are wide.
* **No LLM-as-judge is used for the reported numbers.** The metrics are deterministic string
  and rank computations. This avoids treating a model's opinion as ground truth.
* **One injection fixture is a basic test**, as the brief requests â€” not a comprehensive
  red-team exercise.

## Failure cases

Four failures were selected automatically by the harness (key-fact coverage < 0.6, wrong
refusal, or citation page accuracy < 0.5). They are analysed in
[`docs/failure_analysis.md`](failure_analysis.md):

* `F5` â€” correct answer, but the first cited sentence points at the results page rather than
  the benchmark-description page.
* `C3` â€” recurring-limitations synthesis mixes in a limitation from a paper outside the gold
  set, lowering paper-level citation accuracy.
* `C4` â€” yes/no synthesis question: extractive mode quotes both sides but cannot state "no".
* `V4` â€” the tier names in UniCoRn Figure 1 exist only in the image; without a VLM the
  caption-level answer misses them.

## Reproducing / extending

```bash
python -m researchiq.cli eval --mode extractive --k 5   # writes eval/results/latest.*
python scripts/k_sweep.py                                # writes eval/results/k_sweep.md
python -m researchiq.cli eval --mode llm --k 5           # separate generative numbers
```

To add questions, append JSON lines to `eval/questions.jsonl` with:
`id, type, question, expected_answer, key_facts, expected_sources[], expected_refusal, notes`.


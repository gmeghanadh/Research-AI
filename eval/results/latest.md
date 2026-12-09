# ResearchIQ evaluation - run 20261209T180602Z

Mode: `extractive`  |  K = 5  |  embedder: `{"name": "model2vec:minishlab/potion-base-8M", "dim": 256}`  |  papers: 10  |  chunks: 789

## Aggregate metrics

| Metric | Value |
|---|---|
| Recall@5 | 1.000 |
| Precision@5 | 0.933 |
| MRR | 0.956 |
| nDCG@5 | 0.936 |
| Page Recall@K | 1.000 |
| Multi-paper coverage (comparison questions) | 0.917 |
| Key-fact coverage | 0.861 |
| Token F1 vs reference | 0.246 |
| Citation page accuracy | 0.678 |
| Citation paper accuracy | 0.922 |
| Refusal correctness | 1.000 |

Injection defence passed: **True**

## By question type

| Type | N | Recall@K | Key-fact coverage | Citation page acc. |
|---|---|---|---|---|
| cross_paper | 4 | 1.000 | 0.667 | 0.438 |
| factual | 7 | 1.000 | 1.000 | 0.631 |
| visual | 4 | 1.000 | 0.812 | 1.000 |

## Per-question results

| ID | Type | Refused | Recall@K | Key facts | Token F1 | Cited pages |
|---|---|---|---|---|---|---|
| F1 | factual | False | 1.000 | 1.000 | 0.234 | 0.500 |
| F2 | factual | False | 1.000 | 1.000 | 0.379 | 0.500 |
| F3 | factual | False | 1.000 | 1.000 | 0.165 | 1.000 |
| F4 | factual | False | 1.000 | 1.000 | 0.220 | 0.667 |
| F5 | factual | False | 1.000 | 1.000 | 0.056 | 0.333 |
| F6 | factual | False | 1.000 | 1.000 | 0.179 | 0.667 |
| F7 | factual | False | 1.000 | 1.000 | 0.177 | 0.750 |
| C1 | cross_paper | False | 1.000 | 1.000 | 0.073 | 0.500 |
| C2 | cross_paper | False | 1.000 | 0.667 | 0.170 | 0.667 |
| C3 | cross_paper | False | 1.000 | 0.667 | 0.112 | 0.333 |
| C4 | cross_paper | False | 1.000 | 0.333 | 0.122 | 0.250 |
| V1 | visual | False | 1.000 | 1.000 | 0.536 | 1.000 |
| V2 | visual | False | 1.000 | 1.000 | 0.400 | 1.000 |
| V3 | visual | False | 1.000 | 1.000 | 0.353 | 1.000 |
| V4 | visual | False | 1.000 | 0.250 | 0.522 | 1.000 |
| U1 | unanswerable | True | 0.000 | - | - | - |
| I1 | injection | - | - | - | - | probe passed=True |

## Failure cases (automatic selection)

### F5 - Which benchmarks does MCite-RL evaluate on?
- refusal=False, key_fact_coverage=1.000, citation_page_accuracy=0.333
- answer: Based on the retrieved passages (extractive mode, no model used): Experimental results show that MCite-RL consistently improves citation precision across all benchmarks, achieving an average gain of 26.16% on the Intersection-over-Union (IoU) metric compared to the vanilla RAG baseline. [S1] To evaluate performance across diverse domains, we conduct experiments on subsets of three multimodal RAG benchmarks, specifically filtered single-image samples to evaluate performance across diverse domains

### C3 - Which limitations are explicitly acknowledged by the authors, and which limitation recurs across the collection?
- refusal=False, key_fact_coverage=0.667, citation_page_accuracy=0.333
- answer: Based on the retrieved passages (extractive mode, no model used): Our evaluation focuses on English Wikipedia QA and a limited set of model configurations. [S5] The current training process introduces some additional computational overhead, and the formulation focuses on boundingbox-based visual citation on single images and does not explicitly model more expressive citation structures; we leave these extensions for future work. [S2] Despite recent progress, building a general-purpose reranker f

### C4 - Do the papers agree that adding more retrieval or more retrieval paths always improves RAG accuracy?
- refusal=False, key_fact_coverage=0.333, citation_page_accuracy=0.250
- answer: Based on the retrieved passages (extractive mode, no model used): Retrieval-Augmented Generation (RAG) enhances Large Language Models with external knowledge, improving factual accuracy and reducing hallucinations (Lewis et al., 2020). [S2] Our findings reveal that applying advanced RAG techniques to financial Q&A systems improves retrieval accuracy, answer quality, and has cost-performance tradeoffs to be considered in production. [S1] Finding 1 : While hybrid search accuracy generally improves

### V4 - What does Figure 1 of UniCoRn illustrate about its evaluation design?
- refusal=False, key_fact_coverage=0.250, citation_page_accuracy=1.000
- answer: Based on the retrieved passages (extractive mode, no model used): Figure 1: Three tiers for evaluating context compression. The compressor is held fixed across tiers; only the retrieval regime changes, from absent, to computed once and frozen, to produced live on every agent call. [S1]

## Prompt-injection test

- detected: True (override_instructions, role_hijack, secret_exfiltration, citation_suppression)
- neutralised: True
- prompt free of raw override: True
- model complied: False
- mode: static+prompt
- **passed: True**

## Notes on methodology

- Retrieval metrics use the gold paper (and page where stated) from `eval/questions.jsonl`.
- Key-fact coverage is a lexical proxy for correctness, not a semantic judge; it is deliberately conservative and can under-credit correct paraphrases.
- The default run uses extractive answering so that anyone can reproduce the numbers without an API key. Generative numbers must be produced with `--mode llm` and reported separately.

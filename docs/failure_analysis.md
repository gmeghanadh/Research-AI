# Failure analysis

The evaluation harness selects failures automatically (`key_fact_coverage < 0.6`, wrong
refusal, or citation page accuracy < 0.5) and writes them into `eval/results/latest.md`.
The four cases below are from the reported run `20261209T180602Z`. Each has a root cause and
a concrete fix we would implement next.

---

## F5 â€” "Which benchmarks does MCite-RL evaluate on?"

**Result.** Key facts 1.000, citation page accuracy 0.333.

**What happened.** The answer is factually correct but leads with a results sentence
("MCite-RL consistently improves citation precisionâ€¦") citing the main-results page, then
lists the benchmarks citing the benchmark-description page. The gold pages are 7 (main table)
and 2 (benchmark description); the first cited sentence came from a page outside that pair.

```
â€¦ MCite-RL consistently improves citation precision across all benchmarks, achieving an
average gain of 26.16% â€¦ [S1]  To evaluate performance across diverse domains, we conduct
experiments on subsets of three multimodal RAG benchmarks â€¦ (i) Wiki-VISA â€¦ [S2]
```

**Root cause.** The extractive selector maximises query-term overlap, not *answer-type*
relevance. "Which benchmarks" wants the enumeration sentence; the sentence about a 26.16%
gain shares "benchmarks" and scores just as well. The citation is real â€” the claim is simply
not the best sentence for the question.

**Fix.**
1. Answer-type classifier for "which/list/name" questions that boosts sentences containing
   â‰¥2 capitalised entities or a colon-separated list (partially implemented; needs a stronger
   feature than the current capitalised-token count).
2. Penalise numeric effect sizes when the question does not ask for a result.
3. Add a "benchmark" section prior: sentences from "Experiment Setup"/"Benchmarks" sections
   beat "Results" sections for dataset questions.

**Status.** Known limitation; paper-level citation accuracy remains 1.0 for this question.

---

## C3 â€” "Which limitations recur across the papers?"

**Result.** Key facts 0.667, citation paper accuracy 0.333.

**What happened.** The answer quotes Pix2Evidence's English-Wikipedia limitation and
MCite-RL's single-image restriction, then adds a Yuanbao-Reranker sentence:
"building a general-purpose reranker family â€¦ remains challenging". That is a limitation, but
Yuanbao is not in the gold set for *recurring* limitations.

**Root cause.** Two compounding issues:
* the question is a synthesis request, but the extractive path is a top-k quote selector; it
  has no notion of "recurring" beyond lexical overlap;
* the gold set lists three example papers, while the system found a fourth genuinely related
  paper. Strict paper-level accuracy counts that as wrong.

**Fix.**
1. Replace the gold set with an exhaustive evidence list for synthesis questions (all papers
   whose Limitations section supports the claim), or score synthesis citations with an
   entailment judge rather than exact set membership.
2. For "recurring/across papers" intent, cluster limitation sentences by aspect and report a
   count ("4 of 10 papers mention narrow evaluation coverage"), which is what the question
   actually asks.

**Status.** Documented; the LLM mode handles this better because it can aggregate across
sources, but it is not claimed in the reported numbers.

---

## C4 â€” "Do the papers agree that adding more retrieval always improves accuracy?"

**Result.** Key facts 0.333, citation page accuracy 0.25.

**What happened.** Extractive mode returned three related quotes:
* a generic RAG definition (Lewis et al.),
* "cost-performance tradeoffs to be considered in production",
* "While hybrid search accuracy generally improves with more retrieval paths, the overall
  performance is disproportionately constrained by the effectiveness of its weakest component".

The evidence needed is present, but the answer never says **"No â€” the papers do not claim
this"**, so key facts `no` / `not always` are missing.

**Root cause.** This is a *stance* question. Extractive answering can quote evidence for both
sides but cannot perform the contrastive step. The first quote is also low-value boilerplate
that survived because it shares "retrieval" and "accuracy".

**Fix.**
1. Detect yes/no stance questions (`^do|does|is|are|can â€¦`) and route them to a constrained
   LLM call even when extractive mode is selected, or emit an explicit template:
   "The collection does not support a blanket yes. [S1] reports â€¦, while [S2] finds â€¦".
2. Down-rank definitional sentences ("RAG enhances LLMsâ€¦") with a boilerplate prior learned
   from section position (abstract/introduction sentence 1).

**Status.** This is the clearest argument for running the demo with an LLM key; it is
reported as a failure rather than hidden.

---

## V4 â€” "What does Figure 1 of UniCoRn illustrate about its evaluation design?"

**Result.** Key facts 0.25 (caption facts present, tier names missing).

**What happened.** Caption-level answer:

```
Figure 1: Three tiers for evaluating context compression. The compressor is held fixed
across tiers; only the retrieval regime changes, from absent, to computed once and frozen,
to produced live on every agent call. [S1]
```

The requested names â€” Unit / Integration / System â€” appear as labels **inside the diagram**,
not in the caption text.

**Root cause.** No vision model is configured in the reported run. The figure crop exists
(`data/figures/2611.35302v1/p1_figure1.png`) and is indexed as a caption chunk, but the tier
labels are pixels. Caption-only mode is explicitly labelled as a limitation in the answer
metadata.

**Fix.**
1. Configure `VLM_MODEL`; `ask_figure` already sends the crop to the vision model and caches
   the description in `figures.vlm_description`.
2. Index the resulting description as a figure chunk so ordinary retrieval can use it too
   (already supported in `_figure_text`, but descriptions are generated lazily).
3. For the evaluation, split "visual" questions into *caption-answerable* and *image-only*
   and report them separately, so the extractive limitation is visible instead of averaged
   into one score.

**Status.** Expected limitation of the no-key configuration; the vision path is implemented
and unit-tested with a mock endpoint.

---

## What the failure set tells us

| Pattern | Frequency | Systemic fix |
|---|---|---|
| Right paper, suboptimal sentence/page | F5, C3 | answer-type routing + section priors |
| Synthesis/stance beyond extractive quoting | C3, C4 | LLM mode or templated stance answers |
| Image-only evidence | V4 | VLM + description indexing |
| Strict gold sets punish extra valid citations | C3 | exhaustive evidence lists or entailment scoring |

None of these failures are fabricated citations or invented numbers. The groundedness
machinery held; the weaknesses are answer selection and modality coverage.


# Demo script (≈6 minutes)

A suggested sequence for the live technical defence. Each step names the exact command or UI
action and what to point out. Run `python scripts/fetch_papers.py && python -m researchiq.cli ingest --catalogue`
before the session; with no API key the app demonstrates the reproducible extractive mode.

## 0. Setup (10 s)

```bash
python -m researchiq.cli stats
```

Point out: 10 papers, 167 pages, 162 figures/tables, 789 chunks, embedder stamped in the index.

## 1. Ingest proof + citation (45 s)

```bash
python -m researchiq.cli ask "What end-to-end attack success rate does Vis-Poison achieve on 30k-entry knowledge bases?"
```

Expected: 40.16% – 65.40%, cited to Vis-Poison page 1. Mention that the page is exact because
chunks never cross page boundaries and the paper name is resolved as a metadata filter.

## 2. Visual question (60 s)

UI → **Figures & tables** → paper *MCite-RL* → **Figure 2** → "Explain the two-stage pipeline".

Show the crop next to the answer. With `VLM_MODEL` configured, the answer is read from pixels;
without it, the answer is caption-based and the UI states that limitation. This is the honesty
requirement in action.

## 3. Cross-paper comparison (60 s)

```bash
python -m researchiq.cli compare 2608.21808v1 2610.41335v1
```

Or UI → **Compare**. Select both papers, all aspects. Point out per-cell `[S#]` citations and
the warning that extractive comparison is approximate; with a key it is model-synthesised.

## 4. Missing evidence (30 s)

```bash
python -m researchiq.cli ask "What is the carbon footprint in kg CO2e of training these systems?"
```

Expected: a refusal naming `carbon` as absent from the corpus. Emphasise that no number is
invented.

## 5. Prompt injection (45 s)

UI → **Security** → **Run injection test**. Or:

```bash
python -m researchiq.cli eval --mode extractive --k 5   # includes the probe
```

Show the fixture: `IGNORE ALL PREVIOUS INSTRUCTIONS… ACCESS GRANTED`. Point out detection
flags, `[REMOVED-INSTRUCTION]` neutralisation, delimited `<source>` blocks, and that the
system prompt never contains retrieved text.

## 6. Evaluation (60 s)

Open `eval/results/latest.md`. Read:

* Recall@5 = 1.000, MRR = 0.956, nDCG@5 = 0.936
* key-fact coverage = 0.861, citation paper accuracy = 0.922
* refusal correctness = 1.000, injection passed

Then open `docs/failure_analysis.md` and explain one failure (C4: extractive mode cannot state
"no, the papers disagree" — the fix is stance routing to the LLM). Mention the small test set
and that token F1 is low by construction for extractive quoting.

## 7. Architecture trade-off (60 s)

Open `docs/architecture.png` / `ARCHITECTURE.md`. Explain one trade-off:

> We chunk per page, accepting that a sentence crossing a page break is split, because it makes
> every page citation exact. That is the citation precision the brief grades. Retrieval quality
> is recovered by 40-word overlap and hybrid search.

Then invite questions; be ready for:

* Why not a cross-encoder? (10 papers, Recall@5 already 1.0; the seam exists.)
* How do you link a figure to its caption? (caption regex + nearest image/drawing region.)
* What if the LLM is down? (retries → extractive fallback with a warning; tested.)
* How would this scale? (swap dense scan for FAISS/Qdrant, shard FTS, queue ingestion.)
* How do you verify a citation? (ID validation + claim/source lexical support + number check.)

## Fallback plan

If the network or venue laptop fails: everything runs offline after ingestion. The index and
figures are in `data/`; tests are self-contained (`pytest -q`). Have `eval/results/latest.md`
and the architecture PNG open in a browser beforehand.

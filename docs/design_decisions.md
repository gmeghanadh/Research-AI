# Design decisions, limitations and future work

This document records *why* the pipeline looks the way it does. Each section states the
choice, alternatives considered, and the trade-off accepted.

## 1. PDF parsing

**Choice.** PyMuPDF's block model (`page.get_text("dict")`) rather than a flat text dump.

A flat dump loses page identity, column structure and figure positions — all of which the
brief requires. Blocks carry bounding boxes and font sizes, which support:

* **two-column reading order** — detect the gutter, split the page into horizontal bands at
  full-width blocks, read left then right within each band;
* **running header/footer removal** — normalise the first/last blocks of every page and drop
  strings repeated on ≥40% of pages;
* **section detection** — font size relative to the body median, heading regexes, bold
  short lines; affiliations and author blocks are rejected so "1 Emory University" never
  becomes a section name;
* **caption detection** — `^(figure|fig\.|table|tab\.)\s*\d+[:.\-|]` on a block that starts
  with the label, not mid-sentence references like "Figure 3 shows…".

**Figure crops.** Architecture diagrams are usually vector drawings, not embedded rasters.
We therefore prefer an embedded image near the caption, then the union of vector drawings in
the band above/below the caption, then (for tables) the text-cell band. The region is rendered
at 150 dpi and stored as PNG. This captures diagrams that an image extractor would miss.

**Trade-off.** Table *cells* are not parsed structurally (no pdfplumber dependency); the crop
plus caption is indexed instead. A VLM can read the crop, and caption questions work without
one. Full cell extraction would need a table-structure model and is listed as future work.

**Scanned pages.** Low text + large image area ⇒ `is_scanned = 1`, `quality = low`, a warning
in the ingest report, and an OCR attempt only if Tesseract is installed. A scanned page is
never silently treated as empty.

## 2. Chunking

**Choice.** ~220-word chunks, 40-word overlap, **never crossing a page boundary**, with
section path and kind metadata.

* Page anchoring makes every citation's page exact. Cross-page chunks force a choice between
  a "start page" that is wrong for half the text or a page-span field that complicates
  evaluation. For a citation-graded task, exactness wins.
* 220 words is large enough to contain a complete claim and small enough for precise
  attribution; 40-word overlap recovers most context lost at page breaks.
* Figures/tables become their own chunks containing the caption, the sentences immediately
  before/after, OCR text and any VLM description. This is what lets a question about
  "Figure 3" retrieve the right visual *before* invoking a vision model.

**Trade-off.** A sentence split across pages appears in two chunks. Documented and accepted.

## 3. Index

**Choice.** SQLite + FTS5 with a section-prefixed searchable text, plus float32 vectors in
the same file.

* 789 chunks × 256 dims ≈ 0.8 MB; a full cosine scan is well under 10 ms. A vector database
  would add a service, a second consistency domain and deployment risk for no measurable gain.
* Section headings are prepended to the FTS text so "limitations" retrieves the Limitations
  section even when the heading is not inside the body chunk — a concrete bug found during
  evaluation.
* Vectors are L2-normalised; the embedder name and dimension are stamped in `index_meta` and
  checked at query time.

**Embedding backends.** `model2vec` (`minishlab/potion-base-8M`) by default: CPU-only, ~30 MB,
no key. `hashing` is a zero-dependency fallback for tests/offline. `openai` is supported for
stronger retrieval. The evaluation numbers in this repository use model2vec.

## 4. Retrieval

**Choice.** BM25 + dense, fused with Reciprocal Rank Fusion, then a transparent reranker.

* Lexical search nails exact terms (model names, "nDCG@10", "RRF"); dense search handles
  paraphrase. RRF avoids normalising incomparable scores and has one parameter (`k = 60`).
* **Paper-name tokens are removed from the BM25 query** and handled as a hard paper filter.
  Without this, a paper that repeats its own name dozens of times outranks genuinely relevant
  passages (observed with "Which limitations does Pix2Evidence acknowledge?").
* **Named-paper detection** uses tokens that occur in exactly one paper title (after removing
  generic academic words). Asking about "MCite-RL" or "UniCoRn" restricts retrieval to that
  paper, which fixed figure questions and raised Recall@1 to 0.933.
* **Exact figure guarantee**: if the question names `Figure N`/`Table N`, the figure chunk is
  injected into the candidate set even if it sits just outside the top-k. Without this, a
  body sentence mentioning the figure could crowd out the caption itself.
* **Explainable rerank**: each hit carries a reason string
  (`rrf+term-coverage+named-paper+exact-figure`), shown in debugging and usable in a demo.

**Why not a cross-encoder?** +100–500 MB and GPU latency for a modest gain on 10 papers. The
`_rerank` seam is ready for one; retrieval at 10 papers is already at Recall@5 = 1.0.

## 5. Grounded generation and refusal

**Choice.** Sources are sanitised, numbered and wrapped in `<source>` blocks; the system
prompt states the instruction hierarchy; citations are validated after generation.

* The system prompt never contains retrieved text. Source delimiters plus an explicit
  "untrusted data" label implement a spotlighting defence.
* Every factual sentence must end with `[S#]`. The validator removes markers that do not map
  to a retrieved source, measures lexical support between claim and source, and flags numbers
  that do not appear in the corpus.
* **Refusal** uses two signals: (a) retrieval confidence (0.50·cosine + 0.55·IDF-weighted
  coverage), and (b) an *unseen-term* test — a question term absent from the entire corpus
  (e.g. "carbon") is strong evidence the collection cannot answer. The unseen test ignores
  generic question verbs, checks morphological variants and title vocabulary, and only fires
  below a confidence threshold. This produced correct refusals on the negative test without
  false refusals on "which limitations recur?".

**Extractive fallback.** With no key, or after an LLM error, the system quotes the best
sentences with the same citation objects. It is deterministic and reproducible, which is why
the committed evaluation numbers are extractive. Its weakness is explicit: it cannot answer
"do the papers agree?" with a synthesised "no" (see failure analysis).

## 6. Comparison and synthesis

Comparison retrieves evidence per `(paper, aspect)` pair (Objective, Method, Datasets,
Metrics, Results, Limitations) rather than issuing one generic query. With an LLM, the model
returns strict JSON with `[S#]` markers per cell; without one, the best-matching sentence per
cell is quoted. The UI renders both the same way and exposes every citation.

Synthesis deliberately separates **reported findings** from **AI-generated suggestions**, as
required by the brief; the fallback prints the exact heading
"AI-generated suggestions (not findings from the papers)".

## 7. Evaluation

* 17 questions: 7 factual, 4 cross-paper, 4 visual, 1 unanswerable, 1 injection.
* Retrieval is scored against gold papers and pages from the labelled file; answering is
  scored with key-fact coverage, token F1, citation page/paper accuracy and refusal correctness.
* The default run uses extractive mode so anyone can reproduce it without a key. Generative
  numbers must be produced with `--mode llm` and reported separately — mixing them would be
  dishonest.
* Failure cases are selected automatically and written to `eval/results/latest.md`.

## 8. Limitations

1. Small labelled set (15 answerable questions). Metrics are a smoke test, not a benchmark.
2. Page-local chunking splits sentences at page boundaries.
3. Tables without a VLM are caption-level only.
4. Extractive mode under-answers synthesis questions and scores low on token F1 by construction.
5. Citation page accuracy penalises legitimate citations to pages outside the gold set;
   paper-level accuracy is the fairer signal (0.922 vs 0.678).
6. The reranker is lexical/structural and tuned on this collection; a cross-encoder would
   generalise better to new corpora.
7. Scanned pages depend on an optional Tesseract install.
8. Local model2vec embeddings (256-d) are weaker than hosted embedding models.

## 9. Future work

* Cross-encoder reranking behind the existing seam; measure the latency/quality trade-off.
* Structure-aware table extraction (Docling/pdfplumber) and cell-level citations.
* Page-span-aware chunks with a `page_span` field to remove the page-boundary split.
* Query decomposition for multi-hop questions (inspired by QDRAG in the collection).
* Self-critique pass that re-checks each citation against its source before display.
* Human-validated evaluation set of 100+ questions, with inter-annotator agreement.
* Incremental ingestion and FAISS/Qdrant backend for 10k+ papers.
* Cache embeddings and LLM answers keyed by content hash to cut cost.

# Architecture

ResearchIQ is a single-process Python application with one shared service facade
(`ResearchIQ`) used by the CLI, the Streamlit UI and the evaluation harness. That
choice is deliberate: the demo, the tests and the reported numbers must exercise
the same code path.

```
┌─────────────┐   ┌──────────────────┐   ┌─────────────────────┐   ┌────────────────────┐
│  PDF corpus │──▶│ Ingestion        │──▶│ Index (SQLite)      │──▶│ Retrieval          │
│ 10 papers   │   │ parse → chunk →  │   │ pages · chunks ·    │   │ BM25 ⊕ dense → RRF │
│             │   │ embed            │   │ FTS5 · vectors ·    │   │ → rerank → top-k   │
└─────────────┘   └──────────────────┘   │ figures · metadata  │   └─────────┬──────────┘
                                          └─────────────────────┘             │
                                                                              ▼
┌─────────────┐   ┌──────────────────┐   ┌─────────────────────┐   ┌────────────────────┐
│ Streamlit   │◀──│ Answer assembly  │◀──│ Grounded generation │◀──│ Evidence pack      │
│ CLI / eval  │   │ citations +      │   │ LLM + validation    │   │ S1..Sk, sanitised  │
│             │   │ refusal + warnings│  │ or extractive       │   │ and delimited      │
└─────────────┘   └──────────────────┘   └─────────────────────┘   └────────────────────┘
```

A rendered version is committed as [`docs/architecture.png`](docs/architecture.png)
(regenerate with `python scripts/make_architecture_diagram.py`).

```mermaid
flowchart LR
    subgraph Ingest
        PDF[PDF] --> P[Layout parser<br/>PyMuPDF blocks]
        P --> T[Page text + sections]
        P --> F[Figure/table regions + captions]
        T --> C[Page-anchored chunks]
        F --> C
        C --> E[Embeddings]
    end

    subgraph Store
        C --> DB[(SQLite)]
        E --> DB
        DB --- FTS[(FTS5 BM25)]
        DB --- VEC[(float32 vectors)]
    end

    subgraph Query
        Q[Question] --> QA[Query analysis<br/>synonyms · figure refs · named paper]
        QA --> BM[BM25]
        QA --> DN[Dense cosine]
        BM --> RRF[Reciprocal Rank Fusion]
        DN --> RRF
        RRF --> RR[Explainable rerank]
        RR --> K[Top-k evidence]
    end

    DB --> BM
    DB --> DN

    K --> GEN{Grounded generation}
    GEN -->|LLM configured| LLM[LLM with delimited<br/>untrusted sources]
    GEN -->|no key / failure| EXT[Extractive quoting]
    LLM --> VAL[Citation + number validation]
    EXT --> VAL
    VAL --> ANS[Answer + sources]
    ANS --> UI[Streamlit / CLI / eval]
```

## Data model

SQLite file `data/researchiq.db`:

| Table | Purpose |
|---|---|
| `papers` | catalogue metadata: title, authors, year, venue, source website/URL, identifier, licence, sha256 |
| `pages` | per-page text, image count, extraction quality, scanned flag |
| `figures` | figure/table label, caption, page, section, crop path, bbox, OCR, VLM description |
| `chunks` | page-anchored chunk text, section, kind (`text`/`figure`/`table`), ordinal, figure link |
| `chunks_fts` | FTS5 virtual table over `section + chunk text` (BM25) |
| `embeddings` | `chunk_id → dim + float32 vector` |
| `index_meta` | active embedder stamp, parser version, ingest timestamps |
| `query_log` | question, mode, refusal, latency, source count, security flags |
| `eval_runs` | evaluation config, metrics, report path |

Chunks are immutable once written. Re-ingesting a paper deletes its rows first, so the
pipeline is idempotent (`ingest --force`).

## Request lifecycle

1. **Validate the question** (length, control characters) and scan it for injection patterns.
2. **Analyse the query**: tokenise, expand a small transparent synonym map (RAG domain),
   detect `Figure N` / `Table N` references, detect comparison and quantitative intent,
   infer whether a specific paper is named from unique title tokens.
3. **Hybrid retrieval**:
   * BM25 over FTS5, with paper-name tokens removed from the lexical query (they are handled
     as a metadata filter/boost, otherwise self-citing papers dominate);
   * dense cosine over normalised 256-d embeddings (model2vec by default);
   * Reciprocal Rank Fusion (`k = 60`);
   * rerank: RRF (0.55) + query-term coverage (0.28) + structural intent (0.12) + exact
     phrase (0.05). Structural intent includes exact figure match, section-name match,
     numeric intent and the named paper.
4. **Decide answerability**: IDF-weighted coverage plus an unseen-term test. If the question
   mentions a content term that appears nowhere in the corpus (e.g. "carbon"), the system
   refuses and names the missing term.
5. **Build the evidence pack**: `S1..Sk` with paper title, page, section, kind and figure
   label. Source bodies are scanned → instruction spans replaced → wrapped in `<source>` tags.
6. **Generate**: LLM (grounded prompt) or deterministic extractive fallback.
7. **Validate citations**: every `[S#]` must map to a retrieved source; unsupported markers
   are removed with a warning; claim/source lexical support is measured; numbers in the
   answer are checked against the retrieved corpus.
8. **Log** the query (mode, refusal, latency, flags) for the UI and failure review.

## Why these choices

| Decision | Reason | Cost |
|---|---|---|
| SQLite + FTS5 + in-process cosine | 789 chunks fit in ~1 MB of vectors; sub-10 ms search; zero servers; reproducible | Not a thousand-paper design (see scaling) |
| Page-local chunks | Exact page citations, which the brief grades | Sentences crossing pages are split |
| Figure crops from the rendered page | Architecture diagrams are usually vector graphics, not embedded rasters | Crops can include axis labels or neighbouring text |
| Table = caption + crop | Reliable across arbitrary table layouts without a fragile cell parser | No structured cell extraction without a VLM |
| RRF instead of score normalisation | BM25 and cosine scores are not comparable | Slightly less tunable |
| Extractive fallback | Works with no key, no network, and is the reproducible evaluation mode | Answers are quoted, not synthesised; low token F1 |
| Local model2vec embeddings | No API key, CPU-only, ~30 MB | Weaker than a large hosted embedder |

## Scaling to thousands of papers

The interfaces are already separated, so the upgrade path is mechanical:

1. replace the in-process vector scan with FAISS/Qdrant/pgvector behind
   `Retriever._dense`;
2. add an embedding queue and batch ingestion;
3. shard FTS5 or move BM25 to OpenSearch;
4. add a cross-encoder reranker behind the existing `_rerank` seam;
5. replace per-query JSON evidence packs with a document store and streaming citations.

The page-anchored chunk schema and the citation contract do not change.

## Failure modes and behaviour

| Failure | Behaviour |
|---|---|
| LLM provider down / 5xx / timeout | bounded retries → `LLMError` → extractive answer with an explicit warning |
| LLM returns malformed JSON (comparison) | parser tolerates fences/trailing text → falls back to extractive comparison |
| LLM cites a non-existent source | marker removed, warning added, citation table only contains real sources |
| PDF is encrypted/malformed/too large | rejected by `validate_pdf` with a safe message |
| Page is scanned | flagged; optional OCR; quality shown in `pages.quality` |
| No evidence | refusal naming the missing term or low confidence |
| Injected instructions in a paper | detected, neutralised, flagged in the answer metadata |

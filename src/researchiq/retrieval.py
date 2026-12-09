"""Hybrid retrieval: BM25 (FTS5) + dense vectors, fused with Reciprocal Rank
Fusion and refined by a transparent, explainable reranker.

Why hybrid?
-----------
Lexical retrieval nails exact terms (model names, "RRF", "nDCG@10", figure
numbers); dense retrieval handles paraphrase and conceptual questions. RRF is
parameter-light and robust, so it is used for fusion instead of score
normalisation across incomparable scales.

Why not a cross-encoder reranker by default?
--------------------------------------------
It adds a 100-500 MB model and GPU latency for a modest gain on a 10-paper
corpus. Instead we use a deterministic re-scoring function (term coverage,
phrase match, structural intent like "Figure 3" or "architecture diagram").
A cross-encoder can be added behind `RERANKER=cross-encoder` without changing
the interface; this is listed as a future improvement.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .config import Settings
from .db import Database
from .embeddings import Embedder, deserialize, get_embedder
from .schema import Chunk, RetrievedChunk
from .textutil import expand_terms, keyword_overlap, normalize, tokenize

RRF_K = 60
CANDIDATE_LIMIT = 200
FIGURE_RE = re.compile(r"\b(fig(?:ure)?\.?|tab(?:le)?\.?)\s*(\d+[a-z]?)\b", re.I)
FIGURE_INTENT = re.compile(
    r"\b(figure|fig\.|table|tab\.|diagram|architecture|chart|plot|graph|axis|axes|legend|schematic|"
    r"pipeline|trend|bar|curve)\b", re.I
)
COMPARE_INTENT = re.compile(r"\b(compare|comparison|differ|difference|versus|vs\.?|contrast|trade-?off|"
                            r"both|two papers|across papers)\b", re.I)
QUANT_INTENT = re.compile(r"\b(how many|how much|number of|percentage|what rate|how large|how long|"
                          r"latency|cost|score|accuracy|f1|ndcg|recall|precision|mrr)\b", re.I)

# Title words too common to identify one specific paper.
GENERIC_TITLE_WORDS = {
    "retrieval", "augmented", "generation", "multimodal", "large", "language", "model", "models",
    "benchmark", "benchmarks", "analysis", "experimental", "study", "system", "systems", "search",
    "reranking", "rankers", "compression", "citation", "reliable", "evidence", "visual", "text",
    "knowledge", "graph", "agentic", "learning", "towards", "based", "unified", "efficient",
    "document", "documents", "understanding", "evaluation", "advanced", "hybrid", "framework",
    "method", "methods", "approach", "applications", "review", "survey", "training", "inference",
    "reasoning", "agents", "agent", "long", "context", "structured", "adaptive", "worthwhile",
    "poisoning", "security", "attacks", "layered", "threat", "modeling", "decomposition", "query",
    "synthesis", "preference", "distillation", "grounded", "document-grounded", "text",
}

# Words that describe the *question* rather than its topic. They are excluded
# from the "unseen term" test so a phrasing like "which limitations recur?"
# is not treated as missing evidence.
NON_TOPICAL_TERMS = {
    "recurs", "recur", "recurring", "illustrate", "explain", "summarise", "summarize", "describe",
    "compare", "contrast", "discuss", "mention", "according", "explicit", "explicitly",
    "acknowledge", "acknowledged", "propose", "proposed", "present", "presented", "introduce",
    "introduced", "achieve", "achieved", "improve", "improved", "differ", "difference", "differences",
    "trend", "axis", "axes", "legend", "key", "main", "novel", "overall", "brief", "detailed",
    "step", "definition", "overview", "implication", "rationale", "motivate", "choose", "chosen",
    "design", "evaluate", "evaluated", "measure", "measured", "report", "reported", "show", "shown",
    "provide", "provided", "identify", "determine", "name", "named", "list", "outline", "highlight",
    "characterise", "characterize", "quantify", "assess", "appear", "seem", "remain", "occur",
    "happen", "support", "suggest", "indicate", "perform", "result", "results", "finding", "findings",
    "contribution", "limitation", "limitations", "challenge", "challenges", "example", "examples",
    "reason", "reasons", "purpose", "role", "impact", "effect", "effects", "relate", "related",
    "address", "addressed", "solve", "solved", "tackle", "handle", "allow", "enable", "require",
    "consist", "contain", "include", "included", "use", "used", "using", "work", "works", "paper",
    "papers", "author", "authors", "section", "figure", "figures", "table", "tables", "appendix",
    "collection", "selected", "across", "between", "within", "among", "during", "about", "which",
    "what", "when", "where", "whether", "does", "did", "many", "much", "most", "least",
}


@dataclass
class QueryAnalysis:
    text: str
    terms: list[str]
    wants_figure: bool
    figure_ref: str | None
    is_comparison: bool
    quantitative: bool
    expanded_text: str


def analyse_query(question: str) -> QueryAnalysis:
    terms = expand_terms(question)
    m = FIGURE_RE.search(question)
    figure_ref = None
    if m:
        kind = "table" if m.group(1).lower().startswith("tab") else "figure"
        figure_ref = f"{'Table' if kind == 'table' else 'Figure'} {m.group(2)}"
    return QueryAnalysis(
        text=question,
        terms=terms,
        wants_figure=bool(FIGURE_INTENT.search(question)) or figure_ref is not None,
        figure_ref=figure_ref,
        is_comparison=bool(COMPARE_INTENT.search(question)),
        quantitative=bool(QUANT_INTENT.search(question)),
        expanded_text=" ".join(terms),
    )


class Retriever:
    def __init__(self, db: Database, settings: Settings, embedder: Embedder | None = None):
        self.db = db
        self.settings = settings
        self.embedder = embedder or get_embedder(settings)
        self._cache_key: tuple | None = None
        self._rows: list[dict] = []
        self._matrix: np.ndarray | None = None
        self._index: dict[str, int] = {}
        self._df: dict[str, int] = {}
        self._vocab: set[str] = set()
        self._distinctive: dict[str, set[str]] = {}
        self._unique_title_tokens: set[str] = set()
        self._title_tokens: dict[str, set[str]] = {}
        self._title_vocab: set[str] = set()
        self.last_confidence: float = 0.0
        self.last_coverage: float = 0.0
        self.last_analysis: QueryAnalysis | None = None
        self.last_entity_papers: list[str] = []

    # ------------------------------------------------------------------ cache
    def _ensure_cache(self) -> None:
        n = self.db.count("chunks")
        stamp = self.db.get_meta("embedder", "")
        key = (n, stamp, str(self.db.path.stat().st_mtime_ns if self.db.path.exists() else 0))
        if self._cache_key == key:
            return
        rows = self.db.execute(
            """SELECT c.chunk_id, c.paper_id, c.page_no, c.section, c.kind, c.figure_id,
                      c.text, c.n_words, c.ord, c.content_hash, p.title AS paper_title
               FROM chunks c JOIN papers p ON p.paper_id = c.paper_id"""
        ).fetchall()
        self._rows = [dict(r) for r in rows]
        self._index = {r["chunk_id"]: i for i, r in enumerate(self._rows)}

        # Document frequency over chunks: powers IDF-weighted coverage tests.
        df: dict[str, int] = {}
        for row in self._rows:
            for token in set(tokenize(row["text"])):
                df[token] = df.get(token, 0) + 1
        self._df = df
        self._vocab = {t for t in df if len(t) >= 4}

        # Distinctive title tokens (appear in exactly one paper title) let a
        # question like "Figure 2 of MCite-RL" prefer the right paper.
        titles: dict[str, set[str]] = {}
        token_titles: dict[str, int] = {}
        for row in self._rows:
            pid = row["paper_id"]
            if pid not in titles:
                titles[pid] = {t for t in tokenize(row["paper_title"])
                               if t not in GENERIC_TITLE_WORDS and len(t) > 3}
                for t in titles[pid]:
                    token_titles[t] = token_titles.get(t, 0) + 1
        self._unique_title_tokens = {t for t, n in token_titles.items() if n == 1}
        self._title_tokens = titles
        self._title_vocab = set(token_titles)
        self._distinctive = {
            pid: (toks & self._unique_title_tokens) for pid, toks in titles.items()
        }

        vecs: dict[str, np.ndarray] = {}
        dim = 0
        for r in self.db.execute("SELECT chunk_id, dim, vec FROM embeddings"):
            dim = int(r["dim"]) or dim
            vecs[r["chunk_id"]] = deserialize(r["vec"], int(r["dim"]))
        if dim and vecs:
            mat = np.zeros((len(self._rows), dim), dtype=np.float32)
            for i, row in enumerate(self._rows):
                v = vecs.get(row["chunk_id"])
                if v is not None and v.shape[0] == dim:
                    mat[i] = v
            self._matrix = mat
        else:
            self._matrix = None
        self._cache_key = key

    def df(self, token: str) -> int:
        return self._df.get(token.lower(), 0)

    def unseen_terms(self, terms: Sequence[str]) -> list[str]:
        """Content terms in the question that never occur anywhere in the corpus.

        Morphological variants are checked too, so "acknowledged" does not count
        as missing when "acknowledge" appears in the papers. Generic question
        verbs/adjectives are ignored so that "which limitations recur?" is not
        refused merely because the verb "recur" is rare in academic prose.
        """
        missing: list[str] = []
        for term in dict.fromkeys(terms):
            if len(term) < 5 or term in NON_TOPICAL_TERMS or _stem(term) in NON_TOPICAL_TERMS:
                continue
            variants = {term, _stem(term), _stem(term) + "e"}
            if any(self.df(v) > 0 for v in variants):
                continue
            # Inflectional variants ("reach" vs "reaches") count as present.
            if any(v.startswith(term) or term.startswith(v) for v in self._vocab):
                continue
            # A paper name may be typeset with spaces ("U NI C O R N"), so title
            # vocabulary counts as evidence that the collection covers the term.
            if term in self._title_vocab:
                continue
            missing.append(term)
        return missing


    def _chunk(self, row: dict) -> Chunk:
        return Chunk(
            chunk_id=row["chunk_id"],
            paper_id=row["paper_id"],
            page_no=int(row["page_no"]),
            section=row.get("section") or "",
            kind=row["kind"],
            ord=int(row["ord"]),
            text=row["text"],
            n_words=int(row["n_words"]),
            figure_id=row.get("figure_id"),
            content_hash=row.get("content_hash") or "",
            paper_title=row.get("paper_title") or "",
            figure_label=_label_from_chunk(row),
        )

    # ------------------------------------------------------------------ search
    def search(
        self,
        question: str,
        *,
        k: int | None = None,
        paper_ids: Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
        per_paper: int | None = None,
        use_rerank: bool = True,
    ) -> list[RetrievedChunk]:
        self._ensure_cache()
        if not self._rows:
            return []
        k = k or self.settings.top_k
        analysis = analyse_query(question)
        self.last_analysis = analysis

        allowed = self._allowed(paper_ids, kinds, analysis)
        if not allowed:
            self.last_confidence = 0.0
            return []

        # If the question names a specific paper, restrict retrieval to it.
        q_tokens = set(tokenize(analysis.text))
        entity_papers = sorted(
            pid for pid, tokens in self._distinctive.items()
            if tokens and q_tokens & tokens
        )
        self.last_entity_papers = entity_papers
        if entity_papers:
            focused = {cid for cid in allowed if self._rows[self._index[cid]]["paper_id"] in entity_papers}
            if focused:
                allowed = focused

        lexical = self._lexical(analysis, allowed)
        dense = self._dense(analysis, allowed)

        # ---- Reciprocal Rank Fusion ---------------------------------------
        fused: dict[str, float] = {}
        meta: dict[str, dict] = {}
        for rank, (cid, score) in enumerate(lexical, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            meta.setdefault(cid, {})["bm25"] = score
            meta.setdefault(cid, {})["lexical_rank"] = rank
        for rank, (cid, score) in enumerate(dense, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            meta.setdefault(cid, {})["cosine"] = score
            meta.setdefault(cid, {})["dense_rank"] = rank

        if not fused:
            self.last_confidence = 0.0
            return []

        pool = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[: self.settings.candidates]

        hits: list[RetrievedChunk] = []
        for rank, (cid, rrf) in enumerate(pool):
            row = self._rows[self._index[cid]]
            chunk = self._chunk(row)
            detail = meta.get(cid, {})
            score, reason = (rrf, "rrf")
            if use_rerank:
                score, reason = self._rerank(analysis, chunk, rrf, pool[0][1], entity_papers)
            hits.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    bm25=float(detail.get("bm25", 0.0)),
                    cosine=float(detail.get("cosine", 0.0)),
                    lexical_rank=detail.get("lexical_rank"),
                    dense_rank=detail.get("dense_rank"),
                    rerank=score,
                    reason=reason,
                )
            )
        hits.sort(key=lambda h: h.score, reverse=True)

        if per_paper:
            hits = self._cap_per_paper(hits, per_paper)
        hits = hits[:k]

        top = hits[0] if hits else None
        if top:
            coverage = self._coverage(hits, analysis.terms)
            self.last_coverage = coverage
            entity_bonus = 0.08 if entity_papers and top.chunk.paper_id in entity_papers else 0.0
            self.last_confidence = float(
                min(1.0, 0.50 * max(0.0, top.cosine) + 0.55 * coverage + entity_bonus)
            )
        else:
            self.last_coverage = 0.0
            self.last_confidence = 0.0
        return hits

    def _coverage(self, hits: Sequence[RetrievedChunk], terms: Sequence[str]) -> float:
        """IDF-weighted fraction of query terms present in the top evidence."""
        if not hits or not terms:
            return 0.0
        text_tokens = set(tokenize(" ".join(h.chunk.text for h in hits[:5])))
        total = 0.0
        covered = 0.0
        for term in dict.fromkeys(terms):
            weight = math.log((len(self._rows) + 1) / (self.df(term) + 1)) + 0.1
            total += weight
            if term in text_tokens:
                covered += weight
        return covered / total if total else 0.0

    def _allowed(self, paper_ids, kinds, analysis: QueryAnalysis) -> set[str]:
        allowed = set(self._index)
        if paper_ids:
            wanted = set(paper_ids)
            allowed &= {cid for cid, i in self._index.items() if self._rows[i]["paper_id"] in wanted}
        if kinds:
            wanted_kinds = set(kinds)
            allowed &= {cid for cid, i in self._index.items() if self._rows[i]["kind"] in wanted_kinds}
        return allowed

    def _lexical(self, analysis: QueryAnalysis, allowed: set[str]) -> list[tuple[str, float]]:
        # Paper-name tokens are handled by the metadata boost in `_rerank`.
        # Leaving them in the BM25 query lets a paper that repeats its own name
        # outrank genuinely relevant passages from other papers.
        terms = [t for t in analysis.terms
                 if len(t) > 1 and t not in self._unique_title_tokens][:14]
        if not terms:
            terms = [t for t in analysis.terms if len(t) > 1][:14]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"*' for t in dict.fromkeys(terms))
        raw = self.db.fts_search(match, limit=CANDIDATE_LIMIT)
        return [(cid, score) for cid, score in raw if cid in allowed][:CANDIDATE_LIMIT]

    def _dense(self, analysis: QueryAnalysis, allowed: set[str]) -> list[tuple[str, float]]:
        if self._matrix is None or self._matrix.size == 0:
            return []
        qvec = self.embedder.encode([analysis.text])[0]
        if qvec.shape[0] != self._matrix.shape[1]:
            return []
        sims = self._matrix @ qvec
        mask = np.full(len(self._rows), -np.inf, dtype=np.float32)
        idx = np.array([self._index[cid] for cid in allowed], dtype=np.int64)
        if idx.size == 0:
            return []
        mask[idx] = sims[idx]
        top_n = min(CANDIDATE_LIMIT, idx.size)
        top_idx = np.argpartition(-mask, top_n - 1)[:top_n]
        top_idx = top_idx[np.argsort(-mask[top_idx])]
        out: list[tuple[str, float]] = []
        for i in top_idx:
            val = float(mask[i])
            if not math.isfinite(val):
                continue
            out.append((self._rows[int(i)]["chunk_id"], val))
        return out

    def _rerank(self, analysis: QueryAnalysis, chunk: Chunk, rrf: float, top_rrf: float,
                entity_papers: Sequence[str] = ()) -> tuple[float, str]:
        rrf_norm = rrf / top_rrf if top_rrf else 0.0
        overlap = keyword_overlap(analysis.terms, chunk.text)
        phrase = 0.0
        q = normalize(analysis.text).lower()
        if 5 < len(q) <= 80 and q in normalize(chunk.text).lower():
            phrase = 1.0
        structural = 0.0
        reasons = ["rrf", "term-coverage"]
        if chunk.paper_id in entity_papers:
            structural += 0.9
            reasons.append("named-paper")
        if analysis.figure_ref:
            if chunk.figure_label.lower() == analysis.figure_ref.lower():
                structural += 1.5
                reasons.append("exact-figure")
            elif chunk.kind in {"figure", "table"}:
                structural += 0.35
        elif analysis.wants_figure and chunk.kind in {"figure", "table"}:
            structural += 0.5
            reasons.append("visual-intent")
        section_overlap = keyword_overlap(analysis.terms, chunk.section)
        if section_overlap > 0.5:
            structural += 0.35
            reasons.append("section-match")
        if chunk.section:
            section_tokens = set(tokenize(chunk.section))
            matched = section_tokens & set(analysis.terms)
            if matched:
                structural += min(0.6, 0.35 * len(matched))
                reasons.append("section-intent")
        if analysis.quantitative:
            numbers = re.findall(r"\d{2,}(?:[.,]\d+)?%?", chunk.text)
            if numbers:
                structural += 0.25
                reasons.append("numeric")
        if chunk.kind in {"figure", "table"}:
            reasons.append(chunk.kind)
        score = 0.55 * rrf_norm + 0.28 * overlap + 0.12 * min(structural, 1.6) + 0.05 * phrase
        if phrase:
            reasons.append("phrase")
        return float(score), "+".join(reasons)

    @staticmethod
    def _cap_per_paper(hits: Iterable[RetrievedChunk], cap: int) -> list[RetrievedChunk]:
        seen: dict[str, int] = {}
        out: list[RetrievedChunk] = []
        for hit in hits:
            pid = hit.chunk.paper_id
            if seen.get(pid, 0) >= cap:
                continue
            seen[pid] = seen.get(pid, 0) + 1
            out.append(hit)
        return out

    # -------------------------------------------------------------- inspection
    def evidence_pack(self, hits: Sequence[RetrievedChunk]) -> list[dict]:
        """Convert hits to numbered, citable sources (S1..Sn)."""
        pack = []
        for i, hit in enumerate(hits, start=1):
            pack.append(
                {
                    "id": f"S{i}",
                    "chunk": hit.chunk,
                    "score": hit.score,
                    "snippet": hit.chunk.text[:700],
                }
            )
        return pack


def _label_from_chunk(row: dict) -> str:
    text = row.get("text") or ""
    m = re.match(r"^(Figure|Table)\s+\d+[a-z]?", text)
    return m.group(0) if m else ""


def _stem(word: str) -> str:
    """Very small suffix stripper used only for corpus-presence checks."""
    w = word.lower()
    for suffix in ("ations", "ation", "ments", "ment", "ings", "ing", "edly", "ed", "ies", "es", "ly", "s"):
        if len(w) - len(suffix) >= 4 and w.endswith(suffix):
            return w[: -len(suffix)]
    return w

"""Answering: retrieval -> grounded generation -> citation validation -> fallback.

Two answering modes
-------------------
1. ``llm``: a grounded prompt with delimited untrusted sources, then a citation
   validator that checks every [S#] refers to a real retrieved source and that
   the claim shares vocabulary with it.
2. ``extractive``: a deterministic fallback that quotes sentences from the
   retrieved chunks. It is used when no API key is configured, when the
   provider fails, or when ``mode="extractive"`` is forced (reproducible eval).

Both modes use the same retrieval and the same citation objects, so the
evaluation harness can compare them fairly.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Sequence

from .config import Settings
from .db import Database
from .llm import LLMClient, LLMError, parse_json_object
from .prompts import build_answer_messages, build_compare_messages, build_synthesis_messages
from .retrieval import QueryAnalysis, Retriever, analyse_query
from .schema import Answer, Citation, Comparison, ComparisonRow, Figure, FigureAnswer, RetrievedChunk
from .security import contains_executable_intent, redact, scan_untrusted
from .textutil import keyword_overlap, normalize, sentences, snippet, tokenize

CITE_RE = re.compile(r"\[S(\d+)\]")
INSUFFICIENT_RE = re.compile(r"^\s*INSUFFICIENT_EVIDENCE\s*:\s*(.*)$", re.I | re.S)
NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\s?%|\b\d{3,}(?:\.\d+)?\b")
# A claim plus any citation markers that trail it (markers often follow a full stop).
CLAIM_RE = re.compile(r"[^.!?]+[.!?](?:\s*\[S\d+\])*|[^.!?]+$")

COMPARISON_ASPECTS = [
    ("Objective", "we propose this paper addresses the problem motivation goal contribution objective"),
    ("Method", "method approach architecture model design pipeline we propose we introduce consists of "
               "module encoder training objective"),
    ("Datasets", "datasets benchmarks corpus queries samples splits used for evaluation setup"),
    ("Metrics", "metric accuracy precision recall f1 ndcg mrr iou judge evaluation protocol"),
    ("Results", "results achieves improves outperforms gain percentage points table experiment"),
    ("Limitations", "limitations future work restricted does not cannot failure cases"),
]

# Section-name hints used by the extractive comparison fallback. They stop a
# "Related work" or "Table 2" sentence from filling a Method/Objective cell.
ASPECT_SECTION_HINTS = {
    "Objective": ["introduction", "abstract", "motivation", "overview", "contribution"],
    "Method": ["method", "approach", "architecture", "model", "framework", "design", "proposed"],
    "Datasets": ["experiment", "setup", "data", "benchmark", "evaluation", "corpus"],
    "Metrics": ["metric", "evaluation", "experiment", "protocol", "result"],
    "Results": ["result", "experiment", "evaluation", "performance", "ablation", "analysis"],
    "Limitations": ["limitation", "discussion", "conclusion", "future", "ethical"],
}

ASPECT_CUES = {
    "Objective": ("we propose", "we present", "we introduce", "aim", "goal", "objective", "address"),
    "Method": ("we propose", "we present", "we introduce", "architecture", "module", "consists",
               "pipeline", "encodes", "combines", "framework", "trained"),
    "Datasets": ("dataset", "benchmark", "corpus", "queries", "samples", "split", "wikipedia",
                 "hotpotqa", "nq", "simpleqa", "mmlongbench", "wikivisa", "finragbench"),
    "Metrics": ("metric", "accuracy", "precision", "recall", "f1", "ndcg", "mrr", "iou", "judge"),
    "Results": ("achieves", "improves", "outperforms", "gain", "percent", "points", "table"),
    "Limitations": ("limitation", "limited", "future work", "does not", "cannot", "restricted"),
}


@dataclass
class _Source:
    id: str
    hit: RetrievedChunk


class Answerer:
    def __init__(self, db: Database, settings: Settings, retriever: Retriever | None = None,
                 llm: LLMClient | None = None):
        self.db = db
        self.settings = settings
        self.retriever = retriever or Retriever(db, settings)
        self.llm = llm or LLMClient(settings)

    # ------------------------------------------------------------------- ask
    def ask(self, question: str, *, top_k: int | None = None, paper_ids: Sequence[str] | None = None,
            mode: str = "auto", kinds: Sequence[str] | None = None) -> Answer:
        start = time.perf_counter()
        question = normalize(question or "")
        warnings: list[str] = []
        if len(question) < 3:
            return Answer(question=question, text="Please enter a complete question.", refused=True,
                          refusal_reason="empty question", mode="guard")
        if len(question) > 1000:
            question = question[:1000]
            warnings.append("Question truncated to 1000 characters.")

        # The *user* question is not untrusted code, but it can contain injection
        # attempts; we keep it in the user turn only and never in the system turn.
        scan = scan_untrusted(question)
        security_flags = [f"user-question:{f}" for f in scan.findings]

        hits = self.retriever.search(question, k=top_k, paper_ids=paper_ids, kinds=kinds)
        confidence = self.retriever.last_confidence
        analysis = self.retriever.last_analysis or analyse_query(question)

        # If the question names a specific paper (distinctive title token), keep
        # evidence from that paper and drop distracting look-alikes.
        entity_papers = list(getattr(self.retriever, "last_entity_papers", []) or [])
        if entity_papers:
            focused = [h for h in hits if h.chunk.paper_id in entity_papers]
            if focused:
                hits = focused

        if not hits:
            return self._refusal(question, "No indexed passages matched this question.", start, warnings,
                                 security_flags)

        # Guarantee that an explicitly referenced figure is in the candidate set
        # (it may live just outside the top-K dense/BM25 window).
        if analysis.figure_ref and entity_papers:
            ensured: list[RetrievedChunk] = []
            for pid in entity_papers:
                fig = self.db.find_figure(pid, analysis.figure_ref)
                if not fig:
                    continue
                cid = f"{pid}:p{fig.page_no}:{fig.kind[0]}{_slug(fig.label)}"
                chunk = self.db.chunk(cid)
                if chunk and all(h.chunk.chunk_id != cid for h in hits):
                    ensured.append(RetrievedChunk(chunk=chunk, score=1.0, rerank=1.0, reason="explicit-figure"))
            if ensured:
                hits = ensured + list(hits)

        # Evidence-availability check: a content term that appears nowhere in
        # the corpus is a strong signal that the collection cannot answer.
        unseen = self.retriever.unseen_terms(analysis.terms)
        if unseen and confidence < 0.62:
            return self._refusal(
                question,
                "The collection never mentions "
                + ", ".join(f"'{t}'" for t in unseen[:4])
                + ", so there is no evidence to support an answer.",
                start, warnings, security_flags, hits,
            )

        if confidence < self.settings.min_confidence and not self._has_exact_visual(hits, analysis):
            return self._refusal(
                question,
                "Retrieved passages are too weakly related to support a reliable answer "
                f"(confidence {confidence:.2f} < {self.settings.min_confidence:.2f}).",
                start, warnings, security_flags, hits,
            )

        sources = [{"id": f"S{i}", "chunk": h.chunk, "score": h.score, "hit": h}
                   for i, h in enumerate(hits, start=1)]
        source_map = {s["id"]: s for s in sources}

        use_llm = self.llm.available and mode in {"auto", "llm"}
        if use_llm:
            try:
                return self._answer_with_llm(question, sources, analysis, start, warnings, security_flags)
            except LLMError as exc:
                warnings.append(
                    "The language model was unavailable, so a deterministic extractive answer "
                    "was produced instead."
                )
                self.llm.last_error = str(exc)
        elif mode == "llm" and not self.llm.available:
            warnings.append("LLM mode requested but no API key is configured; using extractive mode.")

        return self._answer_extractive(question, sources, analysis, start, warnings, security_flags)

    # --------------------------------------------------------------- LLM path
    def _answer_with_llm(self, question, sources, analysis, start, warnings, security_flags) -> Answer:
        messages, flags = build_answer_messages(question, sources)
        raw = self.llm.chat(messages, max_tokens=800)
        speed_ms = int((time.perf_counter() - start) * 1000)

        m = INSUFFICIENT_RE.match(raw)
        if m:
            answer = Answer(
                question=question,
                text=("The paper collection does not provide enough evidence to answer this question. "
                      f"{redact(m.group(1).strip())}"),
                refused=True,
                refusal_reason="model reported insufficient evidence",
                mode="llm",
                warnings=warnings + ["Model reported insufficient evidence in the collection."],
                security_flags=security_flags + flags,
                latency_ms=speed_ms,
            )
            self._log(answer)
            return answer

        text, citations, cite_warnings = self._validate_citations(raw, sources)
        warnings.extend(cite_warnings)
        if contains_executable_intent(text):
            raise LLMError("model output contained executable content")
        answer = Answer(
            question=question,
            text=text,
            citations=citations,
            refused=False,
            mode="llm",
            warnings=warnings,
            security_flags=security_flags + flags,
            latency_ms=speed_ms,
        )
        self._log(answer)
        return answer

    # -------------------------------------------------------- extractive path
    def _answer_extractive(self, question, sources, analysis, start, warnings, security_flags) -> Answer:
        if analysis.figure_ref:
            matching = [s for s in sources
                        if s["hit"].chunk.figure_label.lower() == analysis.figure_ref.lower()]
            if matching:
                sources = matching
        picks: list[tuple[float, str, str, RetrievedChunk]] = []
        expected_key = analysis.figure_ref.lower() if analysis.figure_ref else ""
        asks_for_list = bool(re.search(r"\b(what are|which|list|name|identify)\b", question, re.I))
        caption_pick: tuple[float, str, str, RetrievedChunk] | None = None
        for source in sources:
            hit: RetrievedChunk = source["hit"]
            chunk = hit.chunk
            if expected_key and chunk.figure_label.lower() == expected_key and chunk.kind in {"figure", "table"}:
                excerpt = _caption_text(chunk.text)
                if len(excerpt) > 40 and caption_pick is None:
                    caption_pick = (1.0, excerpt, source["id"], hit)
            for sent in sentences(chunk.text):
                sent = re.sub(r"^(Caption|Surrounding text|Text inside the visual|Figure description):\s*", "",
                              sent, flags=re.I)
                if len(sent) < 45 or len(sent) > 700:
                    continue
                if not re.match(r"[A-Z0-9(\[]", sent):
                    continue
                if not _usable_sentence(sent):
                    continue
                ov = keyword_overlap(analysis.terms, sent)
                score = 0.62 * ov + 0.38 * hit.score
                if analysis.quantitative and re.search(r"\d{2,}(?:[.,]\d+)?%?", sent):
                    score += 0.12
                if keyword_overlap(analysis.terms, chunk.section) >= 0.6:
                    score += 0.08
                if asks_for_list:
                    entities = len(re.findall(r"\b[A-Z][A-Za-z0-9\-]{1,}\b", sent))
                    if entities >= 3:
                        score += 0.12
                if expected_key and chunk.figure_label.lower() == expected_key:
                    score += 0.35
                picks.append((score, sent, source["id"], hit))

        picks.sort(key=lambda p: p[0], reverse=True)
        if analysis.figure_ref and caption_pick is not None:
            chosen: list[tuple] = [caption_pick]
        else:
            chosen = _select_picks(picks, analysis, sources)

        if not chosen:
            return self._refusal(question, "No usable sentence-level evidence was found.", start,
                                 warnings, security_flags, sources)

        if analysis.is_comparison:
            by_paper: dict[str, list[tuple]] = {}
            for pick in chosen:
                by_paper.setdefault(pick[3].chunk.paper_id, []).append(pick)
            lines = ["Evidence from the collection (extractive mode, no model used):"]
            for pid, group in by_paper.items():
                title = group[0][3].chunk.paper_title
                lines.append(f"- {title}: " + " ".join(f"{sent} [{sid}]" for _, sent, sid, _ in group[:2]))
            body = "\n".join(lines)
        else:
            prefix = "Based on the retrieved passages (extractive mode, no model used): "
            body = prefix + " ".join(f"{sent} [{sid}]" for _, sent, sid, _ in chosen)

        text, citations, cite_warnings = self._validate_citations(body, sources)
        warnings.extend(cite_warnings)
        answer = Answer(
            question=question,
            text=text,
            citations=citations,
            refused=False,
            mode="extractive",
            warnings=warnings,
            security_flags=security_flags,
            latency_ms=int((time.perf_counter() - start) * 1000),
        )
        self._log(answer)
        return answer

    # ------------------------------------------------------------- validation
    def _validate_citations(self, text: str, sources: Sequence[dict]) -> tuple[str, list[Citation], list[str]]:
        warnings: list[str] = []
        source_map = {s["id"]: s for s in sources}
        used_ids: list[str] = []
        unknown: set[str] = set()

        for m in CITE_RE.finditer(text):
            sid = f"S{m.group(1)}"
            if sid not in source_map:
                unknown.add(m.group(0))
            elif sid not in used_ids:
                used_ids.append(sid)
        for marker in unknown:
            text = text.replace(marker, "")
        if unknown:
            warnings.append(f"Removed {len(unknown)} citation marker(s) that did not match a retrieved source.")

        sentences_list = _split_claims(text)
        support_by_id: dict[str, list[float]] = {sid: [] for sid in used_ids}
        for claim, ids in sentences_list:
            if not ids:
                continue
            for sid in ids:
                if sid in source_map:
                    support_by_id[sid].append(keyword_overlap(tokenize(claim), source_map[sid]["chunk"].text))

        citations: list[Citation] = []
        for sid in used_ids:
            src = source_map[sid]
            chunk = src["chunk"]
            supports = support_by_id.get(sid) or [0.0]
            citations.append(
                Citation(
                    source_id=sid,
                    chunk_id=chunk.chunk_id,
                    paper_id=chunk.paper_id,
                    paper_title=chunk.paper_title,
                    page=chunk.page_no,
                    section=chunk.section,
                    kind=chunk.kind,
                    figure_label=chunk.figure_label,
                    snippet=snippet(chunk.text,
                                    list(self.retriever.last_analysis.terms) if self.retriever.last_analysis else [],
                                    300),
                    score=float(src.get("score", 0.0)),
                    support=round(float(sum(supports) / len(supports)), 3),
                )
            )
        if citations and sum(c.support for c in citations) / len(citations) < 0.15:
            warnings.append("Some citations have low lexical support; treat them as approximate.")

        uncited = [claim for claim, ids in sentences_list
                   if not ids and re.search(r"\b(is|are|was|were|reports?|shows?|achieves?)\b", claim)]
        if len(uncited) >= 2 and not INSUFFICIENT_RE.match(text):
            warnings.append(f"{len(uncited)} sentence(s) contain factual verbs but no citation.")

        # Numeric sanity check: numbers in the answer should appear in the sources.
        corpus = " ".join(s["chunk"].text for s in sources)
        missing_numbers = [n for n in set(NUMBER_RE.findall(text)) if n.replace(" ", "") not in corpus.replace(" ", "")]
        if missing_numbers:
            warnings.append(f"Numbers not found verbatim in retrieved sources: {', '.join(sorted(missing_numbers)[:5])}")

        if not citations and not INSUFFICIENT_RE.match(text):
            warnings.append("The answer contains no citations.")
        return text.strip(), citations, warnings

    # ---------------------------------------------------------------- refusal
    def _refusal(self, question, reason, start, warnings, security_flags, hits=None) -> Answer:
        text = (
            "The selected paper collection does not contain enough evidence to answer this question.\n\n"
            f"Why: {reason}\n\n"
            "What would help: a paper in the collection that addresses this specific aspect, "
            "or a narrower question about the papers that are indexed."
        )
        answer = Answer(
            question=question,
            text=text,
            refused=True,
            refusal_reason=reason,
            mode="refusal",
            warnings=warnings,
            security_flags=security_flags,
            latency_ms=int((time.perf_counter() - start) * 1000),
        )
        if hits:
            answer.citations = [
                Citation(
                    source_id=f"S{i}", chunk_id=h.chunk.chunk_id, paper_id=h.chunk.paper_id,
                    paper_title=h.chunk.paper_title, page=h.chunk.page_no, section=h.chunk.section,
                    kind=h.chunk.kind, figure_label=h.chunk.figure_label,
                    snippet=snippet(h.chunk.text, [], 220), score=h.score, support=0.0,
                )
                for i, h in enumerate(hits[:3], start=1)
            ]
        self._log(answer)
        return answer

    @staticmethod
    def _has_exact_visual(hits: Sequence[RetrievedChunk], analysis: QueryAnalysis) -> bool:
        if not analysis.figure_ref:
            return False
        return any(h.chunk.figure_label.lower() == analysis.figure_ref.lower() for h in hits)

    def _log(self, answer: Answer) -> None:
        try:
            self.db.log_query(
                answer.question, answer.mode, answer.refused, answer.latency_ms,
                len(answer.citations), answer.security_flags,
                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
        except Exception:
            pass

    # ------------------------------------------------------------- comparison
    def compare(self, paper_ids: Sequence[str], aspects: Sequence[str] | None = None,
                *, mode: str = "auto") -> Comparison:
        paper_ids = [p for p in dict.fromkeys(paper_ids)][:4]
        if len(paper_ids) < 2:
            raise ValueError("Select at least two papers to compare.")
        papers = {pid: self.db.get_paper(pid) for pid in paper_ids}
        missing = [pid for pid, p in papers.items() if p is None]
        if missing:
            raise ValueError(f"Unknown paper id(s): {', '.join(missing)}")
        aspect_names = list(aspects) if aspects else [a for a, _ in COMPARISON_ASPECTS]
        aspect_queries = dict(COMPARISON_ASPECTS)

        evidence: list[dict] = []
        per_cell_hits: dict[tuple[str, str], list[RetrievedChunk]] = {}
        counter = 1
        for aspect in aspect_names:
            query = aspect_queries.get(aspect, aspect)
            for pid in paper_ids:
                hits = self.retriever.search(f"{aspect}: {query}", k=2, paper_ids=[pid])
                per_cell_hits[(aspect, pid)] = hits
                for hit in hits[:2]:
                    evidence.append({"id": f"S{counter}", "chunk": hit.chunk, "score": hit.score, "hit": hit})
                    counter += 1

        warnings: list[str] = []
        used_llm = False
        if self.llm.available and mode in {"auto", "llm"} and evidence:
            try:
                titles = {pid: papers[pid].title for pid in paper_ids}
                messages, flags = build_compare_messages(titles, evidence, aspect_names)
                raw = self.llm.chat(messages, max_tokens=1500, json_mode=False)
                data = parse_json_object(raw)
                rows: list[ComparisonRow] = []
                for row in data.get("rows", []):
                    aspect = str(row.get("aspect", "")).strip()
                    cells = row.get("cells") or {}
                    if not aspect or not isinstance(cells, dict):
                        continue
                    clean_cells: dict[str, str] = {}
                    for pid in paper_ids:
                        cell = str(cells.get(pid, "") or "not reported in retrieved evidence")
                        text, cits, _ = self._validate_citations(cell, evidence)
                        clean_cells[pid] = text
                    rows.append(ComparisonRow(aspect=aspect, cells=clean_cells))
                if rows:
                    summary, scits, w = self._validate_citations(str(data.get("summary", "")), evidence)
                    warnings.extend(w + [f"source-security:{f}" for f in flags])
                    used_llm = True
                    return Comparison(paper_ids=paper_ids, rows=rows, summary=summary,
                                      mode="llm", warnings=warnings)
                warnings.append("Model returned an unusable comparison; using extractive comparison.")
            except LLMError:
                warnings.append("LLM unavailable for comparison; using extractive comparison.")

        rows = []
        all_citations: list[Citation] = []
        for aspect in aspect_names:
            aspect_query = aspect_queries.get(aspect, aspect)
            aspect_terms = tokenize(aspect_query)
            section_hints = ASPECT_SECTION_HINTS.get(aspect, [])
            cues = ASPECT_CUES.get(aspect, ())
            row_citations: list[Citation] = []
            cells: dict[str, str] = {}
            for pid in paper_ids:
                candidates: list[tuple[float, str, str]] = []
                for ev in evidence:
                    if ev["chunk"].paper_id != pid:
                        continue
                    section_lower = (ev["chunk"].section or "").lower()
                    hint_bonus = 0.18 if any(h in section_lower for h in section_hints) else 0.0
                    section_overlap = keyword_overlap(aspect_terms, ev["chunk"].section)
                    for sent in sentences(ev["chunk"].text):
                        sent = re.sub(r"^(Caption|Surrounding text|Text inside the visual|Figure description):\s*",
                                      "", sent, flags=re.I)
                        if len(sent) < 40 or _is_boilerplate(sent):
                            continue
                        if not re.match(r"[A-Z0-9(\[]", sent):
                            continue
                        if re.match(r"^(Figure|Table)\s+\d+", sent):
                            continue  # captions are evidence for visual questions, not method/objective cells
                        if not _usable_sentence(sent):
                            continue
                        ov = keyword_overlap(aspect_terms, sent)
                        numeric = 1.0 if re.search(r"\d{2,}(?:[.,]\d+)?%?", sent) else 0.0
                        cue_bonus = 0.16 if any(c in sent.lower() for c in cues) else 0.0
                        score = (0.40 * ov + 0.20 * ev["score"] + 0.18 * section_overlap
                                 + hint_bonus + cue_bonus)
                        if aspect in {"Datasets", "Metrics", "Results"}:
                            score += 0.12 * numeric
                        candidates.append((score, sent[:420], ev["id"]))
                candidates.sort(key=lambda c: c[0], reverse=True)
                if candidates and candidates[0][0] > 0.22:
                    _, sent, sid = candidates[0]
                    cell = f"{sent} [{sid}]"
                else:
                    cell = "not reported in retrieved evidence"
                clean, cits, _ = self._validate_citations(cell, evidence)
                cells[pid] = clean
                row_citations.extend(cits)
            # de-duplicate citations by source id
            seen_sources: set[str] = set()
            unique_cits = []
            for c in row_citations:
                if c.source_id in seen_sources:
                    continue
                seen_sources.add(c.source_id)
                unique_cits.append(c)
            all_citations.extend(unique_cits)
            rows.append(ComparisonRow(aspect=aspect, cells=cells, citations=unique_cits))
        summary = ("This comparison was assembled extractively from retrieved passages; "
                   "each statement quotes the paper it comes from. Enable an LLM for a synthesised summary.")
        warnings.append("Extractive comparison is approximate: it quotes one sentence per cell. "
                        "Configure LLM_API_KEY for a synthesised comparison.")
        return Comparison(paper_ids=paper_ids, rows=rows, summary=summary,
                          mode="llm" if used_llm else "extractive", warnings=warnings)

    # -------------------------------------------------------------- synthesis
    def synthesize(self, question: str | None = None) -> Answer:
        probe = question or ("Compare the main findings, limitations and open research gaps across "
                             "the indexed papers on advanced retrieval-augmented generation.")
        hits = self.retriever.search(probe, k=10)
        if not hits:
            return Answer(question=probe, text="No papers are indexed yet.", refused=True, mode="refusal")
        # diversify: at most 2 chunks per paper
        hits = self.retriever._cap_per_paper(hits, 2)[:10]
        sources = [{"id": f"S{i}", "chunk": h.chunk, "score": h.score, "hit": h}
                   for i, h in enumerate(hits, start=1)]
        if self.llm.available:
            try:
                messages, flags = build_synthesis_messages(sources, probe)
                raw = self.llm.chat(messages, max_tokens=900)
                text, cits, warns = self._validate_citations(raw, sources)
                return Answer(question=probe, text=text, citations=cits, mode="llm",
                              warnings=warns + [f"source-security:{f}" for f in flags])
            except LLMError:
                pass
        lines = ["Extractive synthesis (no model configured).", "",
                 "**What the collection reports**"]
        for s in sources[:6]:
            for sent in sentences(s["chunk"].text):
                if len(sent) < 60 or _is_boilerplate(sent):
                    continue
                lines.append(f"- {sent} [{s['id']}]")
                break
        lines += ["", "**AI-generated suggestions (not findings from the papers)**",
                  "- Consider evaluating these systems on a shared, contamination-checked benchmark;",
                  "- Consider reporting citation precision alongside answer accuracy;",
                  "- Consider adversarial visual/text evidence as a standard robustness test."]
        text, cits, warns = self._validate_citations("\n".join(lines), sources)
        return Answer(question=probe, text=text, citations=cits, mode="extractive", warnings=warns)

    # ------------------------------------------------------------ figure Q&A
    def ask_figure(self, paper_id: str, label: str, question: str) -> FigureAnswer:
        fig = self.db.find_figure(paper_id, label)
        if fig is None:
            raise ValueError(f"No {label} found for this paper.")
        limitations: list[str] = []
        method = "caption"
        description = fig.vlm_description

        if not description and self.llm.available and fig.image_path:
            try:
                from .prompts import build_vision_prompt

                description = self.llm.vision(
                    build_vision_prompt("Describe the figure and its main components.", fig.caption,
                                        self.db.get_paper(paper_id).title if self.db.get_paper(paper_id) else paper_id,
                                        fig.page_no),
                    fig.image_path,
                )
                self.db.save_vlm_description(fig.figure_id, description, self.settings.vlm_model)
                method = "vlm"
            except LLMError:
                limitations.append("The vision model was unavailable; the answer uses the caption and OCR text only.")
        if not description:
            ocr = _try_ocr(fig.image_path)
            if ocr:
                fig.ocr_text = ocr
                method = "ocr+caption"
            description = fig.caption
            limitations.append("Visual pixels were not interpreted by a vision model; interpretation is caption-based.")

        context = f"{description}\n\nCaption: {fig.caption}\n\nSurrounding text: {fig.linked_text[:600]}"
        answer_text = self._answer_about_figure(question, context, fig)
        chunk_id = f"{paper_id}:p{fig.page_no}:{fig.kind[0]}{_slug(fig.label)}"
        chunk = self.db.chunk(chunk_id)
        citations = []
        if chunk:
            citations.append(
                Citation(source_id="S1", chunk_id=chunk.chunk_id, paper_id=paper_id,
                         paper_title=chunk.paper_title, page=fig.page_no, section=fig.section,
                         kind=fig.kind, figure_label=fig.label, snippet=fig.caption[:300],
                         score=1.0, support=0.9)
            )
        return FigureAnswer(question=question, figure=fig, description=description, answer=answer_text,
                            method=method, limitations=limitations, citations=citations)

    def _answer_about_figure(self, question: str, context: str, fig: Figure) -> str:
        if self.llm.available:
            try:
                messages = [
                    {"role": "system", "content": "Answer questions about a scientific figure using ONLY the "
                                                  "provided description and caption. If the description does not "
                                                  "cover it, say so."},
                    {"role": "user", "content": f"QUESTION: {question}\n\nFIGURE CONTEXT:\n{context}"},
                ]
                return self.llm.chat(messages, max_tokens=400)
            except LLMError:
                pass
        return (
            f"{fig.label} (page {fig.page_no}) - caption-based reading: {fig.caption} "
            f"{('Visible text: ' + fig.ocr_text[:300]) if fig.ocr_text else ''}"
        ).strip()


def _split_claims(text: str) -> list[tuple[str, list[str]]]:
    """Split an answer into (claim, [S#]) pairs, keeping trailing citations attached."""
    out: list[tuple[str, list[str]]] = []
    for match in CLAIM_RE.finditer(text):
        segment = match.group(0).strip()
        if not segment:
            continue
        ids = [f"S{m}" for m in CITE_RE.findall(segment)]
        claim = CITE_RE.sub("", segment).strip()
        if len(claim) < 15:
            continue
        out.append((claim, ids))
    return out


def _select_picks(picks: list[tuple], analysis, sources) -> list[tuple]:
    picks = sorted(picks, key=lambda p: p[0], reverse=True)
    cutoff = picks[0][0] * 0.45 if picks else 0.0
    chosen: list[tuple] = []
    per_paper: dict[str, int] = {}
    seen: set[str] = set()
    max_picks = 5 if analysis.is_comparison else 4
    n_papers = len({s["hit"].chunk.paper_id for s in sources})
    per_paper_cap = 2 if n_papers > 1 else max_picks
    for pick in picks:
        score, sent, sid, hit = pick
        if score < cutoff and chosen:
            continue
        if _is_boilerplate(sent):
            continue
        key = normalize(sent).lower()[:140]
        if key in seen:
            continue
        if any(len(k) > 40 and (k[:60] in key or key[:60] in k) for k in seen):
            continue
        if per_paper.get(hit.chunk.paper_id, 0) >= per_paper_cap:
            continue
        seen.add(key)
        per_paper[hit.chunk.paper_id] = per_paper.get(hit.chunk.paper_id, 0) + 1
        chosen.append(pick)
        if len(chosen) >= max_picks:
            break
    return chosen


def _slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", label.lower())


def _caption_text(chunk_text: str) -> str:
    """Turn 'Figure 3 (page 7, section: X). Caption: ...' into readable evidence."""
    text = re.sub(r"^(Figure|Table)\s+\d+[a-z]?\s*\([^)]*\)\.\s*", "", chunk_text)
    text = re.sub(r"^Caption:\s*", "", text)
    text = text.split("Surrounding text:")[0]
    return normalize(text)[:700]


BOILERPLATE_RE = re.compile(
    r"(university|institute of technology|department of|corresponding author|@\w+\.\w+|"
    r"keywords?\s*:|copyright|all rights reserved|arxiv:\d)", re.I
)


def _usable_sentence(sent: str) -> bool:
    """Reject table dumps, reference strings and glyph noise."""
    tokens = sent.split()
    if len(tokens) < 8:
        return False
    numeric = sum(1 for t in tokens if re.fullmatch(r"[\d.,%()\[\]↑↓+\-−/]+", t))
    if numeric / len(tokens) > 0.3:
        return False
    alpha = sum(1 for t in tokens if re.search(r"[A-Za-z]{3,}", t))
    return alpha >= 4


def _is_boilerplate(sentence: str) -> bool:
    if BOILERPLATE_RE.search(sentence):
        return True
    if len(re.findall(r"\[\d+\]", sentence)) >= 3:
        return True
    tokens = sentence.split()
    if len(tokens) > 8:
        tiny = sum(1 for t in tokens if len(t.strip(".,;:()")) <= 1)
        if tiny / len(tokens) > 0.28:  # spaced-out glyph runs such as "U NI C O R N"
            return True
    return False


def _try_ocr(image_path: str | None) -> str:
    if not image_path:
        return ""
    try:
        from PIL import Image
        import pytesseract
    except Exception:
        return ""
    try:
        return pytesseract.image_to_string(Image.open(image_path))[:2000]
    except Exception:
        return ""

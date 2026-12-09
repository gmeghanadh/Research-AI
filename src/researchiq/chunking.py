"""Chunking strategy: page-anchored, section-aware, figure-aware.

Rules (documented in docs/design_decisions.md):
* A chunk never spans pages. This guarantees that a page citation is exact,
  which matters more than the small loss of cross-page context. Overlap of
  40 words between adjacent chunks recovers most of that context.
* Target size ~220 words (≈1,200-1,500 characters). Small enough for precise
  citations, large enough to contain a complete argument.
* Every chunk carries paper id, page, section path, kind and ordinal.
* Figures/tables become their own chunks containing the caption, the sentence
  before/after it, and any OCR text. This is what allows a visual question to
  retrieve the right figure before the vision model is invoked.
"""

from __future__ import annotations

import re

from .parsing import ParsedDocument, ParsedPage
from .schema import Chunk, Figure
from .textutil import normalize, sentences, sha1, word_count

TARGET_WORDS = 220
OVERLAP_WORDS = 40
MAX_CHARS = 2200
SKIP_SECTION_RE = re.compile(r"^\s*(\d+\.?\s*)?(references|bibliography|literature cited|works cited)\s*$", re.I)


def _split_long_block(text: str, max_words: int = 240) -> list[str]:
    if word_count(text) <= max_words:
        return [text]
    out, buf = [], []
    for sent in sentences(text):
        if word_count(" ".join(buf + [sent])) > max_words and buf:
            out.append(" ".join(buf))
            buf = []
        buf.append(sent)
    if buf:
        out.append(" ".join(buf))
    return out or [text]


def _overlap_tail(text: str, n_words: int = OVERLAP_WORDS) -> str:
    words = text.split()
    return " ".join(words[-n_words:])


def chunk_document(doc: ParsedDocument, paper_id: str, paper_title: str = "") -> list[Chunk]:
    chunks: list[Chunk] = []
    ordinal = 0
    seen_hashes: set[str] = set()

    for page in doc.pages:
        for chunk in _chunk_page(page, paper_id, paper_title, ordinal):
            if chunk.content_hash in seen_hashes:
                continue
            seen_hashes.add(chunk.content_hash)
            chunks.append(chunk)
            ordinal += 1

    # Figure / table chunks ---------------------------------------------------
    for fig in doc.figures:
        text = _figure_text(fig)
        if len(text) < 30:
            continue
        ordinal += 1
        kind = fig["kind"]
        label = fig["label"]
        cid = f"{paper_id}:p{fig['page_no']}:{kind[0]}{_slug(label)}"
        chunks.append(
            Chunk(
                chunk_id=cid,
                paper_id=paper_id,
                page_no=fig["page_no"],
                section=fig.get("section") or "",
                kind=kind,
                ord=ordinal,
                text=text,
                n_words=word_count(text),
                figure_id=fig["figure_id"],
                content_hash=sha1(paper_id + text),
                paper_title=paper_title,
                figure_label=label,
            )
        )
    return chunks


def _figure_text(fig: dict) -> str:
    parts = [
        f"{fig['label']} (page {fig['page_no']}"
        + (f", section: {fig['section']}" if fig.get("section") else "")
        + f"). Caption: {fig['caption']}"
    ]
    if fig.get("vlm_description"):
        parts.append(f"Figure description: {fig['vlm_description']}")
    if fig.get("ocr_text"):
        parts.append(f"Text inside the visual: {fig['ocr_text'][:800]}")
    if fig.get("linked_text"):
        parts.append(f"Surrounding text: {fig['linked_text'][:600]}")
    return normalize(" ".join(parts))[:MAX_CHARS]


def _chunk_page(page: ParsedPage, paper_id: str, paper_title: str, start_ordinal: int) -> list[Chunk]:
    units: list[tuple[str, str, str]] = []  # (text, section, kind)
    for block in page.blocks:
        if block.kind != "text" or block.is_caption:
            continue
        if not block.section:  # heading block
            continue
        if SKIP_SECTION_RE.match(block.section):  # bibliography noise
            continue
        for piece in _split_long_block(block.text):
            if word_count(piece) < 8:
                continue
            units.append((piece, block.section, "text"))

    if not units:
        return []

    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_words = 0
    section = units[0][1]
    ordinal = start_ordinal

    def flush() -> None:
        nonlocal buf, buf_words, ordinal
        if not buf:
            return
        text = normalize(" ".join(buf))[:MAX_CHARS]
        if word_count(text) < 12:
            buf, buf_words = [], 0
            return
        ordinal += 1
        cid = f"{paper_id}:p{page.page_no}:t{ordinal:04d}"
        chunks.append(
            Chunk(
                chunk_id=cid,
                paper_id=paper_id,
                page_no=page.page_no,
                section=section,
                kind="text",
                ord=ordinal,
                text=text,
                n_words=word_count(text),
                figure_id=None,
                content_hash=sha1(paper_id + text),
                paper_title=paper_title,
            )
        )
        tail = _overlap_tail(text)
        buf = [tail] if tail else []
        buf_words = word_count(tail)

    for text, unit_section, _kind in units:
        if buf and section != unit_section:
            flush()
            section = unit_section
            buf, buf_words = [], 0
        if buf_words + word_count(text) > TARGET_WORDS and buf_words > 40:
            flush()
        buf.append(text)
        buf_words += word_count(text)

    # final flush without carrying overlap
    if buf:
        text = normalize(" ".join(buf))[:MAX_CHARS]
        if word_count(text) >= 12:
            ordinal += 1
            cid = f"{paper_id}:p{page.page_no}:t{ordinal:04d}"
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    paper_id=paper_id,
                    page_no=page.page_no,
                    section=section,
                    kind="text",
                    ord=ordinal,
                    text=text,
                    n_words=word_count(text),
                    figure_id=None,
                    content_hash=sha1(paper_id + text),
                    paper_title=paper_title,
                )
            )
    return chunks


def _slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", label.lower())

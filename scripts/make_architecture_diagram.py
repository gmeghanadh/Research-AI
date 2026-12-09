"""Render docs/architecture.png with PyMuPDF (no extra dependencies).

Kept ASCII-only on purpose: PyMuPDF's built-in Helvetica has no em-dash, circled
plus or arrow glyphs, and silently renders them as "?" in the PNG. The script
asserts that every string it draws is ASCII.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "architecture.png"

W, H = 1500, 980
INK = (0.12, 0.14, 0.18)
MUTED = (0.40, 0.43, 0.50)
ACCENT = (0.13, 0.35, 0.65)
FILL = (0.955, 0.965, 0.985)

_texts: list[str] = []


def _ascii(text: str) -> str:
    _texts.append(text)
    assert all(ord(c) < 128 for c in text), f"non-ASCII glyph in diagram: {text!r}"
    return text


def box(page, rect, title, lines, fill=FILL, border=ACCENT):
    page.draw_rect(rect, color=border, fill=fill, width=1.3)
    x0, y0, x1, y1 = rect
    page.insert_textbox(pymupdf.Rect(x0 + 12, y0 + 8, x1 - 12, y0 + 32),
                        _ascii(title), fontsize=13.5, fontname="hebo", color=ACCENT)
    page.insert_textbox(pymupdf.Rect(x0 + 12, y0 + 34, x1 - 12, y1 - 8),
                        _ascii("\n".join(lines)), fontsize=9.4, fontname="helv",
                        color=INK, lineheight=1.32)


def arrow(page, start, end, label="", vertical=False):
    page.draw_line(start, end, color=MUTED, width=1.5)
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    ux, uy = dx / length, dy / length
    size = 8
    left = (end[0] - ux * size - uy * size * 0.55, end[1] - uy * size + ux * size * 0.55)
    right = (end[0] - ux * size + uy * size * 0.55, end[1] - uy * size - ux * size * 0.55)
    page.draw_line(end, left, color=MUTED, width=1.5)
    page.draw_line(end, right, color=MUTED, width=1.5)
    if not label:
        return
    if vertical:
        rect = pymupdf.Rect(end[0] + 8, (start[1] + end[1]) / 2 - 9, end[0] + 130, (start[1] + end[1]) / 2 + 9)
    else:
        mid = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        rect = pymupdf.Rect(mid[0] - 55, mid[1] - 22, mid[0] + 55, mid[1] - 6)
    page.draw_rect(rect + (-3, -2, 3, 2), color=None, fill=(1, 1, 1))
    page.insert_textbox(rect, _ascii(label), fontsize=8.5, fontname="helv",
                        color=MUTED, align=1)


def main() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=W, height=H)
    page.draw_rect(pymupdf.Rect(0, 0, W, H), color=None, fill=(1, 1, 1))

    page.insert_textbox(pymupdf.Rect(40, 24, W - 40, 60),
                        _ascii("ResearchIQ: multimodal RAG over 10 research papers"),
                        fontsize=21, fontname="hebo", color=INK)
    page.insert_textbox(pymupdf.Rect(40, 62, W - 40, 88),
                        _ascii("Every answer is grounded in retrieved, page-anchored evidence with validated citations."),
                        fontsize=10.5, fontname="helv", color=MUTED)

    top_y0, top_y1 = 112, 356
    box(page, pymupdf.Rect(40, top_y0, 370, top_y1), "1. Ingest and parse", [
        "PyMuPDF block model",
        "- reading order for 2 columns",
        "- running header/footer removal",
        "- section + caption detection",
        "- figure/table page crops",
        "- scanned-page flag + OCR",
        "- upload validation",
    ])
    box(page, pymupdf.Rect(400, top_y0, 730, top_y1), "2. Chunk and index", [
        "Page-anchored chunks (~220 words)",
        "- 40-word overlap, never cross-page",
        "- section + kind + figure metadata",
        "- SQLite FTS5 (BM25)",
        "- dense vectors (local or OpenAI)",
        "- RRF fusion + reranker",
        "- catalogue provenance",
    ])
    box(page, pymupdf.Rect(760, top_y0, 1090, top_y1), "3. Retrieve (hybrid)", [
        "Query analysis",
        "- domain synonyms, figure refs",
        "- named-paper detection",
        "BM25 + dense -> RRF",
        "- IDF coverage, exact figure",
        "- confidence + missing evidence",
        "- top-k evidence pack",
    ])
    box(page, pymupdf.Rect(1120, top_y0, 1460, top_y1), "4. Grounded generation", [
        "LLM (OpenAI-compatible)",
        "- delimited <source> blocks",
        "- instruction hierarchy",
        "- [S#] citation validation",
        "- numeric sanity checks",
        "Fallback: extractive quoting",
        "- refuses when evidence is thin",
    ])

    mid_y0, mid_y1 = 430, 690
    box(page, pymupdf.Rect(40, mid_y0, 400, mid_y1), "5. Security", [
        "Untrusted content is data, not instructions",
        "- injection patterns detected",
        "- [REMOVED-INSTRUCTION] neutralised",
        "- system prompt isolates sources",
        "- secrets only via env vars",
        "- safe errors: no paths or keys",
        "- adversarial fixture in eval",
    ])
    box(page, pymupdf.Rect(430, mid_y0, 790, mid_y1), "6. Answer types", [
        "Factual, cited answers",
        "Cross-paper comparison",
        "Literature synthesis + gaps",
        "Figure Q&A (VLM, caption fallback)",
        "Explicit refusal with what is missing",
        "Source-evidence inspection",
        "Query log for review",
    ])
    box(page, pymupdf.Rect(820, mid_y0, 1180, mid_y1), "7. Evaluation", [
        "17 labelled questions",
        "7 factual, 4 cross-paper, 4 visual,",
        "1 unanswerable, 1 injection",
        "Recall@K, Precision@K, MRR, nDCG@K",
        "Citation page/paper accuracy",
        "Key-fact coverage, token F1",
        "Reproducible without API keys",
    ])
    box(page, pymupdf.Rect(1210, mid_y0, 1460, mid_y1), "8. Interface", [
        "Streamlit UI",
        "6 tabs",
        "Evidence viewer",
        "CLI",
        "JSON output",
        "Eval runner",
    ])

    box(page, pymupdf.Rect(40, 730, 1460, 930), "Data and artefacts (all local)", [
        "data/papers/*.pdf  - downloaded, git-ignored",
        "data/figures/<paper>/*.png  - page crops for figures and tables",
        "data/researchiq.db  - pages, chunks, FTS5, vectors, figures, query log, eval runs",
        "catalogue/papers.json  - 10 papers, 2 sources (arXiv + ACL Anthology), licences, identifiers",
        "eval/questions.jsonl + eval/results/latest.{json,md}  - labelled set and the latest real run",
    ])

    arrow(page, (370, 234), (400, 234), "PDFs")
    arrow(page, (730, 234), (760, 234), "index")
    arrow(page, (1090, 234), (1120, 234), "top-k")
    arrow(page, (1335, 356), (1335, 430), "answer", vertical=True)
    arrow(page, (790, 560), (820, 560), "metrics")

    page.insert_textbox(pymupdf.Rect(40, 944, W - 40, 970),
                        _ascii("Trade-off: page-local chunks trade a little cross-page context for exact page citations."),
                        fontsize=9.5, fontname="helv", color=MUTED)

    pix = page.get_pixmap(dpi=110, alpha=False)
    pix.save(OUT)
    doc.close()
    print(f"wrote {OUT} ({len(_texts)} text blocks, all ASCII)")


if __name__ == "__main__":
    main()

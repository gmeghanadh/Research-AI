"""Render docs/architecture.png with PyMuPDF (no extra dependencies).

Keeps the architecture diagram in the repository as a reviewable artifact
instead of a binary someone has to trust.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "architecture.png"

W, H = 1500, 1000
INK = (0.12, 0.14, 0.18)
MUTED = (0.42, 0.45, 0.52)
ACCENT = (0.15, 0.38, 0.68)


def box(page, rect, title, lines, fill=(0.95, 0.96, 0.98), border=ACCENT):
    page.draw_rect(rect, color=border, fill=fill, width=1.4)
    x0, y0, x1, y1 = rect
    page.insert_textbox(pymupdf.Rect(x0 + 12, y0 + 8, x1 - 12, y0 + 34), title,
                        fontsize=15, fontname="hebo", color=ACCENT)
    page.insert_textbox(pymupdf.Rect(x0 + 12, y0 + 36, x1 - 12, y1 - 8),
                        "\n".join(lines), fontsize=10.5, fontname="helv", color=INK, lineheight=1.35)


def arrow(page, start, end, label="", dashed=False):
    page.draw_line(start, end, color=MUTED, width=1.6, dashes="[4 3]" if dashed else None)
    # Arrow head (PyMuPDF's draw_line has no lineEnd argument).
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    ux, uy = dx / length, dy / length
    size = 9
    left = (end[0] - ux * size - uy * size * 0.55, end[1] - uy * size + ux * size * 0.55)
    right = (end[0] - ux * size + uy * size * 0.55, end[1] - uy * size - ux * size * 0.55)
    page.draw_line(end, left, color=MUTED, width=1.6)
    page.draw_line(end, right, color=MUTED, width=1.6)
    if label:
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        page.insert_textbox(pymupdf.Rect(mx - 90, my - 26, mx + 90, my - 6), label,
                            fontsize=9, fontname="helv", color=MUTED, align=1)


def main() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=W, height=H)
    page.draw_rect(pymupdf.Rect(0, 0, W, H), color=None, fill=(1, 1, 1))

    page.insert_textbox(pymupdf.Rect(40, 26, W - 40, 64),
                        "ResearchIQ — multimodal RAG over 10 research papers",
                        fontsize=22, fontname="hebo", color=INK)
    page.insert_textbox(pymupdf.Rect(40, 64, W - 40, 92),
                        "Every answer is grounded in retrieved, page-anchored evidence with validated citations.",
                        fontsize=11, fontname="helv", color=MUTED)

    box(page, pymupdf.Rect(40, 120, 330, 330), "1. Ingest & parse",
        ["PyMuPDF block model", "• reading-order fix for 2 columns",
         "• running header/footer removal", "• section headings", "• figure/table captions",
         "• page crops (vector + raster)", "• scanned-page flag + optional OCR",
         "• upload validation (magic bytes, size, pages)"])
    box(page, pymupdf.Rect(380, 120, 700, 330), "2. Chunk & index",
        ["Page-anchored chunks (~220 words)", "• 40-word overlap, never cross-page",
         "• section + kind + figure metadata", "• SQLite FTS5 (BM25)",
         "• dense vectors (model2vec / OpenAI)", "• RRF fusion + explainable rerank",
         "• catalogue provenance + licences"])
    box(page, pymupdf.Rect(750, 120, 1070, 330), "3. Retrieve (hybrid)",
        ["Query analysis", "• domain synonyms, figure refs", "• named-paper detection",
         "BM25 ⊕ dense → RRF", "• IDF-weighted coverage", "• exact-figure guarantee",
         "• confidence + missing-evidence test"])
    box(page, pymupdf.Rect(1120, 120, 1460, 330), "4. Grounded generation",
        ["LLM (any OpenAI-compatible)", "• delimited <source> blocks",
         "• instruction hierarchy", "• [S#] citation validation",
         "• numeric sanity check", "Fallback: extractive quoting",
         "• refuses when evidence is thin"])

    box(page, pymupdf.Rect(40, 420, 420, 640), "5. Security",
        ["Untrusted content is data, never instructions",
         "• injection patterns detected", "• [REMOVED-INSTRUCTION] neutralisation",
         "• system prompt isolates retrieved text", "• secrets only via env vars",
         "• safe errors: no paths, keys or traces", "• adversarial fixture in eval"])
    box(page, pymupdf.Rect(470, 420, 880, 640), "6. Answer types",
        ["Factual, cited answers", "Cross-paper comparison table",
         "Literature synthesis + AI-generated gaps", "Figure Q&A (VLM, caption/OCR fallback)",
         "Explicit refusal with what is missing", "Source-evidence inspection in the UI"])
    box(page, pymupdf.Rect(930, 420, 1300, 640), "7. Evaluation",
        ["17 labelled questions (17 = 7 factual +",
         "4 cross-paper + 4 visual + 1 refusal + 1 injection)",
         "Recall@K · Precision@K · MRR · nDCG@K", "Citation page/paper accuracy",
         "Key-fact coverage · Token F1", "Failure cases + documented limitations",
         "Reproducible without API keys"])

    box(page, pymupdf.Rect(1340, 420, 1460, 640), "8. UI",
        ["Streamlit", "6 tabs", "evidence view"])

    box(page, pymupdf.Rect(40, 720, 1460, 940), "Data & artefacts (all local)",
        ["data/papers/*.pdf  — downloaded, git-ignored", "data/figures/<paper>/*.png  — page crops for figures and tables",
         "data/researchiq.db  — pages, chunks, FTS5, vectors, figures, query log, eval runs",
         "catalogue/papers.json  — 10 papers, 2 sources (arXiv + ACL Anthology), licences, identifiers",
         "eval/questions.jsonl + eval/results/latest.{json,md}  — the labelled set and the latest real run"])

    arrow(page, (330, 225), (380, 225), "PDFs")
    arrow(page, (700, 225), (750, 225), "index")
    arrow(page, (1070, 225), (1120, 225), "top-k")
    arrow(page, (1250, 330), (1250, 420), "answer")
    arrow(page, (930, 530), (1300, 530), "")
    arrow(page, (880, 530), (930, 530), "metrics")

    page.insert_textbox(pymupdf.Rect(40, 950, W - 40, 980),
                        "Trade-off: page-local chunking trades a little cross-page context for exact page citations — "
                        "the citation accuracy the brief asks for.",
                        fontsize=10, fontname="helv", color=MUTED)

    pix = page.get_pixmap(dpi=110, alpha=False)
    pix.save(OUT)
    doc.close()
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

from __future__ import annotations

from researchiq.chunking import chunk_document
from researchiq.parsing import parse_pdf


def test_parse_extracts_title_sections_and_figures(pdf, settings):
    doc = parse_pdf(pdf, figures_dir=settings.figures_dir, paper_id="test")
    assert "Test Paper" in doc.title
    assert doc.n_pages == 3
    sections = {b.section for page in doc.pages for b in page.blocks if b.section}
    assert any("Method" in s for s in sections)
    labels = {f["label"] for f in doc.figures}
    assert "Figure 1" in labels
    assert "Table 1" in labels


def test_figure_has_crop_and_caption(pdf, settings):
    doc = parse_pdf(pdf, figures_dir=settings.figures_dir, paper_id="test")
    fig = next(f for f in doc.figures if f["label"] == "Figure 1")
    assert fig["caption"].startswith("Figure 1:")
    assert fig["page_no"] == 2
    assert fig["image_path"] is not None
    assert fig["image_source"] in {"page_region", "embedded"}


def test_chunks_are_page_anchored_and_include_figures(pdf, settings):
    doc = parse_pdf(pdf, figures_dir=settings.figures_dir, paper_id="test")
    chunks = chunk_document(doc, "test", "A Test Paper")
    assert chunks
    assert {c.page_no for c in chunks} <= {1, 2, 3}
    figures = [c for c in chunks if c.figure_id]
    assert figures, "figure chunk must exist for visual retrieval"
    assert {c.figure_label for c in figures} >= {"Figure 1"}
    assert all(c.n_words > 0 for c in chunks)
    # Chunks never span pages: citation page is exact.
    for c in chunks:
        assert c.page_no >= 1


def test_no_reference_chunks(tmp_path, settings):
    from tests.conftest import make_pdf
    from researchiq.parsing import parse_pdf as parse

    path = make_pdf(tmp_path / "p.pdf", body="Body text about retrieval. " * 20)
    import pymupdf

    doc = pymupdf.open(path)
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(60, 60, 540, 85), "References", fontsize=13, fontname="hebo")
    page.insert_textbox(pymupdf.Rect(60, 90, 540, 300),
                        "[1] A. Author. A cited paper. In Proceedings, 2024.\n" * 8, fontsize=9)
    doc.saveIncr()
    doc.close()

    parsed = parse(path, paper_id="p")
    chunks = chunk_document(parsed, "p", "P")
    assert not any("A cited paper" in c.text for c in chunks)

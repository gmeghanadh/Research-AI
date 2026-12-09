"""Shared fixtures: a synthetic, self-contained PDF so tests need no network."""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from researchiq.config import Settings  # noqa: E402
from researchiq.embeddings import HashingEmbedder  # noqa: E402


def make_pdf(path: Path, *, title: str = "A Test Paper on Hybrid Retrieval",
             abstract: str = "We study hybrid retrieval for retrieval-augmented generation.",
             body: str = "Hybrid retrieval combines lexical BM25 with dense vectors.",
             caption: str = "Figure 1: Architecture of the test system with a retriever and a reader.",
             table_caption: str = "Table 1: Results on the synthetic benchmark.") -> Path:
    """Create a 3-page PDF that looks like a miniature research paper."""
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_textbox(pymupdf.Rect(60, 60, 540, 120), title, fontsize=18, fontname="helv")
    p1.insert_textbox(pymupdf.Rect(60, 130, 540, 160), "Ada Lovelace, Alan Turing", fontsize=10)
    p1.insert_textbox(pymupdf.Rect(60, 180, 540, 230), "Abstract", fontsize=12, fontname="hebo")
    p1.insert_textbox(pymupdf.Rect(60, 235, 540, 340), abstract, fontsize=10)

    p2 = doc.new_page()
    p2.insert_textbox(pymupdf.Rect(60, 60, 540, 85), "3 Method", fontsize=13, fontname="hebo")
    p2.insert_textbox(pymupdf.Rect(60, 90, 540, 220), body, fontsize=10)
    # A drawn "diagram" above the caption (vector figure, as in real papers).
    p2.draw_rect(pymupdf.Rect(90, 300, 480, 430), color=(0, 0, 0), width=1)
    p2.draw_line(pymupdf.Point(120, 365), pymupdf.Point(450, 365), color=(0, 0, 0), width=1)
    p2.insert_textbox(pymupdf.Rect(60, 440, 540, 500), caption, fontsize=9)

    p3 = doc.new_page()
    p3.insert_textbox(pymupdf.Rect(60, 60, 540, 85), "4 Results", fontsize=13, fontname="hebo")
    p3.insert_textbox(pymupdf.Rect(60, 90, 540, 240),
                      "Our method reaches 62.4 percent accuracy on the synthetic benchmark. "
                      "The ablation without reranking drops to 55.1 percent.", fontsize=10)
    p3.insert_textbox(pymupdf.Rect(60, 260, 540, 380), "Method | Accuracy\nHybrid | 62.4\nDense | 55.1",
                      fontsize=9)
    p3.insert_textbox(pymupdf.Rect(60, 400, 540, 440), table_caption, fontsize=9)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    data = tmp_path / "data"
    (data / "papers").mkdir(parents=True)
    return Settings(
        root=tmp_path,
        data_dir=data,
        papers_dir=data / "papers",
        figures_dir=data / "figures",
        db_path=data / "test.db",
        llm_base_url="http://127.0.0.1:9/v1",
        llm_api_key="",
        llm_model="",
        llm_timeout=2,
        llm_retries=0,
        llm_temperature=0.0,
        vlm_model="",
        embedding_provider="hashing",
        embedding_model="",
        top_k=5,
        candidates=20,
        min_confidence=0.18,
        max_upload_mb=5,
        max_pdf_pages=20,
    )


@pytest.fixture()
def pdf(tmp_path: Path) -> Path:
    return make_pdf(tmp_path / "test_paper.pdf")


@pytest.fixture()
def embedder() -> HashingEmbedder:
    return HashingEmbedder()

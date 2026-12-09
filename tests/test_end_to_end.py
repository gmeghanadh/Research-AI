from __future__ import annotations

from pathlib import Path

from researchiq.service import ResearchIQ
from tests.conftest import make_pdf


def _entry(pid: str, title: str) -> dict:
    return {
        "paper_id": pid, "title": title, "authors": ["Test Author"], "year": 2026,
        "venue": "Test venue", "source_website": "arXiv", "source_url": "https://example.org",
        "identifier": f"arXiv:{pid}", "license": "CC BY 4.0", "filename": f"{pid}.pdf",
    }


def test_end_to_end_ingest_ask_compare(tmp_path, settings):
    paths = []
    specs = [
        ("p1", "Hybrid Retrieval for RAG",
         "We study hybrid retrieval for retrieval-augmented generation.",
         "Hybrid retrieval fuses lexical and dense search. Our hybrid system reaches 62.4 percent accuracy."),
        ("p2", "Compression for RAG",
         "We study context compression for retrieval-augmented generation.",
         "Compression and reranking reduce context tokens. Compression reduces tokens by 75 percent."),
    ]
    for pid, title, abstract, body in specs:
        p = make_pdf(tmp_path / f"{pid}.pdf", title=title, abstract=abstract, body=body,
                     caption=f"Figure 1: Architecture of {title}.")
        paths.append((pid, title, p))

    iq = ResearchIQ(settings=settings)
    for pid, title, path in paths:
        report = iq.ingest(path, _entry(pid, title))
        assert report.chunks > 0
        assert report.figures >= 1

    assert iq.stats()["papers"] == 2

    answer = iq.ask("What accuracy does the hybrid system reach?", mode="extractive")
    assert not answer.refused
    assert "62.4" in answer.text
    assert answer.citations
    assert answer.citations[0].page >= 1

    refusal = iq.ask("What is the carbon footprint of the training run?", mode="extractive")
    assert refusal.refused

    comparison = iq.compare(["p1", "p2"])
    assert len(comparison.rows) >= 3
    assert set(comparison.paper_ids) == {"p1", "p2"}
    assert comparison.mode in {"extractive", "llm"}

    figure = iq.ask_figure("p1", "Figure 1", "What does this figure show?")
    assert figure.figure.label == "Figure 1"
    assert figure.answer

    # Re-ingestion is idempotent.
    iq.ingest(paths[0][2], _entry("p1", paths[0][1]))
    assert iq.stats()["papers"] == 2
    iq.close()

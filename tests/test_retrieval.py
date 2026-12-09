from __future__ import annotations

from datetime import datetime, timezone

from researchiq.answering import Answerer
from researchiq.db import Database
from researchiq.embeddings import serialize
from researchiq.retrieval import Retriever
from researchiq.schema import Chunk, Paper


def _seed(db: Database, embedder, rows):
    for paper_id, title, chunks in rows:
        db.upsert_paper(Paper(
            paper_id=paper_id, title=title, authors=["A. Author"], year=2026,
            venue="Test", source_website="arXiv", source_url="https://example.org",
            identifier=paper_id, filename=f"{paper_id}.pdf", license="CC BY 4.0",
            sha256="x", n_pages=2, added_at=datetime.now(timezone.utc).isoformat(),
        ))
        chunks = [
            Chunk(chunk_id=f"{paper_id}:{i}", paper_id=paper_id, page_no=i + 1,
                  section=section, kind=kind, ord=i, text=text, n_words=len(text.split()),
                  figure_id=None, content_hash=str(i), paper_title=title)
            for i, (text, section, kind) in enumerate(chunks)
        ]
        db.add_chunks(chunks)
        vecs = embedder.encode([c.text for c in chunks])
        with db.tx() as conn:
            conn.executemany("INSERT INTO embeddings (chunk_id,dim,vec) VALUES (?,?,?)",
                             [(c.chunk_id, embedder.dim, serialize(vecs[i])) for i, c in enumerate(chunks)])


def test_hybrid_search_returns_relevant_chunk(settings, embedder):
    db = Database(settings.db_path)
    _seed(db, embedder, [
        ("p1", "Balancing the Blend: Hybrid Search", [
            ("Hybrid search fuses lexical BM25 and dense vector retrieval with reciprocal rank fusion.", "3 Method", "text"),
            ("The appendix lists dataset licences and download dates.", "Appendix", "text"),
        ]),
        ("p2", "Unrelated Paper on Vision", [
            ("Convolutional networks classify images of animals.", "2 Method", "text"),
        ]),
    ])
    retriever = Retriever(db, settings, embedder)
    hits = retriever.search("how does hybrid search fuse lexical and dense retrieval?", k=3)
    assert hits
    assert hits[0].chunk.paper_id == "p1"
    assert "reciprocal rank fusion" in hits[0].chunk.text.lower()
    assert retriever.last_confidence > 0.2


def test_filters_and_named_paper_restriction(settings, embedder):
    db = Database(settings.db_path)
    _seed(db, embedder, [
        ("p1", "Balancing the Blend: Hybrid Search", [
            ("Hybrid search combines lexical and dense retrieval.", "3 Method", "text")]),
        ("p2", "A Different Paper on Hybrid Search", [
            ("Hybrid search is also discussed here with different trade-offs.", "3 Method", "text")]),
    ])
    retriever = Retriever(db, settings, embedder)
    hits = retriever.search("hybrid search", k=5)
    assert {h.chunk.paper_id for h in hits} == {"p1", "p2"}

    hits = retriever.search("hybrid search", k=5, paper_ids=["p2"])
    assert all(h.chunk.paper_id == "p2" for h in hits)

    # A distinctive title token acts as a hard paper filter.
    hits = retriever.search("What does the Blend paper say about hybrid search?", k=5)
    assert all(h.chunk.paper_id == "p1" for h in hits)


def test_extractive_answer_has_valid_citations(settings, embedder):
    db = Database(settings.db_path)
    _seed(db, embedder, [
        ("p1", "A Test Paper", [
            ("Our method reaches 62.4 percent accuracy on the synthetic benchmark.", "4 Results", "text")]),
    ])
    retriever = Retriever(db, settings, embedder)
    answerer = Answerer(db, settings, retriever)
    answer = answerer.ask("What accuracy does the method reach?", mode="extractive")
    assert not answer.refused
    assert "62.4" in answer.text
    assert answer.citations
    assert all(c.paper_id == "p1" for c in answer.citations)
    assert "[S1]" in answer.text


def test_refuses_when_evidence_is_missing(settings, embedder):
    db = Database(settings.db_path)
    _seed(db, embedder, [
        ("p1", "A Test Paper", [("Documents are chunked by page for exact citations.", "3 Method", "text")]),
    ])
    retriever = Retriever(db, settings, embedder)
    answerer = Answerer(db, settings, retriever)
    answer = answerer.ask("What is the carbon footprint of training?", mode="extractive")
    assert answer.refused
    assert "does not contain enough evidence" in answer.text.lower()


def test_citation_validator_drops_unknown_sources(settings, embedder):
    db = Database(settings.db_path)
    _seed(db, embedder, [("p1", "A Test Paper", [("A grounded sentence about retrieval.", "1 Intro", "text")])])
    retriever = Retriever(db, settings, embedder)
    answerer = Answerer(db, settings, retriever)
    chunk = db.chunks("p1")[0]
    sources = [{"id": "S1", "chunk": chunk, "score": 1.0}]
    text, citations, warnings = answerer._validate_citations("A claim [S1] and a fake claim [S9].", sources)
    assert "[S9]" not in text
    assert [c.source_id for c in citations] == ["S1"]
    assert any("did not match" in w for w in warnings)

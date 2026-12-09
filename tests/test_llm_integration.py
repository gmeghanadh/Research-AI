"""End-to-end LLM path: grounded answering, citation validation, and graceful fallback."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from researchiq.answering import Answerer
from researchiq.db import Database
from researchiq.embeddings import HashingEmbedder, serialize
from researchiq.retrieval import Retriever
from researchiq.schema import Chunk, Paper


class _Handler(BaseHTTPRequestHandler):
    fail = False
    reply = "The hybrid system reaches 62.4 percent accuracy [S1]."

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        if type(self).fail:
            self.send_response(503)
            self.end_headers()
            return
        body = json.dumps({"choices": [{"message": {"content": type(self).reply}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture()
def server():
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    _Handler.fail = False
    _Handler.reply = "The hybrid system reaches 62.4 percent accuracy [S1]."
    yield httpd.server_address[1]
    httpd.shutdown()


def _db(tmp_path, settings, embedder):
    db = Database(tmp_path / "llm.db")
    db.upsert_paper(Paper(
        paper_id="p1", title="Hybrid Retrieval for RAG", authors=["A. Author"], year=2026,
        venue="Test", source_website="arXiv", source_url="https://example.org",
        identifier="p1", filename="p1.pdf", license="CC BY 4.0", sha256="x",
        n_pages=1, added_at=datetime.now(timezone.utc).isoformat(),
    ))
    chunk = Chunk(chunk_id="p1:c1", paper_id="p1", page_no=3, section="4 Results",
                  kind="text", ord=1,
                  text="Our hybrid system reaches 62.4 percent accuracy on the synthetic benchmark.",
                  n_words=12, figure_id=None, content_hash="h", paper_title="Hybrid Retrieval for RAG")
    db.add_chunks([chunk])
    vec = embedder.encode([chunk.text])
    with db.tx() as conn:
        conn.execute("INSERT INTO embeddings (chunk_id,dim,vec) VALUES (?,?,?)",
                     (chunk.chunk_id, embedder.dim, serialize(vec[0])))
    return db


def test_llm_answer_is_grounded_and_cited(tmp_path, settings, server):
    from researchiq.config import Settings

    cfg = Settings(**{**settings.__dict__,
                      "llm_base_url": f"http://127.0.0.1:{server}/v1",
                      "llm_api_key": "test-key", "llm_model": "mock"})
    embedder = HashingEmbedder()
    db = _db(tmp_path, cfg, embedder)
    answerer = Answerer(db, cfg, Retriever(db, cfg, embedder))
    answer = answerer.ask("What accuracy does the hybrid system reach?", mode="llm")
    assert answer.mode == "llm"
    assert "62.4" in answer.text
    assert [c.source_id for c in answer.citations] == ["S1"]
    assert answer.citations[0].page == 3


def test_provider_failure_falls_back_to_extractive(tmp_path, settings, server):
    from researchiq.config import Settings

    cfg = Settings(**{**settings.__dict__,
                      "llm_base_url": f"http://127.0.0.1:{server}/v1",
                      "llm_api_key": "test-key", "llm_model": "mock"})
    embedder = HashingEmbedder()
    db = _db(tmp_path, cfg, embedder)
    answerer = Answerer(db, cfg, Retriever(db, cfg, embedder))
    _Handler.fail = True
    answer = answerer.ask("What accuracy does the hybrid system reach?", mode="auto")
    assert answer.mode == "extractive"
    assert "62.4" in answer.text
    assert any("unavailable" in w for w in answer.warnings)


def test_unknown_citation_is_removed(tmp_path, settings, server):
    from researchiq.config import Settings

    cfg = Settings(**{**settings.__dict__,
                      "llm_base_url": f"http://127.0.0.1:{server}/v1",
                      "llm_api_key": "test-key", "llm_model": "mock"})
    embedder = HashingEmbedder()
    db = _db(tmp_path, cfg, embedder)
    answerer = Answerer(db, cfg, Retriever(db, cfg, embedder))
    _Handler.reply = "The system reaches 62.4 percent [S1] and 99 percent [S7]."
    answer = answerer.ask("What accuracy does the hybrid system reach?", mode="llm")
    assert "[S7]" not in answer.text
    assert any("did not match" in w for w in answer.warnings)

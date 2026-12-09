from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from researchiq.config import Settings
from researchiq.llm import LLMClient, LLMError, parse_json_object


class _Handler(BaseHTTPRequestHandler):
    fail = False
    last_payload = {}

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        type(self).last_payload = payload
        if type(self).fail:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b'{"error":"boom"}')
            return
        body = json.dumps({
            "choices": [{"message": {"content": "Grounded answer [S1]"}}],
        }).encode()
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
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    _Handler.fail = False
    yield httpd.server_address[1]
    httpd.shutdown()


def _settings(port: int, retries: int = 0) -> Settings:
    return Settings(
        root=".", data_dir=".", papers_dir=".", figures_dir=".", db_path="test.db",
        llm_base_url=f"http://127.0.0.1:{port}/v1", llm_api_key="test-key", llm_model="mock",
        llm_timeout=5, llm_retries=retries, llm_temperature=0.0, vlm_model="mock-vision",
        embedding_provider="hashing", embedding_model="", top_k=5, candidates=20,
        min_confidence=0.18, max_upload_mb=5, max_pdf_pages=20,
    )


def test_chat_parses_openai_response(server):
    client = LLMClient(_settings(server))
    out = client.chat([{"role": "user", "content": "hi"}])
    assert out == "Grounded answer [S1]"
    assert _Handler.last_payload["model"] == "mock"


def test_provider_error_raises_sanitised_llm_error(server):
    _Handler.fail = True
    client = LLMClient(_settings(server))
    with pytest.raises(LLMError) as exc:
        client.chat([{"role": "user", "content": "hi"}])
    assert "test-key" not in str(exc.value)


def test_vision_sends_image_parts(server, tmp_path):
    img = tmp_path / "fig.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
    client = LLMClient(_settings(server))
    out = client.vision("describe", img)
    assert "Grounded answer" in out
    content = _Handler.last_payload["messages"][1]["content"]
    assert any(part.get("type") == "image_url" for part in content)


def test_malformed_response_raises(server):
    class Bad(_Handler):
        def do_POST(self):  # noqa: N802
            body = b'{"unexpected": true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = HTTPServer(("127.0.0.1", 0), Bad)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        client = LLMClient(_settings(httpd.server_address[1]))
        with pytest.raises(LLMError):
            client.chat([{"role": "user", "content": "hi"}])
    finally:
        httpd.shutdown()


def test_parse_json_object_handles_fences():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('noise {"b": 2} tail') == {"b": 2}
    assert parse_json_object("not json") == {}

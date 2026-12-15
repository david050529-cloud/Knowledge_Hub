from __future__ import annotations

import dataclasses
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from conftest import write_config

from kh.config import load_settings
from kh.embeddings import EmbeddingClient
from kh.llm import LLMClient


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        server = self.server
        server.paths.append(self.path)
        if self.path.endswith("/chat/completions"):
            server.chat_payloads.append(payload)
            if not server.chat_replies:
                content = '{"ok": true}'
            else:
                content = server.chat_replies.pop(0)
            response = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": payload.get("model", "test"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        elif self.path.endswith("/embeddings"):
            inputs = payload.get("input")
            inputs = [inputs] if isinstance(inputs, str) else list(inputs)
            response = {
                "object": "list",
                "data": [
                    {
                        "object": "embedding",
                        "index": index,
                        "embedding": [float(index + 1), 1.0, 0.0, 0.0],
                    }
                    for index in range(len(inputs))
                ],
                "model": payload.get("model", "test"),
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


@pytest.fixture
def mock_openai_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.paths = []
    server.chat_payloads = []
    server.chat_replies = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_openai_compatible_chat_and_embeddings(tmp_path: Path, mock_openai_server):
    server, base_url = mock_openai_server
    server.chat_replies = ['{"ok": true}']
    config = write_config(
        tmp_path,
        provider="openai",
        embedding_provider="openai",
        llm_base_url=base_url,
        embedding_base_url=base_url,
    )
    settings = load_settings(config, cwd=tmp_path)
    client = LLMClient(settings)
    messages = [{"role": "user", "content": "test"}]
    assert client.chat_json(messages) == {"ok": True}
    assert server.paths[-1] == "/v1/chat/completions"
    assert server.chat_payloads[-1]["model"] == "test-model"

    embeddings = EmbeddingClient(settings).embed(["first", "second"])
    assert len(embeddings) == 2
    assert embeddings[0].shape == (4,)
    assert server.paths[-1] == "/v1/embeddings"


def test_chat_json_retries_invalid_content(tmp_path: Path, mock_openai_server):
    server, base_url = mock_openai_server
    server.chat_replies = ["this is not json", '{"ok": true}']
    config = write_config(
        tmp_path,
        provider="openai",
        embedding_provider="hashing",
        llm_base_url=base_url,
    )
    settings = load_settings(config, cwd=tmp_path)
    settings = dataclasses.replace(
        settings,
        llm=dataclasses.replace(settings.llm, json_retries=1),
    )
    assert LLMClient(settings).chat_json([{"role": "user", "content": "test"}]) == {"ok": True}
    assert len(server.chat_payloads) == 2

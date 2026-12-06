"""A mock OpenAI-compatible endpoint for SparkModelBench lane tests.

Stdlib only, loopback only, and it fabricates nothing that looks like a measurement:
every number it returns is a fixed placeholder, so a file produced against it can only
ever be a test artifact. Never submit or publish anything from this server.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

# Fixed placeholders. Not measurements.
PLACEHOLDER_DECODE_TOKENS_S = 42.0
PLACEHOLDER_PREFILL_TTFT_S = 0.05


class _Handler(BaseHTTPRequestHandler):
    server_version = "bitwidth-mock/1"

    def log_message(self, *args: Any) -> None:  # silence stderr
        pass

    def _json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _sse(self, events: list[dict[str, Any]]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for e in events:
            self.wfile.write(b"data: " + json.dumps(e).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def _body(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/health"):
            return self._json(200, {"ok": True})
        if self.path.startswith("/v1/models"):
            return self._json(200, {"object": "list",
                                    "data": [{"id": "mock-model", "owned_by": "bitwidth-mock"}]})
        return self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        body = self._body()
        if self.path.startswith("/tokenize"):
            prompt = body.get("prompt") or ""
            n = max(1, len(prompt.split()))
            return self._json(200, {"tokens": list(range(1, n + 1)), "count": n})
        if self.path.startswith("/v1/completions"):
            prompt = body.get("prompt")
            if isinstance(prompt, list):
                n_in = len(prompt)
            else:
                n_in = max(1, len(str(prompt or "").split()))
            n_out = int(body.get("max_tokens") or 8)
            if body.get("stream"):
                events = [{"choices": [{"index": 0, "text": "tok ", "finish_reason": None}]}
                          for _ in range(min(n_out, 4))]
                events.append({"choices": [{"index": 0, "text": "", "finish_reason": "length"}],
                               "usage": {"prompt_tokens": n_in, "completion_tokens": n_out,
                                         "prompt_tokens_details": {"cached_tokens": 0}}})
                return self._sse(events)
            return self._json(200, {"choices": [{"index": 0, "text": "x" * 16, "finish_reason": "length"}],
                                    "usage": {"prompt_tokens": n_in, "completion_tokens": n_out}})
        if self.path.startswith("/v1/chat/completions"):
            msgs = body.get("messages") or []
            content = " ".join(str(m.get("content") or "") for m in msgs)
            n_in = max(1, len(content.split()))
            n_out = int(body.get("max_tokens") or 16)
            if body.get("stream"):
                events = [{"choices": [{"index": 0, "delta": {"content": "answer "},
                                        "finish_reason": None}]} for _ in range(min(n_out, 4))]
                events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                               "usage": {"prompt_tokens": n_in, "completion_tokens": n_out,
                                         "prompt_tokens_details": {"cached_tokens": 0}}})
                return self._sse(events)
            return self._json(200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": "42"},
                                                 "finish_reason": "length"}],
                                    "usage": {"prompt_tokens": n_in, "completion_tokens": n_out}})
        return self._json(404, {"error": "not found"})


class MockEndpoint:
    """Context manager: starts the server on loopback and exposes its root URL."""

    def __init__(self) -> None:
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.started = time.time()

    def __enter__(self) -> "MockEndpoint":
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.httpd.shutdown()
        self.thread.join(timeout=5)
        self.httpd.server_close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"


MOCK_APPLIANCE = {
    "hardware": "mock (test fixture, not a machine)",
    "topology": "TP=1 mock",
    "negotiated_link_speed": "not applicable",
    "model": "bitwidth-lab/mock-model",
    "model_revision": "0" * 40,
    "quantisation": "mock",
    "kv_cache_dtype": "mock",
    "serving_engine": "mock-endpoint/1.0",
    "serving_image": "sha256:" + "0" * 64,
    "drafter": "none",
    "context_limit": 1048576,
    "scheduler": "mock, max-num-seqs 4",
    "competing_traffic": "none",
}

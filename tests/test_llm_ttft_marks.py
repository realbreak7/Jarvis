"""Client-side LLM TTFT mark instrumentation (reasoning vs content)."""

from __future__ import annotations

import asyncio
import json
import unittest

from inference_backend import ChatRequest, ChatStreamState, InferenceConfig
from openai_compat_backend import OpenAICompatBackend


def _sse(obj) -> bytes:
    if obj == "[DONE]":
        return b"data: [DONE]\n\n"
    return f"data: {json.dumps(obj)}\n\n".encode()


def _delta(**fields) -> dict:
    return {"choices": [{"delta": fields}]}


class _StreamResponse:
    def __init__(self, chunks: list[bytes], status_code: int = 200):
        self._chunks = chunks
        self.status_code = status_code
        self.is_error = status_code >= 400

    async def aiter_bytes(self):
        for chunk in self._chunks:
            yield chunk

    async def aread(self) -> bytes:
        return b""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _FakeHTTP:
    def __init__(self, stream_chunks: list[bytes] | None = None):
        self.stream_chunks = stream_chunks or []
        self.captured: dict = {}

    def stream(self, method: str, path: str, **kwargs):
        self.captured = {"method": method, "path": path, **kwargs}
        return _StreamResponse(self.stream_chunks)


class LlmTtftMarksTests(unittest.IsolatedAsyncioTestCase):
    def _backend(self, http: _FakeHTTP) -> OpenAICompatBackend:
        backend = OpenAICompatBackend(InferenceConfig(base_url="http://test/v1", model="8.9GB"))
        backend.http = http  # type: ignore[assignment]
        backend._ready = True
        return backend

    async def test_distinguishes_reasoning_and_content_marks(self) -> None:
        noted: list[str] = []
        chunks = [
            _sse(_delta(reasoning_content="denk")),
            _sse(_delta(reasoning_content="en ")),
            _sse(_delta(content="Hallo")),
            _sse(
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 3,
                        "jarvis_timing": {"prefill_ms": 412.5, "lamq_http_received": None},
                    },
                }
            ),
            _sse("[DONE]"),
        ]
        state = ChatStreamState(on_mark=noted.append)
        out = [
            c
            async for c in self._backend(_FakeHTTP(chunks)).stream_chat(
                ChatRequest(messages=[{"role": "user", "content": "x"}]),
                state=state,
            )
        ]
        self.assertEqual(out, ["Hallo"])
        self.assertIn("client_request_start", state.marks)
        self.assertIn("first_reasoning_token", state.marks)
        self.assertIn("last_reasoning_token", state.marks)
        self.assertIn("first_content_token", state.marks)
        self.assertLessEqual(
            state.marks["first_reasoning_token"], state.marks["last_reasoning_token"]
        )
        self.assertLessEqual(
            state.marks["last_reasoning_token"], state.marks["first_content_token"]
        )
        self.assertEqual(state.server_timing.get("prefill_ms"), 412.5)
        self.assertIn("first_reasoning_token", noted)
        self.assertIn("first_content_token", noted)

    async def test_payload_requests_usage_chunk(self) -> None:
        http = _FakeHTTP(stream_chunks=[_sse(_delta(content="ok")), _sse("[DONE]")])
        backend = self._backend(http)
        _ = [c async for c in backend.stream_chat(ChatRequest(messages=[]))]
        self.assertTrue(http.captured["json"]["stream_options"]["include_usage"])


if __name__ == "__main__":
    unittest.main()

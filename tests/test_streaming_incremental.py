"""Content tokens must reach the caller before the model stream finishes."""

from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace

from inference_backend import ChatRequest, InferenceConfig
from llm_service import LLMService
from openai_compat_backend import OpenAICompatBackend
from tool_registry import ToolRegistry


def _sse(payload: dict) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


def _delta(**kwargs: object) -> dict:
    return {"choices": [{"delta": kwargs}]}


class _DelayedStreamResponse:
    def __init__(self, http: "_DelayedHTTP") -> None:
        self._http = http
        self.is_error = False
        self.status_code = 200

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def aiter_bytes(self):
        self._http.seen_first.set()
        yield _sse(_delta(content="Hallo"))
        await self._http.gate.wait()
        yield _sse(_delta(content=" Welt"))
        yield _sse({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        yield b"data: [DONE]\n\n"

    async def aread(self) -> bytes:
        return b""


class _DelayedHTTP:
    def __init__(self) -> None:
        self.gate = asyncio.Event()
        self.seen_first = asyncio.Event()
        self.captured_requests: list[dict] = []

    def stream(self, method: str, path: str, **kwargs):  # noqa: ANN003
        self.captured_requests.append({"method": method, "path": path, **kwargs})
        return _DelayedStreamResponse(self)

    async def aclose(self) -> None:
        return None


class IncrementalStreamingTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_loop_forwards_chunks_before_stream_ends(self) -> None:
        http = _DelayedHTTP()
        backend = OpenAICompatBackend(InferenceConfig(base_url="http://127.0.0.1:9/v1", model="8.9GB"))
        backend.http = http  # type: ignore[assignment]
        backend._ready = True
        service = LLMService(
            memory=SimpleNamespace(  # type: ignore[arg-type]
                wait_until_ready=lambda _t: True,
                context_for=lambda _p, limit=4: "",
                remember_turn=lambda *_: None,
                shutdown=lambda: None,
                latest_chat_summary=lambda *_: None,
                chat_history=lambda *_a, **_k: [],
                chat_history_detailed=lambda *_a, **_k: [],
            ),
            backend=backend,
            tools=ToolRegistry({}),
        )

        gen = service.stream_reply("hi", web_search=False, tools=[], tool_choice=None)
        first = await gen.__anext__()
        self.assertEqual(first, "Hallo")
        self.assertTrue(http.seen_first.is_set())
        # Second token must wait on the gate — proves no full-answer buffering.
        pending = asyncio.create_task(gen.__anext__())
        await asyncio.sleep(0.05)
        self.assertFalse(pending.done())
        http.gate.set()
        second = await pending
        self.assertEqual(second, " Welt")
        rest = "".join([chunk async for chunk in gen])
        self.assertEqual(rest, "")

    async def test_openai_backend_yields_each_content_delta(self) -> None:
        chunks = [
            _sse(_delta(content="A")),
            _sse(_delta(content="B")),
            _sse({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
            b"data: [DONE]\n\n",
        ]

        class _Resp:
            is_error = False
            status_code = 200

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return False

            async def aiter_bytes(self):
                for item in chunks:
                    yield item

            async def aread(self):
                return b""

        class _HTTP:
            def stream(self, *args, **kwargs):  # noqa: ANN002, ANN003
                return _Resp()

            async def aclose(self) -> None:
                return None

        backend = OpenAICompatBackend(InferenceConfig(base_url="http://127.0.0.1:9/v1", model="8.9GB"))
        backend.http = _HTTP()  # type: ignore[assignment]
        out: list[str] = []
        async for piece in backend.stream_chat(ChatRequest(messages=[{"role": "user", "content": "x"}])):
            out.append(piece)
        self.assertEqual(out, ["A", "B"])


if __name__ == "__main__":
    unittest.main()

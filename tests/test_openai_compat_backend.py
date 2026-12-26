"""Mocked LookAtMyQuant / OpenAI-compatible backend tests."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
import unittest

from inference_backend import (
    ChatRequest,
    ChatStreamState,
    InferenceConfig,
    ToolCallAccumulator,
)
from llm_service import LLMService, PRESETS
from openai_compat_backend import OpenAICompatBackend, _iter_sse_json


def _sse(payload: dict | str) -> bytes:
    if isinstance(payload, str):
        return f"data: {payload}\n\n".encode()
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


def _delta(**fields) -> dict:
    return {"choices": [{"delta": fields, "index": 0}]}


class _StreamResponse:
    def __init__(self, chunks: list[bytes], *, status_code: int = 200) -> None:
        self._chunks = chunks
        self.status_code = status_code
        self.is_error = status_code >= 400

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def aiter_bytes(self):
        for chunk in self._chunks:
            yield chunk

    async def aread(self) -> bytes:
        return b"".join(self._chunks) or b'{"error":"boom"}'


class _FakeHTTP:
    def __init__(
        self,
        *,
        models=None,
        stream_chunks=None,
        stream_sets: list[list[bytes]] | None = None,
        stream_status: int = 200,
    ) -> None:
        self.models = models if models is not None else {"data": [{"id": "8.9GB"}]}
        self.stream_chunks = stream_chunks or []
        self.stream_sets = list(stream_sets) if stream_sets is not None else None
        self.stream_status = stream_status
        self.captured: dict | None = None
        self.captured_requests: list[dict] = []
        self.gets: list[str] = []

    async def get(self, path: str, **_kwargs):
        self.gets.append(path)

        class Response:
            def __init__(self, payload):
                self._payload = payload
                self.is_error = False
                self.status_code = 200
                self.text = json.dumps(payload)

            def json(self):
                return self._payload

        return Response(self.models)

    def stream(self, method: str, path: str, **kwargs):
        self.captured = {"method": method, "path": path, **kwargs}
        self.captured_requests.append(self.captured)
        if self.stream_sets is not None:
            chunks = self.stream_sets.pop(0) if self.stream_sets else [b"data: [DONE]\n\n"]
            return _StreamResponse(chunks, status_code=self.stream_status)
        return _StreamResponse(self.stream_chunks, status_code=self.stream_status)


class OpenAICompatBackendTests(unittest.IsolatedAsyncioTestCase):
    def _backend(self, http: _FakeHTTP, **cfg: object) -> OpenAICompatBackend:
        backend = OpenAICompatBackend(
            InferenceConfig(base_url="http://127.0.0.1:8098/v1", model="8.9GB", **cfg)  # type: ignore[arg-type]
        )
        backend.http = http  # type: ignore[assignment]
        return backend

    async def test_ensure_ready_checks_models_and_rejects_missing(self) -> None:
        ok = self._backend(_FakeHTTP())
        await ok.ensure_ready()
        self.assertEqual(ok.http.gets, ["/models"])  # type: ignore[attr-defined]

        # llama-server: accept whichever id is listed after a Fast/Big switch.
        switched = self._backend(_FakeHTTP(models={"data": [{"id": "other"}]}))
        await switched.ensure_ready()
        self.assertEqual(switched.model_id, "other")

        empty = self._backend(_FakeHTTP(models={"data": []}))
        with self.assertRaisesRegex(RuntimeError, "keine Modelle"):
            await empty.ensure_ready()

    async def test_ensure_ready_retries_transient_connection_errors(self) -> None:
        import httpx

        class FlakyHTTP(_FakeHTTP):
            def __init__(self) -> None:
                super().__init__()
                self.failures = 2

            async def get(self, path: str, **kwargs):
                if self.failures > 0:
                    self.failures -= 1
                    self.gets.append(path)
                    raise httpx.ConnectError("Connection refused")
                return await super().get(path, **kwargs)

        backend = self._backend(FlakyHTTP())
        await backend.ensure_ready()
        self.assertTrue(backend._ready)
        self.assertEqual(len(backend.http.gets), 3)  # type: ignore[attr-defined]

    async def test_ensure_ready_fails_after_bounded_retries(self) -> None:
        import httpx

        class DeadHTTP(_FakeHTTP):
            async def get(self, path: str, **kwargs):
                self.gets.append(path)
                raise httpx.ConnectError("Connection refused")

        backend = self._backend(DeadHTTP())
        with self.assertRaisesRegex(RuntimeError, "nicht erreichbar"):
            await backend.ensure_ready()
        self.assertEqual(len(backend.http.gets), 5)  # type: ignore[attr-defined]
        self.assertFalse(backend._ready)

    async def test_stream_maps_reasoning_effort_and_yields_only_content(self) -> None:
        chunks = [
            _sse(_delta(reasoning_content="GEHEIM ", content="Hallo ")),
            b'data: {"choices":[{"delta":{"reasoning":"privat","content":"Welt"}}]}\n\n',
            _sse("[DONE]"),
        ]
        http = _FakeHTTP(stream_chunks=chunks)
        backend = self._backend(http)
        state = ChatStreamState()
        out = [
            piece
            async for piece in backend.stream_chat(
                ChatRequest(messages=[{"role": "user", "content": "x"}], reasoning_effort="high"),
                state=state,
            )
        ]
        self.assertEqual(out, ["Hallo ", "Welt"])
        self.assertNotIn("GEHEIM", "".join(out))
        self.assertNotIn("privat", "".join(out))
        payload = http.captured["json"]
        self.assertEqual(payload["model"], "8.9GB")
        self.assertEqual(payload.get("chat_template_kwargs"), {"enable_thinking": False})
        self.assertNotIn("reasoning_effort", payload)
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["max_tokens"], 2048)  # high effort scales completion budget
        self.assertGreater(float(payload["temperature"]), 0)
        self.assertNotIn("tool_choice", payload)
        self.assertGreater(state.reasoning_chars, 0)
        self.assertGreater(state.content_chars, 0)

    async def test_lamq_compat_still_sends_reasoning_effort(self) -> None:
        http = _FakeHTTP(stream_chunks=[_sse(_delta(content="ok")), _sse("[DONE]")])
        backend = self._backend(http, compat="lamq")
        _ = [
            c
            async for c in backend.stream_chat(
                ChatRequest(messages=[{"role": "user", "content": "x"}], reasoning_effort="high")
            )
        ]
        self.assertEqual(http.captured["json"]["reasoning_effort"], "high")

    async def test_payload_clamps_greedy_temperature(self) -> None:
        http = _FakeHTTP(stream_chunks=[_sse(_delta(content="ok")), _sse("[DONE]")])
        backend = self._backend(http)
        _ = [
            c
            async for c in backend.stream_chat(
                ChatRequest(messages=[{"role": "user", "content": "x"}], temperature=0.0)
            )
        ]
        self.assertGreater(float(http.captured["json"]["temperature"]), 0)

    async def test_payload_honors_request_max_tokens_override(self) -> None:
        http = _FakeHTTP(stream_chunks=[_sse(_delta(content="ok")), _sse("[DONE]")])
        backend = self._backend(http)
        _ = [
            c
            async for c in backend.stream_chat(
                ChatRequest(messages=[{"role": "user", "content": "x"}], max_tokens=256)
            )
        ]
        self.assertEqual(http.captured["json"]["max_tokens"], 256)

    async def test_partial_sse_chunks_and_done_termination(self) -> None:
        # Split mid-event across TCP-like fragments.
        fragments = [
            b"data: {\"choices\":[{\"delta\":{\"content\":\"A\"}}]}\n",
            b"\ndata: {\"choices\":[{\"delta\":{\"content\":\"B\"},\"finish_reason\":\"stop\"}]}\n\n",
            b"data: [DONE]\n\n",
            b"data: {\"choices\":[{\"delta\":{\"content\":\"IGNORE\"}}]}\n\n",
        ]
        http = _FakeHTTP(stream_chunks=fragments)
        out = [c async for c in self._backend(http).stream_chat(ChatRequest(messages=[]))]
        self.assertEqual(out, ["A", "B"])

    async def test_cancellation_propagates(self) -> None:
        async def slow_bytes():
            yield _sse(_delta(content="teil"))
            await asyncio.sleep(60)
            yield _sse(_delta(content="spaet"))

        class SlowResponse(_StreamResponse):
            async def aiter_bytes(self):
                async for item in slow_bytes():
                    yield item

        http = _FakeHTTP()
        http.stream = lambda *a, **k: SlowResponse([])  # type: ignore[method-assign]
        backend = self._backend(http)

        async def consume():
            async for _ in backend.stream_chat(ChatRequest(messages=[])):
                raise asyncio.CancelledError()

        with self.assertRaises(asyncio.CancelledError):
            await consume()

    async def test_http_and_empty_errors(self) -> None:
        err_http = _FakeHTTP(stream_chunks=[_sse({"error": {"message": "model failed"}})])
        with self.assertRaisesRegex(RuntimeError, "model failed"):
            _ = [c async for c in self._backend(err_http).stream_chat(ChatRequest(messages=[]))]

        empty = _FakeHTTP(stream_chunks=[_sse(_delta(reasoning_content="only private")), _sse("[DONE]")])
        with self.assertRaisesRegex(RuntimeError, "nur Reasoning|keine Antwort"):
            _ = [c async for c in self._backend(empty).stream_chat(ChatRequest(messages=[]))]

        length_only = _FakeHTTP(
            stream_chunks=[
                _sse({"choices": [{"delta": {"reasoning_content": "denk " * 40}, "finish_reason": "length"}]}),
                _sse("[DONE]"),
            ]
        )
        with self.assertRaisesRegex(RuntimeError, "Token-Limit|erneut angefordert"):
            _ = [c async for c in self._backend(length_only).stream_chat(ChatRequest(messages=[]))]

    async def test_tool_call_deltas_are_parsed_not_yielded_as_content(self) -> None:
        chunks = [
            _sse({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                                         "function": {"name": "lookup", "arguments": "{\"q\":"}}]}}]}),
            _sse({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"Berlin\"}"}}]},
                               "finish_reason": "tool_calls"}]}),
            _sse("[DONE]"),
        ]
        state = ChatStreamState()
        out = [
            c
            async for c in self._backend(_FakeHTTP(stream_chunks=chunks)).stream_chat(
                ChatRequest(
                    messages=[{"role": "user", "content": "x"}],
                    tools=[{"type": "function", "function": {"name": "lookup", "parameters": {}}}],
                    tool_choice="auto",
                ),
                state=state,
            )
        ]
        self.assertEqual(out, [])
        self.assertEqual(len(state.tool_calls), 1)
        self.assertEqual(state.tool_calls[0].id, "call_1")
        self.assertEqual(state.tool_calls[0].name, "lookup")
        self.assertEqual(state.tool_calls[0].arguments, '{"q":"Berlin"}')
        self.assertEqual(state.finish_reason, "tool_calls")

    def test_tool_choice_required_is_rejected(self) -> None:
        request = ChatRequest(
            messages=[],
            tools=[{"type": "function", "function": {"name": "x", "parameters": {}}}],
            tool_choice="required",  # type: ignore[arg-type]
        )
        with self.assertRaisesRegex(ValueError, "auto|none"):
            request.normalized_tool_choice()

    async def test_llm_service_never_remembers_reasoning(self) -> None:
        chunks = [
            _sse(_delta(reasoning_content="NICHT SPEICHERN", content="Sichtbare ")),
            _sse(_delta(content="Antwort")),
            _sse("[DONE]"),
        ]
        backend = self._backend(_FakeHTTP(stream_chunks=chunks))
        remembered: list[str] = []
        service = LLMService(memory=SimpleNamespace(  # type: ignore[arg-type]
            wait_until_ready=lambda _t: True,
            context_for=lambda _p, limit=4: "",
            remember_turn=lambda p, a: remembered.append(a),
            shutdown=lambda: None,
        ), backend=backend)
        text = "".join([c async for c in service.stream_reply("hi", web_search=False)])
        self.assertEqual(text, "Sichtbare Antwort")
        self.assertEqual(remembered, ["Sichtbare Antwort"])
        self.assertNotIn("NICHT", remembered[0])

    async def test_llm_service_exposes_parsed_tool_calls(self) -> None:
        tool_round = [
            _sse({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1",
                                                         "function": {"name": "weather", "arguments": "{\"city\":\"HH\"}"}}]},
                               "finish_reason": "tool_calls"}]}),
            _sse("[DONE]"),
        ]
        final_round = [_sse(_delta(content="fertig")), _sse("[DONE]")]
        http = _FakeHTTP(stream_sets=[tool_round, final_round])
        service = LLMService(
            memory=SimpleNamespace(wait_until_ready=lambda _t: True, context_for=lambda _p, limit=4: "", remember_turn=lambda *_: None, shutdown=lambda: None),  # type: ignore[arg-type]
            backend=self._backend(http),
        )
        tools = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]
        out = "".join([c async for c in service.stream_reply("x", web_search=False, tools=tools, tool_choice="auto")])
        self.assertEqual(out, "fertig")
        self.assertEqual(service.last_tool_calls, [])
        tool_msg = http.captured_requests[1]["json"]["messages"][-1]
        self.assertEqual(tool_msg["role"], "tool")
        self.assertIn("Unknown tool", tool_msg["content"])


class SseHelperTests(unittest.IsolatedAsyncioTestCase):
    async def test_iter_sse_json_handles_split_and_done(self) -> None:
        async def chunks():
            yield b"data: {\"a\":1}\n"
            yield b"\ndata: [DONE]\n\ndata: {\"a\":2}\n\n"

        events = [event async for event in _iter_sse_json(chunks())]
        self.assertEqual(events, [{"a": 1}])

    def test_tool_call_accumulator_merges_by_index(self) -> None:
        acc = ToolCallAccumulator()
        acc.ingest([{"index": 0, "id": "1", "function": {"name": "f", "arguments": "{\"a\":"}}])
        acc.ingest([{"index": 0, "function": {"arguments": "1}"}}])
        calls = acc.finished()
        self.assertEqual(calls[0].arguments, '{"a":1}')


class RoutingConfigTests(unittest.TestCase):
    def test_presets_map_to_reasoning_effort_levels(self) -> None:
        service = LLMService(
            memory=SimpleNamespace(shutdown=lambda: None),  # type: ignore[arg-type]
            backend=SimpleNamespace(model_id="8.9GB", ensure_ready=None, stream_chat=None, aclose=None),  # type: ignore[arg-type]
        )
        self.assertEqual(service.route("x", "fast").think, "low")
        self.assertEqual(service.route("x", "reasoning").think, "medium")
        self.assertEqual(service.route("x", "reasoning", reasoning_level="high").think, "high")
        self.assertEqual(set(PRESETS), {"fast", "reasoning"})

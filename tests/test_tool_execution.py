"""Tool registry + LLMService tool-execution loop."""

from __future__ import annotations

import asyncio
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from inference_backend import InferenceConfig, ToolCall
from llm_service import LLMService
from openai_compat_backend import OpenAICompatBackend
from tool_registry import (
    MAX_TOOL_ROUNDS,
    ToolRegistry,
    evaluate_expression,
    default_registry,
)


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


def _memory():
    # root/data_dir required by default_registry (vault file roots + AgentManager ledger).
    return SimpleNamespace(
        wait_until_ready=lambda _t: True,
        context_for=lambda _p, limit=4: "",
        remember_turn=lambda *_: None,
        shutdown=lambda: None,
        root=Path("/tmp/jarvis-test-vault-stub"),
        data_dir=Path("/tmp/jarvis-test-data-stub"),
    )


def _tool_call_sse(calls: list[dict], *, finish: str = "tool_calls") -> list[bytes]:
    chunks: list[bytes] = []
    for index, call in enumerate(calls):
        chunks.append(
            _sse(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": index,
                                        "id": call["id"],
                                        "type": "function",
                                        "function": {
                                            "name": call["name"],
                                            "arguments": call["arguments"],
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                }
            )
        )
    chunks.append(_sse({"choices": [{"delta": {}, "finish_reason": finish}]}))
    chunks.append(_sse("[DONE]"))
    return chunks


def _content_sse(text: str) -> list[bytes]:
    return [_sse(_delta(content=text)), _sse({"choices": [{"delta": {}, "finish_reason": "stop"}]}), _sse("[DONE]")]


class _QueueHTTP:
    """Serves successive stream bodies for tool round-trips."""

    def __init__(self, stream_sets: list[list[bytes]], *, stream_status: int = 200) -> None:
        self.models = {"data": [{"id": "8.9GB"}]}
        self.stream_sets = list(stream_sets)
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
        payload = {"method": method, "path": path, **kwargs}
        self.captured = payload
        self.captured_requests.append(payload)
        chunks = self.stream_sets.pop(0) if self.stream_sets else _content_sse("")
        return _StreamResponse(chunks, status_code=self.stream_status)


class CalculatorUnitTests(unittest.TestCase):
    def test_basic_arithmetic(self) -> None:
        self.assertEqual(evaluate_expression("(3 + 5) * 2"), "16")
        self.assertEqual(evaluate_expression("10 // 3"), "3")
        self.assertEqual(evaluate_expression("2 ** 8"), "256")

    def test_rejects_names_and_calls(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_expression("__import__('os').system('x')")
        with self.assertRaises(ValueError):
            evaluate_expression("abs(1)")


class ToolRegistryTests(unittest.IsolatedAsyncioTestCase):
    async def test_unknown_and_bad_json(self) -> None:
        registry = default_registry()
        unknown = await registry.execute(ToolCall(id="1", name="shell", arguments="{}"))
        unknown_payload = json.loads(unknown)
        self.assertIn("Unknown tool", unknown_payload["error"])
        self.assertEqual(unknown_payload["status"], "error")
        self.assertEqual(unknown_payload["category"], "unknown_tool")
        bad = await registry.execute(ToolCall(id="2", name="calculator", arguments="{"))
        bad_payload = json.loads(bad)
        self.assertIn("Malformed", bad_payload["error"])
        self.assertEqual(bad_payload["category"], "malformed_arguments")

    async def test_invalid_args_and_exec_error(self) -> None:
        registry = default_registry()
        missing = await registry.execute(ToolCall(id="1", name="calculator", arguments="{}"))
        missing_payload = json.loads(missing)
        self.assertIn("expression", missing_payload["error"])
        self.assertEqual(missing_payload["category"], "invalid_arguments")
        div0 = await registry.execute(
            ToolCall(id="2", name="calculator", arguments='{"expression":"1/0"}')
        )
        div0_payload = json.loads(div0)
        self.assertIn("error", div0_payload)
        self.assertEqual(div0_payload["status"], "error")
        self.assertEqual(div0_payload["category"], "execution_error")

    async def test_timeout_returns_category(self) -> None:
        from tool_registry import RegisteredTool, ToolRegistry

        def _hang(_args: dict) -> str:
            import time as _time

            _time.sleep(5.0)
            return "never"

        registry = ToolRegistry(
            {
                "slow": RegisteredTool(
                    name="slow",
                    description="hangs",
                    parameters={"type": "object", "properties": {}, "additionalProperties": False},
                    handler=_hang,
                    timeout_s=0.05,
                )
            }
        )
        result = await registry.execute(ToolCall(id="t1", name="slow", arguments="{}"))
        payload = json.loads(result)
        self.assertEqual(payload["status"], "error")
        self.assertEqual(payload["category"], "timeout")
        self.assertIn("timed out", payload["error"])

    async def test_success_logs_ok_without_args(self) -> None:
        import io
        from contextlib import redirect_stdout

        registry = default_registry()
        buf = io.StringIO()
        with redirect_stdout(buf):
            out = await registry.execute(
                ToolCall(id="c1", name="calculator", arguments='{"expression":"2+2"}')
            )
        self.assertEqual(out, "4")
        line = next(line for line in buf.getvalue().splitlines() if line.startswith("[jarvis-tool]"))
        event = json.loads(line.removeprefix("[jarvis-tool] ").strip())
        self.assertEqual(event["tool"], "calculator")
        self.assertTrue(event["ok"])
        self.assertEqual(event["category"], "ok")
        self.assertIn("duration_ms", event)
        self.assertNotIn("expression", event)
        self.assertNotIn("arguments", event)


class ToolLoopTests(unittest.IsolatedAsyncioTestCase):
    def _service(self, http: _QueueHTTP) -> LLMService:
        backend = OpenAICompatBackend(InferenceConfig(base_url="http://127.0.0.1:8098/v1", model="8.9GB"))
        backend.http = http  # type: ignore[assignment]
        return LLMService(memory=_memory(), backend=backend)  # type: ignore[arg-type]

    async def test_calculator_roundtrip(self) -> None:
        http = _QueueHTTP(
            [
                _tool_call_sse(
                    [{"id": "c1", "name": "calculator", "arguments": '{"expression":"(3+5)*2"}'}]
                ),
                _content_sse("Das Ergebnis ist 16."),
            ]
        )
        text = "".join([c async for c in self._service(http).stream_reply("rechne", web_search=False)])
        self.assertEqual(text, "Das Ergebnis ist 16.")
        self.assertEqual(len(http.captured_requests), 2)
        second = http.captured_requests[1]["json"]["messages"]
        self.assertEqual(second[-2]["role"], "assistant")
        self.assertEqual(second[-2]["tool_calls"][0]["function"]["name"], "calculator")
        self.assertEqual(second[-1]["role"], "tool")
        self.assertEqual(second[-1]["content"], "16")
        self.assertEqual(second[-1]["tool_call_id"], "c1")
        self.assertEqual(http.captured_requests[0]["json"]["tool_choice"], "auto")

    async def test_multiple_tool_calls_one_round(self) -> None:
        http = _QueueHTTP(
            [
                _tool_call_sse(
                    [
                        {"id": "a", "name": "calculator", "arguments": '{"expression":"2+2"}'},
                        {"id": "b", "name": "calculator", "arguments": '{"expression":"9*9"}'},
                    ]
                ),
                _content_sse("4 und 81"),
            ]
        )
        text = "".join([c async for c in self._service(http).stream_reply("zwei", web_search=False)])
        self.assertEqual(text, "4 und 81")
        tool_msgs = [m for m in http.captured_requests[1]["json"]["messages"] if m["role"] == "tool"]
        self.assertEqual([m["content"] for m in tool_msgs], ["4", "81"])

    async def test_unknown_tool_still_continues(self) -> None:
        schemas = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]
        http = _QueueHTTP(
            [
                _tool_call_sse([{"id": "w1", "name": "weather", "arguments": '{"city":"HH"}'}]),
                _content_sse("Keine Wetterdaten."),
            ]
        )
        text = "".join(
            [
                c
                async for c in self._service(http).stream_reply(
                    "wetter", web_search=False, tools=schemas, tool_choice="auto"
                )
            ]
        )
        self.assertEqual(text, "Keine Wetterdaten.")
        result = json.loads(http.captured_requests[1]["json"]["messages"][-1]["content"])
        self.assertIn("Unknown tool", result["error"])

    async def test_max_rounds_forces_stop(self) -> None:
        call = _tool_call_sse([{"id": "x", "name": "calculator", "arguments": '{"expression":"1+1"}'}])
        # One initial + MAX_TOOL_ROUNDS executions would request tools forever; provide extras.
        http = _QueueHTTP([call for _ in range(MAX_TOOL_ROUNDS + 2)])
        text = "".join([c async for c in self._service(http).stream_reply("loop", web_search=False)])
        self.assertIn("Werkzeug-Limit", text)
        # initial + MAX executions + one forced-final attempt
        self.assertEqual(len(http.captured_requests), MAX_TOOL_ROUNDS + 1)
        self.assertIsNone(http.captured_requests[-1]["json"].get("tools"))

    async def test_cancellation_mid_loop(self) -> None:
        async def slow_bytes():
            yield _sse(_delta(content="teil"))
            await asyncio.sleep(60)

        class Slow(_StreamResponse):
            async def aiter_bytes(self):
                async for item in slow_bytes():
                    yield item

        http = _QueueHTTP([_content_sse("unused")])
        http.stream = lambda *a, **k: Slow([])  # type: ignore[method-assign]
        service = self._service(http)

        async def consume():
            async for _ in service.stream_reply("x", web_search=False):
                raise asyncio.CancelledError()

        with self.assertRaises(asyncio.CancelledError):
            await consume()

    async def test_model_error_propagates_cleanly(self) -> None:
        http = _QueueHTTP([[_sse({"error": {"message": "boom"}})]], stream_status=200)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            _ = [c async for c in self._service(http).stream_reply("x", web_search=False)]

    async def test_normal_chat_without_tools_unchanged(self) -> None:
        http = _QueueHTTP([_content_sse("Hallo")])
        service = self._service(http)
        # Explicitly disable tools for this turn.
        text = "".join(
            [c async for c in service.stream_reply("hi", web_search=False, tools=[], tool_choice=None)]
        )
        self.assertEqual(text, "Hallo")
        self.assertNotIn("tools", http.captured_requests[0]["json"])
        self.assertEqual(service.last_tool_calls, [])

    async def test_default_turn_offers_calculator_schema(self) -> None:
        http = _QueueHTTP([_content_sse("ok")])
        _ = "".join([c async for c in self._service(http).stream_reply("hi", web_search=False)])
        tools = http.captured_requests[0]["json"]["tools"]
        names = [t["function"]["name"] for t in tools]
        self.assertIn("calculator", names)
        self.assertIn("web_search", names)
        self.assertIn("open_url", names)
        self.assertEqual(http.captured_requests[0]["json"]["tool_choice"], "auto")


class EmptyRegistryTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_registry_skips_tools(self) -> None:
        http = _QueueHTTP([_content_sse("klar")])
        backend = OpenAICompatBackend(InferenceConfig(base_url="http://127.0.0.1:8098/v1", model="8.9GB"))
        backend.http = http  # type: ignore[assignment]
        service = LLMService(memory=_memory(), backend=backend, tools=ToolRegistry({}))  # type: ignore[arg-type]
        text = "".join([c async for c in service.stream_reply("hi", web_search=False)])
        self.assertEqual(text, "klar")
        self.assertNotIn("tools", http.captured_requests[0]["json"])


class SchemaValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_extra_and_wrong_types(self) -> None:
        from tool_registry import CALCULATOR, validate_tool_arguments

        with self.assertRaises(ValueError):
            validate_tool_arguments(CALCULATOR.parameters, {"expression": 3})
        with self.assertRaises(ValueError):
            validate_tool_arguments(CALCULATOR.parameters, {"expression": "1+1", "extra": True})

    async def test_incomplete_json_not_executed(self) -> None:
        from inference_backend import ToolCall
        from tool_registry import default_registry

        result = await default_registry().execute(ToolCall(id="t", name="calculator", arguments='{"expression":'))
        self.assertIn("Malformed", json.loads(result)["error"])


if __name__ == "__main__":
    unittest.main()

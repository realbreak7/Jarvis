"""Regression: reasoning-only empty completions must retry with thinking off."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

from inference_backend import ChatRequest, ChatStreamState, max_tokens_for_effort
from llm_service import LLMService, _is_reasoning_only_empty


class MaxTokensEffortTests(unittest.TestCase):
    def test_effort_scales_completion_budget(self) -> None:
        self.assertEqual(max_tokens_for_effort("low", 1024), 1024)
        self.assertEqual(max_tokens_for_effort("medium", 1024), 1536)
        self.assertEqual(max_tokens_for_effort("high", 1024), 2048)
        self.assertEqual(max_tokens_for_effort("weird", 1024), 1024)


class ReasoningEmptyDetectionTests(unittest.TestCase):
    def test_detects_reasoning_budget_exhaustion(self) -> None:
        state = ChatStreamState(reasoning_chars=1200, finish_reason="length")
        self.assertTrue(
            _is_reasoning_only_empty(
                RuntimeError("Modell hat das Token-Limit nur mit internem Reasoning gefüllt"),
                state,
            )
        )
        filled = ChatStreamState(reasoning_chars=100, content_chars=5, finish_reason="length")
        self.assertFalse(_is_reasoning_only_empty(RuntimeError("x"), filled))


class ReasoningRetryLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_retries_once_with_thinking_disabled(self) -> None:
        payloads: list[dict[str, Any]] = []

        async def fake_stream(request: ChatRequest, *, state: ChatStreamState | None = None):
            payloads.append(
                {
                    "effort": request.reasoning_effort,
                    "thinking": request.enable_thinking,
                    "tools": bool(request.tools),
                }
            )
            stream_state = state or ChatStreamState()
            if request.enable_thinking is not False:
                stream_state.reasoning_chars = 900
                stream_state.finish_reason = "length"
                raise RuntimeError(
                    "Modell hat das Token-Limit nur mit internem Reasoning gefüllt "
                    "(finish_reason=length, reasoning≈900 Zeichen, content=0). "
                    "Antwort wird erneut angefordert."
                )
            stream_state.content_chars = 2
            stream_state.finish_reason = "stop"
            yield "OK"

        backend = SimpleNamespace(
            model_id="8.9GB",
            ensure_ready=AsyncMock(),
            stream_chat=fake_stream,
            aclose=AsyncMock(),
            config=SimpleNamespace(max_tokens=1024),
        )
        service = LLMService(memory=SimpleNamespace(shutdown=lambda: None), backend=backend)  # type: ignore[arg-type]
        route = service.route("Was ist die schnellste Sache?", "reasoning", reasoning_level="medium")
        self.assertEqual(route.think, "medium")
        out = [
            chunk
            async for chunk in service._stream(
                route,
                [{"role": "user", "content": "x"}],
                tools=None,
                tool_choice=None,
            )
        ]
        self.assertEqual(out, ["OK"])
        self.assertEqual(len(payloads), 2)
        self.assertIsNone(payloads[0]["thinking"])
        self.assertFalse(payloads[1]["thinking"])

    async def test_route_honors_low_medium_high(self) -> None:
        backend = SimpleNamespace(model_id="8.9GB", config=SimpleNamespace(max_tokens=1024))
        service = LLMService(memory=SimpleNamespace(shutdown=lambda: None), backend=backend)  # type: ignore[arg-type]
        for level in ("low", "medium", "high"):
            route = service.route("frage", "reasoning", reasoning_level=level)
            self.assertEqual(route.think, level)

    async def test_voice_forces_low_effort_and_token_cap(self) -> None:
        from llm_service import VOICE_MAX_TOKENS

        payloads: list[ChatRequest] = []

        async def fake_stream(request: ChatRequest, *, state: ChatStreamState | None = None):
            payloads.append(request)
            stream_state = state or ChatStreamState()
            stream_state.content_chars = 3
            stream_state.finish_reason = "stop"
            yield "Hi."

        backend = SimpleNamespace(
            model_id="8.9GB",
            ensure_ready=AsyncMock(),
            stream_chat=fake_stream,
            aclose=AsyncMock(),
            config=SimpleNamespace(max_tokens=1024),
        )
        service = LLMService(memory=SimpleNamespace(shutdown=lambda: None), backend=backend)  # type: ignore[arg-type]
        route = service.route("frage", "reasoning", voice=True, reasoning_level="high")
        self.assertEqual(route.think, "low")
        out = [
            chunk
            async for chunk in service._stream(
                route,
                [{"role": "user", "content": "x"}],
                tools=None,
                tool_choice=None,
            )
        ]
        self.assertEqual(out, ["Hi."])
        self.assertEqual(payloads[0].reasoning_effort, "low")
        self.assertEqual(payloads[0].max_tokens, VOICE_MAX_TOKENS)


if __name__ == "__main__":
    unittest.main()

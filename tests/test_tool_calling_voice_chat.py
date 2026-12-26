"""Voice + chat tool-calling policy (mocked HTTP, no GPU)."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from inference_backend import InferenceConfig
from llm_service import LLMService
from openai_compat_backend import OpenAICompatBackend
from tests.test_tool_execution import (
    _QueueHTTP,
    _content_sse,
    _memory,
    _tool_call_sse,
)


class VoiceToolCallingTests(unittest.IsolatedAsyncioTestCase):
    def _service(self, http: _QueueHTTP) -> LLMService:
        backend = OpenAICompatBackend(InferenceConfig(base_url="http://127.0.0.1:8098/v1", model="8.9GB"))
        backend.http = http  # type: ignore[assignment]
        return LLMService(memory=_memory(), backend=backend)  # type: ignore[arg-type]

    async def test_voice_default_tools_include_web_tools(self) -> None:
        http = _QueueHTTP([_content_sse("Kurzantwort.")])
        async for _ in self._service(http).stream_reply(
            "Wetter?", preset="fast", voice=True, web_search=False, remember_turn=False
        ):
            pass
        tools = http.captured_requests[0]["json"]["tools"]
        names = {t["function"]["name"] for t in tools}
        self.assertIn("web_search", names)
        self.assertIn("open_url", names)
        self.assertTrue(all(t["function"].get("parameters") for t in tools))

    async def test_content_only_single_request_no_tool_round(self) -> None:
        http = _QueueHTTP([_content_sse("Nur Text.")])
        text = "".join(
            [
                c
                async for c in self._service(http).stream_reply(
                    "Was ist 2+2?", web_search=False, remember_turn=False
                )
            ]
        )
        self.assertEqual(text, "Nur Text.")
        self.assertEqual(len(http.captured_requests), 1)
        roles = [m["role"] for m in http.captured_requests[0]["json"]["messages"]]
        self.assertNotIn("tool", roles)

    async def test_incomplete_tool_args_model_continues(self) -> None:
        http = _QueueHTTP(
            [
                _tool_call_sse(
                    [{"id": "bad1", "name": "calculator", "arguments": "{"}],
                    finish="tool_calls",
                ),
                _content_sse("Ohne Ergebnis weiter."),
            ]
        )
        text = "".join(
            [c async for c in self._service(http).stream_reply("rechne", web_search=False, remember_turn=False)]
        )
        self.assertEqual(text, "Ohne Ergebnis weiter.")
        tool_msg = http.captured_requests[1]["json"]["messages"][-1]
        self.assertEqual(tool_msg["role"], "tool")
        err = json.loads(tool_msg["content"])
        self.assertEqual(err.get("status"), "error")
        self.assertTrue(
            "Malformed" in err["error"] or "Missing required" in err["error"] or "Incomplete" in err["error"],
            err,
        )

    async def test_voice_continues_after_tool_failure(self) -> None:
        """Voice turn: failed tool stays in-band; model still answers; turn not orphaned."""
        http = _QueueHTTP(
            [
                _tool_call_sse(
                    [{"id": "x1", "name": "calculator", "arguments": '{"expression":"1/0"}'}]
                ),
                _content_sse("Kurz: Rechnung fehlgeschlagen."),
            ]
        )
        marks: list[str] = []
        text = "".join(
            [
                c
                async for c in self._service(http).stream_reply(
                    "rechne",
                    preset="fast",
                    voice=True,
                    web_search=False,
                    remember_turn=False,
                    on_timing=marks.append,
                )
            ]
        )
        self.assertEqual(text, "Kurz: Rechnung fehlgeschlagen.")
        tool_msg = http.captured_requests[1]["json"]["messages"][-1]
        err = json.loads(tool_msg["content"])
        self.assertEqual(err["status"], "error")
        self.assertEqual(err["category"], "execution_error")
        self.assertIn("tool_round_start", marks)
        self.assertIn("tool_round_done", marks)
        self.assertIn("tool_error", marks)

    async def test_web_search_tool_round_trip(self) -> None:
        fake_search = {
            "query": "Berlin news",
            "provider": "ddgs",
            "results": [
                {
                    "title": "Headline",
                    "url": "https://example.com/a",
                    "snippet": "Body",
                    "source": "example.com",
                }
            ],
            "untrusted": True,
        }
        http = _QueueHTTP(
            [
                _tool_call_sse(
                    [{"id": "s1", "name": "web_search", "arguments": '{"query":"Berlin news"}'}]
                ),
                _content_sse("Zusammenfassung."),
            ]
        )
        with patch("web_tools.run_web_search", return_value=fake_search):
            text = "".join(
                [
                    c
                    async for c in self._service(http).stream_reply(
                        "Suche Berlin", web_search=False, remember_turn=False
                    )
                ]
            )
        self.assertEqual(text, "Zusammenfassung.")
        tool_payload = json.loads(http.captured_requests[1]["json"]["messages"][-1]["content"])
        self.assertEqual(tool_payload["results"][0]["title"], "Headline")


if __name__ == "__main__":
    unittest.main()
"""web_search and open_url tool handlers (no network)."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from url_safety import UrlCheckResult
from web_tools import (
    STATUS_EMPTY,
    STATUS_INVALID_QUERY,
    STATUS_MISSING_CONFIG,
    STATUS_OK,
    STATUS_PROVIDER_ERROR,
    STATUS_TIMEOUT,
    ToolContext,
    open_url_handler,
    run_web_search,
    web_search_handler,
)


class WebToolsTests(unittest.TestCase):
    def test_open_url_rejects_unsafe(self) -> None:
        presented: list[dict] = []
        ctx = ToolContext(on_presentation=presented.append)
        out = open_url_handler({"url": "http://127.0.0.1/admin"}, ctx)
        payload = json.loads(out)
        self.assertIn("error", payload)
        self.assertEqual(presented, [])

    def test_open_url_success_presents_webpage(self) -> None:
        presented: list[dict] = []
        ctx = ToolContext(on_presentation=presented.append)
        ok = UrlCheckResult(ok=True, url="https://example.com/", host="example.com")
        with patch("web_tools.validate_public_http_url", return_value=ok):
            out = open_url_handler({"url": "https://example.com/", "title": "Ex"}, ctx)
        payload = json.loads(out)
        self.assertTrue(payload.get("ok"))
        self.assertEqual(len(presented), 1)
        self.assertEqual(presented[0]["type"], "webpage")
        self.assertEqual(presented[0]["url"], "https://example.com/")
        self.assertEqual(presented[0]["source"], "open_url")

    def test_web_search_handler_presentation_shape(self) -> None:
        presented: list[dict] = []
        ctx = ToolContext(on_presentation=presented.append)
        fake = {
            "status": STATUS_OK,
            "query": "jarvis test",
            "provider": "ddgs",
            "results": [
                {
                    "title": "Example",
                    "url": "https://example.com",
                    "snippet": "Demo snippet",
                    "source": "example.com",
                }
            ],
            "untrusted": True,
        }
        with patch("web_tools.run_web_search", return_value=fake):
            out = web_search_handler({"query": "jarvis test"}, ctx)
        model_payload = json.loads(out)
        self.assertEqual(model_payload["query"], "jarvis test")
        self.assertEqual(model_payload["status"], STATUS_OK)
        self.assertEqual(len(model_payload["results"]), 1)
        self.assertEqual(len(presented), 1)
        pres = presented[0]
        self.assertEqual(pres["type"], "search_results")
        self.assertEqual(pres["query"], "jarvis test")
        hit = pres["results"][0]
        self.assertEqual(hit["title"], "Example")
        self.assertEqual(hit["href"], "https://example.com")
        self.assertEqual(hit["body"], "Demo snippet")
        self.assertEqual(hit["domain"], "example.com")

    def test_web_search_empty_query_errors(self) -> None:
        out = web_search_handler({"query": ""})
        payload = json.loads(out)
        self.assertEqual(payload["status"], STATUS_INVALID_QUERY)
        self.assertIn("error", payload)
        self.assertEqual(payload["results"], [])

    def test_empty_results_status_no_presentation(self) -> None:
        presented: list[dict] = []
        ctx = ToolContext(on_presentation=presented.append)
        fake = {
            "status": STATUS_EMPTY,
            "query": "zzznothing",
            "provider": "ddgs",
            "results": [],
            "untrusted": True,
            "note": "do not invent",
        }
        with patch("web_tools.run_web_search", return_value=fake):
            out = web_search_handler({"query": "zzznothing"}, ctx)
        payload = json.loads(out)
        self.assertEqual(payload["status"], STATUS_EMPTY)
        self.assertEqual(payload["results"], [])
        self.assertEqual(presented, [])
        self.assertIn("invent", payload.get("note", "").lower())

    def test_timeout_and_provider_error_statuses(self) -> None:
        with patch("web_tools._ddgs_search", side_effect=TimeoutError("slow")):
            with patch.dict("os.environ", {"JARVIS_SEARCH_PROVIDER": "ddgs"}, clear=False):
                payload = run_web_search("Qwen")
        self.assertEqual(payload["status"], STATUS_TIMEOUT)
        self.assertEqual(payload["results"], [])
        self.assertIn("error", payload)

        with patch("web_tools._ddgs_search", side_effect=RuntimeError("upstream down")):
            payload = run_web_search("Qwen")
        self.assertEqual(payload["status"], STATUS_PROVIDER_ERROR)
        self.assertEqual(payload["results"], [])

    def test_brave_missing_config(self) -> None:
        env = {"JARVIS_SEARCH_PROVIDER": "brave", "BRAVE_SEARCH_API_KEY": "", "JARVIS_BRAVE_API_KEY": ""}
        with patch.dict("os.environ", env, clear=False):
            # Ensure empty keys win over any ambient key for this test.
            with patch("os.environ.get", side_effect=lambda k, d=None: env.get(k, d)):
                payload = run_web_search("Qwen")
        self.assertEqual(payload["status"], STATUS_MISSING_CONFIG)
        self.assertEqual(payload["results"], [])
        self.assertFalse(payload.get("results"))


if __name__ == "__main__":
    unittest.main()

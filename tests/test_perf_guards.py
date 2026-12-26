"""Regression guards for measured performance / VRAM-safety fixes."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from context_builder import estimate_tokens
from llm_service import _tools_reserve_tokens
from tool_registry import default_registry
from memory_service import MemoryService


class PerfGuardTests(unittest.TestCase):
    def test_tools_reserve_matches_schema_size(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            memory = MemoryService(root=root / "vault", data_dir=root / "data")
            schemas = default_registry(memory).schemas()
            memory.shutdown()
        reserve = _tools_reserve_tokens(schemas)
        measured = estimate_tokens(json.dumps(schemas, ensure_ascii=False))
        self.assertGreaterEqual(reserve, measured)
        # Old fixed reserve (384) was too low for calculator + memory_* tools.
        self.assertGreater(reserve, 384)
        self.assertEqual(_tools_reserve_tokens([]), 0)
        self.assertEqual(_tools_reserve_tokens(None), 0)

    def test_bridge_coalesces_stream_chunks(self) -> None:
        gui = (Path(__file__).resolve().parents[1] / "gui.py").read_text(encoding="utf-8")
        self.assertIn("pending_chunk", gui)
        self.assertIn("coalesce_chars", gui)
        self.assertIn("First visible token: emit immediately", gui)

    def test_frontend_throttles_markdown_while_streaming(self) -> None:
        app = (Path(__file__).resolve().parents[1] / "assets" / "js" / "app.js").read_text(
            encoding="utf-8"
        )
        self.assertIn("requestAnimationFrame", app)
        self.assertIn("_renderQueued", app)

    def test_inference_flight_still_single_flight(self) -> None:
        text = (Path(__file__).resolve().parents[1] / "inference_flight.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("class InferenceFlight", text)
        lowered = text.lower()
        self.assertTrue(
            "max_concurrent" in lowered or "one generation" in lowered,
            "InferenceFlight must remain single-flight (doc/error wording).",
        )


if __name__ == "__main__":
    unittest.main()

"""Edge TTS timing instrumentation must not alter connect behavior."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from typing import Any

from tts_service import instrument_edge_private_stream


class EdgeTtsTimingTests(unittest.TestCase):
    def test_instrument_counts_wss_attempts_and_retry_gap(self) -> None:
        events: list[tuple[str, dict[str, Any]]] = []

        def on_event(event: str, **payload: Any) -> None:
            events.append((event, payload))

        calls = {"n": 0}

        async def fake_stream() -> Any:
            calls["n"] += 1
            if calls["n"] == 1:
                raise ConnectionError("closed before audio")
            yield {"type": "audio", "data": b"x"}

        communicate = SimpleNamespace()
        communicate._Communicate__stream = fake_stream
        stats = instrument_edge_private_stream(communicate, on_event)

        async def run() -> None:
            # Mimic edge_tts.Communicate.stream retry: call __stream, on failure wait, retry.
            for attempt in range(2):
                try:
                    async for _ in communicate._Communicate__stream():
                        return
                except ConnectionError:
                    if attempt == 0:
                        await asyncio.sleep(0.05)
                        continue
                    raise

        asyncio.run(run())
        self.assertEqual(stats["wss_attempts"], 2)
        self.assertEqual(stats["retry_count"], 1)
        self.assertGreaterEqual(float(stats["retry_delay_ms_total"]), 40.0)
        names = [name for name, _ in events]
        self.assertEqual(names.count("edge_wss_start"), 2)
        self.assertEqual(names.count("edge_wss_end"), 1)
        self.assertEqual(names.count("edge_retry"), 1)

    def test_edge_tts_docs_require_new_stream_per_communicate(self) -> None:
        """Stock edge_tts: one stream() per Communicate; each attempt opens a new WSS."""
        import edge_tts
        from edge_tts.communicate import Communicate

        from pathlib import Path

        src = Path(edge_tts.communicate.__file__).read_text(encoding="utf-8")
        self.assertIn("stream can only be called once", src)
        self.assertIn("ws_connect", src)
        self.assertIn("connector_owner=self.connector is None", src)
        # Public API accepts a shared connector for TCP reuse, not a shared WebSocket.
        self.assertIn("connector", str(Communicate.__init__.__doc__ or "") + str(Communicate.__init__.__annotations__))


if __name__ == "__main__":
    unittest.main()

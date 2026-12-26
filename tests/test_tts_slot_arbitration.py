"""Fast/Big ↔ Qwen TTS arbitration without loading real models."""

from __future__ import annotations

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch


class SlotArbitrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_big_stops_qwen_before_llama_switch(self) -> None:
        from gui import Bridge

        bridge = Bridge.__new__(Bridge)
        bridge.qwen_tts = MagicMock()
        bridge.tts = MagicMock()
        bridge.tts.prefer_qwen = True
        bridge.tts.backend = "edge"
        bridge.llama = MagicMock()
        bridge.llama.active_slot = "fast"
        bridge.llama.owned = True
        bridge.llama.ensure_slot = AsyncMock(
            return_value={"model_id": "big-id", "context": 8192}
        )
        bridge.core = MagicMock()
        bridge.core.llm.backend = MagicMock()
        bridge.core.llm.context_builder = MagicMock()
        bridge._model_switching = False
        bridge.selected_model = "fast"
        bridge.set_state = MagicMock()
        bridge.emit = MagicMock()
        bridge._status = MagicMock()
        bridge._ensure_qwen_tts = AsyncMock()

        with patch("gui.preset_to_slot", side_effect=lambda s: s):
            await Bridge._ensure_model_slot(bridge, "big", None, boot=True)

        bridge.qwen_tts.stop_owned.assert_called()
        bridge.tts.use_edge.assert_called()
        bridge.llama.ensure_slot.assert_awaited()
        # Big path must not start Qwen TTS.
        bridge._ensure_qwen_tts.assert_not_awaited()

    async def test_fast_starts_qwen_after_llama(self) -> None:
        from gui import Bridge

        bridge = Bridge.__new__(Bridge)
        bridge.qwen_tts = MagicMock()
        bridge.tts = MagicMock()
        bridge.tts.prefer_qwen = True
        bridge.tts.backend = "qwen"
        bridge.llama = MagicMock()
        bridge.llama.active_slot = None
        bridge.llama.owned = False
        bridge.llama.ensure_slot = AsyncMock(
            return_value={"model_id": "fast-id", "context": 4096}
        )
        bridge.core = MagicMock()
        bridge.core.llm.backend = MagicMock()
        bridge.core.llm.context_builder = MagicMock()
        bridge._model_switching = False
        bridge.selected_model = "fast"
        bridge.set_state = MagicMock()
        bridge.emit = MagicMock()
        bridge._status = MagicMock()
        bridge._ensure_qwen_tts = AsyncMock()

        with patch("gui.preset_to_slot", side_effect=lambda s: s):
            await Bridge._ensure_model_slot(bridge, "fast", None, boot=True)

        bridge.llama.ensure_slot.assert_awaited()
        bridge._ensure_qwen_tts.assert_awaited()
        # Must not stop TTS when entering Fast.
        bridge.qwen_tts.stop_owned.assert_not_called()

    async def test_qwen_failure_falls_back_to_edge(self) -> None:
        from gui import Bridge

        bridge = Bridge.__new__(Bridge)
        bridge.qwen_tts = MagicMock()
        bridge.qwen_tts.ensure_running.side_effect = RuntimeError("no vram")
        bridge.tts = MagicMock()
        bridge.tts.prefer_qwen = True
        bridge._status = MagicMock()

        await Bridge._ensure_qwen_tts(bridge, None)
        bridge.tts.use_edge.assert_called()
        bridge.tts.use_qwen.assert_not_called()


if __name__ == "__main__":
    unittest.main()

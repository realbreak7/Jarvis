"""Post-hardening hybrid_rest adversarial unit tests (no CUDA)."""

from __future__ import annotations

import time
import unittest
from unittest.mock import MagicMock, patch

from tts_service import SpeechChunkGrouper


class HybridRestHardeningTests(unittest.TestCase):
    def test_soft_deadline_after_hold_ms(self) -> None:
        g = SpeechChunkGrouper(lambda t, r: True, mode="hybrid_rest", max_hold_ms=40)
        g.feed("A.", 1)
        g.feed("B.", 1)
        self.assertFalse(g.soft_deadline_due)
        time.sleep(0.05)
        self.assertTrue(g.soft_deadline_due)

    def test_double_eos_flush_no_duplicate(self) -> None:
        out: list[str] = []
        g = SpeechChunkGrouper(lambda t, r: out.append(t) or True, mode="hybrid_rest")
        g.feed("A.", 1)
        g.feed("B.", 1)
        self.assertTrue(g.flush())
        self.assertFalse(g.flush())
        self.assertEqual(out, ["A.", "B."])

    def test_feed_after_soft_take_rearms(self) -> None:
        out: list[str] = []
        g = SpeechChunkGrouper(lambda t, r: out.append(t) or True, mode="hybrid_rest")
        g.feed("A.", 1)
        g.feed("B.", 1)
        text, rid = g.take_buffered()
        self.assertEqual(text, "B.")
        g.arm_hold()
        self.assertTrue(g.holding)
        g.feed("C.", 1)
        self.assertEqual(g.buffered, 1)
        self.assertTrue(g.flush())
        self.assertEqual(out, ["A.", "C."])

    def test_cancel_reset_drops_buffer(self) -> None:
        g = SpeechChunkGrouper(lambda t, r: True, mode="hybrid_rest")
        g.feed("A.", 1)
        g.feed("B.", 1)
        g.reset()
        self.assertEqual(g.buffered, 0)
        self.assertFalse(g.holding)

    def test_max_chars_emits_without_losing_hold(self) -> None:
        out: list[str] = []
        g = SpeechChunkGrouper(
            lambda t, r: out.append(t) or True,
            mode="hybrid_rest",
            max_chars=24,
            max_hold_ms=60_000,
        )
        g.feed("Erster Satz.", 1)
        g.feed("Zweiter Satz ist länger.", 1)
        self.assertGreaterEqual(len(out), 2)
        self.assertTrue(g.holding)

    def test_pause_ladder_deadline(self) -> None:
        """Simulate LLM pauses 200–2000 ms against HOLD_MS=800."""
        # Boundary uses >799 ms (float): exact 800/1000 can be <800.0 after *1000.
        for pause_ms, expect_due in ((200, False), (500, False), (801, True), (1200, True), (2000, True)):
            g = SpeechChunkGrouper(lambda t, r: True, mode="hybrid_rest", max_hold_ms=800)
            g.feed("A.", 1)
            g.feed("B.", 1)
            start = 1000.0
            g._buf_since = start
            with patch("tts_service.time.perf_counter", return_value=start + pause_ms / 1000.0):
                self.assertEqual(g.soft_deadline_due, expect_due, f"pause={pause_ms}")

    def test_eos_empty_releases_hold(self) -> None:
        g = SpeechChunkGrouper(lambda t, r: True, mode="hybrid_rest")
        g.feed("Only one.", 1)
        self.assertFalse(g.flush())
        self.assertFalse(g.holding)

    def test_stale_request_rejected(self) -> None:
        g = SpeechChunkGrouper(lambda t, r: True, mode="hybrid_rest")
        g.feed("A.", 1)
        self.assertFalse(g.feed("B.", 2))
        self.assertEqual(g.buffered, 0)


class EmitChunkBufferSemanticsTests(unittest.IsolatedAsyncioTestCase):
    """Exercise QwenTTSService._emit_chunk_buffer EOS vs soft hold semantics."""

    def _bare(self):
        from qwen_tts_service import QwenTTSService
        import asyncio
        import threading

        service = object.__new__(QwenTTSService)
        service._stopped = False
        service._enabled = True
        service._active_request = 1
        service._request_lock = threading.Lock()
        service._pinned_language = "German"
        service._pending = 0
        service._idle_task = None
        service._release_chunk_hold_after_enqueue = False
        service._slots = asyncio.Queue()
        service._loop = asyncio.get_running_loop()
        service.on_status = None
        service.config = MagicMock()
        service.config.uses_clone_voice = True
        service.config.voice_name = "jarvis"
        service.config.mode = "base_clone"
        enqueued: list[str] = []

        async def enqueue(text, request_id, language):
            enqueued.append(text)
            service._pending += 1
            if service._release_chunk_hold_after_enqueue:
                service._release_chunk_hold_after_enqueue = False
                service._chunk_grouper.release_hold()

        service._enqueue = enqueue  # type: ignore
        service._chunk_grouper = SpeechChunkGrouper(
            lambda t, r: True, mode="hybrid_rest", max_hold_ms=60_000
        )
        # Wire speak_direct to schedule enqueue like production
        def speak_direct(text, request_id=None):
            asyncio.get_running_loop().create_task(enqueue(text, request_id, "German"))
            return True

        service._speak_direct = speak_direct  # type: ignore
        service._enqueued = enqueued
        return service

    async def test_soft_emit_keeps_holding(self) -> None:
        service = self._bare()
        g = service._chunk_grouper
        g.feed("A.", 1)
        g.feed("B.", 1)
        ok = service._emit_chunk_buffer(eos=False)
        await asyncio_sleep_zero()
        self.assertTrue(ok)
        self.assertTrue(g.holding)
        self.assertIn("B.", service._enqueued)

    async def test_eos_emit_releases_after_enqueue(self) -> None:
        service = self._bare()
        g = service._chunk_grouper
        g.feed("A.", 1)
        g.feed("B.", 1)
        ok = service._emit_chunk_buffer(eos=True)
        # Run enqueue
        await asyncio_sleep_zero()
        self.assertTrue(ok)
        self.assertFalse(g.holding)

    async def test_emit_rebuffers_when_speak_rejects(self) -> None:
        """MF2: take_buffered + stale speak must not drop soft/EOS remainder."""
        service = self._bare()
        g = service._chunk_grouper
        g.feed("A.", 1)
        g.feed("Rest bleibt.", 1)
        service._speak_direct = lambda text, request_id=None: False  # type: ignore
        self.assertFalse(service._emit_chunk_buffer(eos=False))
        self.assertTrue(g.holding)
        self.assertEqual(g.buffered, 1)
        self.assertIn("Rest bleibt.", g._buf[0])
        self.assertEqual(service._enqueued, [])

    async def test_emit_does_not_rebuffer_after_activate(self) -> None:
        """SF-REBUFFER: cancelled rid must not resurrect onto a newer active request."""
        service = self._bare()
        g = service._chunk_grouper
        g.feed("A.", 1)
        g.feed("Alt.", 1)
        service._active_request = 2
        service._speak_direct = lambda text, request_id=None: False  # type: ignore
        self.assertFalse(service._emit_chunk_buffer(eos=False))
        self.assertEqual(g.buffered, 0)
        self.assertEqual(service._enqueued, [])


class DropSlotsKillGateTests(unittest.IsolatedAsyncioTestCase):
    """MF1: late cancel(old) must not tear down a newer response's PCM player."""

    def _bare_drop(self):
        import asyncio
        import threading

        from qwen_tts_service import QwenTTSService, _Slot

        service = object.__new__(QwenTTSService)
        service._idle_task = None
        service._pending = 0
        service._slots = asyncio.Queue()
        service._current = None
        service._pcm_lock = threading.Lock()
        service._kill_lock = None
        service._pcm_player = object()
        kills: list[str] = []

        async def kill_player() -> None:
            kills.append("kill")
            service._pcm_player = None

        service._kill_player = kill_player  # type: ignore
        service._emit = lambda status, request_id=None: None
        service._kills = kills
        service._Slot = _Slot
        return service

    async def test_cancel_old_keeps_newer_current_player(self) -> None:
        from qwen_tts_service import _Slot

        service = self._bare_drop()
        service._current = _Slot("neu", 11)
        service._pending = 1
        await service._cancel_request(10)
        self.assertEqual(service._kills, [])
        self.assertIsNotNone(service._pcm_player)

    async def test_cancel_except_keeps_matching_current_player(self) -> None:
        from qwen_tts_service import _Slot

        service = self._bare_drop()
        old = _Slot("alt", 10)
        service._slots.put_nowait(old)
        service._pending = 2
        service._current = _Slot("neu", 11)
        await service._cancel_except(11)
        self.assertTrue(old.cancel.is_set())
        self.assertEqual(service._kills, [])
        self.assertIsNotNone(service._pcm_player)

    async def test_cancel_current_still_kills_player(self) -> None:
        from qwen_tts_service import _Slot

        service = self._bare_drop()
        service._current = _Slot("spricht", 12)
        service._pending = 1
        await service._cancel_request(12)
        self.assertEqual(service._kills, ["kill"])

    async def test_cancel_with_no_current_still_kills_idle_pcm(self) -> None:
        service = self._bare_drop()
        service._current = None
        service._pending = 0
        await service._cancel_request(10)
        self.assertEqual(service._kills, ["kill"])


async def asyncio_sleep_zero() -> None:
    import asyncio

    await asyncio.sleep(0)
    await asyncio.sleep(0)


if __name__ == "__main__":
    unittest.main()

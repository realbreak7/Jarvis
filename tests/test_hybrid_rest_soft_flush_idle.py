"""Regression: soft-flush idle path (800 ms deadline + 0.35 s ring) after production fixes."""

from __future__ import annotations

import asyncio
import threading
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from tts_service import SpeechChunkGrouper


class FakeClock:
    def __init__(self, t0: float = 1000.0) -> None:
        self.t = t0

    def perf_counter(self) -> float:
        return self.t

    def advance_ms(self, ms: float) -> None:
        self.t += ms / 1000.0


class SoftFlushIdlePathTests(unittest.IsolatedAsyncioTestCase):
    def _idle_service(self, *, hold_ms: float = 800.0, ring_s: float = 0.35):
        from qwen_tts_service import QwenTTSService
        import qwen_tts_service as qmod
        from pcm_player import CallbackPcmPlayer
        from tests.test_pcm_player import FakeOutputStream

        FakeOutputStream.instances.clear()
        service = object.__new__(QwenTTSService)
        service._stopped = False
        service._enabled = True
        service._pending = 0
        service._play_until = 0.0
        service._pcm_lock = threading.Lock()
        service._request_lock = threading.Lock()
        service._active_request = 1
        service._release_chunk_hold_after_enqueue = False
        service._idle_task = None
        service.PCM_RATE = 24000
        service.PCM_PREBUFFER_MS = 0
        service._loop = asyncio.get_running_loop()
        spoken: list[str] = []

        def speak_direct(text: str, request_id=None) -> bool:
            spoken.append(text)
            service._pending += 1
            return True

        service._speak_direct = speak_direct  # type: ignore
        service._chunk_grouper = SpeechChunkGrouper(
            speak_direct, mode="hybrid_rest", max_hold_ms=hold_ms, max_chars=480
        )
        service._pcm_player = CallbackPcmPlayer(
            samplerate=24000,
            blocksize=64,
            prebuffer_ms=0,
            capacity_ms=2000,
            tail_blocks=1,
            stream_factory=FakeOutputStream,
        )
        # ~0.2 s queued — below RING 0.35 so ring soft-flush is eligible.
        service._pcm_player.write_float32(np.zeros(4800, dtype=np.float32))
        events: list[tuple[str, int | None]] = []
        service._emit = lambda status, request_id=None: events.append((status, request_id))
        service._level = lambda _level: None
        service._spoken = spoken
        service._events = events
        service._qmod = qmod
        service._FakeOutputStream = FakeOutputStream
        service._ring_env = ring_s
        return service

    async def test_ring_threshold_soft_flush_no_typeerror(self) -> None:
        """RING=0.35 path must call queued_seconds as float (SF-RING-TYPEERROR regression)."""
        service = self._idle_service()
        g = service._chunk_grouper
        g.feed("Erster Satz.", 1)
        g.feed("Zweiter Satz gepuffert.", 1)
        self.assertEqual(g.buffered, 1)
        self.assertLessEqual(service._pcm_player.queued_seconds, 0.35)
        # Frag1 finished playing — idle only soft-flushes when pending==0.
        service._pending = 0
        service._spoken.clear()

        old_hold = service._qmod._IDLE_HOLD_MS
        service._qmod._IDLE_HOLD_MS = 50.0
        try:
            with patch.dict("os.environ", {"JARVIS_TTS_CHUNK_RING_FLUSH_S": "0.35"}):
                self.assertFalse(g.soft_deadline_due)
                task = asyncio.create_task(service._idle_when_finished(1))
                for _ in range(50):
                    if "Zweiter Satz gepuffert." in service._spoken:
                        break
                    await asyncio.sleep(0.02)
                self.assertIn("Zweiter Satz gepuffert.", service._spoken)
                self.assertEqual(g.buffered, 0)
                self.assertTrue(g.holding)
                if not task.done():
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                else:
                    await task
        finally:
            service._qmod._IDLE_HOLD_MS = old_hold

    async def test_soft_deadline_800ms_triggers_emit(self) -> None:
        clock = FakeClock()
        service = self._idle_service(hold_ms=800.0)
        # High ring so only deadline (not ring) can fire.
        high_ring = MagicMock()
        type(high_ring).queued_seconds = property(lambda self: 2.0)
        service._pcm_player = high_ring

        with patch("tts_service.time.perf_counter", clock.perf_counter):
            with patch("qwen_tts_service.time.perf_counter", clock.perf_counter):
                service._chunk_grouper.feed("A.", 1)
                service._chunk_grouper.feed("B buffered.", 1)
                service._pending = 0
                service._spoken.clear()
                clock.advance_ms(801)
                self.assertTrue(service._chunk_grouper.soft_deadline_due)
                self.assertTrue(service._emit_chunk_buffer(eos=False))
                self.assertIn("B buffered.", service._spoken)
                self.assertTrue(service._chunk_grouper.holding)
                self.assertEqual(service._chunk_grouper.buffered, 0)

    async def test_debounce_rearm_reschedules_idle(self) -> None:
        """When hold re-arms during debounce, a new idle waiter must be scheduled."""
        service = self._idle_service()
        service._chunk_grouper.release_hold()
        old_hold = service._qmod._IDLE_HOLD_MS
        service._qmod._IDLE_HOLD_MS = 120.0
        try:
            async def rearm_soon() -> None:
                await asyncio.sleep(0.03)
                service._chunk_grouper.arm_hold()

            rearm_t = asyncio.create_task(rearm_soon())
            await service._idle_when_finished(1)
            await rearm_t
            self.assertIsNotNone(service._idle_task)
            self.assertFalse(service._idle_task.done())
            self.assertNotIn(("TTS_IDLE", 1), service._events)
            service._idle_task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await service._idle_task
        finally:
            service._qmod._IDLE_HOLD_MS = old_hold
    async def test_full_idle_mark_end_drain_tts_idle_after_hold_clear(self) -> None:
        service = self._idle_service()
        service._chunk_grouper.reset()
        old_hold = service._qmod._IDLE_HOLD_MS
        service._qmod._IDLE_HOLD_MS = 30.0
        stream = service._FakeOutputStream.instances[-1]
        try:
            async def pump() -> None:
                for _ in range(60):
                    stream.pump(64)
                    await asyncio.sleep(0.01)

            pump_task = asyncio.create_task(pump())
            await service._idle_when_finished(1)
            await pump_task
            self.assertIn(("TTS_IDLE", 1), service._events)
            self.assertIsNone(service._pcm_player)
        finally:
            service._qmod._IDLE_HOLD_MS = old_hold


class DelayedFeedNoLossTests(unittest.TestCase):
    def test_delayed_feeds_then_eos_no_duplicate_no_loss(self) -> None:
        out: list[str] = []
        g = SpeechChunkGrouper(lambda t, r: out.append(t) or True, mode="hybrid_rest", max_hold_ms=800)
        g.feed("Eins.", 1)
        g.feed("Zwei.", 1)
        # Soft take (as idle would)
        joined, rid = g.take_buffered()
        g.arm_hold()
        self.assertEqual(joined, "Zwei.")
        out.append(joined)  # soft speak
        g.feed("Drei nach soft.", 1)
        self.assertTrue(g.flush())
        self.assertEqual(out, ["Eins.", "Zwei.", "Drei nach soft."])
        self.assertFalse(g.holding)

    def test_failed_speak_then_retry_eos(self) -> None:
        calls: list[str] = []
        results = iter([True, False, True])  # S1 ok, soft fail, EOS ok

        def speak2(t, r):
            calls.append(t)
            return next(results)

        g = SpeechChunkGrouper(speak2, mode="hybrid_rest", max_hold_ms=800)
        self.assertTrue(g.feed("S1.", 1))
        g.feed("S2.", 1)
        joined, rid = g.take_buffered()
        assert joined is not None
        self.assertFalse(speak2(joined, rid))
        g.rebuffer(joined, rid)
        self.assertEqual(g.buffered, 1)
        self.assertTrue(g.flush())
        self.assertEqual(calls, ["S1.", "S2.", "S2."])


if __name__ == "__main__":
    unittest.main()

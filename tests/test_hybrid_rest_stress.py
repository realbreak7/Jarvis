"""Adversarial unit/integration stress for SpeechChunkGrouper + hybrid_rest emit path.

No CUDA / no real qwentts.cpp: fake sync speak + FakeClock (perf_counter mock).
"""

from __future__ import annotations

import threading
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

from qwen_tts_service import QwenTTSService
from tts_service import SpeechChunkGrouper


class FakeClock:
    """Controllable stand-in for time.perf_counter (ms-resolution LLM pause sim)."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def perf_counter(self) -> float:
        return self.now

    def advance_ms(self, ms: float) -> None:
        self.now += float(ms) / 1000.0


class RecordingSpeak:
    """Synchronous speak sink used by grouper / service hooks."""

    def __init__(self, *, reject: set[str] | None = None) -> None:
        self.calls: list[tuple[str, int | None]] = []
        self.reject = reject or set()

    def __call__(self, text: str, request_id: int | None = None) -> bool:
        if text in self.reject:
            return False
        self.calls.append((text, request_id))
        return True

    @property
    def texts(self) -> list[str]:
        return [t for t, _ in self.calls]


def _grouper(
    speak: RecordingSpeak,
    *,
    max_hold_ms: float = 800.0,
    max_chars: int = 480,
) -> SpeechChunkGrouper:
    return SpeechChunkGrouper(
        speak,
        mode="hybrid_rest",
        max_hold_ms=max_hold_ms,
        max_chars=max_chars,
    )


class SoftDeadlineStressTests(unittest.TestCase):
    """LLM pause simulation: soft_deadline_due after max_hold_ms without sleeping."""

    def test_soft_deadline_fires_after_hold_ms(self) -> None:
        clock = FakeClock()
        speak = RecordingSpeak()
        g = _grouper(speak, max_hold_ms=800)
        with patch("tts_service.time.perf_counter", clock.perf_counter):
            g.feed("Erster Satz.", 1)
            g.feed("Langsamer Rest.", 1)
            self.assertFalse(g.soft_deadline_due)
            clock.advance_ms(799)
            self.assertFalse(g.soft_deadline_due)
            clock.advance_ms(2)
            self.assertTrue(g.soft_deadline_due)
            # Deadline alone does not emit — production idle loop calls soft flush.
            self.assertEqual(speak.texts, ["Erster Satz."])
            self.assertEqual(g.buffered, 1)

    def test_soft_deadline_clears_after_take(self) -> None:
        clock = FakeClock()
        speak = RecordingSpeak()
        g = _grouper(speak, max_hold_ms=100)
        with patch("tts_service.time.perf_counter", clock.perf_counter):
            g.feed("A.", 1)
            g.feed("B.", 1)
            clock.advance_ms(150)
            self.assertTrue(g.soft_deadline_due)
            joined, rid = g.take_buffered()
            self.assertEqual(joined, "B.")
            self.assertEqual(rid, 1)
            self.assertFalse(g.soft_deadline_due)
            self.assertTrue(g.holding)  # take keeps hold for enqueue race

    def test_soft_flush_then_rearm_deadline_on_next_feed(self) -> None:
        """After soft take+arm_hold, later text restarts the starvation timer."""
        clock = FakeClock()
        speak = RecordingSpeak()
        g = _grouper(speak, max_hold_ms=200)
        with patch("tts_service.time.perf_counter", clock.perf_counter):
            g.feed("S1.", 1)
            g.feed("S2.", 1)
            clock.advance_ms(250)
            self.assertTrue(g.soft_deadline_due)
            joined, _ = g.take_buffered()
            speak(joined or "", 1)
            g.arm_hold()
            self.assertFalse(g.soft_deadline_due)
            clock.advance_ms(500)  # empty buffer → still not due
            self.assertFalse(g.soft_deadline_due)
            g.feed("S3 nach Pause.", 1)
            self.assertFalse(g.soft_deadline_due)
            clock.advance_ms(199)
            self.assertFalse(g.soft_deadline_due)
            clock.advance_ms(2)
            self.assertTrue(g.soft_deadline_due)


class MaxCharsOverflowTests(unittest.TestCase):
    def test_overflow_emits_joined_keeps_holding(self) -> None:
        speak = RecordingSpeak()
        g = _grouper(speak, max_chars=24, max_hold_ms=60_000)
        g.feed("Kurz.", 1)
        long_rest = "Dies ist ein deutlich laengerer zweiter Satz."
        self.assertGreaterEqual(len(long_rest), 24)
        self.assertTrue(g.feed(long_rest, 1))
        self.assertEqual(speak.texts, ["Kurz.", long_rest])
        self.assertTrue(g.holding)
        self.assertEqual(g.buffered, 0)
        self.assertFalse(g.soft_deadline_due)

    def test_overflow_multi_fragment_join(self) -> None:
        speak = RecordingSpeak()
        g = _grouper(speak, max_chars=30, max_hold_ms=60_000)
        g.feed("Eins.", 1)
        g.feed("Zwei kurze.", 1)  # buffered, under cap
        self.assertEqual(speak.texts, ["Eins."])
        self.assertEqual(g.buffered, 1)
        # Third push crosses max_chars → emit joined buffer, hold stays.
        g.feed("Drei und noch mehr Text hier.", 1)
        self.assertEqual(len(speak.texts), 2)
        self.assertIn("Zwei kurze.", speak.texts[1])
        self.assertIn("Drei und noch mehr Text hier.", speak.texts[1])
        self.assertTrue(g.holding)
        self.assertEqual(g.buffered, 0)


class FeedAfterSoftTakeArmHoldTests(unittest.TestCase):
    def test_feed_after_soft_take_and_arm_hold_buffers_again(self) -> None:
        speak = RecordingSpeak()
        g = _grouper(speak)
        g.feed("First.", 7)
        g.feed("Buffered.", 7)
        joined, rid = g.take_buffered()
        self.assertEqual(joined, "Buffered.")
        self.assertEqual(rid, 7)
        self.assertTrue(g.holding)
        g.arm_hold()
        self.assertTrue(g.holding)
        self.assertTrue(g.feed("After soft.", 7))
        self.assertEqual(g.buffered, 1)
        self.assertEqual(speak.texts, ["First."])
        self.assertTrue(g.flush())
        self.assertEqual(speak.texts, ["First.", "After soft."])
        self.assertFalse(g.holding)


class EosEmptyFlushTests(unittest.TestCase):
    def test_eos_empty_flush_releases_hold_no_speak(self) -> None:
        speak = RecordingSpeak()
        g = _grouper(speak)
        g.feed("Nur erster Satz.", 1)
        self.assertTrue(g.holding)
        self.assertFalse(g.flush())
        self.assertEqual(speak.texts, ["Nur erster Satz."])
        self.assertFalse(g.holding)

    def test_double_empty_flush_idempotent(self) -> None:
        speak = RecordingSpeak()
        g = _grouper(speak)
        g.feed("A.", 1)
        self.assertFalse(g.flush())
        self.assertFalse(g.flush())
        self.assertEqual(speak.texts, ["A."])
        self.assertFalse(g.holding)


class StaleRequestIdTests(unittest.TestCase):
    def test_grouper_rejects_mismatched_request_while_buffering(self) -> None:
        speak = RecordingSpeak()
        g = _grouper(speak)
        g.feed("A.", 10)
        self.assertFalse(g.feed("Stale.", 99))
        self.assertEqual(g.buffered, 0)
        self.assertEqual(speak.texts, ["A."])

    def test_grouper_accepts_none_request_id_after_first(self) -> None:
        speak = RecordingSpeak()
        g = _grouper(speak)
        g.feed("A.", 10)
        self.assertTrue(g.feed("B.", None))
        self.assertEqual(g.buffered, 1)


class CancelResetDropsBufferTests(unittest.TestCase):
    def test_reset_drops_buffer_and_hold(self) -> None:
        speak = RecordingSpeak()
        g = _grouper(speak)
        g.feed("A.", 1)
        g.feed("B.", 1)
        g.feed("C.", 1)
        g.reset()
        self.assertEqual(g.buffered, 0)
        self.assertFalse(g.holding)
        self.assertFalse(g.soft_deadline_due)
        g.feed("Neu.", 2)
        self.assertEqual(speak.texts, ["A.", "Neu."])


class NoDuplicateDoubleFlushTests(unittest.TestCase):
    def test_double_flush_emits_once(self) -> None:
        speak = RecordingSpeak()
        g = _grouper(speak)
        g.feed("A.", 1)
        g.feed("B.", 1)
        g.feed("C.", 1)
        self.assertTrue(g.flush())
        self.assertFalse(g.flush())
        self.assertEqual(speak.texts, ["A.", "B. C."])
        self.assertFalse(g.holding)

    def test_take_then_flush_empty_no_duplicate(self) -> None:
        speak = RecordingSpeak()
        g = _grouper(speak)
        g.feed("A.", 1)
        g.feed("B.", 1)
        joined, _ = g.take_buffered()
        speak(joined or "", 1)
        # Production EOS after soft take: empty flush must not re-speak.
        self.assertFalse(g.flush())
        self.assertEqual(speak.texts, ["A.", "B."])


class SoftVsEosHoldSemanticsTests(unittest.TestCase):
    """soft (take+arm_hold) keeps idle gate; EOS flush() releases hold."""

    def test_soft_path_keeps_holding(self) -> None:
        speak = RecordingSpeak()
        g = _grouper(speak)
        g.feed("A.", 1)
        g.feed("B.", 1)
        joined, rid = g.take_buffered()
        self.assertIsNotNone(joined)
        speak(joined or "", rid)
        g.arm_hold()
        self.assertTrue(g.holding)
        self.assertEqual(g.buffered, 0)

    def test_eos_flush_releases_holding(self) -> None:
        speak = RecordingSpeak()
        g = _grouper(speak)
        g.feed("A.", 1)
        g.feed("B.", 1)
        self.assertTrue(g.flush())
        self.assertFalse(g.holding)

    def test_eos_empty_after_first_releases(self) -> None:
        speak = RecordingSpeak()
        g = _grouper(speak)
        g.feed("Only.", 1)
        self.assertFalse(g.flush())
        self.assertFalse(g.holding)

    def test_release_hold_does_not_clear_first_done(self) -> None:
        speak = RecordingSpeak()
        g = _grouper(speak)
        g.feed("A.", 1)
        g.release_hold()
        self.assertFalse(g.holding)
        # Next fragment still buffers (first already spoken).
        g.feed("B.", 1)
        self.assertEqual(speak.texts, ["A."])
        self.assertEqual(g.buffered, 1)
        self.assertTrue(g.holding)


class QwenHybridRestEmitStressTests(unittest.TestCase):
    """QwenTTSService._emit_chunk_buffer / speak / cancel without CUDA or worker thread."""

    def _bare_hybrid(self, speak: RecordingSpeak | None = None) -> QwenTTSService:
        mgr = MagicMock()
        mgr.ready = True
        mgr.config.base_url = "http://127.0.0.1:8095"
        mgr.config.instruct = "test"
        service = object.__new__(QwenTTSService)
        service.manager = mgr
        service.config = mgr.config
        service.on_status = None
        service.on_level = None
        service.on_first_audio = None
        service.on_timing = None
        service.on_response_failed = None
        service._stopped = False
        service._enabled = True
        service._pending = 0
        service._play_until = 0.0
        service._pcm_player = None
        service._pcm_lock = threading.Lock()
        service._current = None
        service._active_request = 1
        service._request_lock = threading.Lock()
        service._idle_task = None
        service._first_audio_emitted = False
        service._first_pcm_emitted = False
        service._pinned_language = None
        service._warmed = False
        service._kill_lock = None
        service._slots = None  # type: ignore[assignment]
        service._client = None
        service._loop = None  # type: ignore[assignment]
        service.PCM_RATE = 24000
        service.PCM_PREBUFFER_MS = 90
        sink = speak or RecordingSpeak()
        service._sync_speak = sink  # type: ignore[attr-defined]
        service._chunk_grouper = SpeechChunkGrouper(
            lambda t, r: service._speak_direct(t, r),
            mode="hybrid_rest",
            max_hold_ms=800,
            max_chars=480,
        )
        service._release_chunk_hold_after_enqueue = False

        def speak_direct(text: str, request_id: int | None = None) -> bool:
            if not service._enabled or not (text := text.strip()) or service._stopped:
                return False
            with service._request_lock:
                if request_id is not None and request_id != service._active_request:
                    return False
            return sink(text, request_id)

        service._speak_direct = speak_direct  # type: ignore[method-assign]
        return service

    def test_soft_emit_arms_hold_eos_sets_release_flag(self) -> None:
        sink = RecordingSpeak()
        svc = self._bare_hybrid(sink)
        svc._active_request = 1
        self.assertTrue(svc.speak("Erster.", 1))
        self.assertTrue(svc.speak("Rest eins.", 1))
        self.assertTrue(svc._chunk_grouper.holding)
        self.assertTrue(svc._emit_chunk_buffer(eos=False))
        self.assertTrue(svc._chunk_grouper.holding)
        self.assertFalse(svc._release_chunk_hold_after_enqueue)
        self.assertEqual(sink.texts, ["Erster.", "Rest eins."])

        self.assertTrue(svc.speak("Noch mehr.", 1))
        self.assertTrue(svc._emit_chunk_buffer(eos=True))
        self.assertTrue(svc._release_chunk_hold_after_enqueue)
        # Hold still true until enqueue would release (we stubbed speak_direct sync).
        self.assertTrue(svc._chunk_grouper.holding)
        self.assertEqual(sink.texts[-1], "Noch mehr.")

    def test_eos_empty_flush_releases_hold(self) -> None:
        sink = RecordingSpeak()
        svc = self._bare_hybrid(sink)
        svc.speak("Nur einer.", 1)
        self.assertFalse(svc.flush_speech_chunks())
        self.assertFalse(svc._chunk_grouper.holding)
        self.assertEqual(sink.texts, ["Nur einer."])

    def test_double_flush_speech_chunks_no_duplicate(self) -> None:
        sink = RecordingSpeak()
        svc = self._bare_hybrid(sink)
        svc.speak("A.", 1)
        svc.speak("B.", 1)
        self.assertTrue(svc.flush_speech_chunks())
        self.assertFalse(svc.flush_speech_chunks())
        self.assertEqual(sink.texts, ["A.", "B."])

    def test_stale_request_id_rejected_by_speak(self) -> None:
        sink = RecordingSpeak()
        svc = self._bare_hybrid(sink)
        svc._active_request = 5
        self.assertTrue(svc.speak("Ok.", 5))
        self.assertFalse(svc.speak("Alt.", 4))
        self.assertEqual(sink.texts, ["Ok."])
        self.assertEqual(svc._chunk_grouper.buffered, 0)

    def test_cancel_resets_buffer_without_loop(self) -> None:
        sink = RecordingSpeak()
        svc = self._bare_hybrid(sink)
        svc.speak("A.", 1)
        svc.speak("B.", 1)
        self.assertEqual(svc._chunk_grouper.buffered, 1)
        with patch("qwen_tts_service.asyncio.run_coroutine_threadsafe") as rcts:
            fut = MagicMock()
            rcts.return_value = fut

            def _close_coro(coro: Any, *_a: Any, **_k: Any) -> MagicMock:
                coro.close()
                return fut

            rcts.side_effect = _close_coro
            svc.cancel(1, wait=True)
            fut.result.assert_called()
        self.assertEqual(svc._chunk_grouper.buffered, 0)
        self.assertFalse(svc._chunk_grouper.holding)
        self.assertIsNone(svc._active_request)
        self.assertFalse(svc._release_chunk_hold_after_enqueue)

    def test_feed_after_service_soft_flush(self) -> None:
        sink = RecordingSpeak()
        svc = self._bare_hybrid(sink)
        svc.speak("S1.", 1)
        svc.speak("S2.", 1)
        self.assertTrue(svc._emit_chunk_buffer(eos=False))
        self.assertTrue(svc._chunk_grouper.holding)
        self.assertTrue(svc.speak("S3 after soft.", 1))
        self.assertEqual(svc._chunk_grouper.buffered, 1)
        self.assertTrue(svc.flush_speech_chunks())
        self.assertEqual(sink.texts, ["S1.", "S2.", "S3 after soft."])

    def test_disabled_emit_resets_grouper(self) -> None:
        sink = RecordingSpeak()
        svc = self._bare_hybrid(sink)
        svc.speak("A.", 1)
        svc.speak("B.", 1)
        svc._enabled = False
        self.assertFalse(svc._emit_chunk_buffer(eos=True))
        self.assertEqual(svc._chunk_grouper.buffered, 0)
        self.assertFalse(svc._chunk_grouper.holding)

    def test_soft_deadline_via_idle_path_simulation(self) -> None:
        """Simulate _idle_when_finished soft branch: deadline → _emit_chunk_buffer(eos=False)."""
        clock = FakeClock()
        sink = RecordingSpeak()
        svc = self._bare_hybrid(sink)
        svc._chunk_grouper = SpeechChunkGrouper(
            svc._speak_direct,
            mode="hybrid_rest",
            max_hold_ms=100,
            max_chars=480,
        )
        with patch("tts_service.time.perf_counter", clock.perf_counter):
            svc.speak("S1.", 1)
            svc.speak("S2 buffered.", 1)
            clock.advance_ms(120)
            self.assertTrue(svc._chunk_grouper.soft_deadline_due)
            # Mirror production soft branch (no ring / pending).
            self.assertTrue(svc._emit_chunk_buffer(eos=False))
            self.assertTrue(svc._chunk_grouper.holding)
            self.assertEqual(sink.texts, ["S1.", "S2 buffered."])
            self.assertEqual(svc._chunk_grouper.buffered, 0)


if __name__ == "__main__":
    unittest.main()

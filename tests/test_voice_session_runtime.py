"""Runtime-facing voice-session regressions (Qt thread affinity + non-blocking stop)."""

from __future__ import annotations

import threading
import time
import unittest
from types import SimpleNamespace
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal, Slot
from PySide6.QtWidgets import QApplication

from gui import Bridge
from stt_service import VoiceActivitySTT


class _FakeLatency:
    def begin_turn(self, **_meta: Any) -> None:
        return None

    def mark(self, *_a: Any, **_k: Any) -> None:
        return None

    def finish(self, **meta: Any) -> dict[str, Any]:
        return {"stages_ms": {}, "meta": meta}

    def interrupt(self) -> None:
        return None

    def interrupt_done(self) -> None:
        return None


class _FakeVoice:
    def __init__(self) -> None:
        self.mode = "idle"
        self.starts = 0
        self.stops = 0
        self.stop_joins: list[bool] = []
        self._last_finalize_meta: dict[str, Any] = {}

    def start(self) -> None:
        self.starts += 1
        self.mode = "listen"

    def stop(self, *, join: bool = True, join_timeout: float = 8.0) -> None:
        self.stops += 1
        self.stop_joins.append(join)
        self.mode = "idle"


class _Host(QObject):
    """Minimal Bridge stand-in that owns Qt timers on the GUI thread."""

    ttsStatusReceived = Signal(str, object)
    voiceResumeRequested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.voice = _FakeVoice()
        self.voice_active = False
        self.voice_streaming = False
        self.voice_queue: list[str] = []
        self._tts_active = False
        self._first_tts_enqueued = False
        self._active_stream_id: int | None = None
        self._active_input_mode: str | None = None
        self._pending_barge_listen = False
        self._voice_session = False
        self._voice_session_id = 0
        self._voice_resume_generation = 0
        self._voice_settle_ms = 50
        self._voice_settle_timer = None
        self._tts_idle_handled = False
        self._unclear_apology_active = False
        self._mic_start_failures = 0
        self._stt_cold = False
        self._prepare_job = None
        self._job = None
        self._stream_sequence = 0
        self.state = "idle"
        self._events: list[tuple[Any, ...]] = []
        self._voice_latency = _FakeLatency()
        self._logs: list[dict[str, Any]] = []
        self.tts = SimpleNamespace(cancel=lambda *_a, **_k: None)
        self.ttsStatusReceived.connect(self._on_tts_status_main)
        self.voiceResumeRequested.connect(self._schedule_voice_resume)

    def emit(self, *args: Any) -> None:
        self._events.append(args)

    def _clear_activity(self, *_a: Any) -> None:
        return None

    def _begin_activity(self, *_a: Any, **_k: Any) -> int:
        return 1

    def _activity(self, *_a: Any, **_k: Any) -> None:
        return None

    def set_state(self, state: str) -> None:
        self.state = state

    def _status(self, status: str) -> None:
        self._events.append(("status", status))

    def _voice_session_log(self, event: str, **meta: Any) -> None:
        self._logs.append({"event": event, **meta})

    @Slot(str, object)
    def _on_tts_status_main(self, status: str, stream_id: object) -> None:
        sid = None if stream_id is None else int(stream_id)  # type: ignore[arg-type]
        Bridge._tts_status(self, status, sid)

    def _tts_response_pending(self) -> bool:
        return Bridge._tts_response_pending(self)

    def _cancel_voice_settle(self) -> None:
        Bridge._cancel_voice_settle(self)

    def _schedule_voice_resume(self) -> None:
        Bridge._schedule_voice_resume(self)

    def _voice_resume_after_settle(self, generation: int) -> None:
        Bridge._voice_resume_after_settle(self, generation)

    def _begin_voice_listen(self, *, cold: bool = False) -> None:
        Bridge._begin_voice_listen(self, cold=cold)

    def _start_voice_session(self) -> None:
        Bridge._start_voice_session(self)

    def _end_voice_session(self, *, reason: str = "manual") -> None:
        Bridge._end_voice_session(self, reason=reason)

    def _interrupt_current(self, message: str | None) -> None:
        Bridge._interrupt_current(self, message)


class VoiceSessionRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _pump(self, ms: int = 80) -> None:
        deadline = time.monotonic() + (ms / 1000.0)
        while time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.005)

    def test_tts_idle_from_worker_thread_resumes_on_qt_thread(self) -> None:
        """Regression: QTimer must not be created on the TTS worker thread."""
        host = _Host()
        Bridge._start_voice_session(host)
        self.assertEqual(host.state, "listening")
        host.voice.mode = "idle"
        host.voice_active = False
        host._active_stream_id = 11
        host._active_input_mode = "voice"
        host._first_tts_enqueued = True
        host._tts_active = True
        host.state = "speaking"
        starts_before = host.voice.starts
        errors: list[str] = []

        def worker() -> None:
            try:
                # Same path as JarvisTTS._emit from the asyncio TTS loop thread.
                host.ttsStatusReceived.emit("TTS_IDLE", 11)
            except Exception as error:  # pragma: no cover
                errors.append(str(error))

        thread = threading.Thread(target=worker, name="jarvis-tts-test")
        thread.start()
        thread.join(timeout=2.0)
        self._pump(120)
        self.assertEqual(errors, [])
        self.assertTrue(host._voice_session)
        self.assertEqual(host.state, "listening")
        self.assertEqual(host.voice.starts, starts_before + 1)
        self.assertTrue(any(row["event"] == "schedule_resume" for row in host._logs))
        self.assertTrue(any(row["event"] == "resume_listen" for row in host._logs))

    def test_three_exchanges_via_marshalled_tts_idle(self) -> None:
        host = _Host()
        host._voice_settle_ms = 20
        Bridge._start_voice_session(host)
        for turn in range(1, 4):
            host.voice.mode = "idle"
            host.voice_active = False
            host._active_stream_id = turn
            host._active_input_mode = "voice"
            host._first_tts_enqueued = True
            host._tts_active = True
            host._tts_idle_handled = False
            host.state = "speaking"
            host.ttsStatusReceived.emit("TTS_IDLE", turn)
            self._pump(80)
            self.assertEqual(host.state, "listening", f"turn={turn}")
            self.assertTrue(host._voice_session, f"turn={turn}")
        self.assertEqual(host.voice.starts, 4)  # start + 3 resumes

    def test_manual_stop_uses_nonblocking_stt_join(self) -> None:
        host = _Host()
        Bridge._start_voice_session(host)
        host._tts_active = True
        host._first_tts_enqueued = True
        host._active_stream_id = 3
        host.state = "speaking"
        t0 = time.perf_counter()
        Bridge.toggleVoice(host)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertFalse(host._voice_session)
        self.assertIn(False, host.voice.stop_joins)
        self.assertLess(elapsed_ms, 200.0)

    def test_stt_stop_join_false_returns_before_worker_finishes(self) -> None:
        stt = VoiceActivitySTT(on_transcript=lambda _t: None)
        released = threading.Event()
        finished = threading.Event()

        def worker() -> None:
            released.wait(timeout=2.0)
            time.sleep(0.25)
            finished.set()

        thread = threading.Thread(target=worker, name="jarvis-stt-slow", daemon=True)
        stt._worker = thread
        stt.running = True
        stt.mode = "listen"
        thread.start()
        released.set()
        t0 = time.perf_counter()
        stt.stop(join=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 100.0)
        self.assertFalse(finished.is_set())
        finished.wait(timeout=2.0)
        self.assertTrue(finished.is_set())

    def test_repeated_start_stop_stays_responsive(self) -> None:
        host = _Host()
        for _ in range(5):
            t0 = time.perf_counter()
            Bridge._start_voice_session(host)
            Bridge._end_voice_session(host, reason="manual")
            self.assertLess((time.perf_counter() - t0) * 1000.0, 150.0)
            self.assertFalse(host._voice_session)
            self.assertEqual(host.state, "idle")

    def test_schedule_resume_from_async_worker_thread(self) -> None:
        """_voice_done / stream errors run on asyncio thread — must marshal QTimer."""
        host = _Host()
        host._voice_settle_ms = 30
        Bridge._start_voice_session(host)
        host.voice.mode = "idle"
        host.voice_active = False
        starts_before = host.voice.starts
        errors: list[str] = []

        def worker() -> None:
            try:
                Bridge._schedule_voice_resume(host)
            except Exception as error:  # pragma: no cover
                errors.append(str(error))

        thread = threading.Thread(target=worker, name="jarvis-async-test")
        thread.start()
        thread.join(timeout=2.0)
        self._pump(100)
        self.assertEqual(errors, [])
        self.assertTrue(host._voice_session)
        self.assertEqual(host.state, "listening")
        self.assertEqual(host.voice.starts, starts_before + 1)


if __name__ == "__main__":
    unittest.main()

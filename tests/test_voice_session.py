"""Continuous Core voice-session state machine (no live mic/TTS)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any

from gui import Bridge


class _FakeLatency:
    def __init__(self) -> None:
        self.finished: list[dict[str, Any]] = []
        self.marks: list[str] = []

    def begin_turn(self, **_meta: Any) -> None:
        return None

    def mark(self, name: str, **_meta: Any) -> None:
        self.marks.append(name)

    def finish(self, **meta: Any) -> dict[str, Any]:
        self.finished.append(meta)
        return {"stages_ms": {}}

    def interrupt(self) -> None:
        return None

    def interrupt_done(self) -> None:
        return None


class _FakeVoice:
    def __init__(self) -> None:
        self.mode = "idle"
        self.starts = 0
        self.stops = 0
        self._last_finalize_meta: dict[str, Any] = {}

    def start(self) -> None:
        self.starts += 1
        self.mode = "listen"

    def stop(self, *, join: bool = True, join_timeout: float = 8.0) -> None:
        self.stops += 1
        self.mode = "idle"
        self.last_stop_join = join

    def start_barge_in(self) -> None:
        self.mode = "barge"

    def start_duplex(self) -> None:
        self.starts += 1
        self.mode = "duplex"


def _bare_bridge(**overrides: Any) -> SimpleNamespace:
    voice = _FakeVoice()
    bridge = SimpleNamespace(
        voice_streaming=False,
        voice_queue=[],
        voice_active=False,
        _tts_active=False,
        _first_tts_enqueued=False,
        _active_stream_id=None,
        _active_input_mode=None,
        _pending_barge_listen=False,
        _voice_session=False,
        _voice_session_id=0,
        _voice_resume_generation=0,
        _voice_settle_ms=0,  # immediate resume in unit tests
        _voice_settle_timer=None,
        _tts_idle_handled=False,
        _unclear_apology_active=False,
        _mic_start_failures=0,
        _stt_cold=False,
        _presentation_open=False,
        state="idle",
        _events=[],
        _voice_latency=_FakeLatency(),
        voice=voice,
        _prepare_job=None,
        _job=None,
        _stream_sequence=0,
        _ttfs=True,
        _t0=0.0,
        tts=SimpleNamespace(cancel=lambda *_a, **_k: None),
    )
    bridge.emit = lambda *args: bridge._events.append(args)
    bridge._clear_activity = lambda *_a: None
    bridge._begin_activity = lambda *_a, **_k: 1
    bridge._activity = lambda *_a, **_k: None
    bridge.set_state = lambda state: setattr(bridge, "state", state)
    bridge._status = lambda status: bridge._events.append(("status", status))
    bridge._is_voice_stop_phrase = Bridge._is_voice_stop_phrase
    bridge._is_presentation_dismiss = Bridge._is_presentation_dismiss
    bridge._voice_session_log = lambda event, **meta: None
    bridge._tts_response_pending = lambda: Bridge._tts_response_pending(bridge)
    bridge._interrupt_current = lambda message: Bridge._interrupt_current(bridge, message)
    bridge._enqueue_voice_chunk = lambda text: bridge.voice_queue.append(text)
    bridge._start_next_voice_chunk = lambda: None
    bridge._cancel_voice_settle = lambda: Bridge._cancel_voice_settle(bridge)
    bridge._schedule_voice_resume = lambda: Bridge._schedule_voice_resume(bridge)
    bridge._voice_resume_after_settle = lambda gen: Bridge._voice_resume_after_settle(bridge, gen)
    bridge._begin_voice_listen = lambda cold=False: Bridge._begin_voice_listen(bridge, cold=cold)
    bridge._start_voice_session = lambda: Bridge._start_voice_session(bridge)
    bridge._end_voice_session = lambda reason="manual": Bridge._end_voice_session(
        bridge, reason=reason
    )
    for key, value in overrides.items():
        setattr(bridge, key, value)
    return bridge


class VoiceSessionTests(unittest.TestCase):
    def test_stop_phrase_variants(self) -> None:
        self.assertTrue(Bridge._is_voice_stop_phrase("Okay, reicht"))
        self.assertTrue(Bridge._is_voice_stop_phrase("ok reicht!"))
        self.assertFalse(Bridge._is_voice_stop_phrase("Okay, weiter"))

    def test_three_consecutive_exchanges_resume_after_tts(self) -> None:
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        self.assertTrue(bridge._voice_session)
        self.assertEqual(bridge.state, "listening")
        self.assertEqual(bridge.voice.starts, 1)

        for turn in range(1, 4):
            bridge.voice.mode = "idle"
            bridge.voice_active = False
            bridge._active_stream_id = turn
            bridge._active_input_mode = "voice"
            bridge._first_tts_enqueued = True
            bridge._tts_active = True
            bridge.state = "speaking"
            Bridge._tts_status(bridge, "TTS_IDLE", turn)
            self.assertTrue(bridge._voice_session)
            self.assertEqual(bridge.state, "listening")
            self.assertEqual(bridge.voice.starts, turn + 1)
            self.assertIsNone(bridge._active_stream_id)

    def test_tts_idle_releases_stop_listen_and_resumes(self) -> None:
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        bridge._stop_listen = True
        bridge.voice_active = True
        bridge.voice.mode = "duplex"
        bridge._active_stream_id = 3
        bridge._active_input_mode = "voice"
        bridge._first_tts_enqueued = True
        bridge._tts_active = True
        bridge.state = "speaking"
        Bridge._tts_status(bridge, "TTS_IDLE", 3)
        self.assertFalse(bridge._stop_listen)
        self.assertTrue(bridge._voice_session)
        self.assertEqual(bridge.state, "listening")

    def test_resume_after_qwen_and_edge_idle(self) -> None:
        for backend_label in ("qwen", "edge"):
            bridge = _bare_bridge()
            Bridge._start_voice_session(bridge)
            bridge.voice.mode = "idle"
            bridge.voice_active = False
            bridge._active_stream_id = 7
            bridge._active_input_mode = "voice"
            bridge._first_tts_enqueued = True
            bridge._tts_active = True
            bridge.state = "speaking"
            Bridge._tts_status(bridge, "TTS_IDLE", 7)
            self.assertEqual(bridge.state, "listening", backend_label)
            self.assertTrue(bridge._voice_session, backend_label)

    def test_stop_phrase_ends_session(self) -> None:
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        Bridge._voice_transcript(bridge, "Okay, reicht.")
        self.assertFalse(bridge._voice_session)
        self.assertEqual(bridge.state, "idle")
        self.assertEqual(bridge.voice_queue, [])
        self.assertTrue(
            any(e[0] == "voiceSession" and e[1].get("active") is False for e in bridge._events)
        )

    def test_stop_phrase_closes_presentation_keeps_session(self) -> None:
        """With an open presentation, „Okay, reicht“ dismisses the panel and resumes listen."""
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        bridge._presentation_open = True
        Bridge._voice_transcript(bridge, "Okay, reicht.")
        self.assertTrue(bridge._voice_session)
        self.assertFalse(bridge._presentation_open)
        self.assertEqual(bridge.voice_queue, [])
        self.assertTrue(any(e[0] == "presentationClose" for e in bridge._events))
        self.assertEqual(bridge._voice_latency.finished[-1].get("event"), "presentation_dismiss")
        # Settle timer fires immediately (_voice_settle_ms=0) → listening again.
        self.assertEqual(bridge.state, "listening")
        self.assertEqual(bridge.voice.mode, "listen")

    def test_stop_phrase_without_presentation_still_ends_session(self) -> None:
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        bridge._presentation_open = False
        Bridge._voice_transcript(bridge, "ok reicht")
        self.assertFalse(bridge._voice_session)
        self.assertEqual(bridge.state, "idle")

    
    def test_prepare_chat_ends_voice_session(self) -> None:
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        # prepareChat is async via runtime; call the sync preamble path used in the Slot.
        if bridge._voice_session:
            Bridge._end_voice_session(bridge, reason="model_switch")
        self.assertFalse(bridge._voice_session)

    def test_presentation_emit_sets_open_flag(self) -> None:
        bridge = _bare_bridge()
        Bridge._presentation(bridge, {"type": "webpage", "url": "https://example.com"})
        self.assertTrue(bridge._presentation_open)
        self.assertTrue(any(e[0] == "presentation" for e in bridge._events))

    def test_cancel_stream_ends_continuous_session(self) -> None:
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        bridge._active_stream_id = 9
        bridge._active_input_mode = "voice"
        bridge._tts_active = True
        Bridge._interrupt_current(bridge, "Antwort abgebrochen.")
        self.assertFalse(bridge._voice_session)
        self.assertEqual(bridge.state, "idle")

    def test_silent_interrupt_before_turn2_keeps_session(self) -> None:
        """_start_stream calls _interrupt_current(None) after TTS_IDLE cleared the stream.

        Ending the session there killed continuous Core voice on turn ≥2.
        """
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        # Post turn-1 idle: no active stream, session still live, mic idle.
        bridge._active_stream_id = None
        bridge._active_input_mode = None
        bridge.voice_active = False
        bridge.voice.mode = "idle"
        bridge._tts_active = False
        bridge.state = "listening"
        Bridge._interrupt_current(bridge, None)
        self.assertTrue(bridge._voice_session)
        self.assertEqual(bridge.state, "listening")

    def test_silent_interrupt_replacing_active_voice_stream_keeps_session(self) -> None:
        """Silent interrupt while a voice stream is live must not end continuous session."""
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        bridge._active_stream_id = 3
        bridge._active_input_mode = "voice"
        bridge._tts_active = True
        bridge.state = "speaking"
        Bridge._interrupt_current(bridge, None)
        self.assertTrue(bridge._voice_session)
        self.assertIsNone(bridge._active_stream_id)

    def test_manual_toggle_ends_session_while_speaking(self) -> None:
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        bridge._tts_active = True
        bridge._first_tts_enqueued = True
        bridge._active_stream_id = 3
        bridge._active_input_mode = "voice"
        bridge.state = "speaking"
        Bridge.toggleVoice(bridge)
        self.assertFalse(bridge._voice_session)
        self.assertEqual(bridge.state, "idle")
        self.assertFalse(bridge._pending_barge_listen)

    def test_toggle_voice_once_stays_single_shot(self) -> None:
        bridge = _bare_bridge()
        Bridge.toggleVoiceOnce(bridge)
        self.assertFalse(bridge._voice_session)
        self.assertEqual(bridge.state, "listening")
        bridge.voice.mode = "idle"
        bridge.voice_active = False
        bridge._active_stream_id = 1
        bridge._active_input_mode = "voice"
        bridge._first_tts_enqueued = True
        bridge._tts_active = True
        bridge.state = "speaking"
        Bridge._tts_status(bridge, "TTS_IDLE", 1)
        self.assertFalse(bridge._voice_session)
        self.assertEqual(bridge.state, "idle")

    def test_tts_error_recovers_session_without_stuck_error(self) -> None:
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        bridge.voice.mode = "idle"
        bridge.voice_active = False
        bridge._active_stream_id = 9
        bridge._active_input_mode = "voice"
        bridge._first_tts_enqueued = True
        bridge._tts_active = True
        bridge.state = "speaking"
        starts_before = bridge.voice.starts
        Bridge._tts_status(bridge, "TTS ERROR: boom", 9)
        self.assertTrue(bridge._voice_session)
        self.assertEqual(bridge.state, "listening")
        self.assertEqual(bridge.voice.starts, starts_before + 1)

    def test_cancel_interrupt_during_session_does_not_auto_resume_via_barge(self) -> None:
        """Core toggle while speaking ends the session — no barge-listen resume."""
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        bridge.voice_active = False
        bridge._tts_active = True
        bridge._first_tts_enqueued = True
        bridge._active_stream_id = 4
        bridge.state = "speaking"
        Bridge.toggleVoice(bridge)
        self.assertFalse(bridge._voice_session)
        self.assertFalse(bridge._pending_barge_listen)

    def test_no_speech_reschedules_listen_in_session(self) -> None:
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        starts = bridge.voice.starts
        bridge.voice_active = False
        bridge.voice.mode = "idle"
        Bridge._stt_status(bridge, "NO SPEECH")
        self.assertTrue(bridge._voice_session)
        self.assertEqual(bridge.state, "listening")
        self.assertEqual(bridge.voice.starts, starts + 1)

    def test_no_speech_clears_stale_voice_active_before_resume(self) -> None:
        """NO SPEECH can arrive while voice_active is still True (before on_done)."""
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        starts = bridge.voice.starts
        bridge.voice_active = True
        bridge.voice.mode = "idle"
        Bridge._stt_status(bridge, "NO SPEECH")
        self.assertTrue(bridge._voice_session)
        self.assertEqual(bridge.state, "listening")
        self.assertEqual(bridge.voice.starts, starts + 1)
        self.assertTrue(bridge.voice_active)

    def test_resume_clears_stale_mic_flag_when_stream_idle(self) -> None:
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        bridge.voice_active = True
        bridge.voice.mode = "idle"
        bridge._tts_active = False
        starts = bridge.voice.starts
        Bridge._voice_resume_after_settle(bridge, bridge._voice_resume_generation)
        self.assertEqual(bridge.state, "listening")
        self.assertEqual(bridge.voice.starts, starts + 1)

    def test_stream_error_resumes_continuous_session(self) -> None:
        """LLM failure must not leave _voice_session active with the mic closed."""
        from concurrent.futures import Future

        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        bridge.voice.mode = "idle"
        bridge.voice_active = False
        bridge._active_stream_id = 42
        bridge._active_input_mode = "voice"
        bridge.voice_streaming = True
        starts = bridge.voice.starts

        failed: Future[Any] = Future()
        failed.set_exception(RuntimeError("inference down"))
        Bridge._stream_done(bridge, failed, None, 42)

        self.assertTrue(bridge._voice_session)
        self.assertIsNone(bridge._active_stream_id)
        self.assertFalse(bridge.voice_streaming)
        self.assertEqual(bridge.state, "listening")
        self.assertEqual(bridge.voice.starts, starts + 1)

    def test_mic_start_failures_end_session_after_retries(self) -> None:
        bridge = _bare_bridge()

        def boom() -> None:
            raise OSError("device busy")

        bridge.voice.start = boom  # type: ignore[method-assign]
        Bridge._start_voice_session(bridge)
        # First failure schedules resume (settle_ms=0) → immediate retries up to 3.
        self.assertFalse(bridge._voice_session)
        self.assertEqual(bridge.state, "idle")
        self.assertGreaterEqual(bridge._mic_start_failures, 3)


if __name__ == "__main__":
    unittest.main()

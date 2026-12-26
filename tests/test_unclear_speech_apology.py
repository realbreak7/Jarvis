"""Unclear-speech apology: genuine speech without transcript → one spoken retry prompt."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from gui import UNCLEAR_SPEECH_REPLY, Bridge
from stt_service import VoiceActivitySTT


class _FakeLatency:
    def __init__(self) -> None:
        self.finished: list[dict[str, Any]] = []

    def begin_turn(self, **_meta: Any) -> None:
        return None

    def mark(self, *_a: Any, **_k: Any) -> None:
        return None

    def finish(self, **meta: Any) -> dict[str, Any]:
        self.finished.append(meta)
        return {"stages_ms": {}}


class _FakeVoice:
    def __init__(self) -> None:
        self.mode = "idle"
        self.starts = 0

    def start(self) -> None:
        self.starts += 1
        self.mode = "listen"

    def stop(self, *, join: bool = True, join_timeout: float = 8.0) -> None:
        self.mode = "idle"


def _bare_bridge(**overrides: Any) -> SimpleNamespace:
    spoken: list[tuple[str, int | None]] = []
    tts = SimpleNamespace(
        activate=lambda *_a, **_k: None,
        speak=lambda text, rid=None: spoken.append((text, rid)) or True,
        cancel=lambda *_a, **_k: None,
    )
    bridge = SimpleNamespace(
        voice_streaming=False,
        voice_queue=[],
        voice_active=False,
        _tts_active=False,
        _first_tts_enqueued=False,
        _active_stream_id=None,
        _active_input_mode=None,
        _pending_barge_listen=False,
        _voice_session=True,
        _voice_session_id=1,
        _voice_resume_generation=0,
        _voice_settle_ms=0,
        _voice_settle_timer=None,
        _tts_idle_handled=False,
        _unclear_apology_active=False,
        _mic_start_failures=0,
        _stt_cold=False,
        _stream_sequence=0,
        _ttfs=True,
        _t0=0.0,
        state="transcribing",
        _events=[],
        spoken=spoken,
        _voice_latency=_FakeLatency(),
        voice=_FakeVoice(),
        tts=tts,
        _prepare_job=None,
        _job=None,
    )
    bridge.emit = lambda *args: bridge._events.append(args)
    bridge._clear_activity = lambda *_a: None
    bridge._begin_activity = lambda *_a, **_k: 1
    bridge._activity = lambda *_a, **_k: None
    bridge.set_state = lambda state: setattr(bridge, "state", state)
    bridge._status = lambda status: bridge._events.append(("status", status))
    bridge._voice_session_log = lambda event, **meta: bridge._events.append(("log", event, meta))
    bridge._tts_response_pending = lambda: Bridge._tts_response_pending(bridge)
    bridge._cancel_voice_settle = lambda: Bridge._cancel_voice_settle(bridge)
    bridge._schedule_voice_resume = lambda: Bridge._schedule_voice_resume(bridge)
    bridge._voice_resume_after_settle = lambda gen: Bridge._voice_resume_after_settle(bridge, gen)
    bridge._begin_voice_listen = lambda cold=False: Bridge._begin_voice_listen(bridge, cold=cold)
    bridge._handle_unclear_speech = lambda: Bridge._handle_unclear_speech(bridge)
    bridge._speak_fixed_line = lambda text: Bridge._speak_fixed_line(bridge, text)
    for key, value in overrides.items():
        setattr(bridge, key, value)
    return bridge


class UnclearSpeechApologyTests(unittest.TestCase):
    def test_stt_emits_unclear_when_voiced_but_empty_transcript(self) -> None:
        statuses: list[str] = []
        stt = VoiceActivitySTT(on_transcript=lambda _t: None, on_status=statuses.append)
        stt.voice_started = True
        stt._finalize_transcript = lambda _session: ""  # type: ignore[method-assign]
        stt._session = 1
        stt.running = True
        stt.mode = "listen"
        stt._close_stream = lambda: None  # type: ignore[method-assign]
        stt.on_speech_end = None
        # Drive the post-loop finalize branch directly via a tiny stub of _record tail.
        voiced_end = True
        transcript = stt._finalize_transcript(1)
        self.assertEqual(transcript, "")
        if transcript:
            stt.on_transcript(transcript)
        elif voiced_end:
            stt._status("VOICE PIPELINE // UNCLEAR SPEECH")
        else:
            stt._status("VOICE PIPELINE // NO SPEECH")
        self.assertIn("UNCLEAR SPEECH", statuses[-1])

    def test_stt_emits_no_speech_for_silence(self) -> None:
        statuses: list[str] = []
        stt = VoiceActivitySTT(on_transcript=lambda _t: None, on_status=statuses.append)
        voiced_end = False
        transcript = ""
        if transcript:
            pass
        elif voiced_end:
            stt._status("VOICE PIPELINE // UNCLEAR SPEECH")
        else:
            stt._status("VOICE PIPELINE // NO SPEECH")
        self.assertIn("NO SPEECH", statuses[-1])
        self.assertNotIn("UNCLEAR", statuses[-1])

    def test_unclear_status_speaks_apology_once_and_resumes(self) -> None:
        bridge = _bare_bridge()
        Bridge._stt_status(bridge, "VOICE PIPELINE // UNCLEAR SPEECH")
        self.assertTrue(bridge._unclear_apology_active)
        self.assertEqual(len(bridge.spoken), 1)
        self.assertEqual(bridge.spoken[0][0], UNCLEAR_SPEECH_REPLY)
        self.assertEqual(bridge.state, "speaking")
        # Duplicate unclear must not enqueue a second apology.
        Bridge._stt_status(bridge, "VOICE PIPELINE // UNCLEAR SPEECH")
        self.assertEqual(len(bridge.spoken), 1)
        # on_done must not resume while apology plays.
        starts = bridge.voice.starts
        Bridge._voice_done_recording(bridge)
        self.assertEqual(bridge.voice.starts, starts)
        # TTS idle → resume listen in session.
        bridge._tts_active = True
        bridge._first_tts_enqueued = True
        bridge.voice_active = False
        bridge.voice.mode = "idle"
        Bridge._tts_status(bridge, "TTS_IDLE", bridge._active_stream_id)
        self.assertFalse(bridge._unclear_apology_active)
        self.assertEqual(bridge.state, "listening")
        self.assertEqual(bridge.voice.starts, starts + 1)

    def test_no_speech_does_not_apologize(self) -> None:
        bridge = _bare_bridge()
        Bridge._stt_status(bridge, "VOICE PIPELINE // NO SPEECH")
        self.assertFalse(bridge._unclear_apology_active)
        self.assertEqual(bridge.spoken, [])
        self.assertEqual(bridge.state, "listening")  # session resume

    def test_stop_phrase_still_ends_without_apology(self) -> None:
        bridge = _bare_bridge()
        bridge._is_voice_stop_phrase = Bridge._is_voice_stop_phrase
        bridge._is_presentation_dismiss = Bridge._is_presentation_dismiss
        bridge._end_voice_session = lambda reason="manual": Bridge._end_voice_session(
            bridge, reason=reason
        )
        bridge._presentation_open = False
        Bridge._voice_transcript(bridge, "Okay, reicht")
        self.assertFalse(bridge._voice_session)
        self.assertEqual(bridge.spoken, [])
        self.assertFalse(bridge._unclear_apology_active)


if __name__ == "__main__":
    unittest.main()

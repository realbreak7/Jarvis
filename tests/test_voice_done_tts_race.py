"""Regression: short voice answers must not drop TTS before first audio."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from gui import Bridge


def _bare_bridge() -> SimpleNamespace:
    bridge = SimpleNamespace(
        voice_streaming=False,
        voice_queue=[],
        voice_active=False,
        _tts_active=False,
        _first_tts_enqueued=False,
        _active_stream_id=1,
        _active_input_mode="voice",
        _pending_barge_listen=False,
        _voice_session=False,
        _voice_session_id=0,
        _voice_resume_generation=0,
        _voice_settle_ms=350,
        _voice_settle_timer=None,
        _tts_idle_handled=False,
        _unclear_apology_active=False,
        _mic_start_failures=0,
        state="thinking",
        _events=[],
        _voice_latency=_FakeLatency(),
        voice=SimpleNamespace(mode="idle", stop=lambda *a, **k: None),
    )
    bridge.emit = lambda *args: bridge._events.append(args)
    bridge._clear_activity = lambda *_a: None
    bridge.set_state = lambda state: setattr(bridge, "state", state)
    bridge._start_next_voice_chunk = lambda: None
    bridge._status = lambda status: bridge._events.append(("status", status))
    bridge._activity = lambda *_a, **_k: None
    bridge._voice_session_log = lambda event, **meta: None
    bridge._tts_response_pending = lambda: Bridge._tts_response_pending(bridge)
    bridge._schedule_voice_resume = lambda: None
    return bridge


class _FakeLatency:
    def __init__(self) -> None:
        self.finished: list[dict] = []

    def finish(self, **meta):  # noqa: ANN003
        self.finished.append(meta)
        return {"stages_ms": {}}

    def interrupt_done(self) -> None:
        return None


class VoiceDoneTtsRaceTests(unittest.TestCase):
    def test_voice_done_keeps_stream_while_tts_enqueued(self) -> None:
        bridge = _bare_bridge()
        bridge.voice_streaming = True
        bridge._first_tts_enqueued = True
        Bridge._voice_done(bridge)
        self.assertEqual(bridge._active_stream_id, 1)
        self.assertEqual(bridge.state, "thinking")
        self.assertFalse(bridge.voice_streaming)

    def test_voice_done_clears_when_no_speech_queued(self) -> None:
        bridge = _bare_bridge()
        bridge.voice_streaming = True
        Bridge._voice_done(bridge)
        self.assertIsNone(bridge._active_stream_id)
        self.assertEqual(bridge.state, "idle")

    def test_stray_tts_idle_none_ignored_during_voice_turn(self) -> None:
        bridge = _bare_bridge()
        bridge._first_tts_enqueued = True
        Bridge._tts_status(bridge, "TTS_IDLE", None)
        self.assertEqual(bridge._voice_latency.finished, [])
        self.assertEqual(bridge._active_stream_id, 1)

    def test_matching_tts_idle_settles_voice_turn(self) -> None:
        bridge = _bare_bridge()
        bridge._first_tts_enqueued = True
        bridge._tts_active = True
        Bridge._tts_status(bridge, "TTS_IDLE", 1)
        self.assertFalse(bridge._first_tts_enqueued)
        self.assertIsNone(bridge._active_stream_id)
        self.assertEqual(bridge.state, "idle")
        self.assertEqual(bridge._voice_latency.finished[-1].get("event"), "tts_idle")

    def test_toggle_treats_enqueued_tts_as_interruptible(self) -> None:
        bridge = _bare_bridge()
        bridge._first_tts_enqueued = True
        self.assertTrue(Bridge._tts_response_pending(bridge))


if __name__ == "__main__":
    unittest.main()

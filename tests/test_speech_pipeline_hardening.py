"""Speech-pipeline regressions: endpointing, speculative reuse, TTS tails, barge-in."""

from __future__ import annotations

import unittest
import unittest.mock
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from gui import Bridge
from qwen_tts_service import QwenTTSService
from stt_service import VoiceActivitySTT


class EndpointHysteresisTests(unittest.TestCase):
    def _listening(self) -> VoiceActivitySTT:
        stt = VoiceActivitySTT(
            on_transcript=lambda _text: None,
            silence_seconds=0.90,
            energy_threshold=0.011,
            min_voice_seconds=0.0,
        )
        stt.running = True
        stt.mode = "listen"
        stt.started_at = 10.0
        stt.last_voice_at = 10.0
        return stt

    def test_quiet_continuation_does_not_start_the_silence_clock(self) -> None:
        stt = self._listening()
        loud = np.full((512, 1), 0.05, dtype=np.float32)
        quiet = np.full((512, 1), 0.007, dtype=np.float32)
        with unittest.mock.patch("time.monotonic", return_value=10.20):
            stt._audio_callback(loud)
        self.assertTrue(stt.voice_started)
        # Below onset, above continuation: still the same utterance.
        with unittest.mock.patch("time.monotonic", return_value=10.70):
            stt._audio_callback(quiet)
        self.assertAlmostEqual(stt.last_voice_at, 10.70, places=3)
        self.assertIsNone(stt._listen_should_stop(now=11.40))

    def test_true_silence_still_ends_after_the_quiet_tail(self) -> None:
        stt = self._listening()
        loud = np.full((512, 1), 0.05, dtype=np.float32)
        silent = np.zeros((512, 1), dtype=np.float32)
        with unittest.mock.patch("time.monotonic", return_value=10.20):
            stt._audio_callback(loud)
        with unittest.mock.patch("time.monotonic", return_value=10.40):
            stt._audio_callback(silent)
        self.assertAlmostEqual(stt.last_voice_at, 10.20, places=3)
        self.assertEqual(stt._listen_should_stop(now=11.10), "trailing_silence")

    def test_short_pause_inside_a_sentence_does_not_finalize(self) -> None:
        stt = self._listening()
        stt.voice_started = True
        stt.last_voice_at = 10.0
        self.assertIsNone(stt._listen_should_stop(now=10.70))
        self.assertIsNone(stt._listen_should_stop(now=10.89))


class SpeculativeReuseTests(unittest.TestCase):
    def test_later_quiet_speech_discards_the_short_snapshot(self) -> None:
        stt = VoiceActivitySTT(on_transcript=lambda _text: None, energy_threshold=0.011)
        stt._session = 4
        stt._spec_started = True
        stt._spec_session = 4
        stt._spec_text = "Der Mond ist"
        spoken = np.full(1600, 0.05, dtype=np.float32)
        quiet_tail = np.full(1600, 0.007, dtype=np.float32)
        stt.frames = [spoken, quiet_tail]
        stt._spec_sample_count = spoken.size
        stt._spec_last_voice_at = 1.0
        stt.last_voice_at = 1.0
        stt._transcribe = MagicMock(return_value="Der Mond ist ein Satellit")  # type: ignore[method-assign]
        self.assertEqual(stt._finalize_transcript(4), "Der Mond ist ein Satellit")
        stt._transcribe.assert_called_once()
        self.assertEqual(stt._last_finalize_source, "final")

    def test_trailing_silence_may_reuse_the_speculative_transcript(self) -> None:
        stt = VoiceActivitySTT(on_transcript=lambda _text: None, energy_threshold=0.011)
        stt._session = 4
        stt._spec_started = True
        stt._spec_session = 4
        stt._spec_text = "Hallo"
        spoken = np.full(1600, 0.05, dtype=np.float32)
        silence = np.zeros(1600, dtype=np.float32)
        stt.frames = [spoken, silence]
        stt._spec_sample_count = spoken.size
        stt._spec_last_voice_at = 1.0
        stt.last_voice_at = 1.0
        stt._transcribe = MagicMock(return_value="should-not-run")  # type: ignore[method-assign]
        self.assertEqual(stt._finalize_transcript(4), "Hallo")
        stt._transcribe.assert_not_called()


class DuplexSelfListenTests(unittest.TestCase):
    def test_playback_without_barge_in_is_not_published(self) -> None:
        self.assertFalse(VoiceActivitySTT.duplex_should_publish(barged=False, voiced=False))
        self.assertFalse(VoiceActivitySTT.duplex_should_publish(barged=False, voiced=True))
        self.assertFalse(VoiceActivitySTT.duplex_should_publish(barged=True, voiced=False))
        self.assertTrue(VoiceActivitySTT.duplex_should_publish(barged=True, voiced=True))


class TtsTailTests(unittest.TestCase):
    def test_trim_keeps_a_coda_below_the_hard_threshold(self) -> None:
        rate = 24000
        speech = np.full(rate // 10, 0.2, dtype=np.float32)
        coda = np.linspace(0.0009, 0.0004, rate // 50, dtype=np.float32)
        trail = np.zeros(rate // 5, dtype=np.float32)
        raw = np.concatenate([speech, coda, trail])
        trimmed, stats = QwenTTSService._trim_fragment_pcm(
            raw, rate=rate, keep_ms=80, thresh=0.001, fade_ms=0, fade_max_ms=0
        )
        # Silence after the coda is removed; the coda itself stays with the syllable.
        self.assertEqual(stats["trailing_removed"], trail.size)
        self.assertLess(float(np.max(np.abs(coda))), 0.001)
        keep = int(rate * 0.08)
        kept_speech = trimmed[keep:-keep]
        self.assertGreaterEqual(kept_speech.size, speech.size + coda.size - 2)
        self.assertAlmostEqual(float(kept_speech[speech.size]), float(coda[0]), places=5)

    def test_cancel_generation_drops_a_late_pcm_write(self) -> None:
        service = object.__new__(QwenTTSService)
        service._stopped = False
        service._pcm_allowed = True
        service._output_gen = 3
        service._pcm_lock = __import__("threading").Lock()
        player = MagicMock()
        service._pcm_player = player
        service._write_pcm_samples(np.ones(8, dtype=np.float32), gen=3)
        player.write_float32.assert_called_once()
        player.write_float32.reset_mock()
        service._output_gen = 4
        service._pcm_allowed = False
        service._write_pcm_samples(np.ones(8, dtype=np.float32), gen=3)
        player.write_float32.assert_not_called()


class UnclearTranscriptTests(unittest.TestCase):
    def test_punctuation_only_transcript_asks_for_a_repeat(self) -> None:
        spoken: list[str] = []
        bridge = SimpleNamespace(
            _voice_session=True,
            _stop_listen=False,
            _unclear_apology_active=False,
            _handle_unclear_speech=lambda: spoken.append("apology"),
            voice_queue=[],
        )
        Bridge._voice_transcript(bridge, "...")
        self.assertEqual(spoken, ["apology"])
        self.assertEqual(bridge.voice_queue, [])

    def test_short_command_stays_usable(self) -> None:
        self.assertTrue(Bridge._usable_voice_transcript("Ja."))
        self.assertFalse(Bridge._usable_voice_transcript("…"))
        self.assertFalse(Bridge._usable_voice_transcript("   "))


class BargeInTransitionTests(unittest.TestCase):
    def test_barge_in_cancels_playback_and_keeps_the_duplex_capture(self) -> None:
        cancelled: list[str | None] = []
        bridge = SimpleNamespace(
            _tts_active=True,
            state="speaking",
            _active_stream_id=9,
            _pending_barge_listen=False,
            _voice_latency=SimpleNamespace(interrupt=lambda: None),
            _interrupt_current=lambda message: cancelled.append(message),
        )
        Bridge._on_barge_in(bridge)
        self.assertTrue(bridge._pending_barge_listen)
        self.assertEqual(cancelled, ["Antwort unterbrochen."])

    def test_barge_in_is_ignored_when_nothing_is_playing(self) -> None:
        bridge = SimpleNamespace(
            _tts_active=False,
            state="listening",
            _active_stream_id=None,
            _pending_barge_listen=False,
            _voice_latency=SimpleNamespace(interrupt=lambda: None),
            _interrupt_current=lambda message: None,
        )
        Bridge._on_barge_in(bridge)
        self.assertFalse(bridge._pending_barge_listen)


class _FakeVoice:
    def __init__(self) -> None:
        self.mode = "duplex"
        self.stops = 0
        self.starts = 0

    def stop(self, *, join: bool = True, join_timeout: float = 8.0) -> None:
        self.stops += 1
        self.mode = "idle"

    def start(self) -> None:
        self.starts += 1
        self.mode = "listen"


class ContinuousListenTests(unittest.TestCase):
    def _speaking_bridge(self) -> SimpleNamespace:
        voice = _FakeVoice()
        bridge = SimpleNamespace(
            voice=voice,
            voice_active=True,
            voice_streaming=False,
            voice_queue=[],
            _tts_active=True,
            _first_tts_enqueued=True,
            _active_stream_id=4,
            _active_input_mode="voice",
            _pending_barge_listen=False,
            _voice_session=True,
            _voice_session_id=1,
            _voice_resume_generation=0,
            _voice_settle_ms=0,
            _voice_settle_timer=None,
            _tts_idle_handled=False,
            _unclear_apology_active=False,
            _stop_listen=True,
            _mic_start_failures=0,
            _stt_cold=False,
            state="speaking",
            _voice_latency=SimpleNamespace(
                finish=lambda **_meta: {"stages_ms": {}},
                begin_turn=lambda **_meta: None,
                mark=lambda *_a, **_k: None,
                interrupt_done=lambda: None,
            ),
        )
        bridge.emit = lambda *_a, **_k: None
        bridge._clear_activity = lambda *_a: None
        bridge._begin_activity = lambda *_a, **_k: 1
        bridge._activity = lambda *_a, **_k: None
        bridge.set_state = lambda state: setattr(bridge, "state", state)
        bridge._status = lambda _status: None
        bridge._voice_session_log = lambda *_a, **_k: None
        bridge._tts_response_pending = lambda: Bridge._tts_response_pending(bridge)
        bridge._cancel_voice_settle = lambda: Bridge._cancel_voice_settle(bridge)
        bridge._schedule_voice_resume = lambda: Bridge._schedule_voice_resume(bridge)
        bridge._voice_resume_after_settle = lambda gen: Bridge._voice_resume_after_settle(bridge, gen)
        bridge._begin_voice_listen = lambda cold=False: Bridge._begin_voice_listen(bridge, cold=cold)
        return bridge

    def test_tts_idle_closes_duplex_then_listens_again(self) -> None:
        bridge = self._speaking_bridge()
        Bridge._tts_status(bridge, "TTS_IDLE", 4)
        self.assertGreaterEqual(bridge.voice.stops, 1)
        self.assertEqual(bridge.voice.mode, "listen")
        self.assertEqual(bridge.voice.starts, 1)
        self.assertFalse(bridge._stop_listen)
        self.assertEqual(bridge.state, "listening")
        self.assertTrue(bridge._voice_session)

    def test_barge_in_keeps_the_open_duplex_capture(self) -> None:
        bridge = self._speaking_bridge()
        bridge._pending_barge_listen = True
        Bridge._tts_status(bridge, "TTS_IDLE", 4)
        self.assertEqual(bridge.voice.stops, 0)
        self.assertEqual(bridge.voice.mode, "duplex")
        self.assertEqual(bridge.state, "listening")

    def test_tts_error_releases_duplex_and_resumes_listening(self) -> None:
        bridge = self._speaking_bridge()
        Bridge._tts_status(bridge, "TTS ERROR: synth failed", 4)
        self.assertGreaterEqual(bridge.voice.stops, 1)
        self.assertEqual(bridge.voice.mode, "listen")
        self.assertEqual(bridge.state, "listening")
        self.assertTrue(bridge._voice_session)


class StreamedFragmentOrderTests(unittest.IsolatedAsyncioTestCase):
    async def test_held_coda_plays_before_the_following_pause(self) -> None:
        import asyncio
        import threading

        from qwen_tts_service import QwenTTSService, _Slot

        rate = 24000
        speech = np.full(int(rate * 0.05), 0.2, dtype=np.float32)
        coda = np.full(int(rate * 0.02), 0.0006, dtype=np.float32)
        pause = np.zeros(int(rate * 0.20), dtype=np.float32)
        later = np.full(int(rate * 0.04), 0.3, dtype=np.float32)
        pcm = np.concatenate([speech, coda, pause, later])
        raw = np.clip(pcm * 32768.0, -32768, 32767).astype(np.int16).tobytes()

        class _Resp:
            def raise_for_status(self) -> None:
                return None

            async def aiter_bytes(self, chunk_size: int = 3840):
                yield raw

        class _Stream:
            async def __aenter__(self):
                return _Resp()

            async def __aexit__(self, *_exc):
                return None

        class _Client:
            def stream(self, *_a, **_k):
                return _Stream()

        written: list[np.ndarray] = []
        service = object.__new__(QwenTTSService)
        service.config = SimpleNamespace(mode="base_clone")
        service.PCM_RATE = rate
        service.PCM_PREBUFFER_MS = 90
        service._request_lock = threading.Lock()
        service._active_request = 1
        service._first_pcm_emitted = True
        service._pcm_allowed = True
        service._output_gen = 1
        service._loop = asyncio.get_running_loop()
        service._speech_body = lambda *_a, **_k: {}
        service._timing = lambda *_a, **_k: None
        service._emit = lambda *_a, **_k: None
        service._notify_first_audio = lambda *_a, **_k: None
        service._level = lambda *_a, **_k: None

        async def _prime() -> None:
            return None

        async def _client():
            return _Client()

        async def _write(samples, _loop) -> None:
            written.append(np.asarray(samples, dtype=np.float32).reshape(-1).copy())

        service._prime_pcm_output = _prime
        service._client_get = _client
        service._write_float32_samples = _write
        slot = _Slot("Hallo", 1, language="German")
        await service._stream_play(slot)
        audio = np.concatenate(written) if written else np.zeros(0, dtype=np.float32)
        self.assertGreater(audio.size, speech.size + coda.size)
        # The quiet coda must stay attached to the first syllable, ahead of the pause.
        coda_at = int(np.argmax(np.abs(audio[: speech.size + coda.size + 8]) >= 0.0004))
        self.assertGreaterEqual(coda_at, 0)
        first_silence = None
        run = 0
        for index, sample in enumerate(np.abs(audio) < 0.0002):
            run = run + 1 if sample else 0
            if run >= int(rate * 0.03):
                first_silence = index - run + 1
                break
        self.assertIsNotNone(first_silence)
        self.assertGreaterEqual(first_silence, speech.size + coda.size - 4)
        later_at = int(np.argmax(np.abs(audio) >= 0.25))
        self.assertGreater(later_at, first_silence)
        # Final syllable is present; EOF fade may soften only the last few milliseconds.
        self.assertGreater(float(np.max(np.abs(audio[later_at:]))), 0.2)

    async def test_cancel_during_stream_does_not_flush_the_held_tail(self) -> None:
        import asyncio
        import threading

        from qwen_tts_service import QwenTTSService, _Slot

        rate = 24000
        speech = np.full(int(rate * 0.06), 0.2, dtype=np.float32)
        raw = np.clip(speech * 32768.0, -32768, 32767).astype(np.int16).tobytes()
        slot = _Slot("Hallo", 1, language="German")

        class _Resp:
            def raise_for_status(self) -> None:
                return None

            async def aiter_bytes(self, chunk_size: int = 3840):
                yield raw
                slot.cancel.set()

        class _Stream:
            async def __aenter__(self):
                return _Resp()

            async def __aexit__(self, *_exc):
                return None

        class _Client:
            def stream(self, *_a, **_k):
                return _Stream()

        written: list[int] = []
        service = object.__new__(QwenTTSService)
        service.config = SimpleNamespace(mode="base_clone")
        service.PCM_RATE = rate
        service.PCM_PREBUFFER_MS = 90
        service._request_lock = threading.Lock()
        service._active_request = 1
        service._first_pcm_emitted = True
        service._pcm_allowed = True
        service._output_gen = 1
        service._loop = asyncio.get_running_loop()
        service._speech_body = lambda *_a, **_k: {}
        service._timing = lambda *_a, **_k: None
        service._emit = lambda *_a, **_k: None
        service._notify_first_audio = lambda *_a, **_k: None
        service._level = lambda *_a, **_k: None

        async def _prime() -> None:
            return None

        async def _client():
            return _Client()

        async def _write(samples, _loop) -> None:
            written.append(int(np.asarray(samples).size))

        service._prime_pcm_output = _prime
        service._client_get = _client
        service._write_float32_samples = _write
        await service._stream_play(slot)
        # Cancel skips the EOF tail flush, so the held fade window is not played late.
        fade = int(rate * 0.008)
        self.assertLessEqual(sum(written), speech.size - fade + 2)

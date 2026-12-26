"""STT trailing-silence endpointing — mid-sentence pauses must not finalize the turn."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from stt_service import DEFAULT_STT_SILENCE, DEFAULT_STT_SPECULATIVE, VoiceActivitySTT


class SttEndpointingTests(unittest.TestCase):
    def _stt(self, **kwargs: object) -> VoiceActivitySTT:
        speculative = kwargs.pop("speculative_silence", None)
        defaults: dict[str, object] = {
            "on_transcript": MagicMock(),
            "on_partial": MagicMock(),
            "silence_seconds": DEFAULT_STT_SILENCE,
        }
        defaults.update(kwargs)
        stt = VoiceActivitySTT(**defaults)  # type: ignore[arg-type]
        if speculative is not None:
            stt.speculative_silence = float(speculative)  # type: ignore[arg-type]
        return stt

    def test_default_silence_in_800_900_ms_band(self) -> None:
        self.assertGreaterEqual(DEFAULT_STT_SILENCE, 0.80)
        self.assertLessEqual(DEFAULT_STT_SILENCE, 0.90)
        stt = VoiceActivitySTT(on_transcript=lambda _t: None)
        self.assertAlmostEqual(stt.silence_seconds, DEFAULT_STT_SILENCE, places=3)
        self.assertLess(stt.speculative_silence, stt.silence_seconds)

    def test_brief_mid_sentence_pauses_do_not_end(self) -> None:
        """Natural pauses of 300 / 500 / 700 ms must keep listening."""
        stt = self._stt()
        stt.voice_started = True
        stt.started_at = 0.0
        stt.last_voice_at = 0.0
        for pause_s in (0.30, 0.50, 0.70):
            self.assertIsNone(
                stt._listen_should_stop(now=pause_s),
                msg=f"pause {pause_s * 1000:.0f} ms should not finalize",
            )

    def test_thinking_pause_below_threshold_continues(self) -> None:
        stt = self._stt(silence_seconds=0.90)
        stt.voice_started = True
        stt.started_at = 0.0
        stt.last_voice_at = 0.0
        self.assertIsNone(stt._listen_should_stop(now=0.80))
        self.assertIsNone(stt._listen_should_stop(now=0.899))

    def test_genuine_trailing_silence_ends_at_threshold(self) -> None:
        stt = self._stt(silence_seconds=0.90)
        stt.voice_started = True
        stt.started_at = 0.0
        stt.last_voice_at = 0.0
        self.assertEqual(stt._listen_should_stop(now=0.90), "trailing_silence")
        self.assertEqual(stt._listen_should_stop(now=1.20), "trailing_silence")

    def test_speech_activity_resets_silence_timer(self) -> None:
        """Each voiced RMS block must reset last_voice_at so brief gaps never accumulate."""
        stt = self._stt(silence_seconds=0.90, energy_threshold=0.01, min_voice_seconds=0.0)
        stt.running = True
        stt.mode = "listen"
        stt.started_at = 100.0
        stt.last_voice_at = 100.0
        rate = stt.sample_rate
        block = 512
        voiced = (np.ones(block, dtype=np.float32) * 0.05).reshape(-1, 1)
        quiet = np.zeros((block, 1), dtype=np.float32)

        with patch("time.monotonic", return_value=100.25):
            stt._audio_callback(voiced)
        self.assertTrue(stt.voice_started)
        self.assertAlmostEqual(stt.last_voice_at, 100.25, places=3)

        # 700 ms of quiet frames — still below trailing silence.
        with patch("time.monotonic", return_value=100.95):
            stt._audio_callback(quiet)
            self.assertIsNone(stt._listen_should_stop(now=100.95))

        # Speech resumes — silence clock resets.
        with patch("time.monotonic", return_value=101.00):
            stt._audio_callback(voiced)
        self.assertAlmostEqual(stt.last_voice_at, 101.00, places=3)
        with patch("time.monotonic", return_value=101.70):
            self.assertIsNone(stt._listen_should_stop(now=101.70))
        with patch("time.monotonic", return_value=101.90):
            self.assertEqual(stt._listen_should_stop(now=101.90), "trailing_silence")

        # Sanity: we did capture audio (not empty).
        self.assertGreater(sum(f.size for f in stt.frames), rate * 0.01)

    def test_multiple_intra_utterance_pauses_single_endpoint(self) -> None:
        """Several consecutive clauses with short gaps stay one request until final silence."""
        stt = self._stt(silence_seconds=0.90)
        stt.voice_started = True
        stt.started_at = 0.0
        # Clause A ends → 500 ms pause → clause B → 700 ms pause → clause C → 950 ms EOS.
        timeline = [
            (0.50, 0.50, None),  # after clause A pause
            (1.20, 1.20, None),  # speech B resets last_voice conceptually
            (1.90, 1.20, None),  # 700 ms after B
            (2.60, 2.60, None),  # speech C
            (3.55, 2.60, "trailing_silence"),  # ≥900 ms after C (avoid float equality)
        ]
        for now, last_voice, expected in timeline:
            stt.last_voice_at = last_voice
            reason = stt._listen_should_stop(now=now)
            self.assertEqual(reason, expected, msg=f"now={now} last_voice={last_voice}")

    def test_old_aggressive_threshold_would_cut_700ms_pause(self) -> None:
        """Document the failure mode: 480 ms silence ended mid-sentence pauses."""
        aggressive = self._stt(silence_seconds=0.48)
        aggressive.voice_started = True
        aggressive.started_at = 0.0
        aggressive.last_voice_at = 0.0
        self.assertEqual(aggressive._listen_should_stop(now=0.50), "trailing_silence")
        fixed = self._stt(silence_seconds=0.90)
        fixed.voice_started = True
        fixed.started_at = 0.0
        fixed.last_voice_at = 0.0
        self.assertIsNone(fixed._listen_should_stop(now=0.50))
        self.assertIsNone(fixed._listen_should_stop(now=0.70))

    def test_latency_delta_from_previous_default(self) -> None:
        """Trailing-wait cost of the safer default vs the old 480 ms aggressiveness."""
        old = 0.48
        new = DEFAULT_STT_SILENCE
        delta_ms = (new - old) * 1000.0
        self.assertAlmostEqual(delta_ms, 420.0, places=0)
        # Speculative head start before EOS (helps eos_to_transcript).
        head_start_ms = (new - DEFAULT_STT_SPECULATIVE) * 1000.0
        self.assertGreaterEqual(head_start_ms, 400.0)

    def test_no_speech_timeout_does_not_apologize_path(self) -> None:
        """Ordinary silence (never voiced) ends as no_speech — not trailing_silence."""
        stt = self._stt()
        stt.voice_started = False
        stt.started_at = 0.0
        stt.last_voice_at = 0.0
        stt.no_speech_timeout = 8.0
        self.assertIsNone(stt._listen_should_stop(now=1.0))
        self.assertEqual(stt._listen_should_stop(now=8.0), "no_speech_timeout")

    def test_speculative_cannot_call_on_transcript(self) -> None:
        stt = self._stt()
        on_transcript = stt.on_transcript
        stt._session = 1
        stt._spec_session = 1
        stt._spec_started = True
        audio = [np.zeros(stt.sample_rate, dtype=np.float32)]
        with patch.object(stt, "_transcribe_frames", return_value="Zwischenstand"):
            self.assertTrue(stt._start_whisper_job(1, audio, kind="speculative"))
            # Allow worker to finish.
            import time

            for _ in range(50):
                with stt.lock:
                    if stt._spec_text is not None:
                        break
                time.sleep(0.01)
        on_transcript.assert_not_called()
        self.assertEqual(stt._spec_text, "Zwischenstand")

    def test_partial_cannot_call_on_transcript(self) -> None:
        stt = self._stt()
        stt.partials_enabled = True
        stt._session = 2
        stt.voice_started = True
        stt.frames = [np.ones(stt.sample_rate, dtype=np.float32) * 0.02]
        on_transcript = stt.on_transcript
        on_partial = stt.on_partial
        with patch.object(stt, "_transcribe_frames", return_value="Teil"):
            self.assertTrue(stt._start_whisper_job(2, list(stt.frames), kind="partial"))
            import time

            for _ in range(50):
                if on_partial.called:
                    break
                time.sleep(0.01)
        on_transcript.assert_not_called()
        on_partial.assert_called_once_with("Teil")

    def test_speculative_clamped_below_silence(self) -> None:
        with patch.dict("os.environ", {"JARVIS_STT_SPECULATIVE": "5.0"}, clear=False):
            stt = VoiceActivitySTT(on_transcript=lambda _t: None, silence_seconds=0.90)
        self.assertLess(stt.speculative_silence, stt.silence_seconds)
        self.assertLessEqual(stt.speculative_silence, 0.90 * 0.55 + 1e-9)


if __name__ == "__main__":
    unittest.main()

"""Voice latency tracer and STT silence trim helpers."""

from __future__ import annotations

import time
import unittest

import numpy as np

from stt_service import VoiceActivitySTT
from voice_latency import VoiceLatencyLog


class VoiceLatencyTests(unittest.TestCase):
    def test_stage_deltas_are_monotonic(self) -> None:
        log = VoiceLatencyLog()
        log._path = self._tmp_path()
        turn = log.begin_turn(cold=True)
        turn.mark("mic_open")
        time.sleep(0.01)
        turn.mark("speech_detect")
        time.sleep(0.01)
        turn.mark("end_of_speech")
        turn.mark("transcript_final")
        turn.mark("first_llm_token")
        turn.mark("first_tts_enqueue")
        turn.mark("first_audio_write")
        turn.mark("playback_start")
        summary = log.finish()
        assert summary is not None
        stages = summary["stages_ms"]
        self.assertIn("eos_to_audible_ms", stages)
        self.assertGreaterEqual(stages["mic_to_speech_detect_ms"], 0)
        self.assertTrue(summary["cold"])

    def test_edge_tts_substage_deltas_and_meta(self) -> None:
        log = VoiceLatencyLog()
        log._path = self._tmp_path()
        log.begin_turn()
        t0 = time.perf_counter()
        log.mark("first_tts_enqueue", at=t0)
        log.mark("edge_wss_start", at=t0 + 0.01)
        log.mark("edge_wss_end", at=t0 + 0.05)
        log.mark("edge_first_mp3", at=t0 + 0.40)
        log.mark("edge_first_pcm", at=t0 + 0.55)
        log.mark("first_audio_write", at=t0 + 0.65)
        log.mark("playback_start", at=t0 + 0.65)
        log.update_meta(edge_retry_count=1, edge_wss_attempts=2, edge_retry_delay_ms_total=100.0)
        summary = log.finish()
        assert summary is not None
        stages = summary["stages_ms"]
        self.assertAlmostEqual(stages["edge_wss_connect_ms"], 40.0, delta=1.0)
        self.assertAlmostEqual(stages["edge_wss_to_first_mp3_ms"], 350.0, delta=1.0)
        self.assertAlmostEqual(stages["first_tts_to_first_mp3_ms"], 400.0, delta=1.0)
        self.assertAlmostEqual(stages["first_mp3_to_first_pcm_ms"], 150.0, delta=1.0)
        self.assertAlmostEqual(stages["first_pcm_to_audible_ms"], 100.0, delta=1.0)
        self.assertAlmostEqual(stages["first_tts_to_first_audio_ms"], 650.0, delta=1.0)
        self.assertEqual(summary["meta"]["edge_retry_count"], 1)
        self.assertEqual(summary["meta"]["edge_wss_attempts"], 2)

    def test_percentiles_need_samples(self) -> None:
        log = VoiceLatencyLog()
        log._path = self._tmp_path()
        self.assertIsNone(log.percentiles("eos_to_audible_ms"))
        for _ in range(3):
            turn = log.begin_turn()
            turn.marks["end_of_speech"] = 1.0
            turn.marks["playback_start"] = 1.4
            log.finish()
        stats = log.percentiles("eos_to_audible_ms")
        assert stats is not None
        self.assertEqual(stats["n"], 3.0)
        self.assertAlmostEqual(stats["p50"], 400.0, delta=0.1)

    def test_trim_silence_keeps_speech(self) -> None:
        stt = VoiceActivitySTT(on_transcript=lambda _t: None)
        rate = stt.sample_rate
        silence = np.zeros(rate // 2, dtype=np.float32)
        tone = (np.sin(np.linspace(0, 40 * np.pi, rate // 2)).astype(np.float32) * 0.2)
        audio = np.concatenate([silence, tone, silence])
        trimmed = stt._trim_silence(audio)
        self.assertLess(trimmed.size, audio.size)
        self.assertGreater(trimmed.size, rate // 4)

    def test_transcribe_disables_whisper_vad_filter(self) -> None:
        """App RMS VAD already gates speech; Silero vad_filter must stay off."""
        stt = VoiceActivitySTT(on_transcript=lambda _t: None)
        rate = stt.sample_rate
        speech = (np.sin(np.linspace(0, 80 * np.pi, rate)).astype(np.float32) * 0.2)
        stt.frames = [speech]
        captured: dict = {}

        class _Seg:
            text = "hallo"

        class _Model:
            def transcribe(self, audio, **kwargs):
                captured.update(kwargs)
                return [_Seg()], None

        stt.model = _Model()
        text = stt._transcribe()
        self.assertEqual(text, "hallo")
        self.assertIs(captured.get("vad_filter"), False)

    def _tmp_path(self):
        import tempfile
        from pathlib import Path

        return Path(tempfile.mkdtemp()) / "voice_latency.jsonl"


if __name__ == "__main__":
    unittest.main()

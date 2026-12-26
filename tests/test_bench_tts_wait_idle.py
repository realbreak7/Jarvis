"""S2S bench: natural TTS drain vs cancel/timeout; incomplete rows excluded from percentiles."""

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_voice_s2s_latency as bench  # noqa: E402


class _FakeTTS:
    voice = "de-DE-KillianNeural"

    def __init__(self, on_status=None, on_level=None, on_first_audio=None) -> None:
        self.on_status = on_status
        self.on_level = on_level
        self.on_first_audio = on_first_audio
        self._prefer_pcm = True
        self.cancelled_at: float | None = None
        self.stopped_at: float | None = None
        self._idle_at: float | None = None
        self._parts: list[str] = []
        self._started = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.drain_delay_s = 0.55
        self.emit_idle_on_cancel = True

    def activate(self, request_id: int) -> None:
        if self.on_status:
            self.on_status("TTS_IDLE", None)

    def speak(self, text: str, request_id: int | None = None) -> bool:
        with self._lock:
            self._parts.append(text)
            if self._started:
                return True
            self._started = True
            rid = request_id

        def run() -> None:
            time.sleep(0.05)
            if self.on_first_audio:
                self.on_first_audio(rid)
            if self.on_status:
                self.on_status("SPEAKING", rid)
            time.sleep(self.drain_delay_s)
            self._idle_at = time.perf_counter()
            if self.on_status:
                self.on_status("TTS_IDLE", rid)

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return True

    def cancel(self, request_id: int | None = None) -> None:
        self.cancelled_at = time.perf_counter()
        # Mimic _drop_slots emitting TTS_IDLE(rid) on cancel — must not forge completion.
        if self.emit_idle_on_cancel and self.on_status:
            self.on_status("TTS_IDLE", request_id)

    def stop(self) -> None:
        self.stopped_at = time.perf_counter()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def _factory(fake: _FakeTTS):
    def factory(*_args, **kwargs):
        fake.on_status = kwargs.get("on_status")
        fake.on_level = kwargs.get("on_level")
        fake.on_first_audio = kwargs.get("on_first_audio")
        return fake

    return factory


class BenchTtsWaitIdleTests(unittest.TestCase):
    def test_natural_drain_marks_playback_complete(self) -> None:
        marks: dict[str, float] = {}
        fake = _FakeTTS()
        with patch.object(bench, "EdgeTTSService", _factory(fake)):
            meta, _tts = bench._tts_into_marks(
                "Mir geht es gut, danke.",
                marks,
                play=True,
                shutdown=True,
            )
        self.assertTrue(meta["playback_ok"])
        self.assertTrue(meta["playback_complete"])
        self.assertEqual(meta["playback_end_reason"], "drained")
        self.assertIn("playback_idle", marks)
        self.assertIn("playback_complete", marks)
        self.assertIsNotNone(fake.cancelled_at)
        assert fake.cancelled_at is not None and fake._idle_at is not None
        self.assertGreaterEqual(fake.cancelled_at, fake._idle_at - 0.02)

    def test_cancel_after_drain_does_not_duplicate_marks(self) -> None:
        marks: dict[str, float] = {}
        fake = _FakeTTS()
        with patch.object(bench, "EdgeTTSService", _factory(fake)):
            meta, _tts = bench._tts_into_marks("Kurzer Satz.", marks, play=True, shutdown=True)
        idle = marks["playback_idle"]
        complete = marks["playback_complete"]
        # Cancel emits another TTS_IDLE(rid); marks must stay first natural timestamps.
        self.assertEqual(marks["playback_idle"], idle)
        self.assertEqual(marks["playback_complete"], complete)
        self.assertTrue(meta["playback_complete"])

    def test_timeout_then_shutdown_no_playback_complete(self) -> None:
        marks: dict[str, float] = {}
        fake = _FakeTTS()
        fake.drain_delay_s = 5.0  # longer than patched budget

        with (
            patch.object(bench, "EdgeTTSService", _factory(fake)),
            patch.object(bench, "_tts_playback_budget_s", return_value=0.15),
        ):
            meta, _tts = bench._tts_into_marks(
                "Dieser Text wird absichtlich zu spät fertig.",
                marks,
                play=True,
                shutdown=True,
            )
        self.assertTrue(meta["playback_ok"])
        self.assertFalse(meta["playback_complete"])
        self.assertEqual(meta["playback_end_reason"], "timeout_then_shutdown")
        self.assertNotIn("playback_complete", marks)
        self.assertNotIn("playback_idle", marks)

    def test_final_trial_shutdown_without_prior_idle(self) -> None:
        """shutdown=True after timeout must not invent idle/complete via cancel TTS_IDLE."""
        marks: dict[str, float] = {}
        fake = _FakeTTS()
        fake.drain_delay_s = 5.0
        with (
            patch.object(bench, "EdgeTTSService", _factory(fake)),
            patch.object(bench, "_tts_playback_budget_s", return_value=0.1),
        ):
            meta, _tts = bench._tts_into_marks("x", marks, play=True, shutdown=True)
        self.assertIsNotNone(fake.cancelled_at)
        self.assertIsNotNone(fake.stopped_at)
        self.assertNotIn("playback_idle", marks)
        self.assertFalse(meta["playback_complete"])

    def test_reuse_skips_cancel_until_shutdown(self) -> None:
        marks: dict[str, float] = {}
        fake = _FakeTTS()
        with patch.object(bench, "EdgeTTSService", _factory(fake)):
            meta, tts = bench._tts_into_marks("Eins.", marks, play=True, shutdown=False)
        self.assertTrue(meta["playback_complete"])
        self.assertEqual(meta["playback_end_reason"], "drained")
        self.assertIsNone(fake.cancelled_at)
        marks2: dict[str, float] = {}
        fake._started = False
        fake._parts.clear()
        meta2, tts2 = bench._tts_into_marks(
            "Zwei.",
            marks2,
            play=True,
            tts=tts,
            shutdown=True,
        )
        self.assertIs(tts2, fake)
        self.assertTrue(meta2["playback_complete"])
        self.assertIsNotNone(fake.stopped_at)

    def test_trial_incomplete_requires_eos_and_natural_playback(self) -> None:
        marks = {
            "speech_detect": 1.0,
            "transcript_final": 2.0,
            "playback_start": 3.0,
        }
        self.assertTrue(
            bench._trial_incomplete(
                marks, "hallo", play=True, tts_meta={"playback_complete": True}
            )
        )
        marks["end_of_speech"] = 1.5
        marks["playback_idle"] = 4.0
        marks["playback_complete"] = 4.0
        self.assertFalse(
            bench._trial_incomplete(
                marks, "hallo", play=True, tts_meta={"playback_complete": True}
            )
        )
        self.assertTrue(
            bench._trial_incomplete(
                marks, "hallo", play=True, tts_meta={"playback_complete": False}
            )
        )

    def test_incomplete_trials_excluded_from_percentile_sample(self) -> None:
        rows = [
            {
                "incomplete": False,
                "cold": False,
                "speech_to_speech_ms": 1000.0,
                "eos_to_audible_ms": 500.0,
            },
            {
                "incomplete": True,
                "cold": False,
                "speech_to_speech_ms": 99999.0,
                "eos_to_audible_ms": 99999.0,
            },
            {
                "incomplete": False,
                "cold": False,
                "speech_to_speech_ms": 2000.0,
                "eos_to_audible_ms": 800.0,
            },
        ]
        play = True
        complete = [
            r
            for r in rows
            if not r.get("incomplete")
            and r.get("speech_to_speech_ms") is not None
            and (not play or r.get("eos_to_audible_ms") is not None)
        ]
        self.assertEqual(len(complete), 2)
        # Incomplete 99999 row must not enter the sample.
        sample_vals = [r["eos_to_audible_ms"] for r in complete]
        self.assertEqual(sample_vals, [500.0, 800.0])
        self.assertEqual(bench._pct(sample_vals, 50), 500.0)
        self.assertNotIn(99999.0, sample_vals)

    def test_playback_budget_scales_with_text(self) -> None:
        short = bench._tts_playback_budget_s("Hallo.")
        long = bench._tts_playback_budget_s("A" * 400)
        self.assertGreaterEqual(short, 3.0)
        self.assertGreater(long, short)
        self.assertLessEqual(long, 90.0)


class SttFinalizeDiagnosticsTests(unittest.TestCase):
    def test_finalize_source_speculative_vs_final(self) -> None:
        from stt_service import VoiceActivitySTT

        stt = VoiceActivitySTT(on_transcript=lambda _t: None)
        stt._session = 1
        stt._spec_session = 1
        stt._spec_text = "spec"
        self.assertEqual(stt._finalize_transcript(1), "spec")
        self.assertEqual(stt._last_finalize_source, "speculative")
        stt._spec_text = None
        stt._spec_started = False
        stt._transcribe = lambda: "final"  # type: ignore[method-assign]
        self.assertEqual(stt._finalize_transcript(1), "final")
        self.assertEqual(stt._last_finalize_source, "final")


if __name__ == "__main__":
    unittest.main()

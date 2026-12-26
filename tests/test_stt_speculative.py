"""Speculative Whisper near EOS must not feed the LLM and must stay session-safe."""

from __future__ import annotations

import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from stt_service import VoiceActivitySTT

ROOT = Path(__file__).resolve().parents[1]


class SttSpeculativeTests(unittest.TestCase):
    def test_finalize_prefers_non_empty_speculative(self) -> None:
        stt = VoiceActivitySTT(on_transcript=lambda _t: None)
        stt._session = 3
        stt._spec_started = True
        stt._spec_session = 3
        stt._spec_text = "Hallo Welt"
        stt._last_whisper_job_ms = 12.5
        stt._transcribe = MagicMock(return_value="fallback")  # type: ignore[method-assign]
        self.assertEqual(stt._finalize_transcript(3), "Hallo Welt")
        stt._transcribe.assert_not_called()
        self.assertEqual(stt._last_finalize_source, "speculative")
        self.assertEqual(stt._last_finalize_meta.get("finalize_source"), "speculative")
        self.assertEqual(stt._last_finalize_meta.get("cpu_threads"), stt.cpu_threads)

    def test_empty_speculative_falls_back_to_final(self) -> None:
        stt = VoiceActivitySTT(on_transcript=lambda _t: None)
        stt._session = 1
        stt._spec_started = True
        stt._spec_session = 1
        stt._spec_text = ""
        stt._transcribe = MagicMock(return_value="final")  # type: ignore[method-assign]
        self.assertEqual(stt._finalize_transcript(1), "final")
        self.assertEqual(stt._last_finalize_source, "final")

    def test_partials_disabled_by_default(self) -> None:
        with patch.dict("os.environ", {"JARVIS_STT_PARTIALS": "0"}, clear=False):
            stt = VoiceActivitySTT(on_transcript=lambda _t: None, on_partial=lambda _t: None)
        self.assertFalse(stt.partials_enabled)
        stt._session = 2
        stt.voice_started = True
        rate = stt.sample_rate
        stt.frames = [(np.sin(np.linspace(0, 20, rate)).astype(np.float32) * 0.2)]
        self.assertFalse(stt._start_partial(2))

    def test_invalidate_clears_speculative_state(self) -> None:
        stt = VoiceActivitySTT(on_transcript=lambda _t: None)
        stt._spec_started = True
        stt._spec_session = 9
        stt._spec_text = "x"
        stt._invalidate_speculative()
        self.assertFalse(stt._spec_started)
        self.assertIsNone(stt._spec_text)
        self.assertEqual(stt._spec_session, -1)

    def test_listen_loop_gives_speculative_priority(self) -> None:
        source = (ROOT / "stt_service.py").read_text(encoding="utf-8")
        self.assertIn("silent_for >= self.speculative_silence", source)
        self.assertIn("_ensure_speculative(session)", source)
        self.assertIn("partials_enabled", source)
        self.assertIn("JARVIS_STT_PARTIALS", source)

    def test_whisper_single_flight_rejects_concurrent_job(self) -> None:
        stt = VoiceActivitySTT(on_transcript=lambda _t: None, on_partial=lambda _t: None)
        stt.partials_enabled = True
        stt._session = 1
        stt._whisper_busy = True
        audio = np.zeros(stt.sample_rate, dtype=np.float32)
        self.assertFalse(stt._start_whisper_job(1, [audio], kind="partial"))
        self.assertFalse(stt._start_whisper_job(1, [audio], kind="speculative"))

    def test_finalize_waits_for_in_flight_speculative(self) -> None:
        stt = VoiceActivitySTT(on_transcript=lambda _t: None)
        stt._session = 5
        stt._spec_started = True
        stt._spec_session = 5
        stt._spec_text = None
        stt._whisper_busy = True
        stt._transcribe = MagicMock(return_value="should-not-run")  # type: ignore[method-assign]

        def release_and_set() -> None:
            time.sleep(0.05)
            with stt.lock:
                stt._spec_text = "aus Spec"
                stt._last_whisper_job_ms = 40.0
            stt._release_whisper_slot()

        threading.Thread(target=release_and_set, daemon=True).start()
        text = stt._finalize_transcript(5)
        self.assertEqual(text, "aus Spec")
        self.assertEqual(stt._last_finalize_source, "speculative")
        stt._transcribe.assert_not_called()

    def test_transcribe_reuses_speculative_after_busy_wait(self) -> None:
        """Exclusive final acquires the same slot and reuses a just-finished speculative."""
        stt = VoiceActivitySTT(on_transcript=lambda _t: None)
        stt._session = 7
        stt._spec_started = True
        stt._spec_session = 7
        stt._spec_text = None
        stt._whisper_busy = True
        stt.frames = [np.zeros(stt.sample_rate, dtype=np.float32)]
        stt._transcribe_frames = MagicMock(return_value="should-not-run")  # type: ignore[method-assign]

        def release_and_set() -> None:
            time.sleep(0.05)
            with stt.lock:
                stt._spec_text = "reuse mich"
            stt._release_whisper_slot()

        threading.Thread(target=release_and_set, daemon=True).start()
        text = stt._transcribe()
        self.assertEqual(text, "reuse mich")
        self.assertEqual(stt._last_finalize_source, "speculative")
        stt._transcribe_frames.assert_not_called()


if __name__ == "__main__":
    unittest.main()

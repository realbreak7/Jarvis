"""Regression: diag harness must not treat activate TTS_IDLE as response done."""

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import diag_tts_speech_playback as diag  # noqa: E402


def _speechish(n: int = 4800, amp: float = 0.2) -> np.ndarray:
    """Non-DC float32 burst that stays above the 1e-4 silence threshold."""
    t = np.arange(n, dtype=np.float32) / 24000.0
    # Offset so zero-crossings never look like inserted silence to _compare_pcm.
    return (amp * 0.5 * (1.0 + np.sin(2.0 * np.pi * 220.0 * t))).astype(np.float32)


class ResponsePlaybackWaiterRaceTests(unittest.TestCase):
    def test_activate_tts_idle_none_does_not_complete(self) -> None:
        waiter = diag.ResponsePlaybackWaiter(request_id=1, min_fragments=2)
        waiter.on_status("TTS_IDLE", None)  # activate → _drop_slots
        self.assertEqual(waiter.activation_idle_count, 1)
        self.assertEqual(waiter.final_idle_count, 0)
        self.assertFalse(waiter._complete.is_set())

        # Even after feeding is marked done, no GENERATING yet → still incomplete.
        waiter.note_fragment_enqueued()
        waiter.note_fragment_enqueued()
        waiter.mark_feeding_done()
        self.assertFalse(waiter._complete.is_set())

    def test_ignoring_only_first_idle_is_insufficient_without_drain(self) -> None:
        """Second TTS_IDLE with matching rid must still require mark_end+drain snapshot."""
        waiter = diag.ResponsePlaybackWaiter(request_id=7, min_fragments=2)
        waiter.on_status("TTS_IDLE", None)
        waiter.note_fragment_enqueued()
        waiter.note_fragment_enqueued()
        waiter.mark_feeding_done()
        waiter.on_status("TTS_GENERATING", 7)
        waiter.note_pcm_pushed(100)
        # Premature response idle without drain snapshot must not complete.
        waiter.on_status("TTS_IDLE", 7)
        self.assertEqual(waiter.final_idle_count, 1)
        self.assertFalse(waiter._complete.is_set())

    def test_full_response_lifecycle_completes_after_drain(self) -> None:
        waiter = diag.ResponsePlaybackWaiter(request_id=1, min_fragments=5)
        # Activate cleanup idle — must be ignored.
        waiter.on_status("TTS_IDLE", None)
        self.assertFalse(waiter._complete.is_set())

        for _ in range(5):
            waiter.note_fragment_enqueued()
            waiter.on_status("TTS_GENERATING", 1)

        audio = _speechish(6000)
        for _ in range(5):
            waiter.note_pcm_pushed(1200)

        waiter.mark_feeding_done()
        self.assertFalse(waiter._complete.is_set())

        waiter.note_mark_end()
        waiter.note_drain_snapshot(
            capture=np.concatenate([np.zeros(2160, dtype=np.float32), audio]),
            stats={
                "samples_pushed": int(audio.size),
                "samples_played": int(audio.size),
                "samples_silent": 2160,
                "app_underruns": 0,
                "active_underrun_frames": 0,
                "rebuffers": 0,
                "pa_underflows": 0,
                "pa_status_flags": 0,
                "presented": True,
                "ended": True,
                "primed": True,
                "active": False,
            },
        )
        # Drain alone is not enough until response-level idle fires.
        self.assertFalse(waiter._complete.is_set())

        waiter.on_status("TTS_IDLE", 1)
        self.assertTrue(waiter._complete.is_set())
        self.assertEqual(waiter.activation_idle_count, 1)
        self.assertEqual(waiter.final_idle_count, 1)
        self.assertIsNotNone(waiter.drain)
        assert waiter.drain is not None
        self.assertTrue(waiter.drain.stats["presented"])
        self.assertTrue(waiter.drain.stats["ended"])

    def test_wait_response_complete_blocks_past_early_idle(self) -> None:
        waiter = diag.ResponsePlaybackWaiter(request_id=3, min_fragments=2)
        done = {"ok": False}

        def producer() -> None:
            waiter.on_status("TTS_IDLE", None)  # activate
            time.sleep(0.05)
            self.assertFalse(waiter._complete.is_set())
            waiter.note_fragment_enqueued()
            waiter.note_fragment_enqueued()
            waiter.on_status("TTS_GENERATING", 3)
            waiter.on_status("TTS_GENERATING", 3)
            waiter.note_pcm_pushed(2400)
            waiter.mark_feeding_done()
            time.sleep(0.05)
            audio = _speechish(4800)
            waiter.note_mark_end()
            waiter.note_drain_snapshot(
                capture=audio,
                stats={
                    "samples_pushed": audio.size,
                    "samples_played": audio.size,
                    "samples_silent": 0,
                    "app_underruns": 0,
                    "active_underrun_frames": 0,
                    "rebuffers": 0,
                    "pa_underflows": 0,
                    "pa_status_flags": 0,
                    "presented": True,
                    "ended": True,
                    "primed": True,
                    "active": False,
                },
            )
            waiter.on_status("TTS_IDLE", 3)
            done["ok"] = True

        thread = threading.Thread(target=producer, daemon=True)
        thread.start()
        snap = waiter.wait_response_complete(timeout=2.0)
        thread.join(timeout=2.0)
        self.assertTrue(done["ok"])
        self.assertGreater(snap.stats["samples_pushed"], 0)
        self.assertGreater(waiter.activation_idle_count, 0)

    def test_empty_push_does_not_complete_even_with_idle(self) -> None:
        waiter = diag.ResponsePlaybackWaiter(request_id=1, min_fragments=2)
        waiter.note_fragment_enqueued()
        waiter.note_fragment_enqueued()
        waiter.mark_feeding_done()
        waiter.on_status("TTS_GENERATING", 1)
        waiter.note_drain_snapshot(
            capture=np.zeros(0, dtype=np.float32),
            stats={
                "samples_pushed": 0,
                "samples_played": 0,
                "samples_silent": 0,
                "app_underruns": 0,
                "active_underrun_frames": 0,
                "rebuffers": 0,
                "pa_underflows": 0,
                "pa_status_flags": 0,
                "presented": True,
                "ended": True,
                "primed": False,
                "active": False,
            },
        )
        waiter.on_status("TTS_IDLE", 1)
        self.assertFalse(waiter._complete.is_set())

    def test_compare_pcm_reports_alignment_for_matching_speech(self) -> None:
        speech = _speechish(5000)
        onset = np.zeros(1000, dtype=np.float32)
        tail = np.zeros(512, dtype=np.float32)
        capture = np.concatenate([onset, speech, tail])
        compare = diag._compare_pcm(speech, capture, intentional_silent=1000 + 512)
        self.assertTrue(compare["aligned_ok"])
        self.assertEqual(compare["expected_samples"], speech.size)
        self.assertEqual(compare["matched_samples"], speech.size)
        self.assertLessEqual(compare["max_err"], 1e-5)
        self.assertEqual(compare["alignment_offset"], 1000)
        self.assertEqual(compare["onset_silence_samples"], 1000)

    def test_compare_pcm_finds_offset_despite_quiet_leading_speech(self) -> None:
        """Quiet leading PCM must not be mistaken for onset silence."""
        quiet = np.full(2000, 5e-5, dtype=np.float32)  # below old 1e-4 thresh
        loud = _speechish(3000, amp=0.25)
        speech = np.concatenate([quiet, loud])
        onset = np.zeros(6144, dtype=np.float32)
        capture = np.concatenate([onset, speech, np.zeros(2560, dtype=np.float32)])
        compare = diag._compare_pcm(
            speech, capture, intentional_silent=6144 + 2560
        )
        self.assertTrue(compare["aligned_ok"], compare)
        self.assertEqual(compare["alignment_offset"], 6144)
        self.assertEqual(compare["max_err"], 0.0)


if __name__ == "__main__":
    unittest.main()

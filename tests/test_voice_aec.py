"""Echo cancellation must keep near-end speech and reject playback echo."""

from __future__ import annotations

import unittest

import numpy as np

from playback_reference import clear_playback, pull_playback, push_playback
from voice_aec import EchoCanceller, SpeechVad, near_end_speech, rms


def _speech(n: int, *, amp: float, f0: float) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / 16000.0
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 4.2 * t)
    sig = (
        0.55 * np.sin(2 * np.pi * f0 * t)
        + 0.35 * np.sin(2 * np.pi * f0 * 2.3 * t)
        + 0.22 * np.sin(2 * np.pi * 910 * t)
    )
    return (amp * env * sig).astype(np.float32)


class EchoCancellationTests(unittest.TestCase):
    def test_double_talk_keeps_near_end_and_echo_only_drops(self) -> None:
        rate = 16000
        n = rate * 2
        delay = int(0.06 * rate)
        far_full = _speech(n + delay, amp=0.30, f0=140)
        echo = far_full[:n] * 0.45
        far = far_full[delay : delay + n]
        near = _speech(n, amp=0.22, f0=220)
        near[: rate // 2] = 0.0
        echo_clean = self._cancel(echo, far)
        talk_clean = self._cancel(np.clip(echo + near, -1, 1), far)
        half = slice(rate, n)
        self.assertLess(rms(echo_clean[half]), 0.02)
        self.assertGreater(rms(talk_clean[half]), 0.03)
        self.assertGreater(rms(talk_clean[half]), rms(echo_clean[half]) * 2.0)

    def test_stale_playback_reference_is_silence(self) -> None:
        clear_playback()
        push_playback(np.ones(2400, dtype=np.float32), 24000)
        clear_playback()
        pulled = pull_playback(320, 16000, delay_ms=0)
        self.assertEqual(float(np.max(np.abs(pulled))), 0.0)

    def test_webrtc_vad_marks_cleaned_speech(self) -> None:
        vad = SpeechVad()
        try:
            speech = _speech(16000, amp=0.2, f0=180)
            heard = 0
            for index in range(0, speech.size, 320):
                if vad.voiced(speech[index : index + 320]):
                    heard += 1
            self.assertGreater(heard, 8)
        finally:
            vad.close()
        quiet = SpeechVad()
        try:
            silence = np.zeros(320, dtype=np.float32)
            flagged = any(quiet.voiced(silence) for _ in range(12))
            self.assertFalse(flagged)
        finally:
            quiet.close()

    def test_near_end_requires_voice_not_raw_level(self) -> None:
        cleaned = np.full(320, 0.05, dtype=np.float32)
        render = np.zeros(320, dtype=np.float32)
        self.assertFalse(near_end_speech(cleaned, render, webrtc_voice=False, floor=0.006))
        self.assertTrue(near_end_speech(cleaned, render, webrtc_voice=True, floor=0.006))

    def _cancel(self, mic: np.ndarray, far: np.ndarray) -> np.ndarray:
        canceller = EchoCanceller(delay_ms=0)
        try:
            chunks = []
            for index in range(0, min(mic.size, far.size), 320):
                cleaned, _flag = canceller.process(mic[index : index + 320], far[index : index + 320])
                if cleaned.size:
                    chunks.append(cleaned)
            return np.concatenate(chunks)
        finally:
            canceller.close()


if __name__ == "__main__":
    unittest.main()

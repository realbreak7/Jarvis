"""Regression: trim Qwen fragment edge silence without inventing phonemes."""

from __future__ import annotations

import unittest

import numpy as np

from qwen_tts_service import QwenTTSService


class FragmentEdgeTrimTests(unittest.TestCase):
    def test_trims_long_leading_and_trailing_silence(self) -> None:
        rate = 24000
        lead = np.zeros(int(rate * 1.0), dtype=np.float32)
        speech = (0.2 * np.sin(2 * np.pi * 220 * np.arange(rate, dtype=np.float32) / rate)).astype(
            np.float32
        )
        # Keep speech away from the silence threshold.
        speech = 0.15 + 0.1 * speech
        trail = np.zeros(int(rate * 1.2), dtype=np.float32)
        raw = np.concatenate([lead, speech, trail])
        trimmed, stats = QwenTTSService._trim_fragment_pcm(
            raw, rate=rate, keep_ms=80, thresh=0.001, fade_ms=0, fade_max_ms=0
        )
        keep = int(rate * 0.08)
        # Original lead/trail discarded; synthetic keep pads re-added.
        self.assertEqual(stats["leading_removed"], int(rate * 1.0))
        self.assertEqual(stats["trailing_removed"], int(rate * 1.2))
        self.assertEqual(trimmed.size, speech.size + 2 * keep)
        # Speech interior preserved bit-exactly when fade_ms=0.
        self.assertEqual(
            float(np.max(np.abs(trimmed[keep : keep + speech.size] - speech))),
            0.0,
        )

    def test_all_quiet_keeps_at_most_keep_ms(self) -> None:
        rate = 24000
        raw = np.zeros(rate * 2, dtype=np.float32)
        trimmed, stats = QwenTTSService._trim_fragment_pcm(
            raw, rate=rate, keep_ms=80, thresh=0.001, fade_ms=0, fade_max_ms=0
        )
        self.assertLessEqual(trimmed.size, int(rate * 0.08))
        self.assertGreater(stats["trailing_removed"], 0)

    def test_fade_only_touches_speech_edges_not_keep_pad(self) -> None:
        """Fades must hit the loud core; keep pads stay zero (old bug: fade×silence)."""
        rate = 24000
        keep_ms = 80
        keep = int(rate * keep_ms / 1000)
        lead = np.zeros(rate, dtype=np.float32)
        speech = np.full(rate, 0.2, dtype=np.float32)
        trail = np.zeros(rate, dtype=np.float32)
        trimmed, stats = QwenTTSService._trim_fragment_pcm(
            np.concatenate([lead, speech, trail]),
            rate=rate,
            keep_ms=keep_ms,
            thresh=0.001,
            fade_ms=8,
            fade_max_ms=8,
        )
        fade = int(rate * 0.008)
        self.assertEqual(trimmed.size, speech.size + 2 * keep)
        self.assertEqual(float(np.max(np.abs(trimmed[:keep]))), 0.0)
        self.assertEqual(float(np.max(np.abs(trimmed[-keep:]))), 0.0)
        # First/last speech samples (just inside the keep pads) are faded down.
        self.assertLess(float(trimmed[keep]), 0.05)
        self.assertLess(float(trimmed[keep + speech.size - 1]), 0.05)
        mid = trimmed[keep + fade : keep + speech.size - fade]
        self.assertTrue(np.allclose(mid, 0.2, atol=1e-6))
        self.assertGreaterEqual(stats["fade_out_ms"], 8)

    def test_abrupt_coda_gets_longer_out_fade(self) -> None:
        rate = 24000
        # Flat 0.12 ending with no natural decay → adaptive out-fade toward max.
        speech = np.full(int(rate * 0.5), 0.12, dtype=np.float32)
        _trimmed, stats = QwenTTSService._trim_fragment_pcm(
            speech, rate=rate, keep_ms=0, thresh=0.001, fade_ms=8, fade_max_ms=48
        )
        self.assertGreaterEqual(stats["fade_out_ms"], 30)
        self.assertLessEqual(stats["fade_out_ms"], 48)
        # Soft ending (last 20 ms near silent) stays near the base fade.
        soft = np.concatenate(
            [
                np.full(int(rate * 0.4), 0.1, dtype=np.float32),
                np.linspace(0.02, 0.0, int(rate * 0.1), dtype=np.float32),
            ]
        )
        _t2, stats_soft = QwenTTSService._trim_fragment_pcm(
            soft, rate=rate, keep_ms=0, thresh=0.001, fade_ms=8, fade_max_ms=48
        )
        self.assertLessEqual(stats_soft["fade_out_ms"], 12)

    def test_trim_does_not_alter_mid_speech_jumps(self) -> None:
        """Regression: Δ≥0.25 mid-speech steps must survive trim/fade unchanged.

        The remaining crackle clusters are Qwen synthesis artifacts; the pipeline
        must not invent, remove, or smooth them (no mid-speech processing).
        """
        rate = 24000
        lead = np.zeros(rate, dtype=np.float32)
        # Quiet body with a deliberate mid-speech step of 0.30 (synthetic harsh jump).
        body = np.full(rate, 0.05, dtype=np.float32)
        mid = rate // 2
        body[mid] = 0.35
        body[mid + 1] = 0.05
        trail = np.zeros(rate, dtype=np.float32)
        raw = np.concatenate([lead, body, trail])
        trimmed, _stats = QwenTTSService._trim_fragment_pcm(
            raw, rate=rate, keep_ms=80, thresh=0.001, fade_ms=8, fade_max_ms=48
        )
        keep = int(rate * 0.08)
        fade_max = int(rate * 0.048)
        # Interior beyond edge fades must match the original body interior.
        core = body
        interior_src = core[fade_max:-fade_max]
        interior_dst = trimmed[keep + fade_max : keep + core.size - fade_max]
        n = min(interior_src.size, interior_dst.size)
        self.assertGreater(n, rate // 4)
        self.assertEqual(float(np.max(np.abs(interior_src[:n] - interior_dst[:n]))), 0.0)
        # The injected jump remains in the trimmed interior.
        d = np.abs(np.diff(trimmed))
        self.assertGreaterEqual(float(np.max(d)), 0.25)

    def test_concat_of_trimmed_fragments_has_short_gaps(self) -> None:
        """Offline proof: 1s edge pads collapse to ~2*keep_ms between speech regions."""
        rate = 24000
        keep_ms = 80
        parts = []
        for _ in range(3):
            lead = np.zeros(rate, dtype=np.float32)
            speech = np.full(int(rate * 0.5), 0.2, dtype=np.float32)
            trail = np.zeros(rate, dtype=np.float32)
            trimmed, _ = QwenTTSService._trim_fragment_pcm(
                np.concatenate([lead, speech, trail]),
                rate=rate,
                keep_ms=keep_ms,
                thresh=0.001,
                fade_ms=0,
                fade_max_ms=0,
            )
            parts.append(trimmed)
        joined = np.concatenate(parts)
        # Between speech blocks: keep + keep silence.
        # Find quiet runs ≥ 50 ms.
        quiet = np.abs(joined) < 0.001
        runs = []
        start = None
        for i, q in enumerate(quiet.tolist()):
            if q and start is None:
                start = i
            elif not q and start is not None:
                runs.append(i - start)
                start = None
        if start is not None:
            runs.append(len(quiet) - start)
        # Interior gaps should be ~160 ms (2*80), not ~2000 ms.
        interior = [r for r in runs if r >= int(rate * 0.05)]
        self.assertTrue(interior)
        self.assertTrue(all(r <= int(rate * 0.20) for r in interior))


if __name__ == "__main__":
    unittest.main()

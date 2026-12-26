"""Regression: odd HTTP PCM chunk sizes must not misalign s16le samples."""

from __future__ import annotations

import unittest

import numpy as np

from qwen_tts_service import QwenTTSService


class TtsPcmAlignmentTests(unittest.TestCase):
    def test_take_aligned_s16_carries_odd_remainder(self) -> None:
        pending = bytearray()
        # 3 bytes → 2 usable + 1 carried
        first = QwenTTSService._take_aligned_s16(pending, b"\x01\x02\x03")
        self.assertEqual(first, b"\x01\x02")
        self.assertEqual(bytes(pending), b"\x03")
        # Next odd chunk completes the carried byte into one sample + leftover
        second = QwenTTSService._take_aligned_s16(pending, b"\x04\x05")
        self.assertEqual(second, b"\x03\x04")
        self.assertEqual(bytes(pending), b"\x05")
        third = QwenTTSService._take_aligned_s16(pending, b"\x06")
        self.assertEqual(third, b"\x05\x06")
        self.assertEqual(bytes(pending), b"")

    def test_odd_drop_without_carry_corrupts_pcm(self) -> None:
        """Document the failure mode this fix prevents (byte-shift digital noise)."""
        pcm = (np.arange(8000, dtype=np.int16) * 7).tobytes()
        sizes = [1501, 1499, 2001, 1023, 3840]
        chunks: list[bytes] = []
        pos = 0
        for size in sizes * 3:
            if pos >= len(pcm):
                break
            chunks.append(pcm[pos : pos + size])
            pos += size
        self.assertTrue(any(len(chunk) % 2 for chunk in chunks))
        # Broken path: drop odd byte per chunk (old behavior).
        broken = bytearray()
        for chunk in chunks:
            if len(chunk) % 2:
                chunk = chunk[:-1]
            broken.extend(chunk)
        # Fixed path: carry remainder.
        pending = bytearray()
        fixed = bytearray()
        for chunk in chunks:
            fixed.extend(QwenTTSService._take_aligned_s16(pending, chunk))
        good = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype=np.int16)
        bad = np.frombuffer(bytes(broken[: len(broken) - (len(broken) % 2)]), dtype=np.int16)
        ok = np.frombuffer(bytes(fixed), dtype=np.int16)
        m = min(len(good), len(bad), len(ok))
        self.assertGreater(int(np.max(np.abs(good[:m].astype(np.int32) - bad[:m].astype(np.int32)))), 0)
        self.assertEqual(int(np.max(np.abs(good[: len(ok)].astype(np.int32) - ok.astype(np.int32)))), 0)


if __name__ == "__main__":
    unittest.main()

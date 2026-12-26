"""SpeechChunkGrouper: first fragment immediate; hybrid_rest buffers until flush."""

from __future__ import annotations

import time
import unittest

from tts_service import SpeechChunkGrouper


class SpeechChunkGrouperTests(unittest.TestCase):
    def test_off_passthrough(self) -> None:
        out: list[tuple[str, int | None]] = []
        g = SpeechChunkGrouper(lambda t, r: out.append((t, r)) or True, mode="off")
        self.assertTrue(g.feed("Eins.", 1))
        self.assertTrue(g.feed("Zwei.", 1))
        self.assertEqual(out, [("Eins.", 1), ("Zwei.", 1)])
        self.assertFalse(g.holding)
        self.assertFalse(g.flush())

    def test_hybrid_rest_buffers_until_flush(self) -> None:
        out: list[str] = []
        g = SpeechChunkGrouper(lambda t, r: out.append(t) or True, mode="hybrid_rest")
        self.assertTrue(g.feed("Erster Satz.", 7))
        self.assertEqual(out, ["Erster Satz."])
        self.assertTrue(g.holding)
        self.assertTrue(g.feed("Zweiter Satz.", 7))
        self.assertTrue(g.feed("Dritter Satz.", 7))
        self.assertEqual(out, ["Erster Satz."])
        self.assertEqual(g.buffered, 2)
        self.assertTrue(g.flush())
        self.assertEqual(
            out,
            ["Erster Satz.", "Zweiter Satz. Dritter Satz."],
        )
        self.assertFalse(g.holding)
        self.assertEqual(g.buffered, 0)

    def test_max_chars_speak_reject_rebuffers(self) -> None:
        g = SpeechChunkGrouper(
            lambda t, r: False,
            mode="hybrid_rest",
            max_chars=24,
            max_hold_ms=60_000,
        )
        g.feed("Erster Satz.", 1)
        self.assertFalse(g.feed("Zweiter Satz ist länger.", 1))
        self.assertGreaterEqual(g.buffered_chars, 24)
        self.assertTrue(g.holding)

    def test_rebuffer_restores_after_failed_speak(self) -> None:
        g = SpeechChunkGrouper(lambda t, r: True, mode="hybrid_rest")
        g.feed("A.", 1)
        g.feed("B and C.", 1)
        text, rid = g.take_buffered()
        self.assertEqual(text, "B and C.")
        self.assertEqual(g.buffered, 0)
        g.rebuffer(text, rid)
        self.assertEqual(g.buffered, 1)
        self.assertTrue(g.holding)
        self.assertTrue(g.flush())

    def test_take_buffered_keeps_holding(self) -> None:
        out: list[str] = []
        g = SpeechChunkGrouper(lambda t, r: out.append(t) or True, mode="hybrid_rest")
        g.feed("A.", 1)
        g.feed("B.", 1)
        joined, rid = g.take_buffered()
        self.assertEqual(joined, "B.")
        self.assertEqual(rid, 1)
        self.assertTrue(g.holding)
        self.assertEqual(g.buffered, 0)
        g.release_hold()
        self.assertFalse(g.holding)

    def test_feed_rearms_holding_after_release(self) -> None:
        out: list[str] = []
        g = SpeechChunkGrouper(lambda t, r: out.append(t) or True, mode="hybrid_rest")
        g.feed("A.", 1)
        g.feed("B.", 1)
        g.take_buffered()
        g.release_hold()
        self.assertFalse(g.holding)
        g.feed("C.", 1)
        self.assertTrue(g.holding)
        self.assertEqual(g.buffered, 1)

    def test_max_chars_overflow_keeps_holding(self) -> None:
        out: list[str] = []
        g = SpeechChunkGrouper(
            lambda t, r: out.append(t) or True,
            mode="hybrid_rest",
            max_chars=20,
            max_hold_ms=60_000,
        )
        g.feed("Erster Satz hier.", 1)
        # Second fragment pushes buffered chars over max → auto emit, hold stays.
        g.feed("Zweiter langer Satz folgt jetzt.", 1)
        self.assertEqual(len(out), 2)
        self.assertTrue(g.holding)
        self.assertEqual(g.buffered, 0)

    def test_soft_deadline_due(self) -> None:
        g = SpeechChunkGrouper(lambda t, r: True, mode="hybrid_rest", max_hold_ms=50)
        g.feed("A.", 1)
        g.feed("B.", 1)
        self.assertFalse(g.soft_deadline_due)
        time.sleep(0.06)
        self.assertTrue(g.soft_deadline_due)

    def test_hybrid_rest_flush_empty_after_first_only(self) -> None:
        out: list[str] = []
        g = SpeechChunkGrouper(lambda t, r: out.append(t) or True, mode="hybrid_rest")
        self.assertTrue(g.feed("Nur einer.", 1))
        self.assertFalse(g.flush())
        self.assertEqual(out, ["Nur einer."])
        self.assertFalse(g.holding)

    def test_reset_clears_hold(self) -> None:
        out: list[str] = []
        g = SpeechChunkGrouper(lambda t, r: out.append(t) or True, mode="hybrid_rest")
        g.feed("A.", 1)
        g.feed("B.", 1)
        g.reset()
        self.assertFalse(g.holding)
        self.assertEqual(g.buffered, 0)
        g.feed("C.", 2)
        self.assertEqual(out, ["A.", "C."])

    def test_rejects_stale_request_id_while_buffering(self) -> None:
        out: list[str] = []
        g = SpeechChunkGrouper(lambda t, r: out.append(t) or True, mode="hybrid_rest")
        g.feed("A.", 1)
        self.assertFalse(g.feed("B.", 99))
        self.assertEqual(g.buffered, 0)


if __name__ == "__main__":
    unittest.main()

"""SentenceStreamer must emit early speech chunks without waiting for full answers."""

from __future__ import annotations

import unittest

from tts_service import EdgeTTSService, SentenceStreamer


class SentenceStreamerTests(unittest.TestCase):
    def test_first_sentence_dispatches_before_flush(self) -> None:
        out: list[str] = []
        streamer = SentenceStreamer(out.append)
        streamer.feed("Hallo, ich bin Jarvis. ")
        self.assertTrue(out)
        self.assertTrue(out[0].startswith("Hallo"))
        streamer.feed("Weiter geht es mit dem Rest der Antwort.")
        streamer.flush()
        self.assertGreaterEqual(len(out), 2)
        self.assertIn("Weiter", " ".join(out))

    def test_first_clause_can_fire_early(self) -> None:
        out: list[str] = []
        streamer = SentenceStreamer(out.append)
        streamer.feed("Dies ist ein etwas längerer Einstieg, ")
        self.assertTrue(out)
        self.assertGreaterEqual(len(out[0]), SentenceStreamer.FIRST_MIN)
        streamer.flush()

    def test_first_fragment_skips_word_boundary(self) -> None:
        """First fragment waits for clause/sentence — no bare space cuts."""
        out: list[str] = []
        streamer = SentenceStreamer(out.append)
        streamer.feed("Das ist ein kurzer erster Satz ")
        self.assertEqual(out, [])
        streamer.flush()
        self.assertEqual(out, ["Das ist ein kurzer erster Satz"])

    def test_short_utterance_flushes_at_eos(self) -> None:
        out: list[str] = []
        streamer = SentenceStreamer(out.append)
        streamer.feed("Ja.")
        self.assertEqual(out, [])
        streamer.flush()
        self.assertEqual(out, ["Ja."])

    def test_skips_markdown_and_code(self) -> None:
        out: list[str] = []
        streamer = SentenceStreamer(out.append)
        streamer.feed("Siehe **Datei**. ```\ncode\n``` Fertig jetzt.")
        streamer.flush()
        joined = " ".join(out)
        self.assertNotIn("**", joined)
        self.assertNotIn("code", joined)
        self.assertIn("Fertig", joined)

    def test_pcm_prebuffer_is_about_90ms(self) -> None:
        samples = int(EdgeTTSService.PCM_RATE * (EdgeTTSService.PCM_PREBUFFER_MS / 1000.0))
        self.assertGreaterEqual(EdgeTTSService.PCM_PREBUFFER_MS, 80)
        self.assertLessEqual(EdgeTTSService.PCM_PREBUFFER_MS, 100)
        self.assertGreaterEqual(samples, int(0.08 * EdgeTTSService.PCM_RATE))


if __name__ == "__main__":
    unittest.main()

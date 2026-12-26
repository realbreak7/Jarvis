"""Confirmed assistant memory stays local, searchable, and secret-safe."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path


class AssistantMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        os.environ["JARVIS_ASSISTANT_MEMORY"] = str(Path(self._tmp.name) / "memory.sqlite")

    def tearDown(self) -> None:
        os.environ.pop("JARVIS_ASSISTANT_MEMORY", None)
        self._tmp.cleanup()

    def test_preference_outranks_unrelated_open_workflows(self) -> None:
        import assistant_memory

        assistant_memory.remember("workflow", "Finde das Jarvis-Projekt und öffne es.", "Dolphin zeigt den Projektordner.")
        assistant_memory.remember("preference", "Korrigiere: PDFs öffne ich mit Okular.", "PDFs öffne ich mit Okular.")
        hits = assistant_memory.search("Mit welcher Anwendung soll ich PDFs öffnen?", limit=4)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["category"], "preference")
        self.assertIn("Okular", hits[0]["value"])
        named = assistant_memory.search("Welche PDF-Anwendung habe ich dir bestätigt?", limit=4)
        self.assertEqual(named[0]["category"], "preference")

    def test_secret_and_forget(self) -> None:
        import assistant_memory

        blocked = assistant_memory.remember("preference", "login", "password ist geheim")
        self.assertFalse(blocked.get("ok"))
        assistant_memory.remember("preference", "pdf-app", "Okular")
        self.assertTrue(assistant_memory.forget("preference", "pdf-app").get("ok"))
        self.assertEqual(assistant_memory.search("Okular"), [])


if __name__ == "__main__":
    unittest.main()

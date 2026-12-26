"""Local application inventory, file index, and confirmed assistant memory."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import assistant_memory
import system_awareness


class AwarenessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        os.environ["JARVIS_AWARENESS_DIR"] = str(self.root / "state")
        os.environ["JARVIS_ASSISTANT_MEMORY"] = str(self.root / "memory.sqlite")
        apps = self.root / "applications"
        apps.mkdir()
        (apps / "code.desktop").write_text(
            "[Desktop Entry]\nType=Application\nName=Visual Studio Code\nExec=code\nMimeType=text/plain;\n",
            encoding="utf-8",
        )
        docs = self.root / "docs"
        docs.mkdir()
        project = docs / "JarvisProject"
        project.mkdir()
        (project / "AGENTS.md").write_text("project\n", encoding="utf-8")
        (docs / "bericht.pdf").write_bytes(b"%PDF-1.4\n")
        self._old_desktop = system_awareness._desktop_dirs
        self._old_roots = system_awareness.index_roots
        system_awareness._desktop_dirs = lambda: [apps]
        system_awareness.index_roots = lambda: [docs]

    def tearDown(self) -> None:
        system_awareness._desktop_dirs = self._old_desktop
        system_awareness.index_roots = self._old_roots
        os.environ.pop("JARVIS_AWARENESS_DIR", None)
        os.environ.pop("JARVIS_ASSISTANT_MEMORY", None)
        self.tmp.cleanup()

    def test_inventory_finds_installed_app_and_missing_app(self) -> None:
        hits = system_awareness.find_applications("Visual Studio")
        self.assertTrue(any(item["name"] == "Visual Studio Code" for item in hits))
        self.assertFalse(system_awareness.application_installed("DefinitelyMissingAppXYZ"))

    def test_file_index_finds_project_and_pdf(self) -> None:
        system_awareness.refresh_files(force=True)
        projects = system_awareness.find_files("JarvisProject")
        self.assertTrue(any(item["name"] == "JarvisProject" for item in projects))
        pdfs = system_awareness.find_files("bericht pdf")
        self.assertTrue(any(item["suffix"] == ".pdf" for item in pdfs))
        spoken = system_awareness.find_files("Finde das JarvisProject und öffne es.")
        self.assertTrue(spoken)
        self.assertEqual(spoken[0]["name"], "JarvisProject")
        self.assertTrue(system_awareness.find_applications("code"))
        self.assertEqual(system_awareness.find_applications("codex"), [])

    def test_memory_survives_reopen_and_rejects_secrets(self) -> None:
        stored = assistant_memory.remember("preference", "pdf", "Okular")
        self.assertTrue(stored["ok"])
        hits = assistant_memory.search("pdf")
        self.assertEqual(hits[0]["value"], "Okular")
        blocked = assistant_memory.remember("preference", "login", "password=geheim")
        self.assertFalse(blocked["ok"])
        assistant_memory.correct("preference", "pdf", "Evince")
        self.assertEqual(assistant_memory.search("pdf")[0]["value"], "Evince")
        assistant_memory.forget("preference", "pdf")
        self.assertEqual(assistant_memory.search("pdf"), [])


if __name__ == "__main__":
    unittest.main()

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from memory_service import AttachmentValidationError, MemoryService


def png_bytes(marker: bytes = b"") -> bytes:
    """Minimale, signaturgültige PNG-Nutzlast für Speichertests."""
    return b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (b"\x00" * 13) + marker


class MemoryBrowserTests(unittest.TestCase):
    def test_browse_zeigt_echte_vault_dateien_und_suche(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("Notes", "Facts", "Conversations"):
                (root / name).mkdir()
            (root / "Facts" / "profil.md").write_text("Lieblingssprache: Python", encoding="utf-8")
            memory = object.__new__(MemoryService)
            memory.root = root
            result = memory.browse("Python")
            self.assertEqual(result["areas"]["Facts"][0]["path"], "Facts/profil.md")
            self.assertEqual(result["areas"]["Facts"][0]["content"], "Lieblingssprache: Python")

    def test_browse_liefert_alle_bereiche_fuer_die_gedaechtnisansicht(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("Notes", "Facts", "Conversations"):
                (root / name).mkdir()
            (root / "Notes" / "idee.md").write_text("Projektidee Alpha", encoding="utf-8")
            (root / "Facts" / "profil.md").write_text("Lieblingssprache: Python", encoding="utf-8")
            (root / "Conversations" / "2026-01-01.md").write_text("**User:** Hallo", encoding="utf-8")
            memory = object.__new__(MemoryService)
            memory.root = root

            full = memory.browse()
            self.assertEqual(full["root"], str(root))
            self.assertEqual(set(full["areas"]), {"Notes", "Facts", "Conversations"})
            self.assertEqual(full["areas"]["Notes"][0]["path"], "Notes/idee.md")
            self.assertEqual(full["areas"]["Facts"][0]["content"], "Lieblingssprache: Python")
            self.assertEqual(full["areas"]["Conversations"][0]["path"], "Conversations/2026-01-01.md")

            filtered = memory.browse("Python")
            self.assertEqual(filtered["areas"]["Facts"][0]["path"], "Facts/profil.md")
            self.assertEqual(filtered["areas"]["Notes"], [])
            self.assertEqual(filtered["areas"]["Conversations"], [])

    def _memory(self, root: Path, data: Path) -> MemoryService:
        memory = MemoryService(root=root, data_dir=data)
        self.assertTrue(memory.wait_until_ready())
        return memory

    def test_archiv_speichert_lädt_und_löscht_einen_chat_mit_anhang(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            memory = self._memory(root, root / "app-data")
            chat_id = memory.create_chat()
            attachment = memory.save_attachments(chat_id, [("test.png", png_bytes())])
            memory.append_chat_message(chat_id, "user", "Was zeigt das Bild?", attachment)
            memory.append_chat_message(chat_id, "assistant", "Ein Testbild.")
            loaded = memory.get_chat(chat_id)
            self.assertEqual(loaded["messages"][0]["images"][0]["name"], "test.png")
            self.assertTrue(loaded["messages"][0]["images"][0]["data"].startswith("data:image/png;base64,"))
            memory.delete_chat(chat_id)
            self.assertEqual(memory.list_chats(), [])
            self.assertFalse((memory.attachments / chat_id).exists())
            memory.shutdown()

    def test_anhaenge_validieren_formate_groessen_und_duplikate(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            memory = self._memory(root, root / "app-data")
            chat_id = memory.create_chat()
            # Misleading extensions are normalized from magic bytes (browser/Dolphin drops).
            normalized = memory.save_attachments(chat_id, [("falsch.jpg", png_bytes()), ("text.txt", png_bytes(b"2"))])
            self.assertTrue(normalized[0]["name"].endswith(".png"))
            self.assertTrue(normalized[1]["name"].endswith(".png"))
            memory.discard_attachments(chat_id, normalized)
            with self.assertRaises(AttachmentValidationError):
                memory.save_attachments(chat_id, [("gross.png", png_bytes(b"x" * (12 * 1024 * 1024)))])
            with self.assertRaises(AttachmentValidationError):
                memory.save_attachments(chat_id, [("eins.png", png_bytes()), ("zwei.png", png_bytes())])
            self.assertFalse((memory.attachments / chat_id).exists())
            memory.shutdown()

    def test_mehrere_anhaenge_sind_nur_dem_richtigen_chat_zugeordnet(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            memory = self._memory(root, root / "app-data")
            first, second = memory.create_chat(), memory.create_chat()
            files = [("eins.png", png_bytes(b"1")), ("zwei.png", png_bytes(b"2"))]
            attachments = memory.save_attachments(first, files)
            memory.append_chat_message(first, "user", "Mit Anhängen", attachments)
            memory.append_chat_message(second, "user", "Ohne Anhänge")
            loaded = memory.get_chat(first)
            self.assertEqual(len(loaded["messages"][0]["images"]), 2)
            self.assertNotIn("path", loaded["messages"][0]["images"][0])
            self.assertEqual(memory.get_chat(second)["messages"][0]["images"], [])
            memory.delete_chat(first)
            self.assertFalse((memory.attachments / first).exists())
            self.assertTrue(memory.get_chat(second)["messages"])
            memory.shutdown()

    def test_fehlerhafte_speicherung_raeumt_bereits_geschriebene_dateien_auf(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            memory = self._memory(root, root / "app-data")
            chat_id = memory.create_chat()
            with self.assertRaises(AttachmentValidationError):
                memory.save_attachments(chat_id, [("ok.png", png_bytes()), ("defekt.png", b"keine bilddaten")])
            folder = memory.attachments / chat_id
            self.assertFalse(folder.exists() and any(folder.iterdir()))
            memory.append_chat_message(chat_id, "user", "Text funktioniert weiter")
            self.assertEqual(memory.get_chat(chat_id)["messages"][0]["content"], "Text funktioniert weiter")
            memory.shutdown()

    def test_geloeschte_legacy_unterhaltung_wird_nach_neustart_nicht_reimportiert(self) -> None:
        with TemporaryDirectory() as directory:
            root, data = Path(directory) / "vault", Path(directory) / "app-data"
            for name in ("Notes", "Facts", "Conversations"):
                (root / name).mkdir(parents=True)
            legacy = root / "Conversations" / "2026-01-01.md"
            legacy.write_text("## 10:00\n**User:** Hallo\n\n**Jarvis:** Guten Tag", encoding="utf-8")

            first = self._memory(root, data)
            chat_id = first.list_chats()[0]["id"]
            first.delete_chat(chat_id)
            self.assertEqual(first.list_chats(), [])
            self.assertEqual(first.context_for("Hallo"), "")
            first.shutdown()

            restarted = self._memory(root, data)
            self.assertEqual(restarted.list_chats(), [])
            self.assertNotIn("Conversations/2026-01-01.md", [item["ref"] for item in restarted.list_archive_documents()])
            self.assertEqual(restarted.context_for("Hallo"), "")
            restarted.shutdown()

    def test_archivdokument_loescht_nur_eigene_daten_und_bleibt_weg(self) -> None:
        with TemporaryDirectory() as directory:
            root, data = Path(directory) / "vault", Path(directory) / "app-data"
            for name in ("Notes", "Facts", "Conversations"):
                (root / name).mkdir(parents=True)
            target = root / "Conversations" / "entfernen.md"
            other = root / "Conversations" / "behalten.md"
            target.write_text("**User:** Lösche mich\n\n**Jarvis:** Ja", encoding="utf-8")
            other.write_text("**User:** Bleib hier\n\n**Jarvis:** Sicher", encoding="utf-8")
            fact = root / "Facts" / "profil.md"
            fact.write_text("Unabhängige Erinnerung", encoding="utf-8")

            memory = self._memory(root, data)
            self.assertTrue(memory.wait_until_ready())
            memory.delete_archive_document("Conversations/entfernen.md")
            self.assertFalse(target.exists())
            self.assertTrue(other.exists())
            self.assertTrue(fact.exists())
            self.assertNotIn("Conversations/entfernen.md", [item["ref"] for item in memory.list_archive_documents()])
            self.assertNotIn("entfernen", memory.context_for("Lösche mich"))
            memory.shutdown()

            restarted = self._memory(root, data)
            self.assertNotIn("Conversations/entfernen.md", [item["ref"] for item in restarted.list_archive_documents()])
            self.assertIn("Conversations/behalten.md", [item["ref"] for item in restarted.list_archive_documents()])
            self.assertEqual(restarted.browse()["areas"]["Facts"][0]["content"], "Unabhängige Erinnerung")
            restarted.shutdown()

    def test_loeschfehler_wird_fuer_nicht_vorhandene_elemente_gemeldet(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory) / "vault"
            memory = self._memory(root, Path(directory) / "app-data")
            with self.assertRaises(KeyError):
                memory.delete_chat("gibt-es-nicht")
            with self.assertRaises(FileNotFoundError):
                memory.delete_archive_document("Conversations/gibt-es-nicht.md")
            memory.shutdown()

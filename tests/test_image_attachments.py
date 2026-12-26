"""Bestehende Bildanhänge bleiben als Daten erhalten, auch ohne Vision-Modell."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from memory_service import MemoryService


def png() -> bytes:
    return b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 13


class ImageAttachmentDataTests(unittest.TestCase):
    def test_bestehende_anhaenge_und_befunde_bleiben_erhalten_und_verlauf_wird_geladen(self) -> None:
        with TemporaryDirectory() as directory:
            base = Path(directory)
            memory = MemoryService(root=base / "vault", data_dir=base / "data")
            self.assertTrue(memory.wait_until_ready())
            chat = memory.create_chat()
            stored = memory.save_attachments(chat, [("a.png", png())])
            message = memory.append_chat_message(chat, "user", "Frage", stored)
            memory.append_chat_message(chat, "assistant", "Antwort")
            memory.save_image_analysis(chat, message, [stored[0]["id"]], "Frage", "Alter Befund", "archiv")
            self.assertEqual(memory.get_chat(chat)["messages"][0]["images"][0]["name"], "a.png")
            self.assertIn("Alter Befund", memory.image_context_for(chat))
            self.assertEqual(memory.chat_history(chat),
                             [{"role": "user", "content": "Frage"}, {"role": "assistant", "content": "Antwort"}])
            memory.shutdown()

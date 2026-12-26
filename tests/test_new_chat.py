"""Neuer-Chat-Fluss: frische IDs, Wechsel und Archiv-Erhalt."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from memory_service import MemoryService


class NewChatFlowTests(unittest.TestCase):
    def _memory(self, directory: str) -> MemoryService:
        root = Path(directory) / "vault"
        memory = MemoryService(root=root, data_dir=Path(directory) / "data")
        self.assertTrue(memory.wait_until_ready())
        return memory

    def test_neuer_chat_erzeugt_eigene_id_ohne_alte_nachrichten(self) -> None:
        with TemporaryDirectory() as directory:
            memory = self._memory(directory)
            first = memory.create_chat()
            memory.append_chat_message(first, "user", "Erste Frage")
            memory.append_chat_message(first, "assistant", "Erste Antwort")

            second = memory.create_chat()
            self.assertNotEqual(first, second)
            self.assertEqual(memory.get_chat(second)["messages"], [])
            self.assertEqual(
                [message["content"] for message in memory.get_chat(first)["messages"]],
                ["Erste Frage", "Erste Antwort"],
            )
            memory.shutdown()

    def test_nachrichten_landen_im_aktiven_chat_beim_wechseln(self) -> None:
        with TemporaryDirectory() as directory:
            memory = self._memory(directory)
            first = memory.create_chat()
            memory.append_chat_message(first, "user", "Chat A")
            memory.append_chat_message(first, "assistant", "Antwort A")

            second = memory.create_chat()
            memory.append_chat_message(second, "user", "Chat B")
            memory.append_chat_message(second, "assistant", "Antwort B")

            # Wechsel zurück zum Archivchat und Fortsetzung.
            memory.append_chat_message(first, "user", "Fortsetzung A")
            memory.append_chat_message(first, "assistant", "Weiter A")

            first_messages = [item["content"] for item in memory.get_chat(first)["messages"]]
            second_messages = [item["content"] for item in memory.get_chat(second)["messages"]]
            self.assertEqual(first_messages, ["Chat A", "Antwort A", "Fortsetzung A", "Weiter A"])
            self.assertEqual(second_messages, ["Chat B", "Antwort B"])
            self.assertEqual(
                memory.chat_history(first),
                [
                    {"role": "user", "content": "Chat A"},
                    {"role": "assistant", "content": "Antwort A"},
                    {"role": "user", "content": "Fortsetzung A"},
                    {"role": "assistant", "content": "Weiter A"},
                ],
            )
            memory.shutdown()

    def test_archiv_behaelt_beide_chats_nach_neustart_der_sitzung(self) -> None:
        with TemporaryDirectory() as directory:
            root, data = Path(directory) / "vault", Path(directory) / "data"
            memory = MemoryService(root=root, data_dir=data)
            self.assertTrue(memory.wait_until_ready())
            first = memory.create_chat()
            second = memory.create_chat()
            memory.append_chat_message(first, "user", "Bleibt erhalten")
            memory.append_chat_message(first, "assistant", "Archiv A")
            memory.append_chat_message(second, "user", "Neuer aktiver Chat")
            memory.append_chat_message(second, "assistant", "Archiv B")
            memory.rename_chat(first, "Alter Chat")
            memory.rename_chat(second, "Aktiver Chat")
            memory.shutdown()

            reopened = MemoryService(root=root, data_dir=data)
            self.assertTrue(reopened.wait_until_ready())
            listed = {item["id"]: item for item in reopened.list_chats()}
            self.assertEqual(set(listed), {first, second})
            self.assertEqual(listed[first]["title"], "Alter Chat")
            self.assertEqual(listed[second]["title"], "Aktiver Chat")
            self.assertEqual(reopened.get_chat(first)["messages"][0]["content"], "Bleibt erhalten")
            self.assertEqual(reopened.get_chat(second)["messages"][0]["content"], "Neuer aktiver Chat")
            reopened.shutdown()

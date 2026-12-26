"""Conversation lifecycle: empty chats, titles, persistence ownership, deletion."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from memory_service import MemoryService


class ConversationLifecycleTests(unittest.TestCase):
    def _memory(self, directory: str) -> MemoryService:
        memory = MemoryService(root=Path(directory) / "vault", data_dir=Path(directory) / "data")
        self.assertTrue(memory.wait_until_ready())
        return memory

    def test_empty_chats_hidden_and_purged(self) -> None:
        with TemporaryDirectory() as directory:
            memory = self._memory(directory)
            empty = memory.create_chat()
            filled = memory.create_chat()
            memory.append_chat_message(filled, "user", "Hallo")
            memory.append_chat_message(filled, "assistant", "Hi")

            listed = memory.list_chats()
            self.assertEqual([item["id"] for item in listed], [filled])
            self.assertTrue(memory.delete_chat_if_empty(empty))
            self.assertFalse(memory.delete_chat_if_empty(filled))
            self.assertEqual([item["id"] for item in memory.list_chats()], [filled])
            with self.assertRaises(KeyError):
                memory.get_chat(empty)
            memory.shutdown()

    def test_manual_title_never_overwritten_by_auto(self) -> None:
        with TemporaryDirectory() as directory:
            memory = self._memory(directory)
            chat_id = memory.create_chat()
            memory.append_chat_message(chat_id, "user", "Plane den Wochenendausflug nach München")
            memory.append_chat_message(chat_id, "assistant", "Gerne, hier ist ein kurzer Plan.")
            memory.rename_chat(chat_id, "Mein manueller Titel hier")
            self.assertFalse(
                memory.set_auto_title(chat_id, "Automatischer Titel Vorschlag")
            )
            self.assertFalse(
                memory.set_auto_title(chat_id, "Automatischer Titel Vorschlag", allow_replace_auto=True)
            )
            self.assertEqual(memory.list_chats()[0]["title"], "Mein manueller Titel hier")
            self.assertEqual(memory.list_chats()[0]["title_state"], "manual")
            self.assertIsNone(memory.title_candidate(chat_id))
            memory.shutdown()

    def test_auto_title_once_from_default_then_stable(self) -> None:
        with TemporaryDirectory() as directory:
            memory = self._memory(directory)
            chat_id = memory.create_chat()
            memory.append_chat_message(chat_id, "user", "Erkläre mir Quantencomputing kurz und klar")
            memory.append_chat_message(chat_id, "assistant", "Quantencomputing nutzt Superposition für Berechnungen.")
            candidate = memory.title_candidate(chat_id)
            self.assertIsNotNone(candidate)
            self.assertEqual(candidate["title_state"], "default")
            self.assertTrue(memory.set_auto_title(chat_id, "Kurze Quantencomputing Erklärung"))
            self.assertEqual(memory.list_chats()[0]["title_state"], "auto")
            # Without allow_replace_auto, a second auto pass must no-op.
            self.assertFalse(memory.set_auto_title(chat_id, "Anderer Quanten Titel Hier"))
            self.assertEqual(memory.list_chats()[0]["title"], "Kurze Quantencomputing Erklärung")
            # Bulk rename path may refresh auto titles only.
            self.assertTrue(
                memory.set_auto_title(chat_id, "Neuer Quanten Titel Vorschlag", allow_replace_auto=True)
            )
            self.assertEqual(memory.list_chats()[0]["title"], "Neuer Quanten Titel Vorschlag")
            memory.shutdown()

    def test_messages_persisted_exactly_once_per_role(self) -> None:
        with TemporaryDirectory() as directory:
            memory = self._memory(directory)
            chat_id = memory.create_chat()
            memory.append_chat_message(chat_id, "user", "Eins")
            memory.append_chat_message(chat_id, "assistant", "Zwei")
            messages = memory.get_chat(chat_id)["messages"]
            self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
            self.assertEqual([m["content"] for m in messages], ["Eins", "Zwei"])
            # Second user turn appends once more — no duplicates of the first pair.
            memory.append_chat_message(chat_id, "user", "Drei")
            memory.append_chat_message(chat_id, "assistant", "Vier")
            contents = [m["content"] for m in memory.get_chat(chat_id)["messages"]]
            self.assertEqual(contents, ["Eins", "Zwei", "Drei", "Vier"])
            memory.shutdown()

    def test_cancelled_prepare_leaves_no_empty_archive_row(self) -> None:
        with TemporaryDirectory() as directory:
            memory = self._memory(directory)
            chat_id = memory.create_chat()
            self.assertTrue(memory.delete_chat_if_empty(chat_id))
            self.assertEqual(memory.list_chats(), [])
            memory.shutdown()

    def test_deletion_tombstone_survives_restart(self) -> None:
        with TemporaryDirectory() as directory:
            root, data = Path(directory) / "vault", Path(directory) / "data"
            memory = MemoryService(root=root, data_dir=data)
            self.assertTrue(memory.wait_until_ready())
            chat_id = memory.create_chat()
            memory.append_chat_message(chat_id, "user", "Weg damit")
            memory.append_chat_message(chat_id, "assistant", "OK")
            memory.delete_chat(chat_id)
            memory.shutdown()

            restarted = MemoryService(root=root, data_dir=data)
            self.assertTrue(restarted.wait_until_ready())
            self.assertEqual(restarted.list_chats(), [])
            restarted.shutdown()

    def test_title_candidates_skip_manual_and_incomplete(self) -> None:
        with TemporaryDirectory() as directory:
            memory = self._memory(directory)
            incomplete = memory.create_chat()
            memory.append_chat_message(incomplete, "user", "Nur Frage ohne Antwort hier")
            ready = memory.create_chat()
            memory.append_chat_message(ready, "user", "Plane einen Tagesausflug nach Hamburg")
            memory.append_chat_message(ready, "assistant", "Hier ist ein kompakter Tagesplan.")
            manual = memory.create_chat()
            memory.append_chat_message(manual, "user", "Thema mit genug Text für Titelbildung")
            memory.append_chat_message(manual, "assistant", "Antwort mit genug Inhalt für den Kontext.")
            memory.rename_chat(manual, "Fest gesetzter Titel Name")

            candidates = {item["id"]: item for item in memory.title_candidates()}
            self.assertIn(ready, candidates)
            self.assertNotIn(incomplete, candidates)
            self.assertNotIn(manual, candidates)
            memory.shutdown()


class WebSearchSafetyTests(unittest.TestCase):
    def test_non_http_hrefs_are_dropped(self) -> None:
        from llm_service import LLMService

        cleaned = LLMService._format_web_context  # noqa: F841 — ensure import side works
        service = object.__new__(LLMService)
        with patch.object(service, "_ddgs", return_value=[
            {"href": "javascript:alert(1)", "title": "Bad", "body": "x"},
            {"href": "https://example.com/a", "title": "Good", "body": "ok"},
        ]):
            import asyncio

            async def run():
                return await LLMService._web_results(service, "query")

            results = asyncio.run(run())
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["href"], "https://example.com/a")


if __name__ == "__main__":
    unittest.main()

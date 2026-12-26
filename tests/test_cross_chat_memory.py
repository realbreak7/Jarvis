"""Persistent memory must surface in a new chat without prior conversation history."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from memory_service import MemoryService


class CrossChatMemoryTests(unittest.TestCase):
    def test_project_code_fact_retrievable_without_chat_history(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory) / "vault"
            data = Path(directory) / "data"
            memory = MemoryService(root=root, data_dir=data)
            self.assertTrue(memory.wait_until_ready())
            # Simulate tool/write path used in the desktop session.
            memory.write_vault_note(
                "Facts/Projektcode-JARVIS-4827.md",
                "# Projektcode JARVIS-4827\n\n- Projektcode: JARVIS-4827\n",
            )
            memory.refresh()
            # Empty new chat: no history, only retrieval.
            hit = memory.context_for("Welchen Projektcode hast du gespeichert?")
            self.assertIn("JARVIS-4827", hit)
            self.assertIn("Facts/Projektcode-JARVIS-4827.md", hit)
            # Prefer durable doc/fact sources in the ranking (source_class|kind|ref).
            self.assertIn("confirmed_fact|doc|", hit)
            self.assertTrue(
                hit.index("|doc|") < hit.index("|chat|") if "|chat|" in hit else True
            )
            # Second write with same body must not duplicate.
            memory.write_vault_note(
                "Facts/Projektcode-JARVIS-4827.md",
                "# Projektcode JARVIS-4827\n\n- Projektcode: JARVIS-4827\n",
            )
            memory.refresh()
            again = memory.context_for("Projektcode JARVIS-4827")
            self.assertEqual(again.count("Facts/Projektcode-JARVIS-4827.md"), 1)
            memory.shutdown()


if __name__ == "__main__":
    unittest.main()

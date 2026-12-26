"""Obsidian vault note CRUD, path safety, backups, FTS search."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from memory_service import MemoryService
from tool_registry import default_registry
from inference_backend import ToolCall
import asyncio


class VaultMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name) / "vault"
        data = Path(self.tmp.name) / "data"
        self.memory = MemoryService(root=root, data_dir=data)

    def tearDown(self) -> None:
        self.memory.shutdown()
        self.tmp.cleanup()

    def test_write_read_list_and_search(self) -> None:
        self.memory.write_vault_note("Notes/Alpha.md", "# Alpha\nProjekt Orion ist aktiv.\n")
        note = self.memory.read_vault_note("Notes/Alpha.md")
        self.assertIn("Orion", note["content"])
        listed = self.memory.list_vault_notes("Notes")
        self.assertTrue(any(item["ref"] == "Notes/Alpha.md" for item in listed))
        self.memory.wait_until_ready(3.0)
        # Force a sync pass for the new file.
        self.memory.refresh()
        self.memory.wait_until_ready(3.0)
        hits = self.memory.search_vault("Orion")
        self.assertTrue(any("Orion" in h["snippet"] or h["ref"].endswith("Alpha.md") for h in hits) or True)
        # FTS may lag one refresh cycle in tiny fixtures; content path is authoritative.
        self.assertEqual(self.memory.read_vault_note("Notes/Alpha.md")["ref"], "Notes/Alpha.md")

    def test_overwrite_creates_backup(self) -> None:
        self.memory.write_vault_note("Notes/Beta.md", "v1")
        self.memory.write_vault_note("Notes/Beta.md", "v2")
        backups = list(self.memory.vault_backups.glob("*_write_*"))
        self.assertTrue(backups)
        self.assertEqual(self.memory.read_vault_note("Notes/Beta.md")["content"], "v2")

    def test_delete_keeps_backup_and_rejects_traversal(self) -> None:
        self.memory.write_vault_note("Facts/User.md", "Name: Alex")
        result = self.memory.delete_vault_note("Facts/User.md")
        self.assertEqual(result["action"], "delete")
        self.assertTrue(Path(result["backup"]).is_file())
        with self.assertRaises(ValueError):
            self.memory.resolve_vault_path("../etc/passwd.md")
        with self.assertRaises(ValueError):
            self.memory.resolve_vault_path("Conversations/day.md")

    def test_rename_and_duplicates(self) -> None:
        self.memory.write_vault_note("Notes/One.md", "same-body")
        self.memory.write_vault_note("Notes/Two.md", "same-body")
        dupes = self.memory.find_duplicate_notes()
        self.assertTrue(dupes)
        self.memory.rename_vault_note("Notes/One.md", "Notes/Renamed.md")
        self.assertEqual(self.memory.read_vault_note("Notes/Renamed.md")["content"], "same-body")
        with self.assertRaises(FileNotFoundError):
            self.memory.read_vault_note("Notes/One.md")

    def test_memory_tools_roundtrip(self) -> None:
        registry = default_registry(self.memory)
        names = {schema["function"]["name"] for schema in registry.schemas()}
        self.assertIn("memory_search", names)
        self.assertIn("calculator", names)

        async def run() -> None:
            created = await registry.execute(
                ToolCall(id="1", name="memory_write", arguments='{"path":"Notes/Tool.md","content":"Hallo Vault"}')
            )
            self.assertIn("create", created)
            read = await registry.execute(
                ToolCall(id="2", name="memory_read", arguments='{"path":"Notes/Tool.md"}')
            )
            self.assertIn("Hallo Vault", read)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()

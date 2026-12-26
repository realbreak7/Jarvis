"""Memory Phase 3 slice 2: provenance, conflicts, archive search, budgeted context."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from inference_backend import ToolCall
from memory_service import MemoryService
from tool_registry import default_registry


class GovernedFactsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name) / "vault"
        data = Path(self.tmp.name) / "data"
        self.memory = MemoryService(root=root, data_dir=data)

    def tearDown(self) -> None:
        self.memory.shutdown()
        self.tmp.cleanup()

    def test_fact_write_adds_frontmatter(self) -> None:
        result = self.memory.write_fact(
            "Facts/Project Alpha.md",
            "Projektcode ALPHA-42 gilt dauerhaft.",
            source="tool",
            source_ref="chat:test",
        )
        self.assertNotEqual(result.get("error"), "conflict")
        text = (self.memory.root / "Facts" / "Project Alpha.md").read_text(encoding="utf-8")
        self.assertIn("status: confirmed", text)
        self.assertIn("created:", text)
        self.assertIn("source: tool", text)
        self.assertIn("ALPHA-42", text)
        note = self.memory.read_vault_note("Facts/Project Alpha.md")
        self.assertEqual(note["meta"]["status"], "confirmed")
        self.assertIn("ALPHA-42", note["body"])

    def test_similar_confirmed_blocks_create(self) -> None:
        self.memory.write_fact(
            "Facts/Code A.md",
            "Der Projektcode für Orion lautet ALPHA-42 und bleibt gültig.",
        )
        blocked = self.memory.write_fact(
            "Facts/Code B.md",
            "Projektcode Orion ALPHA-42 ist der aktuelle Code.",
        )
        self.assertEqual(blocked.get("error"), "conflict")
        self.assertTrue(blocked.get("conflicts"))
        self.assertFalse((self.memory.root / "Facts" / "Code B.md").is_file())

    def test_proposed_may_coexist_with_warning(self) -> None:
        self.memory.write_fact(
            "Facts/Code A.md",
            "Der Projektcode für Orion lautet ALPHA-42 und bleibt gültig.",
        )
        proposed = self.memory.write_fact(
            "Facts/Code Proposed.md",
            "Projektcode Orion ALPHA-42 könnte veraltet sein.",
            status="proposed",
            confidence="low",
        )
        self.assertNotEqual(proposed.get("error"), "conflict")
        self.assertEqual(proposed["meta"]["status"], "proposed")
        self.assertTrue(proposed.get("conflicts"))

    def test_confirmed_overwrite_requires_flag(self) -> None:
        self.memory.write_fact("Facts/Name.md", "Nutzer heißt Alex Müller aus Berlin.")
        with self.assertRaises(PermissionError):
            self.memory.write_fact("Facts/Name.md", "Nutzer heißt Alex Schmidt aus Hamburg.")
        ok = self.memory.write_fact(
            "Facts/Name.md",
            "Nutzer heißt Alex Schmidt aus Hamburg.",
            allow_overwrite_confirmed=True,
        )
        self.assertEqual(ok["action"], "write")
        self.assertIn("Schmidt", (self.memory.root / "Facts" / "Name.md").read_text(encoding="utf-8"))
        backups = list(self.memory.vault_backups.glob("*_write_*"))
        self.assertTrue(backups)

    def test_supersede_marks_old(self) -> None:
        self.memory.write_fact(
            "Facts/Old Code.md",
            "Der Projektcode für Orion lautet BETA-7 und bleibt gültig.",
        )
        # supersedes alone must bypass the conflict gate for that target (no force flag).
        new = self.memory.write_fact(
            "Facts/New Code.md",
            "Der Projektcode für Orion lautet ALPHA-42 und bleibt gültig.",
            supersedes="Facts/Old Code.md",
        )
        self.assertNotEqual(new.get("error"), "conflict")
        self.assertEqual(new.get("superseded"), "Facts/Old Code.md")
        old = self.memory.read_vault_note("Facts/Old Code.md")
        self.assertEqual(old["meta"]["status"], "superseded")
        self.assertEqual(new["meta"]["supersedes"], "Facts/Old Code.md")

    def test_search_archive_empty_query_returns_nothing(self) -> None:
        chat_id = self.memory.create_chat()
        self.memory.append_chat_message(chat_id, "user", "Irgendein Archivinhalt ohne Query.")
        self.assertEqual(self.memory.search_archive(""), [])
        self.assertEqual(self.memory.search_archive("   "), [])

    def test_search_archive_includes_role(self) -> None:
        chat_id = self.memory.create_chat()
        self.memory.rename_chat(chat_id, "Rolle Test")
        self.memory.append_chat_message(chat_id, "user", "München Lagerhalle Planung Orion.")
        hits = self.memory.search_archive("München Lagerhalle")
        self.assertTrue(hits)
        self.assertEqual(hits[0].get("role"), "user")

    def test_notes_write_unaffected(self) -> None:
        result = self.memory.write_vault_note("Notes/Scratch.md", "nur eine Notiz ohne Meta")
        self.assertEqual(result["action"], "create")
        text = (self.memory.root / "Notes" / "Scratch.md").read_text(encoding="utf-8")
        self.assertFalse(text.startswith("---"))

    def test_malformed_empty_fact_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.memory.write_fact("Facts/Empty.md", "   ")
        with self.assertRaises(ValueError):
            self.memory.write_fact("Notes/NotAFact.md", "kein Fakt")

    def test_search_archive_returns_title(self) -> None:
        chat_id = self.memory.create_chat()
        self.memory.rename_chat(chat_id, "Orion Planungsgespräch")
        mid = self.memory.append_chat_message(
            chat_id, "user", "Wir speichern den Projektcode ALPHA-42 für Orion."
        )
        hits = self.memory.search_archive("ALPHA-42 Orion")
        self.assertTrue(hits)
        hit = hits[0]
        self.assertEqual(hit["chat_id"], chat_id)
        self.assertEqual(hit["title"], "Orion Planungsgespräch")
        self.assertEqual(hit["message_id"], str(mid))
        self.assertIn("archive:", hit["source"])
        self.assertIn("ALPHA-42", hit["snippet"])

    def test_context_for_includes_provenance(self) -> None:
        self.memory.write_fact(
            "Facts/Project Alpha.md",
            "Projektcode ALPHA-42 gilt dauerhaft.",
            source="tool",
        )
        ctx = self.memory.context_for("Was ist mein Projektcode ALPHA?")
        self.assertIn("ALPHA-42", ctx)
        self.assertIn("status=confirmed", ctx)
        self.assertIn("Facts/", ctx)

    def test_context_for_caps_chat_lines(self) -> None:
        chat_id = self.memory.create_chat()
        self.memory.rename_chat(chat_id, "Viele Treffer")
        for i in range(5):
            self.memory.append_chat_message(
                chat_id, "user", f"Orion Besprechung Nummer {i} über ALPHA-42 Planung."
            )
        self.memory.write_fact(
            "Facts/Orion.md",
            "Orion Projektcode ALPHA-42 ist bestätigt.",
        )
        ctx = self.memory.context_for("Orion ALPHA-42", limit=4)
        lines = [line for line in ctx.splitlines() if line.strip()]
        self.assertLessEqual(len(lines), 4)
        chat_lines = [line for line in lines if "|chat|" in line or line.startswith("- [chat|")]
        self.assertLessEqual(len(chat_lines), 1)

    def test_memory_write_tool_conflict_json(self) -> None:
        from web_tools import ToolContext

        registry = default_registry(self.memory)
        intent_ctx = ToolContext(extra={"user_memory_intent": True, "user_prompt": "Merk dir ALPHA-42"})

        async def run() -> None:
            first = await registry.execute(
                ToolCall(
                    id="1",
                    name="memory_write",
                    arguments=json.dumps(
                        {
                            "path": "Facts/ToolA.md",
                            "content": "Der stabile Projektcode Orion lautet ALPHA-42.",
                        }
                    ),
                ),
                context=intent_ctx,
            )
            self.assertIn("confirmed", first)
            second = await registry.execute(
                ToolCall(
                    id="2",
                    name="memory_write",
                    arguments=json.dumps(
                        {
                            "path": "Facts/ToolB.md",
                            "content": "Projektcode Orion ALPHA-42 bleibt der Code.",
                        }
                    ),
                ),
                context=intent_ctx,
            )
            payload = json.loads(second)
            self.assertEqual(payload.get("error"), "conflict")
            self.assertTrue(payload.get("untrusted"))
            names = {schema["function"]["name"] for schema in registry.schemas()}
            self.assertIn("memory_search_archive", names)
            archive = await registry.execute(
                ToolCall(
                    id="3",
                    name="memory_search_archive",
                    arguments='{"query":"nichts-gibt-es-hoffentlich-nicht-xyzzy"}',
                )
            )
            arch = json.loads(archive)
            self.assertIn("results", arch)
            self.assertTrue(arch.get("untrusted"))

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()

"""Obsidian vault indexing, incremental sync, provenance, and retrieval integrity."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from context_builder import ContextBuilder, ContextBudget
from memory_service import MemoryService, note_title_from_markdown, resolve_memory_vault_root
from tool_registry import default_registry


class ObsidianMemoryIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "vault"
        self.data = Path(self.tmp.name) / "data"
        self.memory = MemoryService(root=self.root, data_dir=self.data)
        self.assertTrue(self.memory.wait_until_ready(3.0))

    def tearDown(self) -> None:
        self.memory.shutdown()
        self.tmp.cleanup()

    def _force_sync(self) -> None:
        self.memory.refresh()
        self.assertTrue(self.memory.wait_until_ready(5.0))

    def _docs_refs(self) -> set[str]:
        with self.memory._lock:
            rows = self.memory.db.execute("SELECT ref FROM docs").fetchall()
        return {str(r[0]) for r in rows}

    def test_resolve_memory_vault_root_env_and_explicit(self) -> None:
        explicit = Path(self.tmp.name) / "explicit-vault"
        self.assertEqual(resolve_memory_vault_root(explicit), explicit)
        with mock.patch.dict(os.environ, {"JARVIS_MEMORY_ROOT": str(self.root)}):
            self.assertEqual(resolve_memory_vault_root(None), self.root)
        with mock.patch.dict(os.environ, {"JARVIS_MEMORY_ROOT": ""}, clear=False):
            default = resolve_memory_vault_root(None)
            self.assertTrue(str(default).endswith("Obsidian/JarvisMemory") or "JarvisMemory" in str(default))

    def test_initial_vault_indexing(self) -> None:
        (self.root / "Notes" / "Alpha.md").write_text("# Alpha\nOrion-Index UNIQUEWORD99\n", encoding="utf-8")
        (self.root / "Facts" / "Beta.md").write_text(
            "---\nstatus: confirmed\nconfidence: high\nsource: obsidian\n---\n\nFakt BETA-INDEX-77\n",
            encoding="utf-8",
        )
        (self.root / "Entities").mkdir(parents=True, exist_ok=True)
        (self.root / "Entities" / "Person.md").write_text("# Person\nEntity PERSON-EXTRA-55\n", encoding="utf-8")
        self._force_sync()
        refs = self._docs_refs()
        self.assertIn("Notes/Alpha.md", refs)
        self.assertIn("Facts/Beta.md", refs)
        self.assertIn("Entities/Person.md", refs)
        ctx = self.memory.context_for("UNIQUEWORD99 Orion")
        self.assertIn("UNIQUEWORD99", ctx)
        self.assertIn("user_note|doc|Notes/Alpha.md", ctx)
        hits = self.memory.search_vault("PERSON-EXTRA-55")
        self.assertTrue(any(h["ref"] == "Entities/Person.md" for h in hits))
        self.assertTrue(any(h.get("source_class") == "obsidian_note" for h in hits if h["ref"] == "Entities/Person.md"))

    def test_incremental_indexing_skips_unchanged_mtime(self) -> None:
        note = self.root / "Notes" / "Stable.md"
        note.write_text("# Stable\nINCREMENTAL-A-111\n", encoding="utf-8")
        self._force_sync()
        mtime_before = self.memory.db.execute(
            "SELECT mtime FROM docs WHERE ref=?", ("Notes/Stable.md",)
        ).fetchone()[0]
        # Second sync without change must keep the same mtime row (no re-upsert needed).
        self._force_sync()
        mtime_after = self.memory.db.execute(
            "SELECT mtime FROM docs WHERE ref=?", ("Notes/Stable.md",)
        ).fetchone()[0]
        self.assertEqual(mtime_before, mtime_after)
        # Modification updates index body.
        time.sleep(0.02)
        note.write_text("# Stable\nINCREMENTAL-B-222\n", encoding="utf-8")
        self._force_sync()
        ctx = self.memory.context_for("INCREMENTAL-B-222")
        self.assertIn("INCREMENTAL-B-222", ctx)
        self.assertNotIn("INCREMENTAL-A-111", ctx)

    def test_external_delete_and_move_purged_from_fts(self) -> None:
        path = self.root / "Notes" / "Temp.md"
        path.write_text("# Temp\nDELETEME-XYZ-33\n", encoding="utf-8")
        self._force_sync()
        self.assertIn("DELETEME-XYZ-33", self.memory.context_for("DELETEME-XYZ-33"))
        path.unlink()
        self._force_sync()
        self.assertNotIn("Notes/Temp.md", self._docs_refs())
        self.assertNotIn("DELETEME-XYZ-33", self.memory.context_for("DELETEME-XYZ-33"))

        src = self.root / "Notes" / "MoveSrc.md"
        src.write_text("# Move\nMOVEKEY-ABC-44\n", encoding="utf-8")
        self._force_sync()
        dst = self.root / "Notes" / "MoveDst.md"
        src.rename(dst)
        self._force_sync()
        refs = self._docs_refs()
        self.assertNotIn("Notes/MoveSrc.md", refs)
        self.assertIn("Notes/MoveDst.md", refs)
        ctx = self.memory.context_for("MOVEKEY-ABC-44")
        self.assertIn("Notes/MoveDst.md", ctx)
        self.assertNotIn("Notes/MoveSrc.md", ctx)

    def test_rename_api_indexes_destination_immediately(self) -> None:
        self.memory.write_vault_note("Notes/OldName.md", "# Title\nRENAME-IMMEDIATE-66\n")
        self.memory.rename_vault_note("Notes/OldName.md", "Notes/NewName.md")
        ctx = self.memory.context_for("RENAME-IMMEDIATE-66")
        self.assertIn("Notes/NewName.md", ctx)
        self.assertNotIn("Notes/OldName.md", ctx)

    def test_duplicate_body_detection_and_context_dedupe(self) -> None:
        body = "# Twin\nSame unique payload DUPBODY-999\n"
        self.memory.write_vault_note("Notes/One.md", body)
        self.memory.write_vault_note("Notes/Two.md", body)
        dupes = self.memory.find_duplicate_notes()
        self.assertTrue(
            any("Notes/One.md" in d.get("refs", "") and "Notes/Two.md" in d.get("refs", "") for d in dupes)
        )
        ctx = self.memory.context_for("DUPBODY-999", limit=4)
        # Identical snippets collapsed to one citation line.
        self.assertEqual(ctx.count("DUPBODY-999"), 1)

    def test_metadata_title_and_source_preservation(self) -> None:
        text = "---\ntitle: Custom Title\nstatus: confirmed\nconfidence: high\nsource: user\nsource_ref: chat:abc\n---\n\nFakt META-PRESERVE-12\n"
        self.memory.write_vault_note("Facts/Meta.md", text)
        note = self.memory.read_vault_note("Facts/Meta.md")
        self.assertEqual(note["meta"]["source"], "user")
        self.assertEqual(note["meta"]["source_ref"], "chat:abc")
        self.assertEqual(note_title_from_markdown(text, fallback="Facts/Meta.md"), "Custom Title")
        browse = self.memory.browse()
        fact = next(item for item in browse["areas"]["Facts"] if item["path"] == "Facts/Meta.md")
        self.assertEqual(fact["title"], "Custom Title")
        self.assertEqual(fact["source_class"], "confirmed_fact")
        ctx = self.memory.context_for("META-PRESERVE-12")
        self.assertIn("status=confirmed", ctx)
        self.assertIn("src=user", ctx)
        self.assertIn("confirmed_fact|doc|Facts/Meta.md", ctx)

    def test_retrieval_relevance_and_source_classes(self) -> None:
        self.memory.write_fact(
            "Facts/Code.md",
            "Projektcode REL-CODE-88 ist bestätigt.",
            source="tool",
        )
        self.memory.write_vault_note(
            "Notes/Meeting.md",
            "# Meeting\nNotiz über REL-NOTE-77 und Orion Planung.\n",
        )
        chat = self.memory.create_chat()
        self.memory.append_chat_message(chat, "user", "Archiv erwähnt REL-CHAT-55 nebenbei.")
        ctx = self.memory.context_for("REL-CODE-88 Projektcode", limit=4)
        self.assertIn("confirmed_fact|doc|Facts/Code.md", ctx)
        self.assertIn("REL-CODE-88", ctx)
        note_ctx = self.memory.context_for("REL-NOTE-77 Meeting", limit=4)
        self.assertIn("user_note|doc|Notes/Meeting.md", note_ctx)
        self.assertIn("src=obsidian", note_ctx)

    def test_sync_keeps_note_written_during_scan(self) -> None:
        original = self.memory._iter_vault_markdown
        started = threading.Event()
        release = threading.Event()

        def slow_iter() -> list[Path]:
            files = original()
            started.set()
            self.assertTrue(release.wait(2.0))
            return files

        self.memory._iter_vault_markdown = slow_iter  # type: ignore[method-assign]
        worker = threading.Thread(target=self.memory._sync_vault)
        worker.start()
        self.assertTrue(started.wait(2.0))
        self.memory.write_vault_note(
            "Notes/Race.md",
            "# Race\nNotiz SYNC-RACE-91 bleibt indexiert.\n",
        )
        release.set()
        worker.join(2.0)
        self.assertFalse(worker.is_alive())
        ctx = self.memory.context_for("SYNC-RACE-91 Race", limit=4)
        self.assertIn("Notes/Race.md", ctx)
        self.assertIn("SYNC-RACE-91", ctx)

    def test_fact_conflict_correction_and_supersede(self) -> None:
        first = self.memory.write_fact(
            "Facts/Old.md",
            "Der Nutzer heißt Alex Müller und wohnt in Berlin dauerhaft.",
        )
        self.assertNotEqual(first.get("error"), "conflict")
        blocked = self.memory.write_fact(
            "Facts/New.md",
            "Nutzer Alex Müller wohnt in Berlin und heißt so.",
        )
        self.assertEqual(blocked.get("error"), "conflict")
        with self.assertRaises(PermissionError):
            self.memory.write_fact("Facts/Old.md", "Nutzer heißt Alex Schmidt in Hamburg.")
        replaced = self.memory.write_fact(
            "Facts/Corrected.md",
            "Nutzer heißt Alex Schmidt und wohnt in Hamburg dauerhaft.",
            supersedes="Facts/Old.md",
            source="user",
        )
        self.assertNotEqual(replaced.get("error"), "conflict")
        self.assertEqual(replaced.get("superseded"), "Facts/Old.md")
        old = self.memory.read_vault_note("Facts/Old.md")
        self.assertEqual(old["meta"]["status"], "superseded")
        ctx = self.memory.context_for("Alex Schmidt Hamburg", limit=4)
        self.assertIn("Facts/Corrected.md", ctx)
        self.assertNotIn("Facts/Old.md", ctx)

    def test_long_conversation_with_obsidian_context_budget(self) -> None:
        self.memory.write_fact(
            "Facts/Budget.md",
            "Vaultschlüssel BUDGET-KEY-42 bleibt gültig.",
            source="tool",
        )
        chat = self.memory.create_chat()
        history = []
        for i in range(40):
            history.append({"role": "user", "content": f"Turn {i}: wir sprechen über Orion und Details Nummer {i}."})
            history.append({"role": "assistant", "content": f"Antwort {i} zu Orion ohne den Vaultschlüssel zu wiederholen."})
            self.memory.append_chat_message(chat, "user", history[-2]["content"])
            self.memory.append_chat_message(chat, "assistant", history[-1]["content"])
        builder = ContextBuilder(
            memory=self.memory,
            budget=ContextBudget(context_limit=4096, reserved_output=512, safety_margin=64),
            retrieval_limit=4,
        )
        built = builder.build(
            system="Du bist Jarvis.",
            user_prompt="Welcher Vaultschlüssel BUDGET-KEY-42 gilt?",
            history=history,
            chat_id=chat,
        )
        joined = "\n".join(m.get("content", "") for m in built.messages)
        self.assertIn("BUDGET-KEY-42", joined)
        self.assertLessEqual(built.estimated_tokens, 4096)
        self.assertTrue(built.retrieved_lines)
        self.assertTrue(any("Facts/Budget.md" in line for line in built.retrieved_lines))

    def test_missing_vault_graceful(self) -> None:
        blocker = Path(self.tmp.name) / "not-a-vault-dir"
        blocker.write_text("file-not-dir", encoding="utf-8")
        data = Path(self.tmp.name) / "data-novault"
        mem = MemoryService(root=blocker, data_dir=data)
        try:
            self.assertFalse(mem.vault_available)
            self.assertTrue(mem.vault_error)
            browse = mem.browse()
            self.assertFalse(browse["vault_available"])
            self.assertEqual(browse["areas"]["Notes"], [])
            # Chat archive still works without vault filesystem.
            chat = mem.create_chat()
            mid = mem.append_chat_message(chat, "user", "Hallo ohne Vault")
            self.assertGreater(mid, 0)
            self.assertEqual(mem.context_for("irgendwas"), "")
            with self.assertRaises(OSError):
                mem.write_vault_note("Notes/X.md", "nope")
        finally:
            mem.shutdown()

    def test_ghost_citation_skipped_before_sync(self) -> None:
        self.memory.write_vault_note("Notes/Ghost.md", "# Ghost\nGHOST-TOKEN-21\n")
        self.assertIn("GHOST-TOKEN-21", self.memory.context_for("GHOST-TOKEN-21"))
        (self.root / "Notes" / "Ghost.md").unlink()
        # Even before sync purge, context_for must not cite missing disk files.
        ctx = self.memory.context_for("GHOST-TOKEN-21")
        self.assertNotIn("GHOST-TOKEN-21", ctx)

    def test_extra_areas_env_allowlist(self) -> None:
        (self.root / "Entities").mkdir(exist_ok=True)
        (self.root / "Logs").mkdir(exist_ok=True)
        (self.root / "Entities" / "E.md").write_text("ENTITY-ONLY-91\n", encoding="utf-8")
        (self.root / "Logs" / "L.md").write_text("LOG-ONLY-92\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"JARVIS_MEMORY_EXTRA_AREAS": "Entities"}):
            self._force_sync()
            refs = self._docs_refs()
            self.assertIn("Entities/E.md", refs)
            self.assertNotIn("Logs/L.md", refs)

    def test_delete_tombstone_blocks_resurrection_until_rewrite(self) -> None:
        self.memory.write_vault_note("Notes/Gone.md", "# Gone\nTOMBSTONE-KEY-17\n")
        self.memory.delete_vault_note("Notes/Gone.md")
        # Simulate Obsidian trash restore without an explicit Jarvis write.
        (self.root / "Notes").mkdir(parents=True, exist_ok=True)
        (self.root / "Notes" / "Gone.md").write_text("# Gone\nTOMBSTONE-KEY-17\n", encoding="utf-8")
        self._force_sync()
        self.assertNotIn("Notes/Gone.md", self._docs_refs())
        self.assertNotIn("TOMBSTONE-KEY-17", self.memory.context_for("TOMBSTONE-KEY-17"))
        # Intentional rewrite clears the tombstone and re-indexes.
        self.memory.write_vault_note("Notes/Gone.md", "# Gone\nTOMBSTONE-KEY-17 restored\n")
        self.assertIn("TOMBSTONE-KEY-17", self.memory.context_for("TOMBSTONE-KEY-17"))

    def test_browse_skips_obsidian_trash_paths(self) -> None:
        trash = self.root / "Notes" / ".trash"
        trash.mkdir(parents=True, exist_ok=True)
        (trash / "Hidden.md").write_text("TRASH-HIDDEN-61\n", encoding="utf-8")
        (self.root / "Notes" / "Visible.md").write_text("VISIBLE-NOTE-62\n", encoding="utf-8")
        browse = self.memory.browse()
        paths = [item["path"] for item in browse["areas"]["Notes"]]
        self.assertIn("Notes/Visible.md", paths)
        self.assertTrue(all(".trash" not in p for p in paths))

    def test_memory_tools_omitted_when_vault_unavailable(self) -> None:
        blocker = Path(self.tmp.name) / "blocked-vault"
        blocker.write_text("x", encoding="utf-8")
        data = Path(self.tmp.name) / "data-tools"
        mem = MemoryService(root=blocker, data_dir=data)
        try:
            self.assertFalse(mem.vault_available)
            names = {schema["function"]["name"] for schema in default_registry(mem).schemas()}
            self.assertNotIn("memory_write", names)
            self.assertNotIn("memory_search", names)
            self.assertIn("calculator", names)
        finally:
            mem.shutdown()


if __name__ == "__main__":
    unittest.main()

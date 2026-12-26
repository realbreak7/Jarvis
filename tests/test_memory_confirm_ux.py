"""Memory Phase 3: durable Facts require user intent or UI confirmation."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from inference_backend import ToolCall
from memory_intent import user_requests_durable_memory
from memory_service import MemoryService
from tool_registry import default_registry
from web_tools import ToolContext


class MemoryConfirmUxTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name) / "vault"
        data = Path(self.tmp.name) / "data"
        self.memory = MemoryService(root=root, data_dir=data)
        self.registry = default_registry(self.memory)

    def tearDown(self) -> None:
        self.memory.shutdown()
        self.tmp.cleanup()

    def test_intent_detector(self) -> None:
        self.assertTrue(user_requests_durable_memory("Merk dir: mein Code ist ALPHA-42."))
        self.assertTrue(user_requests_durable_memory("Bitte speichere das als Fakt."))
        self.assertFalse(user_requests_durable_memory("Was ist mein Projektcode?"))
        self.assertFalse(user_requests_durable_memory("Schreib irgendwas in den Vault."))

    def test_tool_write_without_intent_is_proposed(self) -> None:
        presented: list[dict] = []

        async def run() -> None:
            ctx = ToolContext(
                on_presentation=presented.append,
                extra={"user_prompt": "Was weißt du über Orion?", "user_memory_intent": False},
            )
            raw = await self.registry.execute(
                ToolCall(
                    id="1",
                    name="memory_write",
                    arguments=json.dumps(
                        {
                            "path": "Facts/Orion.md",
                            "content": "Orion Projektcode ist ALPHA-42.",
                            "status": "confirmed",
                        }
                    ),
                ),
                context=ctx,
            )
            payload = json.loads(raw)
            self.assertTrue(payload.get("pending_confirmation"))
            self.assertEqual(payload.get("meta", {}).get("status"), "proposed")
            note = self.memory.read_vault_note("Facts/Orion.md")
            self.assertEqual(note["meta"]["status"], "proposed")
            self.assertTrue(presented)
            self.assertEqual(presented[0].get("type"), "memory_proposal")

        asyncio.run(run())

    def test_tool_write_with_user_intent_confirms(self) -> None:
        async def run() -> None:
            ctx = ToolContext(
                extra={
                    "user_prompt": "Merk dir: Orion Projektcode ist ALPHA-42.",
                    "user_memory_intent": True,
                }
            )
            raw = await self.registry.execute(
                ToolCall(
                    id="1",
                    name="memory_write",
                    arguments=json.dumps(
                        {
                            "path": "Facts/Orion.md",
                            "content": "Orion Projektcode ist ALPHA-42.",
                        }
                    ),
                ),
                context=ctx,
            )
            payload = json.loads(raw)
            self.assertFalse(payload.get("pending_confirmation"))
            self.assertEqual(payload.get("meta", {}).get("status"), "confirmed")

        asyncio.run(run())

    def test_confirm_and_reject_fact(self) -> None:
        self.memory.write_fact(
            "Facts/Pending.md",
            "Temporärer Vorschlag BETA-9.",
            status="proposed",
            confidence="low",
        )
        ctx = self.memory.context_for("BETA-9 Temporärer Vorschlag")
        self.assertNotIn("BETA-9", ctx)

        self.memory.write_fact(
            "Facts/Old.md",
            "Veralteter Orion Code DELTA-0.",
            status="superseded",
        )
        self.assertNotIn("DELTA-0", self.memory.context_for("Orion DELTA-0 Veralteter"))

        approved = self.memory.confirm_fact("Facts/Pending.md")
        self.assertEqual(approved["meta"]["status"], "confirmed")
        ctx2 = self.memory.context_for("BETA-9 Temporärer Vorschlag")
        self.assertIn("BETA-9", ctx2)

        self.memory.write_fact(
            "Facts/Drop.md",
            "Noch ein Vorschlag GAMMA-1.",
            status="proposed",
        )
        rejected = self.memory.reject_fact("Facts/Drop.md")
        self.assertEqual(rejected["action"], "reject_delete")
        self.assertFalse((self.memory.root / "Facts" / "Drop.md").is_file())

    def test_duplicate_proposal_idempotent(self) -> None:
        presented: list[dict] = []

        async def run() -> None:
            ctx = ToolContext(on_presentation=presented.append, extra={"user_memory_intent": False})
            args = json.dumps(
                {"path": "Facts/Dup.md", "content": "Gleicher Text ALPHA-42 Orion."}
            )
            first = json.loads(
                await self.registry.execute(
                    ToolCall(id="1", name="memory_write", arguments=args), context=ctx
                )
            )
            second = json.loads(
                await self.registry.execute(
                    ToolCall(id="2", name="memory_write", arguments=args), context=ctx
                )
            )
            self.assertEqual(first.get("meta", {}).get("status"), "proposed")
            self.assertEqual(second.get("action"), "pending_duplicate")
            files = list((self.memory.root / "Facts").glob("*.md"))
            self.assertEqual(len(files), 1)

        asyncio.run(run())

    def test_browse_exposes_proposed(self) -> None:
        self.memory.write_fact("Facts/A.md", "Bestätigt ALPHA.", status="confirmed")
        self.memory.write_fact("Facts/B.md", "Vorschlag BETA.", status="proposed")
        payload = self.memory.browse()
        self.assertEqual(len(payload["proposed"]), 1)
        self.assertEqual(payload["proposed"][0]["path"], "Facts/B.md")
        facts = payload["areas"]["Facts"]
        statuses = {item["path"]: item.get("status") for item in facts}
        self.assertEqual(statuses.get("Facts/B.md"), "proposed")


if __name__ == "__main__":
    unittest.main()

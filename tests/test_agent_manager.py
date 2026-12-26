"""Agent task ledger + tool registry hooks."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from agent_manager import AgentManager, MAX_GOAL_LEN
from inference_backend import ToolCall
from tool_registry import default_registry, validate_tool_arguments


class AgentManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name) / "data"
        self.mgr = AgentManager(self.data)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_create_persists_json(self) -> None:
        record = self.mgr.create_task("Summarize notes")
        path = self.data / "agent_tasks" / f"{record.id}.json"
        self.assertTrue(path.is_file())
        self.assertEqual(record.status, "pending")
        self.assertEqual(record.subtasks, [])

    def test_create_with_subtask_metadata(self) -> None:
        record = self.mgr.create_task(
            "Plan",
            subtasks=[{"title": "step A", "status": "planned"}],
        )
        self.assertEqual(len(record.subtasks), 1)
        loaded = self.mgr.get_task(record.id)
        self.assertEqual(loaded.subtasks[0]["title"], "step A")

    def test_cancel_idempotent(self) -> None:
        record = self.mgr.create_task("x")
        cancelled = self.mgr.cancel_task(record.id)
        self.assertEqual(cancelled.status, "cancelled")
        again = self.mgr.cancel_task(record.id)
        self.assertEqual(again.status, "cancelled")

    def test_rejects_bad_id(self) -> None:
        with self.assertRaises(ValueError):
            self.mgr.get_task("../evil")

    def test_goal_length_guard(self) -> None:
        with self.assertRaises(ValueError):
            self.mgr.create_task("x" * (MAX_GOAL_LEN + 1))


class AgentToolRegistryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name) / "data"
        self.registry = default_registry(agent_manager=AgentManager(self.data))

    async def asyncTearDown(self) -> None:
        self.tmp.cleanup()

    def test_tools_registered(self) -> None:
        names = {s["function"]["name"] for s in self.registry.schemas()}
        self.assertTrue(
            {"agent_task_create", "agent_task_status", "agent_task_cancel"}.issubset(names)
        )

    async def test_create_status_cancel_flow(self) -> None:
        create_schema = self.registry.get("agent_task_create")
        assert create_schema is not None
        validate_tool_arguments(create_schema.parameters, {"goal": "do thing"})
        created_raw = await self.registry.execute(
            ToolCall(id="1", name="agent_task_create", arguments='{"goal": "do thing"}')
        )
        created = json.loads(created_raw)
        self.assertTrue(created.get("untrusted"))
        task_id = created["task"]["id"]

        status_raw = await self.registry.execute(
            ToolCall(id="2", name="agent_task_status", arguments=json.dumps({"id": task_id}))
        )
        status = json.loads(status_raw)
        self.assertEqual(status["task"]["goal"], "do thing")

        cancel_raw = await self.registry.execute(
            ToolCall(id="3", name="agent_task_cancel", arguments=json.dumps({"id": task_id}))
        )
        cancel = json.loads(cancel_raw)
        self.assertEqual(cancel["task"]["status"], "cancelled")

    async def test_unknown_task_errors_in_band(self) -> None:
        raw = await self.registry.execute(
            ToolCall(
                id="4",
                name="agent_task_status",
                arguments='{"id": "00000000-0000-4000-8000-000000000099"}',
            )
        )
        payload = json.loads(raw)
        self.assertIn("error", payload)


if __name__ == "__main__":
    unittest.main()
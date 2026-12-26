"""remember_turn must not silently promote regex matches to durable facts."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from memory_service import MemoryService


class RememberTurnNoAutoFactTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        root = base / "vault"
        data = base / "data"
        root.mkdir()
        data.mkdir()
        self.memory = MemoryService(root=root, data_dir=data)

    def tearDown(self) -> None:
        self.memory.shutdown()
        self._tmp.cleanup()

    def _wait_pool(self) -> None:
        # remember_turn submits to a thread pool; wait briefly for _store.
        deadline = time.time() + 3.0
        while time.time() < deadline:
            with self.memory._lock:
                turns = self.memory.db.execute(
                    "SELECT COUNT(*) FROM mem WHERE kind='turn'"
                ).fetchone()[0]
            if turns:
                return
            time.sleep(0.05)

    def test_merk_dir_does_not_create_fact_rows(self) -> None:
        self.memory.remember_turn("Merk dir: mein Projektcode ist ALPHA-42.", "Alles klar.")
        self._wait_pool()
        with self.memory._lock:
            facts = self.memory.db.execute("SELECT body FROM mem WHERE kind='fact'").fetchall()
            turns = self.memory.db.execute("SELECT COUNT(*) FROM mem WHERE kind='turn'").fetchone()[0]
        self.assertEqual(facts, [])
        self.assertGreaterEqual(turns, 1)
        user_facts = self.memory.root / "Facts" / "User Facts.md"
        self.assertFalse(user_facts.is_file())

    def test_memory_write_fact_is_retrievable(self) -> None:
        self.memory.write_vault_note(
            "Facts/Project Alpha.md",
            "# Project Alpha\n\nProjektcode: ALPHA-42\n",
        )
        ctx = self.memory.context_for("Was ist mein Projektcode ALPHA?")
        self.assertIn("ALPHA-42", ctx)
        self.assertIn("Facts/", ctx)


if __name__ == "__main__":
    unittest.main()

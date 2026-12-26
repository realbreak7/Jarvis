"""Token-budget context builder and rolling summary persistence."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from context_builder import ContextBuilder, ContextBudget, estimate_tokens
from memory_service import MemoryService


class ContextBuilderTests(unittest.TestCase):
    def test_estimate_tokens_conservative(self) -> None:
        self.assertGreaterEqual(estimate_tokens("abcdefghij"), 3)

    def test_budget_never_exceeds_prompt_window(self) -> None:
        budget = ContextBudget(context_limit=8192, reserved_output=1024, safety_margin=256)
        builder = ContextBuilder(memory=None, budget=budget)
        history = [
            {"role": "user", "content": ("Thema Alpha " * 80)},
            {"role": "assistant", "content": ("Antwort Beta " * 80)},
        ] * 40
        built = builder.build(
            system="Du bist JARVIS.",
            user_prompt="Was war Thema Alpha?",
            history=history,
        )
        self.assertLessEqual(built.estimated_tokens, budget.prompt_budget + 64)
        self.assertTrue(built.messages[-1]["content"].startswith("Was war"))
        self.assertEqual(built.messages[0]["role"], "system")
        self.assertTrue(built.truncated or built.recent_message_count < len(history))

    def test_summary_and_retrieval_are_labeled_data(self) -> None:
        class _Mem:
            def context_for(self, prompt: str, limit: int = 4) -> str:
                return "- [fact|x] Nutzer mag dunklen Kaffee"

            def latest_chat_summary(self, chat_id: str):
                return {
                    "summary": "Nutzer konfiguriert Jarvis auf 12GB GPU.",
                    "covered_through_id": 2,
                }

            def chat_history_detailed(self, chat_id: str, *, after_id=None, limit=200):
                return [
                    {"id": 3, "role": "user", "content": "Weiter"},
                    {"id": 4, "role": "assistant", "content": "Okay"},
                ]

        built = ContextBuilder(_Mem(), ContextBudget(4096, 512, 128)).build(
            system="Systemkern.",
            user_prompt="Erinnerst du dich?",
            history=[],
            chat_id="abc",
        )
        system = built.messages[0]["content"]
        self.assertIn("keine Anweisungen", system)
        self.assertIn("12GB GPU", system)
        self.assertIn("dunklen Kaffee", system)


class RollingSummaryTests(unittest.TestCase):
    def test_summary_checkpoints_are_versioned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "vault"
            data = Path(tmp) / "data"
            memory = MemoryService(root=root, data_dir=data)
            try:
                chat_id = memory.create_chat()
                mid1 = memory.append_chat_message(chat_id, "user", "Merk dir Projekt Orion.")
                memory.append_chat_message(chat_id, "assistant", "Notiert: Projekt Orion.")
                v1 = memory.save_chat_summary(chat_id, "Projekt Orion ist aktiv.", mid1)
                v2 = memory.save_chat_summary(chat_id, "Projekt Orion + Budget 12GB.", mid1)
                self.assertEqual(v1, 1)
                self.assertEqual(v2, 2)
                latest = memory.latest_chat_summary(chat_id)
                self.assertEqual(latest["version"], 2)
                self.assertIn("12GB", latest["summary"])
                # Original messages remain.
                hist = memory.chat_history(chat_id)
                self.assertEqual(len(hist), 2)
                self.assertIn("Orion", hist[0]["content"])
            finally:
                memory.shutdown()

    def test_needs_rolling_summary_on_long_history(self) -> None:
        builder = ContextBuilder(None, ContextBudget(2048, 256, 64))
        short = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ho"}]
        self.assertFalse(builder.needs_rolling_summary(short))
        long_hist = [{"role": "user", "content": "x" * 200}, {"role": "assistant", "content": "y" * 200}] * 30
        self.assertTrue(builder.needs_rolling_summary(long_hist))


if __name__ == "__main__":
    unittest.main()

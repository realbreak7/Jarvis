"""Unit tests for owned llama-server Fast/Big lifecycle (no real GPU/server)."""

from __future__ import annotations

import asyncio
import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from llama_manager import (
    LlamaConfig,
    LlamaServerManager,
    SlotSpec,
    _default_big_model,
    _default_fast_model,
    build_server_cmd,
    preset_to_slot,
    validate_slot_files,
)


def _cfg(tmp: Path, **overrides: object) -> LlamaConfig:
    fast = tmp / "fast.gguf"
    big1 = tmp / "Qwen-00001-of-00003.gguf"
    big2 = tmp / "Qwen-00002-of-00003.gguf"
    big3 = tmp / "Qwen-00003-of-00003.gguf"
    fast.write_bytes(b"fast")
    big1.write_bytes(b"b1")
    big2.write_bytes(b"b2")
    big3.write_bytes(b"b3")
    bin_path = tmp / "llama-server"
    bin_path.write_text("#!/bin/sh\n", encoding="utf-8")
    bin_path.chmod(0o755)
    base = dict(
        bin=bin_path,
        host="127.0.0.1",
        port=18098,
        temperature=0.35,
        max_tokens=1024,
        ready_timeout=2.0,
        fast=SlotSpec("fast", fast, 4096, "Fast"),
        big=SlotSpec("big", big1, 8192, "Big"),
    )
    base.update(overrides)
    return LlamaConfig(**base)  # type: ignore[arg-type]


class LlamaManagerTests(unittest.TestCase):
    def test_preset_to_slot_routing(self) -> None:
        self.assertEqual(preset_to_slot("fast"), "fast")
        self.assertEqual(preset_to_slot("voice"), "fast")
        self.assertEqual(preset_to_slot("reasoning"), "big")
        self.assertEqual(preset_to_slot("chat"), "big")
        self.assertEqual(preset_to_slot("writing"), "big")

    def test_default_models_remain_the_measured_pair(self) -> None:
        cleaned = {
            key: value
            for key, value in os.environ.items()
            if key not in {"JARVIS_FAST_MODEL", "JARVIS_BIG_MODEL"}
        }
        with patch.dict(os.environ, cleaned, clear=True):
            self.assertEqual(_default_fast_model().name, "Qwen3.5-9B.i1-Q5_K_M.gguf")
            self.assertEqual(
                _default_big_model().name,
                "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
            )

    def test_build_cmd_fast_and_big(self) -> None:
        tmp = Path(self.id().replace(".", "_"))
        # use TemporaryDirectory via setUp patterns — inline Paths
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as raw:
            root = Path(raw)
            cfg = _cfg(root)
            fast_cmd = build_server_cmd(cfg.bin, cfg.fast, cfg.host, cfg.port)
            self.assertIn("-ngl", fast_cmd)
            self.assertEqual(fast_cmd[fast_cmd.index("-ngl") + 1], "99")
            self.assertIn("--jinja", fast_cmd)
            self.assertNotIn("--fit", fast_cmd)
            self.assertEqual(fast_cmd[fast_cmd.index("-c") + 1], "4096")
            self.assertIn("--jinja", fast_cmd)

            big_cmd = build_server_cmd(cfg.bin, cfg.big, cfg.host, cfg.port)
            self.assertIn("--fit", big_cmd)
            self.assertEqual(big_cmd[big_cmd.index("--fit-target") + 1], "1024")
            self.assertIn("--lazy-mode", big_cmd)
            self.assertIn("--jinja", big_cmd)
            self.assertNotIn("-ot", big_cmd)
            self.assertTrue(str(cfg.big.model_path).endswith("-00001-of-00003.gguf"))

    def test_validate_big_requires_all_shards(self) -> None:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as raw:
            root = Path(raw)
            cfg = _cfg(root)
            validate_slot_files(cfg.big)
            cfg.big.model_path.with_name("Qwen-00003-of-00003.gguf").unlink()
            with self.assertRaisesRegex(RuntimeError, "Big-Shard fehlt"):
                validate_slot_files(cfg.big)

    def test_refuses_foreign_port_occupant(self) -> None:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as raw:
            manager = LlamaServerManager(_cfg(Path(raw)))
            with patch.object(manager, "_port_open", return_value=True), patch.object(
                manager, "_adopt_if_compatible", return_value=None
            ):
                with self.assertRaisesRegex(RuntimeError, "nicht von Jarvis"):
                    asyncio.run(manager.ensure_slot("fast"))

    def test_adopts_matching_orphan_on_configured_port(self) -> None:
        """Restart must reuse a healthy Fast orphan on :port instead of failing 'belegt'."""
        from tempfile import TemporaryDirectory
        from lamq_manager import SmokeResult

        with TemporaryDirectory() as raw:
            cfg = _cfg(Path(raw))
            manager = LlamaServerManager(cfg)
            model_id = str(cfg.fast.model_path)
            with patch.object(manager, "_port_open", return_value=True), patch.object(
                manager, "_find_peer_llama_pids", return_value=[51438]
            ), patch.object(manager, "_pid_matches_model", return_value=True), patch.object(
                manager, "_get_json", return_value={"data": [{"id": model_id}]}
            ), patch.object(
                manager, "smoke_completion", return_value=SmokeResult(ok=True, content="OK")
            ), patch.object(manager, "_spawn") as spawn:
                result = asyncio.run(manager.ensure_slot("fast"))
            spawn.assert_not_called()
            self.assertTrue(result.get("adopted"))
            self.assertTrue(manager.owned)
            self.assertEqual(manager.active_slot, "fast")
            self.assertEqual(manager._process.pid, 51438)  # type: ignore[union-attr]

    def test_does_not_adopt_wrong_model_orphan(self) -> None:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as raw:
            manager = LlamaServerManager(_cfg(Path(raw)))
            with patch.object(manager, "_port_open", return_value=True), patch.object(
                manager, "_find_peer_llama_pids", return_value=[99]
            ), patch.object(manager, "_pid_matches_model", return_value=False), patch.object(
                manager, "_spawn"
            ) as spawn:
                with self.assertRaisesRegex(RuntimeError, "nicht von Jarvis"):
                    asyncio.run(manager.ensure_slot("fast"))
            spawn.assert_not_called()
            self.assertFalse(manager.owned)

    def test_blocks_switch_while_inference_active(self) -> None:
        from tempfile import TemporaryDirectory
        from inference_flight import reset_inference_flight_for_tests

        with TemporaryDirectory() as raw:
            manager = LlamaServerManager(_cfg(Path(raw)))
            flight = reset_inference_flight_for_tests()
            with flight.sync_hold("stream_chat"):
                with self.assertRaisesRegex(RuntimeError, "Inferenz aktiv"):
                    asyncio.run(manager.ensure_slot("big"))

    def test_same_slot_reuse_allowed_while_inference_active(self) -> None:
        from tempfile import TemporaryDirectory
        from inference_flight import reset_inference_flight_for_tests

        with TemporaryDirectory() as raw:
            manager = LlamaServerManager(_cfg(Path(raw)))
            proc = MagicMock()
            proc.poll.return_value = None
            manager._process = proc
            manager._owned = True
            manager._slot = "fast"
            manager._model_id = "fast.gguf"
            flight = reset_inference_flight_for_tests()
            with flight.sync_hold("stream_chat"):
                with patch.object(manager, "_port_open", return_value=True), patch.object(
                    manager, "_get_json", return_value={"data": [{"id": "fast.gguf"}]}
                ), patch.object(
                    manager, "smoke_completion"
                ) as smoke, patch.object(manager, "_spawn") as spawn:
                    result = asyncio.run(manager.ensure_slot("fast"))
            spawn.assert_not_called()
            smoke.assert_not_called()  # must not contend for InferenceFlight
            self.assertTrue(result.get("verified"))
            self.assertFalse(result.get("switched"))
            self.assertEqual(result.get("model_id"), "fast.gguf")

    def test_shutdown_only_owned(self) -> None:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as raw:
            manager = LlamaServerManager(_cfg(Path(raw)))
            proc = MagicMock()
            proc.poll.return_value = None
            proc.pid = 4242
            manager._process = proc
            manager._owned = True
            manager._slot = "fast"
            with patch.object(manager, "_port_open", return_value=False), patch(
                "llama_manager._nvidia_used_mib", return_value=500.0
            ):
                manager.shutdown()
            proc.terminate.assert_called_once()
            self.assertFalse(manager.owned)
            self.assertIsNone(manager.active_slot)

    def test_ensure_reuses_healthy_owned_slot(self) -> None:
        from tempfile import TemporaryDirectory
        from lamq_manager import SmokeResult

        with TemporaryDirectory() as raw:
            manager = LlamaServerManager(_cfg(Path(raw)))
            proc = MagicMock()
            proc.poll.return_value = None
            manager._process = proc
            manager._owned = True
            manager._slot = "fast"
            manager._model_id = "fast.gguf"
            with patch.object(manager, "_port_open", return_value=True), patch.object(
                manager, "_get_json", return_value={"data": [{"id": "fast.gguf"}]}
            ), patch.object(
                manager, "smoke_completion", return_value=SmokeResult(ok=True, content="OK")
            ), patch.object(manager, "_spawn") as spawn:
                result = asyncio.run(manager.ensure_slot("fast"))
            spawn.assert_not_called()
            self.assertFalse(result["started"])
            self.assertEqual(result["slot"], "fast")


if __name__ == "__main__":
    unittest.main()

"""Unit tests for owned LookAtMyQuant lifecycle (no real GPU/server)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from io import BytesIO

from lamq_manager import (
    LamqConfig,
    LamqServerManager,
    SMOKE_MAX_TOKENS,
    _lamq_project_root,
    _model_names,
    evaluate_smoke_payload,
)


def _cfg(**overrides: object) -> LamqConfig:
    base = dict(
        bin=Path("/tmp/lamq"),
        model="8.9GB",
        device="cuda:0",
        host="127.0.0.1",
        port=8098,
        context=8192,
        max_tokens=1024,
        temperature=0.35,
        reasoning_effort="medium",
        model_id="8.9GB",
        drafter="",
        prompt_cache=2,
        ready_timeout=5,
        cwd=Path("/tmp"),
        cuda_global_kv="",
        cuda_shared_loop_kv=True,
        cuda_global_kv_plan="",
        prefill_chunk=None,
        cuda_kv_vram_cells=None,
    )
    base.update(overrides)
    return LamqConfig(**base)  # type: ignore[arg-type]


class LamqManagerTests(unittest.TestCase):
    def test_model_names_extract_ids(self) -> None:
        self.assertEqual(_model_names({"data": [{"id": "8.9GB"}, {"name": "other"}]}), {"8.9GB", "other"})
        self.assertEqual(_model_names(None), set())

    def test_lamq_project_root_from_venv_bin(self) -> None:
        root = _lamq_project_root(Path("/home/user/Models/LookAtMyQuant/.venv/bin/lamq"))
        self.assertEqual(root, Path("/home/user/Models/LookAtMyQuant"))

    def test_reuses_correct_running_server(self) -> None:
        from lamq_manager import SmokeResult

        manager = LamqServerManager(_cfg())
        with patch.object(manager, "probe", return_value={
            "reachable": True,
            "health": {"status": "ok"},
            "model_ids": ["8.9GB"],
            "has_expected_model": True,
        }), patch.object(manager, "smoke_completion", return_value=SmokeResult(ok=True, content="OK")):
            import asyncio

            result = asyncio.run(manager.ensure_ready())
        self.assertFalse(result["started"])
        self.assertTrue(result["verified"])
        self.assertFalse(manager.owned)

    def test_rejects_listed_model_without_smoke(self) -> None:
        from lamq_manager import SmokeResult

        # Permanent smoke failure still fails — but after the ready deadline (busy is retried).
        manager = LamqServerManager(_cfg(ready_timeout=0.01))
        with patch.object(manager, "probe", return_value={
            "reachable": True,
            "health": {"status": "ok"},
            "model_ids": ["8.9GB"],
            "has_expected_model": True,
        }), patch.object(
            manager,
            "smoke_completion",
            return_value=SmokeResult(ok=False, error="empty completion content"),
        ):
            import asyncio

            with self.assertRaisesRegex(RuntimeError, "Inference-Smoke fehlgeschlagen|empty completion"):
                asyncio.run(manager.ensure_ready())

    def test_retries_busy_smoke_on_existing_server(self) -> None:
        """Regression: 503 model-busy must not fail boot on the first probe."""
        from lamq_manager import SmokeResult

        manager = LamqServerManager(_cfg(ready_timeout=5.0))
        busy = SmokeResult(ok=False, error="model busy / server overloaded: ...", http_status=503)
        ok = SmokeResult(ok=True, content="OK")
        with patch.object(manager, "probe", return_value={
            "reachable": True,
            "health": {"status": "ok"},
            "model_ids": ["8.9GB"],
            "has_expected_model": True,
        }), patch.object(manager, "smoke_completion", side_effect=[busy, busy, ok]):
            import asyncio

            result = asyncio.run(manager.ensure_ready())
        self.assertTrue(result["verified"])
        self.assertFalse(result["started"])

    def test_refuses_wrong_occupant_on_port(self) -> None:
        manager = LamqServerManager(_cfg(prompt_cache=0))
        with patch.object(manager, "is_correct_instance", return_value=False), \
             patch.object(manager, "_port_open", return_value=True):
            import asyncio

            with self.assertRaisesRegex(RuntimeError, "fremde Prozesse"):
                asyncio.run(manager.ensure_ready())

    def test_waits_for_peer_loader_instead_of_double_spawn(self) -> None:
        """Cold-start race: another lamq serve is loading — do not spawn a second copy."""
        from lamq_manager import SmokeResult
        import asyncio

        manager = LamqServerManager(_cfg(ready_timeout=5.0))
        ready_snap = {
            "reachable": True,
            "health": {"status": "ok"},
            "model_ids": ["8.9GB"],
            "has_expected_model": True,
        }
        # First gate in ensure_ready is False (still loading); wait loop then sees True.
        correct_calls = {"n": 0}

        def is_correct() -> bool:
            correct_calls["n"] += 1
            return correct_calls["n"] > 1

        with patch.object(manager, "is_correct_instance", side_effect=is_correct), \
             patch.object(manager, "_port_open", return_value=False), \
             patch.object(manager, "_find_peer_serve_pids", return_value=[4242]), \
             patch.object(manager, "_spawn") as spawn, \
             patch.object(manager, "smoke_completion", return_value=SmokeResult(ok=True, content="OK")), \
             patch.object(manager, "probe", return_value=ready_snap):
            result = asyncio.run(manager.ensure_ready())
        spawn.assert_not_called()
        self.assertTrue(result["verified"])
        self.assertFalse(result["started"])

    def test_peer_loader_vanished_fails_fast(self) -> None:
        import asyncio

        manager = LamqServerManager(_cfg(ready_timeout=8.0))
        with patch.object(manager, "is_correct_instance", return_value=False), \
             patch.object(manager, "_port_open", return_value=False), \
             patch.object(manager, "_find_peer_serve_pids", side_effect=[[999], [], [], [], []]), \
             patch.object(manager, "_spawn") as spawn, \
             patch.object(manager, "_tail_log", return_value="(test log)"):
            # First ensure_ready call sees peer → wait path (no spawn). Peer then vanishes.
            with self.assertRaisesRegex(RuntimeError, "Prozess verschwunden|Kein LookAtMyQuant"):
                asyncio.run(manager.ensure_ready())
        spawn.assert_not_called()

    def test_owned_process_death_fails_immediately(self) -> None:
        import asyncio

        manager = LamqServerManager(_cfg(ready_timeout=30.0))
        dead = MagicMock()
        dead.poll.return_value = 1
        dead.returncode = 1
        manager._process = dead
        manager._owned = True
        with patch.object(manager, "is_correct_instance", return_value=False), \
             patch.object(manager, "_port_open", return_value=False), \
             patch.object(manager, "_find_peer_serve_pids", return_value=[]), \
             patch.object(manager, "_spawn", MagicMock()), \
             patch.object(manager, "_tail_log", return_value="boom"):
            # Force the owned wait path directly.
            with self.assertRaisesRegex(RuntimeError, "beendete sich früh"):
                asyncio.run(manager._wait_for_smoke(
                    None, started=True, owned=True, loading_note="x", require_owned_process=True,
                ))

    def test_shutdown_only_kills_owned_process(self) -> None:
        manager = LamqServerManager()
        foreign = MagicMock()
        manager._process = foreign
        manager._owned = False
        manager.shutdown()
        foreign.terminate.assert_not_called()

        owned = MagicMock()
        owned.poll.return_value = None
        manager._process = owned
        manager._owned = True
        manager.shutdown()
        owned.terminate.assert_called_once()
        self.assertFalse(manager.owned)

    def test_spawn_uses_project_cwd_not_venv(self) -> None:
        project = Path("/tmp/LookAtMyQuant-test-root")
        manager = LamqServerManager(_cfg(
            bin=project / ".venv" / "bin" / "lamq",
            cwd=project,
        ))
        handle = MagicMock()
        with patch("lamq_manager.subprocess.Popen") as popen, \
             patch.object(Path, "is_file", return_value=True), \
             patch.object(Path, "is_dir", return_value=True), \
             patch.object(Path, "mkdir"), \
             patch.object(Path, "open", return_value=handle):
            popen.return_value = MagicMock(poll=MagicMock(return_value=None))
            manager._spawn(None)
        self.assertEqual(popen.call_args.kwargs.get("cwd"), str(project))
        self.assertTrue(manager.owned)

    def test_spawn_passes_max_tokens(self) -> None:
        manager = LamqServerManager(_cfg(max_tokens=1024, prompt_cache=0, temperature=0.35))
        handle = MagicMock()
        with patch("lamq_manager.subprocess.Popen") as popen, \
             patch.object(Path, "is_file", return_value=True), \
             patch.object(Path, "is_dir", return_value=True), \
             patch.object(Path, "mkdir"), \
             patch.object(Path, "open", return_value=handle):
            popen.return_value = MagicMock(poll=MagicMock(return_value=None))
            manager._spawn(None)
        cmd = popen.call_args.args[0]
        env = popen.call_args.kwargs.get("env") or {}
        self.assertIn("--max-tokens", cmd)
        self.assertEqual(cmd[cmd.index("--max-tokens") + 1], "1024")
        self.assertIn("--temp", cmd)
        self.assertEqual(cmd[cmd.index("--temp") + 1], "0.35")
        self.assertNotIn("--prompt-cache", cmd)
        self.assertEqual(env.get("LAMQ_CUDA_SHARED_LOOP_KV"), "1")
        self.assertIn("expandable_segments", env.get("PYTORCH_CUDA_ALLOC_CONF", ""))

    def test_smoke_body_disables_thinking_and_caps_tokens(self) -> None:
        manager = LamqServerManager(_cfg(max_tokens=1024, temperature=0.35))
        captured: dict[str, object] = {}

        class _Resp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self):
                return b'{"choices":[{"message":{"content":"OK"},"finish_reason":"stop"}]}'

        def fake_urlopen(request, timeout=0):  # noqa: ANN001
            captured["body"] = json.loads(request.data.decode("utf-8"))
            return _Resp()

        with patch("lamq_manager.urlopen", side_effect=fake_urlopen):
            self.assertTrue(manager.smoke_generate())
            result = manager.smoke_completion()
        self.assertTrue(result.ok)
        self.assertEqual(result.content, "OK")
        body = captured["body"]
        self.assertEqual(body["max_tokens"], SMOKE_MAX_TOKENS)
        self.assertGreater(float(body["temperature"]), 0)
        self.assertEqual(body["reasoning_effort"], "none")
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    def test_smoke_rejects_reasoning_only(self) -> None:
        manager = LamqServerManager(_cfg())

        class _Resp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self):
                return json.dumps({
                    "choices": [{
                        "message": {"role": "assistant", "content": "", "reasoning_content": "thinking..."},
                        "finish_reason": "length",
                    }]
                }).encode()

        with patch("lamq_manager.urlopen", return_value=_Resp()):
            result = manager.smoke_completion()
            self.assertFalse(result.ok)
            self.assertIn("reasoning-only", result.diagnostic)
            self.assertFalse(manager.smoke_generate())

    def test_smoke_rejects_empty_content(self) -> None:
        result = evaluate_smoke_payload({
            "choices": [{"message": {"content": "  "}, "finish_reason": "stop"}]
        })
        self.assertFalse(result.ok)
        self.assertIn("empty completion", result.diagnostic)

    def test_smoke_accepts_valid_content(self) -> None:
        result = evaluate_smoke_payload({
            "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]
        })
        self.assertTrue(result.ok)
        self.assertEqual(result.content, "OK")

    def test_smoke_cuda_oom_diagnostic(self) -> None:
        manager = LamqServerManager(_cfg())
        error = HTTPError(
            "http://127.0.0.1:8098/v1/chat/completions",
            500,
            "err",
            hdrs=None,  # type: ignore[arg-type]
            fp=BytesIO(b'{"error":{"message":"CUDA out of memory"}}'),
        )
        with patch("lamq_manager.urlopen", side_effect=error):
            result = manager.smoke_completion()
        self.assertFalse(result.ok)
        self.assertIn("CUDA OOM", result.diagnostic)

    def test_ensure_ready_includes_smoke_diagnostic(self) -> None:
        manager = LamqServerManager(_cfg(ready_timeout=0.01))
        with patch.object(manager, "probe", return_value={
            "reachable": True,
            "health": {"status": "ok"},
            "model_ids": ["8.9GB"],
            "has_expected_model": True,
        }), patch.object(manager, "smoke_completion", return_value=__import__(
            "lamq_manager", fromlist=["SmokeResult"]
        ).SmokeResult(ok=False, error="reasoning-only response (empty content)", reasoning="x", finish_reason="length")):
            import asyncio

            with self.assertRaisesRegex(RuntimeError, "reasoning-only"):
                asyncio.run(manager.ensure_ready())


class EvaluateSmokePayloadTests(unittest.TestCase):
    def test_server_error_object(self) -> None:
        result = evaluate_smoke_payload({"error": {"message": "model is busy"}})
        self.assertFalse(result.ok)
        self.assertIn("busy", result.diagnostic)

    def test_missing_choices(self) -> None:
        result = evaluate_smoke_payload({"choices": []})
        self.assertFalse(result.ok)
        self.assertIn("no choices", result.diagnostic)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for single-flight llama-server request serialization (mocked; no GPU)."""

from __future__ import annotations

import asyncio
import os
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

from inference_flight import InferenceFlight, get_inference_flight, reset_inference_flight_for_tests


class InferenceFlightTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.flight = reset_inference_flight_for_tests()

    def test_singleton_shared(self) -> None:
        self.assertIs(get_inference_flight(), self.flight)

    def test_sync_hold_serializes(self) -> None:
        order: list[str] = []
        with self.flight.sync_hold("a"):
            order.append("a")
        with self.flight.sync_hold("b"):
            order.append("b")
        self.assertEqual(order, ["a", "b"])
        self.assertIsNone(self.flight.holder)

    def test_sync_hold_releases_on_error(self) -> None:
        with self.assertRaises(ValueError):
            with self.flight.sync_hold("boom"):
                raise ValueError("x")
        self.assertIsNone(self.flight.holder)

    def test_acquire_timeout(self) -> None:
        tight = InferenceFlight(acquire_timeout=0.05)
        with tight.sync_hold("holder"):
            with self.assertRaisesRegex(RuntimeError, "Inference busy"):
                with tight.sync_hold("waiter"):
                    pass

    async def test_async_hold_queues_second_caller(self) -> None:
        order: list[str] = []
        release_first = asyncio.Event()

        async def first() -> None:
            async with self.flight.hold("first"):
                order.append("first-enter")
                await release_first.wait()
                order.append("first-exit")

        async def second() -> None:
            await asyncio.sleep(0.02)
            async with self.flight.hold("second"):
                order.append("second")

        task1 = asyncio.create_task(first())
        task2 = asyncio.create_task(second())
        await asyncio.sleep(0.05)
        self.assertEqual(order, ["first-enter"])
        release_first.set()
        await asyncio.gather(task1, task2)
        self.assertEqual(order, ["first-enter", "first-exit", "second"])
        self.assertIsNone(self.flight.holder)

    async def test_async_hold_releases_on_cancel(self) -> None:
        started = asyncio.Event()

        async def runner() -> None:
            async with self.flight.hold("cancel-me"):
                started.set()
                await asyncio.sleep(10)

        task = asyncio.create_task(runner())
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertIsNone(self.flight.holder)


class PromptCacheDefaultTests(unittest.TestCase):
    def test_lamq_prompt_cache_defaults_to_zero(self) -> None:
        from lamq_manager import LamqConfig

        env = os.environ.copy()
        env.pop("JARVIS_LAMQ_PROMPT_CACHE", None)
        env.pop("JARVIS_LAMQ_CONTEXT", None)
        env.pop("JARVIS_LAMQ_CUDA_GLOBAL_KV", None)
        env.pop("JARVIS_LAMQ_CUDA_SHARED_LOOP_KV", None)
        env.pop("JARVIS_LAMQ_PREFILL_CHUNK", None)
        with patch.dict(os.environ, env, clear=True):
            cfg = LamqConfig.from_env()
        self.assertEqual(cfg.prompt_cache, 0)
        self.assertEqual(cfg.context, 8192)
        # Proven baseline after host A/B: shared loop on, no global KV quant default.
        self.assertEqual(cfg.cuda_global_kv, "")
        self.assertTrue(cfg.cuda_shared_loop_kv)
        self.assertIsNone(cfg.prefill_chunk)

    def test_spawn_sets_cuda_kv_env_and_optional_prefill(self) -> None:
        from lamq_manager import LamqConfig, LamqServerManager

        manager = LamqServerManager(LamqConfig(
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
            prompt_cache=0,
            ready_timeout=5,
            cwd=Path("/tmp"),
            cuda_global_kv="q4_0",
            cuda_shared_loop_kv=True,
            cuda_global_kv_plan="",
            prefill_chunk=512,
            cuda_kv_vram_cells=None,
        ))
        handle = MagicMock()
        with patch("lamq_manager.subprocess.Popen") as popen, \
             patch.object(Path, "is_file", return_value=True), \
             patch.object(Path, "is_dir", return_value=True), \
             patch.object(Path, "mkdir"), \
             patch.object(Path, "open", return_value=handle):
            popen.return_value = MagicMock(poll=MagicMock(return_value=None))
            manager._spawn(None)
        cmd = popen.call_args.args[0]
        env = popen.call_args.kwargs["env"]
        self.assertNotIn("--prompt-cache", cmd)
        self.assertIn("--context", cmd)
        self.assertIn("8192", cmd)
        self.assertIn("--max-tokens", cmd)
        self.assertEqual(cmd[cmd.index("--max-tokens") + 1], "1024")
        self.assertIn("--prefill-chunk", cmd)
        self.assertEqual(cmd[cmd.index("--prefill-chunk") + 1], "512")
        self.assertEqual(env.get("LAMQ_CUDA_GLOBAL_KV"), "q4_0")
        self.assertEqual(env.get("LAMQ_CUDA_SHARED_LOOP_KV"), "1")
        self.assertEqual(env.get("PYTORCH_CUDA_ALLOC_CONF"), "expandable_segments:True")

    def test_spawn_clears_global_kv_when_unset(self) -> None:
        from lamq_manager import LamqConfig, LamqServerManager

        manager = LamqServerManager(LamqConfig(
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
            prompt_cache=0,
            ready_timeout=5,
            cwd=Path("/tmp"),
            cuda_global_kv="",
            cuda_shared_loop_kv=True,
        ))
        handle = MagicMock()
        with patch("lamq_manager.subprocess.Popen") as popen, \
             patch.object(Path, "is_file", return_value=True), \
             patch.object(Path, "is_dir", return_value=True), \
             patch.object(Path, "mkdir"), \
             patch.object(Path, "open", return_value=handle), \
             patch.dict(os.environ, {"LAMQ_CUDA_GLOBAL_KV": "q4_0"}, clear=False):
            popen.return_value = MagicMock(poll=MagicMock(return_value=None))
            manager._spawn(None)
        env = popen.call_args.kwargs["env"]
        self.assertNotIn("LAMQ_CUDA_GLOBAL_KV", env)
        self.assertEqual(env.get("LAMQ_CUDA_SHARED_LOOP_KV"), "1")
        cmd = popen.call_args.args[0]
        self.assertNotIn("--prefill-chunk", cmd)

    def test_max_tokens_defaults_to_1024(self) -> None:
        from inference_backend import resolve_max_tokens, resolve_temperature
        from lamq_manager import LamqConfig

        env = os.environ.copy()
        env.pop("JARVIS_LAMQ_MAX_TOKENS", None)
        env.pop("JARVIS_INFERENCE_MAX_TOKENS", None)
        env.pop("JARVIS_LAMQ_TEMP", None)
        env.pop("JARVIS_INFERENCE_TEMP", None)
        env.pop("JARVIS_LAMQ_ALLOW_GREEDY", None)
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(resolve_max_tokens(), 1024)
            self.assertGreater(resolve_temperature("0"), 0)
            cfg = LamqConfig.from_env()
        self.assertEqual(cfg.max_tokens, 1024)
        self.assertGreater(cfg.temperature, 0)


class StreamChatFlightTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_chat_acquires_flight(self) -> None:
        from inference_backend import ChatRequest, InferenceConfig
        from openai_compat_backend import OpenAICompatBackend

        flight = reset_inference_flight_for_tests()
        backend = OpenAICompatBackend(InferenceConfig(base_url="http://127.0.0.1:9/v1", model="8.9GB"))
        entered: list[str] = []

        @asynccontextmanager
        async def tracking_hold(purpose: str = "async"):
            entered.append(purpose)
            yield

        class _Resp:
            is_error = False

            async def aiter_bytes(self):
                return
                yield b""  # pragma: no cover — make this an async generator

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return False

        with patch.object(backend.http, "stream", return_value=_Resp()), \
             patch("openai_compat_backend.get_inference_flight") as get_flight:
            get_flight.return_value.hold = tracking_hold
            with self.assertRaisesRegex(RuntimeError, "keine Antwort"):
                async for _ in backend.stream_chat(ChatRequest(messages=[{"role": "user", "content": "hi"}])):
                    pass
        self.assertEqual(entered, ["stream_chat"])
        # Real flight must remain free after the patched call.
        self.assertIsNone(flight.holder)


if __name__ == "__main__":
    unittest.main()

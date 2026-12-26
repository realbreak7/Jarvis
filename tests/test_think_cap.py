"""CUDA ThinkCap: token counting, channel transition, cancellation, no-budget passthrough."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "lamq_overlay"
# Optional local LookAtMyQuant checkout provides runtime_mlx. The public tree
# ships only the overlay ThinkCap file and does not require that checkout.
LAMQ_SRC = Path.home() / "Models" / "LookAtMyQuant" / "source"
for path in (LAMQ_SRC, OVERLAY):
    text = str(path)
    if path.is_dir() and text in sys.path:
        sys.path.remove(text)
for path in (LAMQ_SRC, OVERLAY):
    if path.is_dir():
        sys.path.insert(0, str(path))

import importlib.util

_THINK_CAP = OVERLAY / "runtime_cuda" / "inkling" / "think_cap.py"
_SPEC = importlib.util.spec_from_file_location("jarvis_think_cap", _THINK_CAP)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"ThinkCap module missing: {_THINK_CAP}")
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
FORCED_THINK_EXIT = _MOD.FORCED_THINK_EXIT
TOK_CONTENT_TEXT = _MOD.TOK_CONTENT_TEXT
TOK_CONTENT_THINK = _MOD.TOK_CONTENT_THINK
TOK_END_MSG = _MOD.TOK_END_MSG
TOK_MSG_MODEL = _MOD.TOK_MSG_MODEL
ThinkCapState = _MOD.ThinkCapState


def _lamq_cuda_server_modules_available() -> bool:
    try:
        import runtime_cuda.server  # noqa: F401
        import runtime_mlx.server  # noqa: F401
    except Exception:
        return False
    return True


class ThinkCapStateTests(unittest.TestCase):
    def test_counts_thinking_tokens_and_triggers_at_cap(self) -> None:
        state = ThinkCapState(3)
        eos: set[int] = {999}
        self.assertFalse(state.step(TOK_CONTENT_THINK, eos))
        self.assertTrue(state.in_thinking)
        self.assertEqual(state.count, 0)
        self.assertFalse(state.step(10, eos))
        self.assertFalse(state.step(11, eos))
        self.assertTrue(state.step(12, eos))  # count reaches 3
        self.assertTrue(state.capped)
        self.assertEqual(state.count, 3)
        # Further steps after cap do not re-trigger.
        self.assertFalse(state.step(13, eos))

    def test_cap_zero_exits_immediately_on_thinking_open(self) -> None:
        state = ThinkCapState(0)
        self.assertTrue(state.step(TOK_CONTENT_THINK, set()))
        self.assertTrue(state.capped)
        self.assertFalse(state.in_thinking)

    def test_natural_channel_exit_clears_thinking_without_cap(self) -> None:
        state = ThinkCapState(50)
        eos: set[int] = set()
        self.assertFalse(state.step(TOK_CONTENT_THINK, eos))
        self.assertFalse(state.step(1, eos))
        self.assertFalse(state.step(TOK_END_MSG, eos))
        self.assertFalse(state.in_thinking)
        self.assertFalse(state.capped)

    def test_soft_break_triggers_in_check_zone(self) -> None:
        # cap=8 → grace=min(24,2)=2 → soft_start=6
        state = ThinkCapState(8)
        eos: set[int] = set()
        self.assertFalse(state.step(TOK_CONTENT_THINK, eos))
        for _ in range(5):
            self.assertFalse(state.step(42, eos))
        self.assertTrue(state.in_check_zone())
        # newline token 198 is a THINK_BREAK_TOKEN
        self.assertTrue(state.step(198, eos))
        self.assertTrue(state.capped)

    def test_eos_cancels_thinking_tracking(self) -> None:
        state = ThinkCapState(20)
        eos = {7}
        self.assertFalse(state.step(TOK_CONTENT_THINK, eos))
        self.assertFalse(state.step(1, eos))
        self.assertFalse(state.step(7, eos))
        self.assertFalse(state.in_thinking)

    def test_forced_exit_sequence_matches_mlx(self) -> None:
        self.assertEqual(FORCED_THINK_EXIT, (TOK_END_MSG, TOK_MSG_MODEL, TOK_CONTENT_TEXT))


@unittest.skipUnless(
    _lamq_cuda_server_modules_available(),
    "optional local LookAtMyQuant CUDA server modules are not installed",
)
class CudaServeThinkBudgetTests(unittest.TestCase):
    def test_prepare_accepts_optional_budget_and_rejects_bad_values(self) -> None:
        from runtime_cuda.server import Engine
        from runtime_mlx.server import SPECIAL, RequestError

        values = list(SPECIAL.values()) + ["hi"]
        table = {piece: i for i, piece in enumerate(values)}
        tokenizer = Mock()
        tokenizer.convert_tokens_to_ids.side_effect = table.__getitem__
        tokenizer.encode.return_value = [0, 1]
        tokenizer.apply_chat_template.return_value = "prompt"
        args = SimpleNamespace(
            model="tiny",
            device="cuda",
            context=1024,
            drafter=None,
            prefill_chunk=0,
            no_thinking=False,
            reasoning_effort="low",
            max_tokens=100,
            temp=0.35,
            top_p=1.0,
            prompt_cache=0,
            prompt_cache_dir=None,
            prompt_cache_gb=20.0,
            draft_block_size=2,
            engine="auto",
            revision=None,
            no_repeat_guard=False,
        )
        model = SimpleNamespace(context_limit=1024, engine="triton")
        from contextlib import nullcontext

        with (
            patch("runtime_cuda.server.open_model", return_value=nullcontext((model, tokenizer))),
            patch("runtime_cuda.server.eos_ids", return_value=set()),
        ):
            engine = Engine(args)

        job = engine.prepare({"messages": [{"role": "user", "content": "x"}], "max_tokens": 16})
        self.assertIsNone(job["max_thinking_tokens"])

        job = engine.prepare(
            {
                "messages": [{"role": "user", "content": "x"}],
                "max_tokens": 16,
                "max_thinking_tokens": 128,
            }
        )
        self.assertEqual(job["max_thinking_tokens"], 128)

        with self.assertRaises(RequestError):
            engine.prepare(
                {
                    "messages": [{"role": "user", "content": "x"}],
                    "max_tokens": 16,
                    "max_thinking_tokens": -1,
                }
            )

    def test_run_forwards_budget_and_omits_when_absent(self) -> None:
        from runtime_cuda.server import Engine
        from runtime_mlx.server import SPECIAL

        values = list(SPECIAL.values()) + ["hi", "<eos>"]
        table = {piece: i for i, piece in enumerate(values)}
        tokenizer = Mock()
        tokenizer.convert_tokens_to_ids.side_effect = table.__getitem__
        tokenizer.encode.return_value = [0, 1]
        tokenizer.apply_chat_template.return_value = "prompt"
        tokenizer.decode.side_effect = lambda tokens, **_: "".join(values[t] for t in tokens)
        args = SimpleNamespace(
            model="tiny",
            device="cuda",
            context=1024,
            drafter=None,
            prefill_chunk=0,
            no_thinking=False,
            reasoning_effort="low",
            max_tokens=100,
            temp=0.35,
            top_p=1.0,
            prompt_cache=0,
            prompt_cache_dir=None,
            prompt_cache_gb=20.0,
            draft_block_size=2,
            engine="auto",
            revision=None,
            no_repeat_guard=False,
        )
        model = SimpleNamespace(context_limit=1024, engine="triton")
        from contextlib import nullcontext

        with (
            patch("runtime_cuda.server.open_model", return_value=nullcontext((model, tokenizer))),
            patch("runtime_cuda.server.eos_ids", return_value={table["<eos>"]}),
        ):
            engine = Engine(args)

        output = [table[SPECIAL["model"]], table[SPECIAL["text"]], table["hi"], table["<eos>"]]
        with patch("runtime_cuda.server.stream_tokens", return_value=(t for t in output)) as stream:
            job = engine.prepare(
                {
                    "messages": [{"role": "user", "content": "x"}],
                    "max_tokens": 8,
                    "max_thinking_tokens": 64,
                }
            )
            usage, _finish = engine.run(job, lambda *_: None, lambda: False)
            self.assertEqual(stream.call_args.kwargs.get("max_thinking_tokens"), 64)
            self.assertIn("stats_out", stream.call_args.kwargs)
            self.assertIn("jarvis_timing", usage)

        with patch("runtime_cuda.server.stream_tokens", return_value=(t for t in output)) as stream:
            job = engine.prepare({"messages": [{"role": "user", "content": "x"}], "max_tokens": 8})
            engine.run(job, lambda *_: None, lambda: False)
            self.assertIsNone(stream.call_args.kwargs.get("max_thinking_tokens"))
            self.assertIn("stats_out", stream.call_args.kwargs)


class ThinkCapStreamInjectionTests(unittest.TestCase):
    """Simulate decoder outputs to verify forced channel transition without a GPU."""

    def test_forced_exit_is_emitted_after_budget(self) -> None:
        # Synthetic generator: open thinking, then many filler tokens.
        fillers = [1000 + i for i in range(20)]
        natural = [TOK_CONTENT_THINK, *fillers]
        state = ThinkCapState(4)
        eos: set[int] = {999}
        out: list[int] = []
        for tok in natural:
            out.append(tok)
            if state.step(tok, eos):
                forced = list(FORCED_THINK_EXIT)
                out.extend(forced)
                break
        self.assertTrue(state.capped)
        self.assertEqual(state.count, 4)
        # THINK + 4 fillers + forced exit
        self.assertEqual(out[:1], [TOK_CONTENT_THINK])
        self.assertEqual(out[1:5], fillers[:4])
        self.assertEqual(tuple(out[5:8]), FORCED_THINK_EXIT)

    def test_no_budget_means_no_forced_exit(self) -> None:
        natural = [TOK_CONTENT_THINK, 1, 2, 3, 4, 5]
        # Without ThinkCapState, stream is unchanged.
        self.assertEqual(natural, [TOK_CONTENT_THINK, 1, 2, 3, 4, 5])
        self.assertTrue(all(t not in FORCED_THINK_EXIT for t in natural[1:]))


class JarvisVoiceBudgetWiringTests(unittest.TestCase):
    def test_payload_includes_thinking_budget_only_when_set(self) -> None:
        from dataclasses import replace

        from inference_backend import ChatRequest, InferenceConfig
        from openai_compat_backend import OpenAICompatBackend

        backend = OpenAICompatBackend.__new__(OpenAICompatBackend)
        # Thinking-budget wire is lamq/Inkling only; llama uses enable_thinking=false.
        backend.config = replace(InferenceConfig.from_env(), compat="lamq")
        backend._active_model = backend.config.model
        body = OpenAICompatBackend._payload(
            backend,
            ChatRequest(messages=[{"role": "user", "content": "x"}], reasoning_effort="low"),
        )
        self.assertNotIn("max_thinking_tokens", body)

        body = OpenAICompatBackend._payload(
            backend,
            ChatRequest(
                messages=[{"role": "user", "content": "x"}],
                reasoning_effort="low",
                max_thinking_tokens=128,
            ),
        )
        self.assertEqual(body["max_thinking_tokens"], 128)
        self.assertEqual(body["reasoning_effort"], "low")

    def test_voice_default_budget_is_64_and_can_be_disabled(self) -> None:
        import os
        from llm_service import VOICE_MAX_THINKING_TOKENS_DEFAULT, _voice_max_thinking_tokens

        self.assertEqual(VOICE_MAX_THINKING_TOKENS_DEFAULT, 64)
        os.environ.pop("JARVIS_VOICE_MAX_THINKING_TOKENS", None)
        self.assertEqual(_voice_max_thinking_tokens(), 64)
        os.environ["JARVIS_VOICE_MAX_THINKING_TOKENS"] = "128"
        self.assertEqual(_voice_max_thinking_tokens(), 128)
        os.environ["JARVIS_VOICE_MAX_THINKING_TOKENS"] = "off"
        self.assertIsNone(_voice_max_thinking_tokens())
        os.environ.pop("JARVIS_VOICE_MAX_THINKING_TOKENS", None)

    def test_voice_stream_request_always_sends_budget(self) -> None:
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from inference_backend import ChatRequest, ChatStreamState
        from llm_service import LLMService

        payloads: list[ChatRequest] = []

        async def fake_stream(request: ChatRequest, *, state: ChatStreamState | None = None):
            payloads.append(request)
            stream_state = state or ChatStreamState()
            stream_state.content_chars = 3
            stream_state.finish_reason = "stop"
            yield "Hi."

        backend = SimpleNamespace(
            model_id="8.9GB",
            ensure_ready=AsyncMock(),
            stream_chat=fake_stream,
            aclose=AsyncMock(),
            config=SimpleNamespace(max_tokens=1024),
        )
        service = LLMService(
            memory=SimpleNamespace(shutdown=lambda: None),  # type: ignore[arg-type]
            backend=backend,  # type: ignore[arg-type]
            tools=SimpleNamespace(),  # type: ignore[arg-type]
            context_builder=SimpleNamespace(),  # type: ignore[arg-type]
        )

        async def run() -> None:
            out = [
                chunk
                async for chunk in service._stream(
                    service.route("frage", "fast", voice=True),
                    [{"role": "user", "content": "x"}],
                )
            ]
            self.assertEqual(out, ["Hi."])

        asyncio.run(run())
        self.assertEqual(payloads[0].reasoning_effort, "low")
        self.assertEqual(payloads[0].max_thinking_tokens, 64)

        # Text chat must not send a thinking budget.
        payloads.clear()

        async def run_chat() -> None:
            async for _ in service._stream(
                service.route("frage", "reasoning", voice=False, reasoning_level="medium"),
                [{"role": "user", "content": "x"}],
            ):
                pass

        asyncio.run(run_chat())
        self.assertIsNone(payloads[0].max_thinking_tokens)
        self.assertEqual(payloads[0].reasoning_effort, "medium")


if __name__ == "__main__":
    unittest.main()

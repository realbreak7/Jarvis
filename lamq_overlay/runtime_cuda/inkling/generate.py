"""Streaming serial generation for packed Inkling-2-Mini on CUDA (counterpart of `runtime_mlx/inkling/generate.py`).

One greedy decode step - embedding, 48 layer visits, LM-head argmax, writing the token back and advancing the
position - is captured once in a CUDA graph and replayed per token. The host reads tokens back every `sync_every`
steps (the MLX runtime's one-step `async_eval` pipeline, generalised), so the GPU never waits on Python.

When `max_thinking_tokens` is set, decoding switches to a single-step loop that mirrors MLX
`_ThinkCapState`: after the thinking budget, `<|end_message|><|message_model|><|content_text|>`
is injected into both the output stream and the KV cache.
"""
from __future__ import annotations

import statistics
import time
from typing import Any, Iterator, Sequence

import torch

from .model import Inkling2Cache, Inkling2LoopPacked
from .think_cap import FORCED_THINK_EXIT, ThinkCapState


class GreedyDecodeGraph:
    """A captured greedy decode step bound to one cache. `tok` holds the input token and receives the output."""

    def __init__(self, model: Inkling2LoopPacked, cache: Inkling2Cache, max_steps: int, blocked: Sequence[int] = ()):
        self.model, self.cache, self.blocked = model, cache, frozenset(int(t) for t in blocked)
        self.cols = cols = model.blocked_columns(self.blocked)  # held: the graph reads this memory
        dev = model.device
        self.tok = torch.zeros(1, dtype=torch.long, device=dev)
        self.out = torch.zeros(max_steps + 1, dtype=torch.long, device=dev)
        self.step = torch.zeros(1, dtype=torch.long, device=dev)
        # warm up on a scratch cache: Triton compiles, rotation factors and block tables get created outside capture
        scratch = model.make_cache(
            cache.capacity,
            global_kv_mode=cache.global_kv_mode,
            kv_vram_cells=cache.kv_vram_cells,
            prefill_chunk=cache.prefill_chunk,
        )
        with torch.cuda.device(dev):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    model.argmax(model.decode_step(self.tok, scratch), cols)
            torch.cuda.current_stream().wait_stream(s)
            del scratch
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                nxt = model.argmax(model.decode_step(self.tok, cache), cols)
                self.tok.copy_(nxt)
                self.out.index_copy_(0, self.step, nxt)
                self.step.add_(1)

    def replay(self):
        self.graph.replay()


def _prefill_logits(
    model: Inkling2LoopPacked,
    ids: list[int],
    cache: Inkling2Cache,
    *,
    blocked: frozenset[int],
    prompt_cache: Any,
) -> tuple[torch.Tensor, int]:
    reused = 0
    if prompt_cache is not None and len(ids) > 1:
        mkey = f"{model.packed_dir.resolve()}|kv={cache.global_kv_mode}"
        hit = prompt_cache.match(ids, model_key=mkey)
        if hit is not None:
            saved_toks, snap = hit
            cache.restore_from_snapshot(snap)
            reused = len(saved_toks)
        if reused < len(ids) - 1:
            model.prefill(ids[reused : len(ids) - 1], cache)
            prompt_cache.store(ids[: len(ids) - 1], cache.snapshot_cpu(), model_key=mkey)
            logits = model.prefill(ids[len(ids) - 1 :], cache)
        else:
            logits = model.prefill(ids[reused:], cache)
    else:
        logits = model.prefill(ids, cache)
    if blocked:
        logits[-1, sorted(blocked)] = float("-inf")
    return logits, reused


def _stream_serial_think_cap(
    model: Inkling2LoopPacked,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int,
    eos: set[int],
    blocked: frozenset[int],
    cache: Inkling2Cache,
    prompt_cache: Any,
    max_thinking_tokens: int,
    stats_out: dict[str, Any] | None,
) -> Iterator[list[int]]:
    """Single-step greedy decode with MLX-parity thinking budget (forced channel transition)."""
    th_state = ThinkCapState(max_thinking_tokens)
    ids = [int(t) for t in prompt_ids]
    cols = model.blocked_columns(blocked)
    tok_buf = torch.zeros(1, dtype=torch.long, device=model.device)

    torch.cuda.synchronize(model.device)
    t0 = time.perf_counter()
    logits, reused = _prefill_logits(model, ids, cache, blocked=blocked, prompt_cache=prompt_cache)
    first = int(logits[-1].argmax())
    t1 = time.perf_counter()

    emitted = 1
    step_ms: list[float] = []
    trig0 = th_state.step(first, eos)
    yield [first]
    init_feed = [first]
    if trig0 and emitted < max_tokens:
        forced0 = list(FORCED_THINK_EXIT[: max_tokens - emitted])
        emitted += len(forced0)
        yield forced0
        init_feed.extend(forced0)

    if first not in eos and emitted < max_tokens:
        # Feed [first, ...forced] into KV (MLX forward_argmax(init_feed)), then sample onward.
        pending_feed = init_feed
        while emitted < max_tokens:
            ts = time.perf_counter()
            h = None
            for tok in pending_feed:
                tok_buf.fill_(int(tok))
                h = model.decode_step(tok_buf, cache)
            assert h is not None
            nxt = int(model.argmax(h, cols).item())
            step_ms.append((time.perf_counter() - ts) * 1e3)
            trig = th_state.step(nxt, eos)
            emitted += 1
            yield [nxt]
            if nxt in eos or emitted >= max_tokens:
                break
            pending_feed = [nxt]
            if trig:
                forced = list(FORCED_THINK_EXIT[: max_tokens - emitted])
                emitted += len(forced)
                yield forced
                if emitted >= max_tokens:
                    break
                pending_feed.extend(forced)

    t2 = time.perf_counter()
    cache.seq_len = int(cache.pos.item())
    if stats_out is not None:
        decode_s = max(t2 - t1, 1e-9)
        stats_out.update({
            "mode": "serial-cuda-think-cap",
            "prompt_tokens": len(ids),
            "prompt_cached_tokens": reused,
            "generated_tokens": emitted,
            "prompt_s": round(t1 - t0, 4),
            "prefill_tok_s": round(len(ids) / max(t1 - t0, 1e-9), 1),
            "decode_tok_s": round((emitted - 1) / decode_s, 2) if emitted > 1 else 0.0,
            "median_step_ms": round(statistics.median(step_ms), 2) if step_ms else 0.0,
            "peak_gb": round(torch.cuda.max_memory_allocated(model.device) / 1e9, 3),
            "thinking_capped": bool(th_state.capped),
            "thinking_tokens": int(th_state.count),
        })


def stream_serial(
    model: Inkling2LoopPacked,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 256,
    eos_ids: Sequence[int] = (200006,),
    cache: Inkling2Cache | None = None,
    graph: GreedyDecodeGraph | None = None,
    sync_every: int = 8,
    blocked: Sequence[int] = (),
    prompt_cache: Any = None,
    stats_out: dict[str, Any] | None = None,
    max_thinking_tokens: int | None = None,
) -> Iterator[list[int]]:
    """Greedy single-token generation; yields lists of new token ids. Pass `cache` and `graph` to reuse a capture.
    Tokens in `blocked` are never generated.

    `max_thinking_tokens=None` preserves the CUDA-graph path unchanged. An integer budget enables
    MLX-parity thinking-cap injection (optional; omitted requests behave exactly as before).
    """
    eos = {int(x) for x in eos_ids}
    blocked_set = frozenset(int(t) for t in blocked)
    ids = [int(t) for t in prompt_ids]
    need = len(ids) + max_tokens + sync_every
    if cache is None:
        cache = model.make_cache(max(1024, ((need + 255) // 256) * 256))
    else:
        cache.reset()
    if need > cache.capacity:
        raise ValueError(f"prompt + max_tokens needs {need} positions, cache holds {cache.capacity}")

    if max_thinking_tokens is not None:
        yield from _stream_serial_think_cap(
            model,
            ids,
            max_tokens=max_tokens,
            eos=eos,
            blocked=blocked_set,
            cache=cache,
            prompt_cache=prompt_cache,
            max_thinking_tokens=max_thinking_tokens,
            stats_out=stats_out,
        )
        return

    if graph is None or graph.cache is not cache or graph.blocked != blocked_set:
        graph = GreedyDecodeGraph(model, cache, max_tokens + sync_every, blocked_set)

    torch.cuda.synchronize(model.device)
    t0 = time.perf_counter()
    logits, reused = _prefill_logits(model, ids, cache, blocked=blocked_set, prompt_cache=prompt_cache)
    first = int(logits[-1].argmax())
    t1 = time.perf_counter()
    yield [first]
    emitted, step_ms = 1, []
    if first not in eos and max_tokens > 1:
        graph.tok.fill_(first)
        graph.step.zero_()
        done = False
        read = 0
        ts = time.perf_counter()
        while not done and emitted < max_tokens:
            n = min(sync_every, max_tokens - emitted)
            for _ in range(n):
                graph.replay()
            new = graph.out[read : read + n].tolist()  # syncs
            now = time.perf_counter()
            step_ms += [(now - ts) * 1e3 / n] * n
            ts = now
            read += n
            out = []
            for t in new:
                out.append(t)
                emitted += 1
                if t in eos:
                    done = True
                    break
            yield out
    t2 = time.perf_counter()
    cache.seq_len = int(cache.pos.item())
    if stats_out is not None:
        decode_s = max(t2 - t1, 1e-9)
        stats_out.update({
            "mode": "serial-cuda-graph",
            "prompt_tokens": len(ids),
            "prompt_cached_tokens": reused,
            "generated_tokens": emitted,
            "prompt_s": round(t1 - t0, 4),
            "prefill_tok_s": round(len(ids) / max(t1 - t0, 1e-9), 1),
            "decode_tok_s": round((emitted - 1) / decode_s, 2) if emitted > 1 else 0.0,
            "median_step_ms": round(statistics.median(step_ms), 2) if step_ms else 0.0,
            "peak_gb": round(torch.cuda.max_memory_allocated(model.device) / 1e9, 3),
        })


def generate_serial(model: Inkling2LoopPacked, prompt_ids: Sequence[int], **kw) -> list[int]:
    return [t for chunk in stream_serial(model, prompt_ids, **kw) for t in chunk]

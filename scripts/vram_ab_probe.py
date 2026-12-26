#!/usr/bin/env python3
"""One-variable VRAM A/B probes for LookAtMyQuant CUDA on the host GPU.

Agent sandboxes often cannot call nvidia-smi (NVML) or restart the live serve
process. Run this on the desktop host after each single-knob restart.

Theoretical KV sizes (Inkling2 defaults: 40 SW + 8 global visits, Hkv=8, D=128,
window=1024, loop_passes=3 → shared_loop collapses global unique slots 8→4):

  capacity≈2048, prefill=1024 (typical short chat need):
    shared=off fp16: SW 320 + G 64  = 384 MiB
    shared=on  fp16: SW 320 + G 32  = 352 MiB
    shared=on  q4_0: SW 320 + G  9  = 329 MiB
    shared=on  fp16 prefill=512: SW 240 + G 32 = 272 MiB

  capacity=8192 (worst-case full context request):
    shared=off fp16: 576 MiB | shared=on fp16: 448 | shared=on q4_0: 356

Variants (change ONE env/CLI knob per restart; keep 8.9GB pack, context 8192,
max_tokens 1024, temp 0.35):

  A  baseline     SHARED_LOOP=1  GLOBAL_KV unset (fp16)  default prefill
  B  kv_q4        SHARED_LOOP=1  GLOBAL_KV=q4_0
  C  kv_q8        SHARED_LOOP=1  GLOBAL_KV=q8_0
  D  no_share     SHARED_LOOP=0  GLOBAL_KV unset
  E  prefill_512  SHARED_LOOP=1  GLOBAL_KV unset  --prefill-chunk 512

Jarvis-owned spawn (from repo .env):

  JARVIS_LAMQ_CUDA_SHARED_LOOP_KV=1
  JARVIS_LAMQ_CUDA_GLOBAL_KV=q4_0          # only after B beats A on free+quality
  # JARVIS_LAMQ_PREFILL_CHUNK=512          # only after E is measured

Manual serve example for variant B:

  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  LAMQ_CUDA_SHARED_LOOP_KV=1 LAMQ_CUDA_GLOBAL_KV=q4_0 \\
  lamq serve 8.9GB --device cuda:0 --host 127.0.0.1 --port 8098 \\
    --context 8192 --max-tokens 1024 --temp 0.35 --reasoning-effort medium \\
    --model-id 8.9GB

Then:

  .venv/bin/python scripts/vram_ab_probe.py --label B_kv_q4 --count 5

nvidia-smi accounting: memory.total − memory.used − memory.free is a persistent
driver gap (~361 MiB on the measured 5070). Treat memory.free as allocatable
headroom; do not add the gap to free.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request


def nvidia_query() -> dict[str, float] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
    except (FileNotFoundError, subprocess.SubprocessError, OSError) as error:
        print(f"nvidia-smi unavailable: {error}", file=sys.stderr)
        return None
    parts = [p.strip() for p in out.split(",")]
    if len(parts) < 4:
        return None
    total, used, free, util = (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))
    return {
        "total_mib": total,
        "used_mib": used,
        "free_mib": free,
        "util_pct": util,
        "accounting_gap_mib": total - used - free,
    }


def post_stream(
    base: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    effort: str,
    max_tokens: int,
    temperature: float,
    thinking: bool,
) -> dict[str, object]:
    body: dict[str, object] = {
        "model": model,
        "stream": True,
        "temperature": temperature,
        "reasoning_effort": effort,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if not thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    request = urllib.request.Request(
        f"{base.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer not-needed"},
        method="POST",
    )
    started = time.perf_counter()
    first = None
    content_chars = 0
    reasoning_chars = 0
    finish = None
    status = None
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            status = getattr(response, "status", 200)
            buffer = ""
            while True:
                chunk = response.read(256)
                if not chunk:
                    break
                buffer += chunk.decode("utf-8", "replace")
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        ended = time.perf_counter()
                        return _result(
                            status, first, started, ended, content_chars, reasoning_chars, finish, None
                        )
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    err = event.get("error")
                    if err:
                        raise RuntimeError(str(err))
                    for choice in event.get("choices") or []:
                        finish = (choice or {}).get("finish_reason") or finish
                        delta = (choice or {}).get("delta") or {}
                        c = delta.get("content") or ""
                        r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        if c or r:
                            if first is None:
                                first = time.perf_counter()
                            content_chars += len(c)
                            reasoning_chars += len(r)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:400]
        raise RuntimeError(f"HTTP {error.code}: {detail}") from error
    ended = time.perf_counter()
    return _result(status, first, started, ended, content_chars, reasoning_chars, finish, None)


def _result(
    status: int | None,
    first: float | None,
    started: float,
    ended: float,
    content_chars: int,
    reasoning_chars: int,
    finish: str | None,
    err: str | None,
) -> dict[str, object]:
    ttft = (first or ended) - started
    wall = ended - started
    gen = max(0.0, wall - ttft)
    return {
        "status": status,
        "ttft_s": round(ttft, 3),
        "wall_s": round(wall, 3),
        "gen_s": round(gen, 3),
        "content_chars": content_chars,
        "reasoning_chars": reasoning_chars,
        "finish_reason": finish,
        "error": err,
    }


def print_theory() -> None:
    print(__doc__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="http://127.0.0.1:8098/v1")
    parser.add_argument("--model", default="8.9GB")
    parser.add_argument("--label", default="A_baseline", help="Variant tag for CSV rows")
    parser.add_argument("--effort", default="medium", choices=("low", "medium", "high"))
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--no-thinking", action="store_true", help="Disable thinking (stress baseline)")
    parser.add_argument("--growing-history", action="store_true", help="Append prior turns each request")
    parser.add_argument("--theory", action="store_true", help="Print theoretical KV table and exit")
    args = parser.parse_args()

    if args.theory:
        print_theory()
        return 0

    idle = nvidia_query()
    if idle is None:
        print("WARN: continuing without VRAM samples", file=sys.stderr)
    else:
        print(
            f"idle label={args.label} used={idle['used_mib']} free={idle['free_mib']} "
            f"total={idle['total_mib']} gap={idle['accounting_gap_mib']:.1f}"
        )

    try:
        with urllib.request.urlopen(f"{args.base}/models", timeout=5) as response:
            print("models_ok", json.loads(response.read().decode("utf-8")))
    except Exception as error:
        print(f"Server nicht erreichbar: {error}", file=sys.stderr)
        return 2

    history: list[dict[str, str]] = []
    peak_used = idle["used_mib"] if idle else None
    min_free = idle["free_mib"] if idle else None
    ok = 0

    for index in range(1, args.count + 1):
        user = f"Antworte in einem kurzen deutschen Satz. A/B-Probe {args.label} Nr. {index}."
        if args.growing_history:
            messages = list(history) + [{"role": "user", "content": user}]
        else:
            messages = [{"role": "user", "content": user}]
        before = nvidia_query()
        try:
            result = post_stream(
                args.base,
                args.model,
                messages,
                effort=args.effort,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                thinking=not args.no_thinking,
            )
        except Exception as error:
            result = {
                "status": None,
                "ttft_s": 0.0,
                "wall_s": 0.0,
                "gen_s": 0.0,
                "content_chars": 0,
                "reasoning_chars": 0,
                "finish_reason": None,
                "error": str(error),
            }
        after = nvidia_query()
        if after:
            peak_used = max(peak_used or 0.0, after["used_mib"])
            min_free = min(min_free if min_free is not None else after["free_mib"], after["free_mib"])
        print(
            f"req label={args.label} i={index} before={before} after={after} result={result}"
        )
        if result.get("error"):
            print("ABORT", file=sys.stderr)
            return 1
        ok += 1
        if args.growing_history:
            # Best-effort: we only streamed chars; keep a stub assistant turn for length.
            history.append({"role": "user", "content": user})
            history.append({"role": "assistant", "content": f"(probe reply {index}, {result['content_chars']} chars)"})
        time.sleep(0.4)

    print(
        f"summary label={args.label} ok={ok}/{args.count} peak_used_mib={peak_used} "
        f"min_free_mib={min_free} thinking={not args.no_thinking} effort={args.effort}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

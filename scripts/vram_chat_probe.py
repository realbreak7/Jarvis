#!/usr/bin/env python3
"""Host-side VRAM + five sequential Inkling chat probes.

Requires a live LookAtMyQuant server and working nvidia-smi on the host:

  # restart lamq with Jarvis defaults (prompt-cache 0, context 8192), then:
  .venv/bin/python scripts/vram_chat_probe.py

Does not invent metrics. Prints CSV-ish lines for idle / per-request / peak.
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
    return {
        "total_mib": float(parts[0]),
        "used_mib": float(parts[1]),
        "free_mib": float(parts[2]),
        "util_pct": float(parts[3]),
    }


def post_stream(
    base: str, model: str, prompt: str, effort: str, max_tokens: int
) -> tuple[float, float, int, int | None]:
    body = {
        "model": model,
        "stream": True,
        # Non-zero: greedy (0) triggers LAMQ CUDA graph double-KV OOM on 12 GB.
        "temperature": 0.35,
        "reasoning_effort": effort,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    request = urllib.request.Request(
        f"{base.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer not-needed"},
        method="POST",
    )
    started = time.perf_counter()
    first = None
    chars = 0
    status = None
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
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
                        ttft = (first or ended) - started
                        return ttft, ended - started, chars, status
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    err = event.get("error")
                    if err:
                        raise RuntimeError(str(err))
                    for choice in event.get("choices") or []:
                        delta = (choice or {}).get("delta") or {}
                        content = delta.get("content") or ""
                        if content:
                            if first is None:
                                first = time.perf_counter()
                            chars += len(content)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"HTTP {error.code}: {detail}") from error
    ended = time.perf_counter()
    return (first or ended) - started, ended - started, chars, status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8098/v1")
    parser.add_argument("--model", default="8.9GB")
    parser.add_argument("--effort", default="medium", choices=("low", "medium", "high"))
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()

    try:
        with urllib.request.urlopen(f"{args.base}/models", timeout=5) as response:
            models = json.loads(response.read().decode("utf-8"))
        print("models_ok", models)
    except Exception as error:
        print(f"Server nicht erreichbar: {error}", file=sys.stderr)
        return 2

    idle = nvidia_query()
    print("idle_vram", idle)
    peak_used = idle["used_mib"] if idle else None
    min_free = idle["free_mib"] if idle else None

    prompts = [
        f"Antworte in einem kurzen deutschen Satz. Testnachricht Nummer {i}."
        for i in range(1, args.count + 1)
    ]
    for index, prompt in enumerate(prompts, 1):
        before = nvidia_query()
        try:
            ttft, wall, chars, status = post_stream(
                args.base, args.model, prompt, args.effort, args.max_tokens
            )
            err = None
        except Exception as error:
            ttft = wall = chars = 0
            status = None
            err = str(error)
        after = nvidia_query()
        during = after  # best-effort; true peak needs dmon
        if after:
            peak_used = max(peak_used or 0, after["used_mib"])
            min_free = min(min_free if min_free is not None else after["free_mib"], after["free_mib"])
        print(
            f"req={index} status={status} err={err!r} ttft_s={ttft:.3f} wall_s={wall:.3f} "
            f"chars={chars} before={before} after={after}"
        )
        if err:
            print("ABORT", file=sys.stderr)
            return 1
        time.sleep(0.5)

    print("summary_peak_used_mib", peak_used)
    print("summary_min_free_mib", min_free)
    print("cuda_errors_in_this_script", "none_observed_in_http_path")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

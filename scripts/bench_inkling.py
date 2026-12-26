#!/usr/bin/env python3
"""Host-side Inkling latency/throughput probe against LookAtMyQuant :8098.

Run on the real GPU host (not inside a GPU-less sandbox):

  .venv/bin/python scripts/bench_inkling.py
  .venv/bin/python scripts/bench_inkling.py --prompt "Erkläre kurz MoE." --effort low

Reports TTFT, completion tokens/sec, and wall time. Does not invent metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def _post_stream(base: str, body: dict) -> tuple[float, float, int, str]:
    request = urllib.request.Request(
        f"{base.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer not-needed"},
        method="POST",
    )
    started = time.perf_counter()
    first = None
    chars = 0
    text_parts: list[str] = []
    with urllib.request.urlopen(request, timeout=300) as response:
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
                    return ttft, ended - started, chars, "".join(text_parts)
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                for choice in event.get("choices") or []:
                    delta = (choice or {}).get("delta") or {}
                    content = delta.get("content") or ""
                    if content:
                        if first is None:
                            first = time.perf_counter()
                        chars += len(content)
                        text_parts.append(content)
    ended = time.perf_counter()
    return (first or ended) - started, ended - started, chars, "".join(text_parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8098/v1")
    parser.add_argument("--model", default="8.9GB")
    parser.add_argument("--effort", default="low", choices=("low", "medium", "high"))
    parser.add_argument("--prompt", default="Antworte in einem kurzen Satz: Was ist 17*23?")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--warmup", action="store_true", help="discard one warm-up request first")
    args = parser.parse_args()

    try:
        with urllib.request.urlopen(f"{args.base}/models", timeout=5) as response:
            models = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        print(f"Server nicht erreichbar unter {args.base}: {error}", file=sys.stderr)
        return 2

    ids = [item.get("id") for item in models.get("data", []) if isinstance(item, dict)]
    print(json.dumps({"models": ids}, ensure_ascii=False))
    body = {
        "model": args.model,
        "stream": True,
        "temperature": 0.2,
        "reasoning_effort": args.effort,
        "max_tokens": args.max_tokens,
        "messages": [{"role": "user", "content": args.prompt}],
    }
    if args.warmup:
        print("warmup...")
        _post_stream(args.base, body)

    ttft, wall, chars, text = _post_stream(args.base, body)
    # Rough token estimate: ~4 chars/token for German/English mix; label clearly.
    est_tokens = max(chars / 4.0, 1.0)
    gen_tps = est_tokens / max(wall - ttft, 1e-6)
    print(json.dumps({
        "ttft_s": round(ttft, 3),
        "wall_s": round(wall, 3),
        "completion_chars": chars,
        "est_completion_tokens": round(est_tokens, 1),
        "est_gen_tokens_per_s": round(gen_tps, 2),
        "note": "est_* uses ~4 chars/token; prefer server usage stats when available",
        "preview": text[:180],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

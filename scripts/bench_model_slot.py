#!/usr/bin/env python3
"""Sequential llama-server benchmark for one Jarvis model slot.

Measures TTFT, decode speed, VRAM, RAM, context, tools, German, and coding.
Does not change production model routing.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def post(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def tokenize_count(base: str, text: str) -> int:
    body = post(base + "/tokenize", {"content": text, "add_special": False}, timeout=30)
    tokens = body.get("tokens") or []
    return len(tokens)


def prompt_of_tokens(base: str, target: int) -> tuple[str, int]:
    unit = "Jarvis prüft den Kontext mit einem ruhigen deutschen Satz. "
    text = unit
    while tokenize_count(base, text) < target:
        text += unit * max(1, (target - tokenize_count(base, text)) // 8)
    # Trim back toward the target without dropping below it by more than a few tokens.
    tokens = post(base + "/tokenize", {"content": text, "add_special": False}, timeout=30)["tokens"]
    if len(tokens) > target + 8:
        # Binary trim on characters.
        lo, hi = 0, len(text)
        best = text
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = text[:mid]
            count = tokenize_count(base, candidate)
            if count >= target:
                best = candidate
                hi = mid - 1
            else:
                lo = mid + 1
        text = best
    return text, tokenize_count(base, text)


TEMPLATE_KWARGS: dict[str, Any] = {"enable_thinking": False}


def stream_chat(base: str, messages: list[dict[str, Any]], max_tokens: int, tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": "local",
        "messages": messages,
        "temperature": 0.35,
        "max_tokens": max_tokens,
        "stream": True,
        "chat_template_kwargs": dict(TEMPLATE_KWARGS),
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first = None
    chunks: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    finish = ""
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            event = json.loads(body)
            if event.get("usage"):
                usage = event["usage"]
            choice = (event.get("choices") or [{}])[0]
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            content = delta.get("content") or ""
            if content:
                if first is None:
                    first = time.perf_counter()
                chunks.append(content)
            for call in delta.get("tool_calls") or []:
                tool_calls.append(call)
    ended = time.perf_counter()
    text = "".join(chunks)
    ttft = None if first is None else first - started
    gen_s = None if first is None else max(1e-6, ended - first)
    # Token count of the visible answer, not including the prompt.
    out_tokens = tokenize_count(base, text) if text else 0
    tps = None if not gen_s or out_tokens <= 1 else (out_tokens - 1) / gen_s
    return {
        "ttft_s": None if ttft is None else round(ttft, 4),
        "total_s": round(ended - started, 4),
        "text": text,
        "output_tokens": out_tokens,
        "tok_s": None if tps is None else round(tps, 2),
        "finish_reason": finish,
        "tool_calls": tool_calls,
        "usage": usage,
    }


def gpu() -> dict[str, float] | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            check=False,
            capture_output=True,
            text=True,
            timeout=4,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    used, free, total = [float(part.strip()) for part in proc.stdout.strip().split(",")]
    return {"used_mib": used, "free_mib": free, "total_mib": total}


def rss_mib(pid: int) -> float | None:
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            return round(int(line.split()[1]) / 1024.0, 1)
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8108")
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--template-kwargs",
        default='{"enable_thinking": false}',
        help="JSON object merged into chat_template_kwargs. Production Jarvis sends enable_thinking false.",
    )
    parser.add_argument("--ttft-max-tokens", type=int, default=16)
    parser.add_argument("--decode-max-tokens", type=int, default=160)
    args = parser.parse_args()
    base = args.base.rstrip("/")
    template_kwargs = json.loads(args.template_kwargs)
    global TEMPLATE_KWARGS
    TEMPLATE_KWARGS = template_kwargs

    report: dict[str, Any] = {
        "label": args.label,
        "base": base,
        "pid": args.pid,
        "gpu_idle": gpu(),
        "rss_mib_idle": rss_mib(args.pid),
    }

    # Warm the server once so the timed runs are not cold-start loads.
    stream_chat(base, [{"role": "user", "content": "Antworte nur mit OK."}], 8)

    ttft_rows = []
    for target in (100, 1000, 4000):
        prompt, count = prompt_of_tokens(base, target)
        runs = []
        for run_index in range(3):
            # A unique prefix keeps llama.cpp from answering the next run out of the prompt cache.
            nonce = f"Messlauf {target}-{run_index}-{time.time_ns()}."
            result = stream_chat(
                base,
                [
                    {"role": "system", "content": "Antworte knapp."},
                    {"role": "user", "content": nonce + "\n" + prompt + "\nNenne nur die Zahl 7."},
                ],
                args.ttft_max_tokens,
            )
            runs.append({"ttft_s": result["ttft_s"], "finish_reason": result["finish_reason"], "text": result["text"][:80]})
        values = [row["ttft_s"] for row in runs if row["ttft_s"] is not None]
        ttft_rows.append(
            {
                "target_tokens": target,
                "prompt_tokens": count,
                "runs": runs,
                "ttft_first_s": values[0] if values else None,
                "ttft_median_s": sorted(values)[len(values) // 2] if values else None,
            }
        )
    report["ttft"] = ttft_rows

    decode = stream_chat(
        base,
        [{"role": "user", "content": "Schreibe einen sachlichen deutschen Absatz mit etwa 120 Wörtern über lokale Sprachmodelle."}],
        args.decode_max_tokens,
    )
    report["decode"] = {
        "tok_s": decode["tok_s"],
        "output_tokens": decode["output_tokens"],
        "ttft_s": decode["ttft_s"],
        "total_s": decode["total_s"],
        "text": decode["text"],
        "finish_reason": decode["finish_reason"],
    }
    report["gpu_after_decode"] = gpu()
    report["rss_mib_after_decode"] = rss_mib(args.pid)

    german = stream_chat(
        base,
        [{"role": "user", "content": "Antworte auf Deutsch in zwei vollständigen Sätzen: Warum ist der Himmel blau?"}],
        120,
    )
    english = stream_chat(
        base,
        [{"role": "user", "content": "Answer in two English sentences: why is the sky blue?"}],
        120,
    )
    report["german"] = german["text"]
    report["english"] = english["text"]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Add two integers.",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"],
                },
            },
        }
    ]
    tool = stream_chat(
        base,
        [{"role": "user", "content": "Was ist 17 plus 25? Rufe calculator auf und rechne nicht selbst."}],
        80,
        tools=tools,
    )
    assembled_name = ""
    assembled_args = ""
    for call in tool["tool_calls"]:
        function = call.get("function") or {}
        if function.get("name"):
            assembled_name = str(function["name"])
        assembled_args += str(function.get("arguments") or "")
    report["tool_call"] = {
        "text": tool["text"],
        "tool_calls": tool["tool_calls"],
        "finish_reason": tool["finish_reason"],
        "native_tool_call": bool(tool["tool_calls"]),
        "name": assembled_name,
        "arguments": assembled_args,
    }

    coding = stream_chat(
        base,
        [{"role": "user", "content": "Schreibe nur eine Python-Funktion is_palindrome(text: str) -> bool. Ignoriere Großschreibung und Leerzeichen. Keine Erklärung."}],
        180,
    )
    report["coding"] = coding["text"]

    agent = stream_chat(
        base,
        [
            {"role": "user", "content": "Lies den Wert mit dem Werkzeug und sage danach nur die Summe aus Werkzeugwert und 3."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "calculator", "arguments": "{\"a\": 4, \"b\": 0}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "{\"result\": 4}"},
        ],
        40,
        tools=tools,
    )
    report["agent_followup"] = agent["text"]

    # Context probe: fill most of a long window and ask for a marker already in the prompt.
    marker = "RAUMNUMMER-4821"
    long_prompt, long_count = prompt_of_tokens(base, 3500)
    context = stream_chat(
        base,
        [{"role": "user", "content": long_prompt + f"\nDie geheime Marke ist {marker}. Nenne nur die Marke."}],
        24,
    )
    report["context"] = {
        "prompt_tokens": long_count,
        "reply": context["text"],
        "recalled": marker in context["text"],
        "finish_reason": context["finish_reason"],
    }
    report["gpu_final"] = gpu()
    report["rss_mib_final"] = rss_mib(args.pid)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("label", "ttft", "decode", "tool_call", "context", "gpu_final", "rss_mib_final")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

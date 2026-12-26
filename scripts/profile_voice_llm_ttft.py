#!/usr/bin/env python3
"""Warm LLM TTFT decomposition for production voice config (no STT / no TTS audio).

Uses the same body Jarvis voice turns send: fast system + VOICE_RULE, effort=low,
max_tokens=384, max_thinking_tokens=64, temperature=0.35.

Client marks are measured from SSE deltas. Server prefill/generation marks come from
usage.jarvis_timing when the LAMQ CUDA overlay exposes them; otherwise labeled null.

Writes /tmp/jarvis-ttft-profile/voice_llm_ttft_profile.json
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

from llm_service import PRESETS, VOICE_MAX_TOKENS, VOICE_RULE, VOICE_MAX_THINKING_TOKENS_DEFAULT
from tts_service import SentenceStreamer

PROMPTS = [
    "Was ist zwei plus zwei?",
    "Warum ist der Himmel blau? Kurz.",
    "Was ergibt fünf mal sechs?",
    "Wer schrieb Faust?",
    "Erkläre kurz, was RAM ist.",
    "Sag kurz guten Abend.",
]

SYSTEM = f"{PRESETS['fast'].system} {VOICE_RULE}"
OUT = Path("/tmp/jarvis-ttft-profile/voice_llm_ttft_profile.json")


def _pct(vals: list[float], p: float) -> float | None:
    s = sorted(v for v in vals if v is not None)
    if not s:
        return None
    return s[int(round((p / 100) * (len(s) - 1)))]


def _ms(marks: dict[str, float], a: str, b: str) -> float | None:
    if a not in marks or b not in marks:
        return None
    return round((marks[b] - marks[a]) * 1000.0, 1)


def _run(prompt: str) -> dict:
    body = {
        "model": "8.9GB",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "stream": True,
        "temperature": 0.35,
        "max_tokens": VOICE_MAX_TOKENS,
        "reasoning_effort": "low",
        "max_thinking_tokens": VOICE_MAX_THINKING_TOKENS_DEFAULT,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8098/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    marks: dict[str, float] = {"client_request_start": time.perf_counter()}
    reason_chars = content_chars = 0
    parts: list[str] = []
    server_timing: dict | None = None
    first_tts_at: float | None = None

    def _on_tts(text: str) -> None:
        nonlocal first_tts_at
        if first_tts_at is None:
            first_tts_at = time.perf_counter()
            marks["first_tts_enqueue"] = first_tts_at

    streamer = SentenceStreamer(_on_tts)
    with urllib.request.urlopen(req, timeout=180) as resp:
        marks.setdefault("http_response_headers", time.perf_counter())
        buf = b""
        while True:
            chunk = resp.read(256)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    streamer.flush()
                    return _row(
                        prompt, marks, reason_chars, content_chars, parts, server_timing, body
                    )
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if isinstance(event.get("usage"), dict):
                    timing = event["usage"].get("jarvis_timing")
                    if isinstance(timing, dict):
                        server_timing = timing
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    for key in ("reasoning_content", "reasoning", "thinking", "reasoning_text"):
                        val = delta.get(key) or ""
                        if val:
                            reason_chars += len(str(val))
                            marks.setdefault("first_reasoning_token", time.perf_counter())
                            marks["last_reasoning_token"] = time.perf_counter()
                    text = delta.get("content") or ""
                    if text:
                        content_chars += len(text)
                        marks.setdefault("first_content_token", time.perf_counter())
                        marks.setdefault("first_llm_token", marks["first_content_token"])
                        parts.append(str(text))
                        streamer.feed(str(text))
    streamer.flush()
    return _row(prompt, marks, reason_chars, content_chars, parts, server_timing, body)


def _row(
    prompt: str,
    marks: dict[str, float],
    reason_chars: int,
    content_chars: int,
    parts: list[str],
    server_timing: dict | None,
    body: dict,
) -> dict:
    stages = {
        "client_to_http_headers_ms": _ms(marks, "client_request_start", "http_response_headers"),
        "client_to_first_reasoning_ms": _ms(marks, "client_request_start", "first_reasoning_token"),
        "first_reasoning_to_last_reasoning_ms": _ms(
            marks, "first_reasoning_token", "last_reasoning_token"
        ),
        "first_reasoning_to_first_content_ms": _ms(
            marks, "first_reasoning_token", "first_content_token"
        ),
        "last_reasoning_to_first_content_ms": _ms(
            marks, "last_reasoning_token", "first_content_token"
        ),
        "client_to_first_content_ms": _ms(marks, "client_request_start", "first_content_token"),
        "first_content_to_first_tts_ms": _ms(marks, "first_content_token", "first_tts_enqueue"),
        "client_to_first_tts_ms": _ms(marks, "client_request_start", "first_tts_enqueue"),
    }
    prefill_ms = None if not server_timing else server_timing.get("prefill_ms")
    return {
        "prompt": prompt,
        "stages_ms": stages,
        "reasoning_chars": reason_chars,
        "content_chars": content_chars,
        "preview": "".join(parts)[:160],
        "server_timing": server_timing,
        "prefill_ms": prefill_ms,
        "unavailable": {
            "lamq_http_received": "not exposed by runtime_mlx HTTP layer",
            "prefill_ms": None
            if prefill_ms is None
            else "measured",
            "generation_start": None
            if not server_timing or server_timing.get("generation_start_unix") is None
            else "measured_engine_run",
        },
        "config": {
            "reasoning_effort": body["reasoning_effort"],
            "max_tokens": body["max_tokens"],
            "max_thinking_tokens": body["max_thinking_tokens"],
            "temperature": body["temperature"],
        },
    }


def main() -> int:
    print("warmup")
    _run(PROMPTS[0])
    rows = []
    for prompt in PROMPTS[:5]:
        row = _run(prompt)
        rows.append(row)
        print(
            "warm",
            row["stages_ms"].get("client_to_first_content_ms"),
            "reason_span",
            row["stages_ms"].get("first_reasoning_to_first_content_ms"),
            "prefill",
            row.get("prefill_ms"),
            row["preview"][:50],
        )

    def collect(key: str) -> list[float]:
        return [r["stages_ms"][key] for r in rows if r["stages_ms"].get(key) is not None]

    prefill_vals = [r["prefill_ms"] for r in rows if r.get("prefill_ms") is not None]
    summary = {
        "n_warm": len(rows),
        "config": rows[0]["config"] if rows else {},
        "client_to_first_content_ms": {
            "p50": _pct(collect("client_to_first_content_ms"), 50),
            "p95": _pct(collect("client_to_first_content_ms"), 95),
        },
        "client_to_first_reasoning_ms": {
            "p50": _pct(collect("client_to_first_reasoning_ms"), 50),
            "p95": _pct(collect("client_to_first_reasoning_ms"), 95),
        },
        "first_reasoning_to_first_content_ms": {
            "p50": _pct(collect("first_reasoning_to_first_content_ms"), 50),
            "p95": _pct(collect("first_reasoning_to_first_content_ms"), 95),
        },
        "first_reasoning_to_last_reasoning_ms": {
            "p50": _pct(collect("first_reasoning_to_last_reasoning_ms"), 50),
            "p95": _pct(collect("first_reasoning_to_last_reasoning_ms"), 95),
        },
        "first_content_to_first_tts_ms": {
            "p50": _pct(collect("first_content_to_first_tts_ms"), 50),
            "p95": _pct(collect("first_content_to_first_tts_ms"), 95),
        },
        "client_to_http_headers_ms": {
            "p50": _pct(collect("client_to_http_headers_ms"), 50),
            "p95": _pct(collect("client_to_http_headers_ms"), 95),
        },
        "prefill_ms": {
            "p50": _pct(prefill_vals, 50),
            "p95": _pct(prefill_vals, 95),
            "n": len(prefill_vals),
            "note": "null when overlay jarvis_timing absent (restart LAMQ with overlay)",
        },
        "unavailable": [
            "lamq_http_received (runtime_mlx HTTP accept — not in CUDA overlay)",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, indent=2))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

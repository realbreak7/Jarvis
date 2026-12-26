#!/usr/bin/env python3
"""Warm TTFT bench for voice-shaped requests with max_thinking_tokens budgets.

Requires LookAtMyQuant CUDA serve restarted with Jarvis `lamq_overlay` on PYTHONPATH
(see scripts/restart_lamq_with_thinkcap.sh). Does not change production defaults.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path

PROMPTS = [
    "Was ist zwei plus zwei?",
    "Warum ist der Himmel blau? Kurz.",
    "Was ergibt fünf mal sechs?",
    "Wer schrieb Faust?",
    "Erkläre kurz, was RAM ist.",
    "Sag kurz guten Abend.",
    "Wie heißt die Hauptstadt von Frankreich?",
    "Was ist drei plus fünf?",
]
SYSTEM = (
    "Du bist JARVIS. Antworte ausschließlich auf Deutsch, präzise und direkt. "
    "Antworte gesprochen und sofort: höchstens zwei kurze Sätze, "
    "kein Markdown, keine Listen, keine Emojis, keine Vorreden. "
    "Schreibe Zahlen und Abkürzungen aus. "
    "Interne Überlegungen auf das Nötigste begrenzen; schnell zur Antwort kommen."
)
BAD = re.compile(r"(?i)(\bthe user\b|\bsystem prompt\b|^user\b|\bi need to\b|user대답)")
BUDGETS = (None, 64, 128, 256)


def _ok(text: str) -> bool:
    t = " ".join(text.split()).strip()
    return bool(t) and len(t) <= 280 and not BAD.search(t)


def _pct(vals: list[float], p: float) -> float | None:
    s = sorted(v for v in vals if v is not None)
    if not s:
        return None
    return s[int(round((p / 100) * (len(s) - 1)))]


def _run(prompt: str, budget: int | None) -> dict:
    body: dict = {
        "model": "8.9GB",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "stream": True,
        "temperature": 0.35,
        "max_tokens": 384,
        "reasoning_effort": "low",
    }
    if budget is not None:
        body["max_thinking_tokens"] = budget
    req = urllib.request.Request(
        "http://127.0.0.1:8098/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    reason = content = 0
    first = None
    parts: list[str] = []
    with urllib.request.urlopen(req, timeout=180) as resp:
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
                    text = "".join(parts)
                    return {
                        "budget": budget,
                        "prompt": prompt,
                        "ttft_ms": None if first is None else round((first - t0) * 1000, 1),
                        "done_ms": round((time.perf_counter() - t0) * 1000, 1),
                        "reasoning_chars": reason,
                        "content_chars": content,
                        "preview": text[:140],
                        "ok": _ok(text),
                    }
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                delta = (event.get("choices") or [{}])[0].get("delta") or {}
                for key in ("reasoning_content", "reasoning", "thinking", "reasoning_text"):
                    val = delta.get(key) or ""
                    if val:
                        reason += len(val)
                text = delta.get("content") or ""
                if text:
                    if first is None:
                        first = time.perf_counter()
                    content += len(text)
                    parts.append(text)
    text = "".join(parts)
    return {
        "budget": budget,
        "prompt": prompt,
        "ttft_ms": None if first is None else round((first - t0) * 1000, 1),
        "done_ms": round((time.perf_counter() - t0) * 1000, 1),
        "reasoning_chars": reason,
        "content_chars": content,
        "preview": text[:140],
        "ok": _ok(text),
    }


def main() -> int:
    print("warmup baseline")
    _run(PROMPTS[0], None)
    rows: list[dict] = []
    for budget in BUDGETS:
        label = "baseline" if budget is None else f"budget_{budget}"
        print("phase", label)
        for prompt in PROMPTS:
            row = _run(prompt, budget)
            rows.append(row)
            print(
                label,
                row["ttft_ms"],
                "reason_chars",
                row["reasoning_chars"],
                "ok",
                row["ok"],
                row["preview"][:60],
            )
    summary = {}
    for budget in BUDGETS:
        xs = [r["ttft_ms"] for r in rows if r["budget"] == budget]
        rs = [r["reasoning_chars"] for r in rows if r["budget"] == budget]
        key = "baseline" if budget is None else f"budget_{budget}"
        summary[key] = {
            "ttft_p50": _pct(xs, 50),
            "ttft_p95": _pct(xs, 95),
            "reason_chars_p50": _pct(rs, 50),
            "reason_chars_p95": _pct(rs, 95),
            "quality": sum(1 for r in rows if r["budget"] == budget and r["ok"]),
            "n": len(xs),
        }
    out = {"summary": summary, "rows": rows}
    path = Path("/tmp/jarvis-ttft-profile/think_cap_voice_bench.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, indent=2))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

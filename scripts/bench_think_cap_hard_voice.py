#!/usr/bin/env python3
"""Hard German voice quality + TTFT: baseline (no budget) vs max_thinking_tokens=64.

Categories: multi-step, technical, math, follow-ups, longer conversational.
Does not change production defaults.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path

SYSTEM = (
    "Du bist JARVIS. Antworte ausschließlich auf Deutsch, präzise und direkt. "
    "Antworte gesprochen und sofort: höchstens zwei kurze Sätze, "
    "kein Markdown, keine Listen, keine Emojis, keine Vorreden. "
    "Schreibe Zahlen und Abkürzungen aus. "
    "Interne Überlegungen auf das Nötigste begrenzen; schnell zur Antwort kommen."
)

# (category, prompt, optional prior user/assistant turns for follow-ups)
CASES: list[tuple[str, str, list[dict[str, str]]]] = [
    ("math", "Wenn ein Zug mit 90 km/h 45 Minuten fährt, wie weit kommt er?", []),
    ("math", "Löse kurz: 3x plus 5 gleich 20. Was ist x?", []),
    ("math", "Was ist 17 mal 23? Nur das Ergebnis und ein kurzer Rechenweg.", []),
    ("multistep", "Ich habe Milch, Eier und Mehl. Kann ich Pfannkuchen machen, und was fehlt noch?", []),
    ("multistep", "Plane in zwei Sätzen einen kurzen Abend: Sport, Abendessen, Lesen.", []),
    ("multistep", "Vergleiche kurz Bus und Bahn für den Weg zur Arbeit bei Regen.", []),
    ("technical", "Erkläre kurz, was ein GPU-KV-Cache ist und warum er Speicher braucht.", []),
    ("technical", "Was unterscheidet TCP und UDP in einem Satzpaar?", []),
    ("technical", "Warum braucht ein Transformer Attention, kurz und verständlich?", []),
    ("followup", "Und wie viel sind das in Metern?", [
        {"role": "user", "content": "Ein Brett ist 2,5 Meter lang."},
        {"role": "assistant", "content": "Das Brett ist zweieinhalb Meter lang."},
    ]),
    ("followup", "Welche Farbe hatte ich gerade genannt?", [
        {"role": "user", "content": "Merke dir: Mein Lieblingsauto ist blau."},
        {"role": "assistant", "content": "Alles klar, dein Lieblingsauto ist blau."},
    ]),
    ("followup", "Passt das auch für Vegetarier?", [
        {"role": "user", "content": "Ich koche heute Pasta Carbonara."},
        {"role": "assistant", "content": "Gute Wahl, Carbonara ist schnell und sättigend."},
    ]),
    ("long_conv", "Erzähl mir in zwei Sätzen, wie du mir morgen bei einer Präsentation helfen kannst.", []),
    ("long_conv", "Ich bin gestresst und habe wenig Zeit. Was soll ich als Erstes tun?", []),
    ("long_conv", "Fasse zusammen, worauf ich bei einem ersten Jobinterview achten sollte.", []),
]

BAD = re.compile(
    r"(?i)(\bthe user\b|\bsystem prompt\b|^user\b|\bi need to\b|\blet me\b|user대답|"
    r"chain of thought|as an ai|als ki\b)"
)


def _ok(text: str) -> bool:
    t = " ".join(text.split()).strip()
    if not t or len(t) > 320 or BAD.search(t):
        return False
    # Spoken answers should stay short: prefer ≤3 sentence-ish stops.
    stops = len(re.findall(r"[.!?…]", t))
    return stops <= 4


def _pct(vals: list[float], p: float) -> float | None:
    s = sorted(v for v in vals if v is not None)
    if not s:
        return None
    return s[int(round((p / 100) * (len(s) - 1)))]


def _run(category: str, prompt: str, history: list[dict[str, str]], budget: int | None) -> dict:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM}, *history, {"role": "user", "content": prompt}]
    body: dict = {
        "model": "8.9GB",
        "messages": messages,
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
                        "category": category,
                        "budget": budget,
                        "prompt": prompt,
                        "ttft_ms": None if first is None else round((first - t0) * 1000, 1),
                        "done_ms": round((time.perf_counter() - t0) * 1000, 1),
                        "reasoning_chars": reason,
                        "content_chars": content,
                        "preview": text[:180],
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
        "category": category,
        "budget": budget,
        "prompt": prompt,
        "ttft_ms": None if first is None else round((first - t0) * 1000, 1),
        "done_ms": round((time.perf_counter() - t0) * 1000, 1),
        "reasoning_chars": reason,
        "content_chars": content,
        "preview": text[:180],
        "ok": _ok(text),
    }


def main() -> int:
    print("warmup")
    _run("warmup", "Sag kurz hallo.", [], 64)
    rows: list[dict] = []
    for budget in (None, 64):
        label = "baseline" if budget is None else "budget_64"
        print("phase", label)
        for category, prompt, history in CASES:
            row = _run(category, prompt, history, budget)
            rows.append(row)
            print(label, category, row["ttft_ms"], "ok", row["ok"], "reason", row["reasoning_chars"], row["preview"][:70])

    def summarize(budget: int | None) -> dict:
        subset = [r for r in rows if r["budget"] == budget]
        xs = [r["ttft_ms"] for r in subset]
        by_cat: dict[str, dict] = {}
        for cat in sorted({r["category"] for r in subset}):
            crows = [r for r in subset if r["category"] == cat]
            by_cat[cat] = {
                "n": len(crows),
                "quality": sum(1 for r in crows if r["ok"]),
                "ttft_p50": _pct([r["ttft_ms"] for r in crows], 50),
            }
        return {
            "n": len(subset),
            "quality": sum(1 for r in subset if r["ok"]),
            "ttft_p50": _pct(xs, 50),
            "ttft_p95": _pct(xs, 95),
            "reason_p50": _pct([r["reasoning_chars"] for r in subset], 50),
            "by_category": by_cat,
        }

    summary = {"baseline": summarize(None), "budget_64": summarize(64)}
    out = {"summary": summary, "rows": rows}
    path = Path("/tmp/jarvis-ttft-profile/think_cap_hard_voice.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, indent=2, ensure_ascii=False))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

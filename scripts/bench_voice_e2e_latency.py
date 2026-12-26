#!/usr/bin/env python3
"""End-to-end voice latency: transcript_final/EOS → Killian audible playback.

Mirrors gui voice stages after STT:
  end_of_speech/transcript_final → first_llm_token → first_tts_enqueue → playback_start

Fresh EdgeTTSService per trial (avoids cancel-stuck sessions). Killian default.
STT is excluded (transcript already final). Use --play for real device playback.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tts_service import EdgeTTSService, SentenceStreamer  # noqa: E402

SYSTEM = (
    "Du bist JARVIS. Antworte ausschließlich auf Deutsch, präzise und direkt. "
    "Antworte gesprochen und sofort: höchstens zwei kurze Sätze, "
    "kein Markdown, keine Listen, keine Emojis, keine Vorreden. "
    "Schreibe Zahlen und Abkürzungen aus. "
    "Interne Überlegungen auf das Nötigste begrenzen; schnell zur Antwort kommen."
)

PROMPTS = [
    "Wie wird das Wetter morgen?",
    "Was ist zweiunddreißig plus achtzehn?",
    "Erkläre kurz, was ein Router macht.",
    "Plane in zwei Sätzen meinen Feierabend.",
]


def _pct(vals: list[float | None], p: float) -> float | None:
    s = sorted(v for v in vals if v is not None)
    if not s:
        return None
    return s[int(round((p / 100) * (len(s) - 1)))]


def _run_one(prompt: str, budget: int | None, *, play: bool) -> dict:
    if not play:
        os.environ["JARVIS_TTS_PCM"] = "0"

    marks: dict[str, float] = {}
    t_eos = time.perf_counter()
    marks["end_of_speech"] = t_eos
    marks["transcript_final"] = t_eos

    ready = threading.Event()
    err_box: dict[str, str | None] = {"err": None}
    rid = int(time.time() * 1000) % 1_000_000

    def on_status(status: str, request_id=None) -> None:  # noqa: ANN001
        if status == "SPEAKING" and "playback_start" not in marks:
            marks["playback_start"] = time.perf_counter()
            ready.set()
        if str(status).startswith("TTS ERROR"):
            err_box["err"] = status
            ready.set()

    def on_first_audio(request_id) -> None:  # noqa: ANN001
        if "first_audio_write" not in marks:
            marks["first_audio_write"] = time.perf_counter()
        if "playback_start" not in marks:
            marks["playback_start"] = marks["first_audio_write"]
        ready.set()

    tts = EdgeTTSService(
        on_status=on_status,
        on_level=lambda _level: None,
        on_first_audio=on_first_audio,
    )
    if not play:
        tts._prefer_pcm = False
    tts.warm()
    tts.activate(rid)

    enqueue_lock = threading.Lock()

    def dispatch(sentence: str) -> None:
        with enqueue_lock:
            if "first_tts_enqueue" not in marks:
                marks["first_tts_enqueue"] = time.perf_counter()
        tts.speak(sentence, rid)

    streamer = SentenceStreamer(dispatch)
    reason = content = 0
    parts: list[str] = []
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
    with urllib.request.urlopen(req, timeout=180) as resp:
        buf = b""
        done = False
        while not done:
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
                    done = True
                    break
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
                    if "first_llm_token" not in marks:
                        marks["first_llm_token"] = time.perf_counter()
                    content += len(text)
                    parts.append(text)
                    streamer.feed(text)

    # Wait for audible start; allow Edge network + decode.
    ok = ready.wait(timeout=60)
    if play and ok:
        time.sleep(0.6)
    tts.cancel(rid)
    time.sleep(0.15)
    tts.stop()

    def delta_ms(a: str, b: str) -> float | None:
        if a not in marks or b not in marks:
            return None
        return round((marks[b] - marks[a]) * 1000, 1)

    return {
        "prompt": prompt,
        "budget": budget,
        "ok": bool(ok and "playback_start" in marks),
        "sent_max_thinking_tokens": "max_thinking_tokens" in body,
        "budget_value": body.get("max_thinking_tokens"),
        "preview": "".join(parts).strip()[:160],
        "reasoning_chars": reason,
        "content_chars": content,
        "tts_error": err_box["err"],
        "voice": tts.voice,
        "stages_ms": {
            "eos_to_first_llm_ms": delta_ms("end_of_speech", "first_llm_token"),
            "first_llm_to_first_tts_ms": delta_ms("first_llm_token", "first_tts_enqueue"),
            "first_tts_to_playback_ms": delta_ms("first_tts_enqueue", "playback_start"),
            "eos_to_audible_ms": delta_ms("end_of_speech", "playback_start"),
        },
    }


def main() -> int:
    play = "--play" in sys.argv
    print("warmup llm")
    # Cheap warm completion with budget.
    body = {
        "model": "8.9GB",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Sag kurz hallo."},
        ],
        "stream": False,
        "temperature": 0.35,
        "max_tokens": 64,
        "reasoning_effort": "low",
        "max_thinking_tokens": 64,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8098/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        resp.read()

    rows: list[dict] = []
    for budget in (None, 64):
        label = "baseline" if budget is None else "budget_64"
        print("phase", label, "play" if play else "no-play")
        for prompt in PROMPTS:
            row = _run_one(prompt, budget, play=play)
            rows.append(row)
            print(
                label,
                "eos_audible",
                row["stages_ms"].get("eos_to_audible_ms"),
                "llm",
                row["stages_ms"].get("eos_to_first_llm_ms"),
                "ok",
                row["ok"],
                "budget_sent",
                row["budget_value"],
                row["preview"][:55],
            )

    def summarize(budget: int | None) -> dict:
        subset = [r for r in rows if r["budget"] == budget]
        return {
            "n": len(subset),
            "ok": sum(1 for r in subset if r["ok"]),
            "eos_to_audible_p50_ms": _pct([r["stages_ms"].get("eos_to_audible_ms") for r in subset], 50),
            "eos_to_audible_p95_ms": _pct([r["stages_ms"].get("eos_to_audible_ms") for r in subset], 95),
            "eos_to_first_llm_p50_ms": _pct([r["stages_ms"].get("eos_to_first_llm_ms") for r in subset], 50),
            "first_tts_to_playback_p50_ms": _pct(
                [r["stages_ms"].get("first_tts_to_playback_ms") for r in subset], 50
            ),
            "all_voice_requests_sent_expected_budget": all(
                (r["budget_value"] == budget) if budget is not None else (r["budget_value"] is None)
                for r in subset
            ),
            "voice": subset[0]["voice"] if subset else None,
        }

    summary = {"baseline": summarize(None), "budget_64": summarize(64)}
    out = {
        "summary": summary,
        "rows": rows,
        "note": (
            "EOS starts at transcript_final (STT excluded). "
            "eos_to_audible_ms = LLM TTFT + sentence cut + Killian first audio/playback."
        ),
    }
    path = Path("/tmp/jarvis-ttft-profile/voice_e2e_latency.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, indent=2, ensure_ascii=False))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

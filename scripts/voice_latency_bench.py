#!/usr/bin/env python3
"""Measure voice-pipeline stage latencies with real Edge-TTS (and optional mic/play).

Does not invent numbers. Prints structured JSON. Distinguishes cold vs warm.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tts_service import EdgeTTSService, SentenceStreamer  # noqa: E402


def bench_sentence_streamer() -> dict:
    chunks = [
        "Guten Tag, ",
        "ich prüfe die Latenz. ",
        "Danach folgt ein längerer zweiter Satz mit mehr Inhalt für die Warteschlange.",
    ]
    times: list[float] = []
    first_at = {"t": None}

    def dispatch(_text: str) -> None:
        if first_at["t"] is None:
            first_at["t"] = time.perf_counter()

    t0 = time.perf_counter()
    streamer = SentenceStreamer(dispatch)
    for chunk in chunks:
        streamer.feed(chunk)
        times.append(time.perf_counter() - t0)
    streamer.flush()
    return {
        "first_dispatch_ms": None if first_at["t"] is None else round((first_at["t"] - t0) * 1000, 1),
        "feed_elapsed_ms": [round(v * 1000, 1) for v in times],
    }


async def _edge_first_byte_ms(text: str, voice: str) -> float:
    import edge_tts

    t0 = time.perf_counter()
    communicate = edge_tts.Communicate(text, voice)
    async for part in communicate.stream():
        if part["type"] == "audio" and part.get("data"):
            return round((time.perf_counter() - t0) * 1000, 1)
    return round((time.perf_counter() - t0) * 1000, 1)


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def bench_edge_network(repeats: int) -> dict:
    """Edge-TTS network → first MP3 byte (no local player required)."""
    voice = os.getenv("JARVIS_EDGE_VOICE", "de-DE-KillianNeural")
    samples = []
    for index in range(repeats):
        try:
            ms = asyncio.run(_edge_first_byte_ms("Kurzer Latenztest eins.", voice))
            samples.append({"cold": index == 0, "ok": True, "first_mp3_byte_ms": ms})
        except Exception as error:
            samples.append({"cold": index == 0, "ok": False, "error": str(error)})
    vals = [s["first_mp3_byte_ms"] for s in samples if s.get("first_mp3_byte_ms") is not None]
    warm = vals[1:] if len(vals) > 1 else vals
    return {
        "samples": samples,
        "cold_ms": vals[0] if vals else None,
        "warm_p50_ms": _pct(warm, 50),
        "warm_p95_ms": _pct(warm, 95),
    }


def bench_tts_playback(repeats: int, play: bool) -> dict:
    events: list[dict] = []
    ready = threading.Event()
    if not play:
        os.environ["JARVIS_TTS_PCM"] = "0"

    def on_status(status: str, request_id=None) -> None:  # noqa: ANN001
        events.append({"t": time.perf_counter(), "status": status, "id": request_id})
        if status == "SPEAKING" or str(status).startswith("TTS ERROR"):
            ready.set()

    def on_first_audio(request_id) -> None:  # noqa: ANN001
        events.append({"t": time.perf_counter(), "status": "FIRST_AUDIO", "id": request_id})
        ready.set()

    service = EdgeTTSService(
        on_status=on_status,
        on_level=lambda _level: None,
        on_first_audio=on_first_audio,
    )
    if not play:
        service._prefer_pcm = False

    samples = []
    for index in range(repeats):
        ready.clear()
        before = len(events)
        rid = 1000 + index
        t0 = time.perf_counter()
        service.activate(rid)
        service.speak("Kurzer Latenztest eins.", rid)
        ok = ready.wait(timeout=30)
        t_speak = time.perf_counter()
        time.sleep(0.35 if play else 0.1)
        service.cancel(rid)
        time.sleep(0.05)
        slice_events = events[before:]
        first_audio = next((e for e in slice_events if e["status"] in {"FIRST_AUDIO", "SPEAKING"}), None)
        err = next((e for e in slice_events if str(e["status"]).startswith("TTS ERROR")), None)
        samples.append(
            {
                "cold": index == 0,
                "ok": bool(first_audio),
                "enqueue_to_speaking_ms": None
                if not first_audio
                else round((first_audio["t"] - t0) * 1000, 1),
                "wall_ms": round((t_speak - t0) * 1000, 1),
                "error": None if not err else err["status"],
            }
        )
    prefer = service._prefer_pcm
    service.stop()
    warm = [s["enqueue_to_speaking_ms"] for s in samples if s["enqueue_to_speaking_ms"] is not None]
    warm_vals = warm[1:] if len(warm) > 1 else warm
    return {
        "samples": samples,
        "warm_p50_ms": _pct(warm_vals, 50),
        "warm_p95_ms": _pct(warm_vals, 95),
        "cold_ms": samples[0]["enqueue_to_speaking_ms"] if samples else None,
        "pcm_preferred": prefer,
    }


def bench_mic_optional(seconds: float) -> dict:
    try:
        import numpy as np
        import sounddevice as sd
    except Exception as error:
        return {"error": f"import: {error}"}
    try:
        t0 = time.perf_counter()
        audio = sd.rec(int(seconds * 16000), samplerate=16000, channels=1, dtype="float32")
        sd.wait()
        elapsed = time.perf_counter() - t0
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        return {
            "capture_s": seconds,
            "wall_ms": round(elapsed * 1000, 1),
            "rms": round(rms, 5),
            "input_device": str(sd.default.device),
        }
    except Exception as error:
        return {"error": str(error)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tts-repeats", type=int, default=3)
    parser.add_argument("--play", action="store_true", help="Play TTS through the local audio device")
    parser.add_argument("--mic", type=float, default=0.0, help="Optional mic capture seconds")
    args = parser.parse_args()

    report = {
        "sentence_streamer": bench_sentence_streamer(),
        "edge_network": bench_edge_network(max(1, args.tts_repeats)),
        "tts_playback": bench_tts_playback(max(1, args.tts_repeats), play=args.play),
    }
    if args.mic > 0:
        report["mic"] = bench_mic_optional(args.mic)

    out = Path(tempfile.gettempdir()) / "jarvis-voice-latency-bench.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

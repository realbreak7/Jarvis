#!/usr/bin/env python3
"""Host continuity check for response-level callback PCM playback.

Uses synthetic non-zero fragments so interior silence is always an inserted gap
(not natural quiet from a speech WAV).

Cases:
  1) five back-to-back fragments — must be gap-free, bit-exact
  2) five fragments with short 30 ms producer delays
  3) genuine 350 ms stall inside a fragment
  4) cancel mid-response
  5) ear-check: diag WAV as one continuous push (optional)

  .venv/bin/python scripts/verify_pcm_player_host.py
"""

from __future__ import annotations

import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pcm_player import CallbackPcmPlayer  # noqa: E402


def save_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    i16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(i16.tobytes())


def silence_runs(audio: np.ndarray, *, thresh: float = 1e-5, min_run: int = 240) -> list[dict]:
    silent = np.abs(audio) < thresh
    runs: list[dict] = []
    start = None
    for i, s in enumerate(silent.tolist()):
        if s and start is None:
            start = i
        elif not s and start is not None:
            length = i - start
            if length >= min_run:
                runs.append(
                    {
                        "start": int(start),
                        "samples": int(length),
                        "ms": round(length * 1000 / 24000, 1),
                    }
                )
            start = None
    if start is not None:
        length = len(audio) - start
        if length >= min_run:
            runs.append(
                {
                    "start": int(start),
                    "samples": int(length),
                    "ms": round(length * 1000 / 24000, 1),
                }
            )
    return runs


def play_parts(
    parts: list[np.ndarray],
    *,
    name: str,
    inter_delay_ms: float = 0.0,
    mid_stall_ms: float = 0.0,
    mid_stall_part: int = 0,
    cancel_after_parts: int | None = None,
    prebuffer_ms: float = 90.0,
) -> dict:
    expected = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    player = CallbackPcmPlayer(
        samplerate=24000,
        blocksize=1024,
        prebuffer_ms=prebuffer_ms,
        capacity_ms=3000,
        tail_blocks=2,
        capture_max_samples=max(int(24000 * 20), expected.size + 48000),
    )
    t0 = time.perf_counter()
    player.start()
    for i, part in enumerate(parts):
        if cancel_after_parts is not None and i >= cancel_after_parts:
            player.clear()
            break
        if i and inter_delay_ms > 0:
            time.sleep(inter_delay_ms / 1000.0)
        if mid_stall_ms > 0 and i == mid_stall_part and part.size > 8000:
            # Prime + play ~200 ms, then stall so the ring goes empty while primed.
            head = int(24000 * 0.20)
            player.write_float32(part[:head])
            # Wait until the head has mostly played before stalling.
            while player.ring.available > int(24000 * 0.02):
                time.sleep(0.005)
            time.sleep(mid_stall_ms / 1000.0)
            player.write_float32(part[head:])
        else:
            player.write_float32(part)
    if cancel_after_parts is None:
        player.mark_end()
        ok = player.wait_drained(40.0)
    else:
        ok = True
    stats = player.stats()
    cap = player.capture_copy()
    player.stop()

    # Strip leading onset silence (prebuffer gate), then compare exact samples.
    max_err = None
    interior: list[dict] = []
    aligned_ok = False
    if cancel_after_parts is None and expected.size:
        # Onset silence then exact speech then optional tail silence.
        thresh = 1e-5
        nz = np.where(np.abs(cap) >= thresh)[0]
        if nz.size:
            start = int(nz[0])
            speech = cap[start : start + expected.size]
            if speech.size == expected.size:
                max_err = float(np.max(np.abs(speech - expected)))
                aligned_ok = max_err < 1e-5
                # Any silence inside the expected speech window is an inserted gap
                # (synthetic fragments are never near-zero).
                interior = silence_runs(speech, min_run=240)
            else:
                max_err = None

    out = ROOT / ".cache" / f"pcm_continuity_{name}.wav"
    save_wav(out, cap)
    return {
        "name": name,
        "drained": ok,
        "pushed": stats.samples_pushed,
        "played": stats.samples_played,
        "match_counts": stats.samples_pushed == stats.samples_played,
        "pa_underflows": stats.pa_underflows,
        "app_underruns": stats.app_underruns,
        "active_underrun_frames": stats.active_underrun_frames,
        "rebuffers": stats.rebuffer_count,
        "max_err": max_err,
        "aligned_ok": aligned_ok,
        "interior_silence_runs": interior,
        "total_ms": round((time.perf_counter() - t0) * 1000, 1),
        "capture_wav": str(out),
    }


def main() -> int:
    # Five synthetic fragments — constant non-zero amplitudes, no natural quiet.
    frag_n = 28032  # same size as prior host test fragments (~1.17 s)
    frags = [
        np.full(frag_n, 0.05 * (i + 1), dtype=np.float32) for i in range(5)
    ]

    results = [
        play_parts(frags, name="back_to_back", inter_delay_ms=0),
        play_parts(frags, name="short_delays_30ms", inter_delay_ms=30),
        play_parts(
            frags,
            name="mid_stall_350ms",
            inter_delay_ms=0,
            mid_stall_ms=350,
            mid_stall_part=2,
        ),
        play_parts(frags, name="cancel_after_2", cancel_after_parts=2),
    ]

    # Ear-check: real diag WAV pushed as one continuous buffer (not fragmented).
    diag = ROOT / ".cache" / "diag_tts_noise_gpu" / "portaudio_playback.wav"
    if diag.is_file():
        with wave.open(str(diag), "rb") as w:
            audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        audio_f = audio.astype(np.float32) / 32768.0
        results.append(play_parts([audio_f], name="diag_continuous"))

    report_path = ROOT / ".cache" / "pcm_player_host_verify.json"
    report_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    print(f"wrote {report_path}", flush=True)

    b2b = results[0]
    delays = results[1]
    stall = results[2]
    ok = (
        b2b["drained"]
        and b2b["pa_underflows"] == 0
        and b2b["match_counts"]
        and b2b["aligned_ok"]
        and len(b2b["interior_silence_runs"]) == 0
        and b2b["app_underruns"] == 0
        and delays["aligned_ok"]
        and delays["app_underruns"] == 0
        and delays["pa_underflows"] == 0
        and stall["app_underruns"] > 0  # genuine stall must be counted
        and stall["pa_underflows"] == 0
        and stall["rebuffers"] == 0  # must resume without a second onset gate
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

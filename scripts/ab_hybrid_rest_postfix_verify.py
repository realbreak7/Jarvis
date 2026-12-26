#!/usr/bin/env python3
"""Fresh CUDA verify AFTER MF1/MF2/queued_seconds/soft-flush fixes.

Writes under .cache/diag_tts_speech_playback/hybrid_verify_postfix/
Does not delete prior hybrid_verify_wavs/LISTEN baselines.
Includes slow_llm run that pauses between sentences to exercise soft-flush.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".cache" / "diag_tts_speech_playback" / "hybrid_verify_postfix"
PRIOR_LISTEN = ROOT / ".cache" / "diag_tts_speech_playback" / "hybrid_verify_wavs" / "LISTEN"
DIAG = ROOT / "scripts" / "diag_tts_speech_playback.py"
PY = ROOT / ".venv" / "bin" / "python"

DEFAULT = (
    "Die Wiedergabe muss wie natürliche Sprache klingen und darf nicht knacken. "
    "Zwischen den einzelnen Sätzen soll der Fluss erhalten bleiben. "
    "Der Callback-Player hält dabei eine einzige durchgehende Sitzung offen. "
    "Wir prüfen außerdem, dass das Ende nicht abgeschnitten wird. "
    "Zum Schluss bestätigen Drain und Idle den sauberen Abschluss der Antwort."
)
VARIETY = (
    "Ja. Die Antwort lautet 42 Punkte. "
    "Schließlich prüfen wir schwierige Endungen wie Möglichkeit und Geschwindigkeit. "
    "Danach kommt eine längere Pause, bevor der letzte Satz mit Aufmerksamkeit endet. "
    "Fertig."
)
SLOW_LLM = DEFAULT  # same text; pauses between sentences exercise soft-flush


def run_diag(name: str, text: str, port: int, *, pause_ms: float = 0.0) -> dict:
    dest = OUT / name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    env = os.environ.copy()
    env["JARVIS_TTS_CHUNK_MODE"] = "hybrid_rest"
    env["JARVIS_TTS_PCM_CAPTURE_S"] = "180"
    env["JARVIS_TTS_PCM_DIAG"] = "1"
    log = dest / "run.log"
    cmd = [
        str(PY),
        str(DIAG),
        "--port",
        str(port),
        "--out-dir",
        str(dest),
        "--text",
        text,
        "--inter-sentence-pause-ms",
        str(pause_ms),
    ]
    t0 = time.perf_counter()
    with log.open("w") as fh:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - t0
    report_path = dest / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {"ok": False}
    report["_verify"] = {
        "name": name,
        "exit_code": proc.returncode,
        "wall_s": round(wall, 3),
        "port": port,
        "pause_ms": pause_ms,
        "log": str(log),
    }
    log_text = log.read_text(errors="replace")
    report["_verify"]["soft_flush_seen"] = "chunk_soft_flush" in log_text
    report["_verify"]["typeerror_seen"] = "TypeError" in log_text
    for line in log_text.splitlines():
        if "first PCM push into CallbackPcmPlayer in" in line:
            try:
                report["_verify"]["first_pcm_s"] = float(line.rsplit(" in ", 1)[1].rstrip("s"))
            except ValueError:
                pass
            break
    (dest / "report_verify.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def score_wav(path: Path) -> dict:
    sys.path.insert(0, str(ROOT))
    from scripts.ab_tts_chunk_strategy import score_pcm

    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    sc = score_pcm(x)
    absx = np.abs(x)
    nz = np.flatnonzero(absx >= 0.01)
    if nz.size:
        core = x[: int(nz[-1]) + 1]
        sc["speech_core_last20_peak"] = float(np.max(np.abs(core[-480:])))
        sc["speech_core_last50_peak"] = float(np.max(np.abs(core[-1200:])))
    return sc


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = ROOT / ".cache/diag_tts_speech_playback/chunk_ab/default/sentences_run0_joined.wav"
    summary: dict = {
        "baseline_sentences": str(baseline),
        "prior_listen": str(PRIOR_LISTEN),
        "runs": {},
    }
    jobs = [
        ("default", DEFAULT, 18220, 0.0),
        ("variety", VARIETY, 18221, 0.0),
        # >HOLD_MS and longer than typical first-sentence audio so pending→0 while rest is buffered.
        ("slow_llm", SLOW_LLM, 18222, 3500.0),
    ]
    for name, text, port, pause in jobs:
        print(f"[postfix] {name} port={port} pause_ms={pause}", flush=True)
        rep = run_diag(name, text, port, pause_ms=pause)
        orig = OUT / name / "qwen_original.wav"
        cap = OUT / name / "callback_capture.wav"
        ps = rep.get("player_stats") or {}
        checks = rep.get("checks") or {}
        entry = {
            "ok": bool(rep.get("ok")) and rep["_verify"]["exit_code"] == 0,
            "max_err": (rep.get("compare") or {}).get("max_err"),
            "first_pcm_s": rep["_verify"].get("first_pcm_s"),
            "soft_flush_seen": rep["_verify"].get("soft_flush_seen"),
            "typeerror_seen": rep["_verify"].get("typeerror_seen"),
            "player_stats": ps,
            "checks": checks,
            "qwen_score": score_wav(orig) if orig.exists() else None,
            "callback_score": score_wav(cap) if cap.exists() else None,
            "wavs": {"original": str(orig), "callback": str(cap)},
            "ttfa_ok": (
                rep["_verify"].get("first_pcm_s") is not None
                and float(rep["_verify"]["first_pcm_s"]) < 0.150
            ),
            # Live soft-flush gaps intentionally empty the ring while waiting for the
            # next LLM sentence → app_underruns expected; PA underflows must stay 0.
            "pa_ok": (ps.get("pa_underflows", 1) == 0) if ps else False,
            "strict_underrun_ok": (
                ps.get("app_underruns", 1) == 0 and ps.get("pa_underflows", 1) == 0
            )
            if ps
            else False,
            "drain_ok": bool(ps.get("presented") and ps.get("ended")) if ps else False,
            "idle_ok": bool(checks.get("tts_idle", True)),
        }
        summary["runs"][name] = entry
        print(
            f"[postfix] {name} ok={entry['ok']} ttfa={entry['first_pcm_s']} "
            f"jumps={(entry['qwen_score'] or {}).get('jumps_ge_0.25_refrac5')} "
            f"soft_flush={entry['soft_flush_seen']} typeerror={entry['typeerror_seen']} "
            f"pa_ok={entry['pa_ok']} drain_ok={entry['drain_ok']}",
            flush=True,
        )
        time.sleep(0.5)

    listen = OUT / "LISTEN"
    listen.mkdir(exist_ok=True)
    for name in summary["runs"]:
        for kind, fname in (("callback", "callback_capture.wav"), ("original", "qwen_original.wav")):
            src = OUT / name / fname
            if src.exists():
                shutil.copy2(src, listen / f"{name}_{kind}.wav")
    if baseline.exists():
        shutil.copy2(baseline, listen / "baseline_sentences_joined.wav")
    # Retain prior listen set by copying reference listing (do not delete prior dir).
    if PRIOR_LISTEN.exists():
        summary["prior_listen_files"] = sorted(p.name for p in PRIOR_LISTEN.iterdir())

    default = summary["runs"].get("default") or {}
    variety = summary["runs"].get("variety") or {}
    slow = summary["runs"].get("slow_llm") or {}
    summary["slow_llm_soft_flush_exercised"] = bool(slow.get("soft_flush_seen"))
    summary["slow_llm_note"] = (
        "Diag pcm_aligned fails on slow_llm because soft-flush inserts live silence "
        "gaps between synth units (app_underruns expected). Gate on soft_flush_seen, "
        "pa_underflows=0, drain/TTS_IDLE, no TypeError — not contiguous PCM match."
    )
    continuous_ok = all(
        r.get("ok")
        and not r.get("typeerror_seen")
        and r.get("ttfa_ok")
        and r.get("strict_underrun_ok")
        and r.get("drain_ok")
        for r in (default, variety)
    )
    slow_ok = (
        bool(slow)
        and not slow.get("typeerror_seen")
        and slow.get("soft_flush_seen")
        and slow.get("pa_ok")
        and slow.get("drain_ok")
        and slow.get("idle_ok")
        and slow.get("ttfa_ok")
        and (slow.get("player_stats") or {}).get("presented")
        and (slow.get("player_stats") or {}).get("ended")
    )
    summary["all_ok"] = bool(continuous_ok and slow_ok)
    summary["acceptance"] = {
        "no_typeerror": not any(r.get("typeerror_seen") for r in summary["runs"].values()),
        "ttfa_lt_150ms": all(r.get("ttfa_ok") for r in summary["runs"].values()),
        "default_variety_strict_underruns": continuous_ok,
        "slow_llm_soft_flush": bool(slow.get("soft_flush_seen")),
        "slow_llm_pa_underflows_0": bool(slow.get("pa_ok")),
        "drain_idle": all(r.get("drain_ok") for r in summary["runs"].values()),
        "default_jumps": (default.get("qwen_score") or {}).get("jumps_ge_0.25_refrac5"),
    }
    path = OUT / "VERIFY_SUMMARY.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[postfix] wrote {path} all_ok={summary['all_ok']}", flush=True)
    return 0 if summary["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

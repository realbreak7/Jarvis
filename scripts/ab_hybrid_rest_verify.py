#!/usr/bin/env python3
"""Fresh post-hardening hybrid_rest CUDA verification + listen WAVs.

Sequential only. Isolated ports. Does not touch :8095.
Writes under .cache/diag_tts_speech_playback/hybrid_verify_wavs/
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".cache" / "diag_tts_speech_playback" / "hybrid_verify_wavs"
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
PARAGRAPH = (
    "Natürlich spreche ich weiterhin klar und ruhig auf Deutsch, auch wenn die Antwort länger wird. "
    "Wir achten besonders auf Endungen wie Möglichkeit, Geschwindigkeit, Aufmerksamkeit und Vollständigkeit. "
    "Zwischen den Gedanken bleibt der Fluss erhalten, ohne knackende Übergänge oder abgeschnittene Silben. "
    "Am Ende soll der letzte Laut vollständig hörbar sein und der Callback-Player sauber drainen. "
    "Fertig."
)
STRESS_ENDINGS = (
    "Die Möglichkeit einer Geschwindigkeit über Hundert ist unwahrscheinlich. "
    "Dennoch prüfen wir Vollständigkeit, Aufmerksamkeit und Zuverlässigkeit. "
    "Zweiundvierzig Punkte reichen nicht; dreiundfünfzig wären besser. "
    "Schlussendlich bestätigen wir den sauberen Abschluss. "
    "Ende."
)


def run_diag(name: str, text: str, port: int) -> dict:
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
        "log": str(log),
    }
    # Extract first PCM stage from log
    log_text = log.read_text(errors="replace")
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
    import wave
    import numpy as np

    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    sc = score_pcm(x)
    # speech-core ending (ignore trailing keep silence)
    absx = np.abs(x)
    nz = np.flatnonzero(absx >= 0.01)
    if nz.size:
        core = x[: int(nz[-1]) + 1]
        sc["speech_core_last20_peak"] = float(np.max(np.abs(core[-480:])))
        sc["speech_core_last50_peak"] = float(np.max(np.abs(core[-1200:])))
    return sc


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    # Keep sentence baseline pointer
    baseline = ROOT / ".cache/diag_tts_speech_playback/chunk_ab/default/sentences_run0_joined.wav"
    summary: dict = {"baseline_sentences": str(baseline), "runs": {}}
    ports = {"default": 18210, "variety": 18211, "paragraph": 18212, "stress_endings": 18213}
    texts = {
        "default": DEFAULT,
        "variety": VARIETY,
        "paragraph": PARAGRAPH,
        "stress_endings": STRESS_ENDINGS,
    }
    for name, text in texts.items():
        print(f"[verify] {name} port={ports[name]}", flush=True)
        rep = run_diag(name, text, ports[name])
        orig = OUT / name / "qwen_original.wav"
        cap = OUT / name / "callback_capture.wav"
        entry = {
            "ok": bool(rep.get("ok")) and rep["_verify"]["exit_code"] == 0,
            "max_err": (rep.get("compare") or {}).get("max_err"),
            "first_pcm_s": rep["_verify"].get("first_pcm_s"),
            "player_stats": rep.get("player_stats"),
            "qwen_score": score_wav(orig) if orig.exists() else None,
            "callback_score": score_wav(cap) if cap.exists() else None,
            "wavs": {"original": str(orig), "callback": str(cap)},
        }
        summary["runs"][name] = entry
        print(
            f"[verify] {name} ok={entry['ok']} jumps={entry['qwen_score'] and entry['qwen_score']['jumps_ge_0.25_refrac5']} "
            f"jpvm={entry['qwen_score'] and entry['qwen_score']['jumps_per_voiced_min']} "
            f"ttfa_s={entry['first_pcm_s']} max_err={entry['max_err']}",
            flush=True,
        )
        # Ensure server gone before next
        time.sleep(0.5)

    # Copy primary listen roots
    listen = OUT / "LISTEN"
    listen.mkdir(exist_ok=True)
    for name in texts:
        src = OUT / name / "callback_capture.wav"
        if src.exists():
            shutil.copy2(src, listen / f"{name}_callback.wav")
        src2 = OUT / name / "qwen_original.wav"
        if src2.exists():
            shutil.copy2(src2, listen / f"{name}_original.wav")
    if baseline.exists():
        shutil.copy2(baseline, listen / "baseline_sentences_joined.wav")

    summary["all_ok"] = all(r["ok"] for r in summary["runs"].values())
    path = OUT / "VERIFY_SUMMARY.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[verify] wrote {path} all_ok={summary['all_ok']}", flush=True)
    return 0 if summary["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

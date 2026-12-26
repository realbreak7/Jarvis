#!/usr/bin/env python3
"""Generate a labeled WAV set to verify cloned-voice speaker consistency.

Uses the owned Qwen TTS manager (Base + jarvis clone by default). Does not claim
objective embedding scores unless a local speaker-embedding model is available
(none is bundled). Listen to `samples/tts_speaker_consistency/` and compare
onset codes printed from the server log when present.

Also reports TTFA / RTF / free VRAM when nvidia-smi works.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import sys
import time
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qwen_tts_manager import QwenTTSServerManager, nvidia_free_mib  # noqa: E402

OUT = ROOT / "eval_qwentts_cpp" / "samples" / "tts_speaker_consistency"
REPORT = OUT / "REPORT.md"

SHORT = [
    "Alles klar.",
    "Fertig.",
    "Verstanden.",
    "Einen Moment bitte.",
    "Ich prüfe das.",
]

MULTI = [
    (
        "multi_a",
        [
            "Ich habe keine Anfrage zu diesem Thema erhalten.",
            "Möchtest du eine spezifische Aufgabe starten?",
            "Sag einfach, womit ich helfen soll.",
        ],
    ),
    (
        "multi_b",
        [
            "Der Termin liegt am Montag um zehn Uhr.",
            "Soll ich eine Erinnerung setzen?",
        ],
    ),
    (
        "multi_c",
        [
            "Kurz: Ja.",
            "Ausführlicher: Die Datei liegt im Ordner Dokumente, Unterordner Jarvis.",
            "Soll ich den Pfad noch einmal wiederholen?",
        ],
    ),
]

IDENTICAL = "Die Stimme bleibt gleich, auch bei Wiederholung."

qwen: QwenTTSServerManager | None = None


def cleanup() -> None:
    if qwen is not None:
        qwen.shutdown()


atexit.register(cleanup)


def pcm_to_wav(pcm: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm)


def synthesize(base: str, text: str, language: str = "German") -> tuple[bytes, float, float]:
    assert qwen is not None
    cfg = qwen.config
    if cfg.uses_clone_voice:
        # Omit temperature: Base+ICL greedy (temp=0) emits silence to max frames.
        body = {
            "input": text,
            "voice": cfg.voice_name,
            "language": language,
            "response_format": "pcm",
            "seed": 42,
        }
    else:
        body = {
            "input": text,
            "instructions": cfg.instruct,
            "language": language,
            "response_format": "pcm",
            "seed": 42,
        }
    req = urllib.request.Request(
        f"{base}/v1/audio/speech",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttfa = None
    buf = bytearray()
    with urllib.request.urlopen(req, timeout=180) as resp:
        while True:
            chunk = resp.read(3840)
            if not chunk:
                break
            if ttfa is None:
                ttfa = time.perf_counter() - t0
            buf.extend(chunk)
    wall = time.perf_counter() - t0
    return bytes(buf), (ttfa or wall), wall


def main() -> int:
    global qwen
    OUT.mkdir(parents=True, exist_ok=True)
    free0 = nvidia_free_mib()
    print(f"free_vram_mib_before={free0}", flush=True)

    qwen = QwenTTSServerManager()
    info = qwen.ensure_running()
    print("qwen", json.dumps(info, default=str), flush=True)
    free1 = nvidia_free_mib()
    print(f"free_vram_mib_after_tts={free1}", flush=True)

    rows: list[dict[str, object]] = []
    base = qwen.config.base_url

    # Short utterances
    for i, text in enumerate(SHORT, 1):
        pcm, ttfa, wall = synthesize(base, text)
        name = f"short_{i:02d}"
        pcm_to_wav(pcm, OUT / f"{name}.wav")
        audio_s = len(pcm) / (24000 * 2)
        rows.append(
            {
                "id": name,
                "kind": "short",
                "chars": len(text),
                "ttfa_ms": round(ttfa * 1000, 1),
                "rtf": round(wall / max(audio_s, 1e-9), 3),
                "audio_s": round(audio_s, 3),
                "text": text,
            }
        )
        print(rows[-1], flush=True)

    # Multi-sentence responses (separate requests, same cloned voice)
    for key, sentences in MULTI:
        for j, text in enumerate(sentences, 1):
            pcm, ttfa, wall = synthesize(base, text)
            name = f"{key}_s{j}"
            pcm_to_wav(pcm, OUT / f"{name}.wav")
            audio_s = len(pcm) / (24000 * 2)
            rows.append(
                {
                    "id": name,
                    "kind": "multi",
                    "chars": len(text),
                    "ttfa_ms": round(ttfa * 1000, 1),
                    "rtf": round(wall / max(audio_s, 1e-9), 3),
                    "audio_s": round(audio_s, 3),
                    "text": text,
                }
            )
            print(rows[-1], flush=True)

    # Identical text twice
    hashes = []
    for n in (1, 2):
        pcm, ttfa, wall = synthesize(base, IDENTICAL)
        name = f"identical_{n}"
        pcm_to_wav(pcm, OUT / f"{name}.wav")
        digest = hashlib.sha256(pcm).hexdigest()[:16]
        hashes.append(digest)
        audio_s = len(pcm) / (24000 * 2)
        rows.append(
            {
                "id": name,
                "kind": "identical",
                "sha256_16": digest,
                "ttfa_ms": round(ttfa * 1000, 1),
                "rtf": round(wall / max(audio_s, 1e-9), 3),
                "audio_s": round(audio_s, 3),
                "text": IDENTICAL,
            }
        )
        print(rows[-1], flush=True)

    free2 = nvidia_free_mib()
    metrics = {
        "mode": qwen.config.mode,
        "voice": qwen.config.voice_name if qwen.config.uses_clone_voice else None,
        "model": str(qwen.config.model),
        "identical_sha_match": hashes[0] == hashes[1],
        "free_vram_mib_before": free0,
        "free_vram_mib_after_tts": free1,
        "free_vram_mib_final": free2,
        "rows": rows,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# TTS speaker consistency (manual listen set)",
        "",
        f"- Mode: `{metrics['mode']}`",
        f"- Voice: `{metrics['voice']}`",
        f"- Model: `{Path(str(metrics['model'])).name}`",
        f"- Identical-text SHA match (seed=42, temp=0): **{metrics['identical_sha_match']}**",
        f"- Free VRAM before/after/final MiB: {free0} / {free1} / {free2}",
        "",
        "No local speaker-embedding model is available in the Jarvis venv;",
        "compare WAVs by ear. Files:",
        "",
    ]
    for row in rows:
        lines.append(f"- `{row['id']}.wav` — {row['kind']} — {row.get('text', '')}")
    lines.append("")
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", REPORT, flush=True)
    print("EVAL_OK" if metrics["identical_sha_match"] else "EVAL_PARTIAL", flush=True)
    return 0 if metrics["identical_sha_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

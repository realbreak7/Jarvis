#!/usr/bin/env python3
"""Chunk-size A/B for Qwen Base Clone synthesis harshness vs latency.

Isolated CUDA tts-server (default :18201). Does not touch production :8095.
Produces WAVs + JSON under .cache/diag_tts_speech_playback/chunk_ab/.

Strategies (identical voice/seed/temp defaults):
  sentences   — one HTTP synth per sentence (baseline)
  groups_2    — consecutive pairs
  groups_3    — consecutive triples
  paragraph   — whole text in one request
  hybrid_rest — sentence 1 alone (stream TTFA), remainder as one request
  hybrid_g2   — sentence 1 alone, then pairs of remaining sentences
  ctx_s2      — mechanism probe: S2 alone vs \"S1. S2.\" for context effect
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qwen_tts_manager import QwenTTSConfig, QwenTTSServerManager  # noqa: E402

RATE = 24000
SEED = 42
PORT_DEFAULT = 18201

DEFAULT_TEXT = (
    "Die Wiedergabe muss wie natürliche Sprache klingen und darf nicht knacken. "
    "Zwischen den einzelnen Sätzen soll der Fluss erhalten bleiben. "
    "Der Callback-Player hält dabei eine einzige durchgehende Sitzung offen. "
    "Wir prüfen außerdem, dass das Ende nicht abgeschnitten wird. "
    "Zum Schluss bestätigen Drain und Idle den sauberen Abschluss der Antwort."
)

VARIETY_TEXT = (
    "Ja. Die Antwort lautet 42 Punkte. "
    "Schließlich prüfen wir schwierige Endungen wie Möglichkeit und Geschwindigkeit. "
    "Danach kommt eine längere Pause, bevor der letzte Satz mit Aufmerksamkeit endet. "
    "Fertig."
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(" ".join(text.split())) if p.strip()]
    return parts


def group_n(items: list[str], n: int) -> list[str]:
    if n <= 0:
        raise ValueError("n must be >= 1")
    out: list[str] = []
    for i in range(0, len(items), n):
        out.append(" ".join(items[i : i + n]))
    return out


def nvidia() -> dict[str, float | str]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    name, total, used, free, util = [x.strip() for x in out.split(",")]
    return {
        "name": name,
        "total_mib": float(total),
        "used_mib": float(used),
        "free_mib": float(free),
        "util": float(util),
    }


def port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def save_wav(path: Path, samples: np.ndarray, rate: int = RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def s16_to_f32(raw: bytes) -> np.ndarray:
    if len(raw) & 1:
        raw = raw[:-1]
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def score_pcm(samples: np.ndarray, rate: int = RATE) -> dict[str, Any]:
    """Jump / harshness metrics normalized by voiced duration."""
    if samples.size == 0:
        return {
            "duration_s": 0.0,
            "voiced_s": 0.0,
            "jumps_ge_0.25_refrac5": 0,
            "jumps_per_voiced_min": 0.0,
            "raw_jumps_ge_0.25": 0,
            "peak": 0.0,
            "rms": 0.0,
            "ending_last20_peak": 0.0,
            "harsh_burst_est": 0,
        }
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    duration_s = float(x.size) / rate
    # Voiced gate: 10 ms frames with RMS > 0.01
    win = max(1, int(rate * 0.01))
    n_frames = x.size // win
    framed = x[: n_frames * win].reshape(n_frames, win)
    frame_rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-20)
    voiced_frames = int(np.sum(frame_rms > 0.01))
    voiced_s = voiced_frames * 0.01

    dx = np.diff(x)
    amp = np.maximum(np.abs(x[:-1]), np.abs(x[1:]))
    hits = np.flatnonzero((np.abs(dx) >= 0.25) & (amp > 0.02))
    refrac = int(rate * 0.005)
    kept: list[int] = []
    last = -10**9
    for i in hits.tolist():
        if i - last >= refrac:
            kept.append(i)
            last = i

    # Rough harsh vs plosive: high local ZCR+HF → fricative/harsh; low → plosive-like
    harsh = 0
    for i in kept:
        a = max(0, i - int(rate * 0.01))
        b = min(x.size, i + int(rate * 0.01))
        seg = x[a:b]
        if seg.size < 8:
            continue
        zc = float(np.mean(seg[:-1] * seg[1:] < 0))
        # Simple high-band energy proxy via first difference RMS
        hf = float(np.sqrt(np.mean(np.diff(seg) ** 2) + 1e-20))
        lf = float(np.sqrt(np.mean(seg**2) + 1e-20))
        if zc > 0.25 or (lf > 1e-6 and hf / lf > 1.2):
            harsh += 1

    last20 = x[-int(rate * 0.02) :] if x.size else x
    jumps = len(kept)
    per_min = (jumps / voiced_s * 60.0) if voiced_s > 0.05 else float("nan")
    return {
        "duration_s": round(duration_s, 4),
        "voiced_s": round(voiced_s, 4),
        "jumps_ge_0.25_refrac5": jumps,
        "jumps_per_voiced_min": None if per_min != per_min else round(per_min, 2),
        "raw_jumps_ge_0.25": int(hits.size),
        "harsh_burst_est": harsh,
        "peak": round(float(np.max(np.abs(x))), 5),
        "rms": round(float(np.sqrt(np.mean(x * x))), 5),
        "ending_last20_peak": round(float(np.max(np.abs(last20))), 5),
        "jump_times_s": [round(i / rate, 4) for i in kept[:40]],
    }


def synthesize(
    client: httpx.Client,
    *,
    text: str,
    voice: str,
    stream_ttfa: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    body = {
        "input": text,
        "language": "German",
        "response_format": "pcm",
        "seed": SEED,
        "voice": voice,
    }
    t0 = time.perf_counter()
    ttfa_ms: float | None = None
    buf = bytearray()
    with client.stream(
        "POST",
        "/v1/audio/speech",
        json=body,
        headers={"Content-Type": "application/json"},
        timeout=180.0,
    ) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_bytes(chunk_size=3840):
            if not chunk:
                continue
            if ttfa_ms is None and stream_ttfa:
                # First non-empty HTTP body bytes ≈ client TTFA for this request
                ttfa_ms = (time.perf_counter() - t0) * 1000.0
            buf.extend(chunk)
    total_ms = (time.perf_counter() - t0) * 1000.0
    if len(buf) & 1:
        buf = buf[:-1]
    samples = s16_to_f32(bytes(buf))
    # If not streaming, TTFA ≈ total (full download)
    if ttfa_ms is None:
        ttfa_ms = total_ms
    meta = {
        "chars": len(text),
        "ttfa_ms": round(ttfa_ms, 1),
        "total_ms": round(total_ms, 1),
        "samples": int(samples.size),
        "duration_s": round(samples.size / RATE, 4),
        "stream_ttfa": bool(stream_ttfa),
    }
    return samples, meta


def join_with_keep(
    parts: list[np.ndarray], keep_ms: float = 80.0, rate: int = RATE
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Concatenate parts with silence-cap style joins (zeros only; no mid fades)."""
    keep = max(0, int(rate * keep_ms / 1000.0))
    thresh = 0.01
    joins: list[dict[str, Any]] = []
    out: list[np.ndarray] = []
    for i, p in enumerate(parts):
        x = np.asarray(p, dtype=np.float32).reshape(-1)
        if x.size == 0:
            continue
        # Cap leading/trailing near-silence to keep samples
        absx = np.abs(x)
        nz = np.flatnonzero(absx >= thresh)
        if nz.size:
            start = max(0, int(nz[0]) - keep)
            end = min(x.size, int(nz[-1]) + 1 + keep)
            core = x[start:end]
        else:
            core = x
        if out:
            left = out[-1]
            pre20 = left[-int(rate * 0.02) :] if left.size else left
            post20 = core[: int(rate * 0.02)] if core.size else core
            joins.append(
                {
                    "index": i,
                    "pre20_peak": float(np.max(np.abs(pre20))) if pre20.size else 0.0,
                    "post20_peak": float(np.max(np.abs(post20))) if post20.size else 0.0,
                }
            )
            # Insert a short keep pad of zeros between fragments (matches product pad idea)
            if keep:
                out.append(np.zeros(keep, dtype=np.float32))
        out.append(core)
    if not out:
        return np.zeros(0, dtype=np.float32), joins
    return np.concatenate(out), joins


def strategy_chunks(name: str, sentences: list[str]) -> list[str]:
    if name == "sentences":
        return list(sentences)
    if name == "groups_2":
        return group_n(sentences, 2)
    if name == "groups_3":
        return group_n(sentences, 3)
    if name == "paragraph":
        return [" ".join(sentences)]
    if name == "hybrid_rest":
        if len(sentences) <= 1:
            return list(sentences)
        return [sentences[0], " ".join(sentences[1:])]
    if name == "hybrid_g2":
        if len(sentences) <= 1:
            return list(sentences)
        return [sentences[0], *group_n(sentences[1:], 2)]
    if name == "hybrid_g3":
        if len(sentences) <= 1:
            return list(sentences)
        return [sentences[0], *group_n(sentences[1:], 3)]
    raise ValueError(f"unknown strategy {name}")


def run_strategy(
    client: httpx.Client,
    *,
    name: str,
    sentences: list[str],
    voice: str,
    out_dir: Path,
    run_id: int,
) -> dict[str, Any]:
    chunks = strategy_chunks(name, sentences)
    parts: list[np.ndarray] = []
    chunk_meta: list[dict[str, Any]] = []
    v0 = nvidia()
    t_wall0 = time.perf_counter()
    for i, chunk in enumerate(chunks):
        # First chunk of every strategy: measure stream TTFA for fair comparison.
        stream = i == 0
        samples, meta = synthesize(client, text=chunk, voice=voice, stream_ttfa=stream)
        meta["chunk_index"] = i
        meta["chunk_text"] = chunk
        meta["chunk_score"] = score_pcm(samples)
        chunk_meta.append(meta)
        parts.append(samples)
        save_wav(out_dir / f"{name}_run{run_id}_chunk{i}.wav", samples)
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    v1 = nvidia()
    joined, joins = join_with_keep(parts)
    save_wav(out_dir / f"{name}_run{run_id}_joined.wav", joined)
    joined_score = score_pcm(joined)
    first_ttfa = chunk_meta[0]["ttfa_ms"] if chunk_meta else None
    total_synth = sum(m["total_ms"] for m in chunk_meta)
    gaps = []
    for i in range(1, len(chunk_meta)):
        # Time from previous chunk completion to this chunk start is not measured
        # separately (sequential). Report this chunk total as next-fragment cost.
        gaps.append(chunk_meta[i]["total_ms"])
    return {
        "strategy": name,
        "run_id": run_id,
        "n_chunks": len(chunks),
        "chunks": chunks,
        "first_ttfa_ms": first_ttfa,
        "total_synth_ms": round(total_synth, 1),
        "wall_ms": round(wall_ms, 1),
        "subsequent_chunk_total_ms": gaps,
        "chunk_meta": chunk_meta,
        "joins": joins,
        "joined_score": joined_score,
        "vram_before": v0,
        "vram_after": v1,
        "joined_wav": str(out_dir / f"{name}_run{run_id}_joined.wav"),
    }


def run_ctx_probe(
    client: httpx.Client, *, sentences: list[str], voice: str, out_dir: Path
) -> dict[str, Any]:
    """Compare S2 alone vs S1+S2 context to separate boundaries vs conditioning."""
    if len(sentences) < 2:
        return {"skipped": True, "reason": "need ≥2 sentences"}
    s1, s2 = sentences[0], sentences[1]
    alone, m_alone = synthesize(client, text=s2, voice=voice, stream_ttfa=False)
    pair, m_pair = synthesize(client, text=f"{s1} {s2}", voice=voice, stream_ttfa=False)
    save_wav(out_dir / "ctx_s2_alone.wav", alone)
    save_wav(out_dir / "ctx_s1_s2.wav", pair)
    return {
        "s2_alone": {"meta": m_alone, "score": score_pcm(alone)},
        "s1_s2_pair": {"meta": m_pair, "score": score_pcm(pair)},
        "note": (
            "If pair has fewer jumps_per_voiced_min than alone despite containing S1+S2, "
            "longer context reduces harshness (not only fewer joins)."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=PORT_DEFAULT)
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / ".cache" / "diag_tts_speech_playback" / "chunk_ab"),
    )
    parser.add_argument("--repeats", type=int, default=2, help="Repeats per strategy (seed fixed)")
    parser.add_argument("--variety", action="store_true", help="Also run variety passage")
    parser.add_argument("--keep-server", action="store_true")
    args = parser.parse_args()

    # Load .env lightly
    env_path = ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["XDG_STATE_HOME"] = str(out / "state")

    gpu = nvidia()
    if gpu["free_mib"] < 1500:
        raise SystemExit(f"ABORT: free VRAM {gpu['free_mib']} MiB too low")

    base = QwenTTSConfig.from_env()
    if base.mode != "base_clone":
        raise SystemExit(f"ABORT: need base_clone, got {base.mode}")
    if args.port == 8095:
        raise SystemExit("ABORT: refuse production port")
    if not port_free(base.host, args.port):
        raise SystemExit(f"ABORT: port {args.port} busy")

    cfg = QwenTTSConfig(
        bin=base.bin,
        model=base.model,
        codec=base.codec,
        host=base.host,
        port=int(args.port),
        ready_timeout=max(base.ready_timeout, 180.0),
        min_free_mib=base.min_free_mib,
        instruct=base.instruct,
        alias=base.alias,
        mode=base.mode,
        voice_name=base.voice_name,
        ref_wav=base.ref_wav,
        ref_text_path=base.ref_text_path,
    )
    manager = QwenTTSServerManager(cfg)
    strategies = [
        "sentences",
        "groups_2",
        "groups_3",
        "paragraph",
        "hybrid_rest",
        "hybrid_g2",
        "hybrid_g3",
    ]

    report: dict[str, Any] = {
        "gpu": gpu,
        "model": str(cfg.model),
        "codec": str(cfg.codec),
        "voice": cfg.voice_name,
        "seed": SEED,
        "strategies": strategies,
        "repeats": args.repeats,
        "passages": {},
    }

    try:
        print(f"[ab] ensure_running port={args.port} model={cfg.model.name}", flush=True)
        info = manager.ensure_running(on_status=lambda m: print(f"[ab] mgr: {m}", flush=True))
        print(f"[ab] ready {info}", flush=True)
        with httpx.Client(base_url=cfg.base_url, timeout=180.0) as client:
            passages = [("default", DEFAULT_TEXT)]
            if args.variety:
                passages.append(("variety", VARIETY_TEXT))
            for pname, text in passages:
                sentences = split_sentences(text)
                print(f"[ab] passage={pname} sentences={len(sentences)}", flush=True)
                pdir = out / pname
                pdir.mkdir(parents=True, exist_ok=True)
                (pdir / "sentences.json").write_text(
                    json.dumps(sentences, ensure_ascii=False, indent=2) + "\n"
                )
                results: dict[str, Any] = {"text": text, "sentences": sentences, "runs": {}}
                for strat in strategies:
                    strat_runs = []
                    for r in range(args.repeats):
                        print(f"[ab] {pname}/{strat} run={r}", flush=True)
                        strat_runs.append(
                            run_strategy(
                                client,
                                name=strat,
                                sentences=sentences,
                                voice=cfg.voice_name,
                                out_dir=pdir,
                                run_id=r,
                            )
                        )
                    results["runs"][strat] = strat_runs
                print(f"[ab] ctx probe {pname}", flush=True)
                results["ctx_probe"] = run_ctx_probe(
                    client, sentences=sentences, voice=cfg.voice_name, out_dir=pdir
                )
                report["passages"][pname] = results
                # Summary table
                summary = []
                for strat, runs in results["runs"].items():
                    jpvm = [x["joined_score"]["jumps_per_voiced_min"] for x in runs]
                    jumps = [x["joined_score"]["jumps_ge_0.25_refrac5"] for x in runs]
                    ttfa = [x["first_ttfa_ms"] for x in runs]
                    summary.append(
                        {
                            "strategy": strat,
                            "n_chunks": runs[0]["n_chunks"],
                            "jumps_mean": round(float(np.mean(jumps)), 2),
                            "jumps_per_voiced_min_mean": round(
                                float(np.mean([j for j in jpvm if j is not None])), 2
                            ),
                            "first_ttfa_ms_mean": round(float(np.mean(ttfa)), 1),
                            "total_synth_ms_mean": round(
                                float(np.mean([x["total_synth_ms"] for x in runs])), 1
                            ),
                            "duration_s_mean": round(
                                float(
                                    np.mean(
                                        [x["joined_score"]["duration_s"] for x in runs]
                                    )
                                ),
                                3,
                            ),
                        }
                    )
                results["summary"] = summary
                report["passages"][pname] = results
                print(json.dumps(summary, indent=2), flush=True)

        report_path = out / "report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[ab] wrote {report_path}", flush=True)
    finally:
        if not args.keep_server:
            manager.stop_owned()
            print("[ab] server stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

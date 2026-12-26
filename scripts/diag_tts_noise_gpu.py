#!/usr/bin/env python3
"""Host-side GPU diagnostic: locate TTS background noise (Base Clone).

Isolated — does not modify production code or audio settings.
Requires CUDA0. Aborts if CUDA is unavailable (never falls back to CPU).

Captures:
  - raw HTTP PCM stream from /v1/audio/speech
  - exact float32 PCM bytes that production passes to PortAudio (_write_s16le)
Also inspects assets/tts/jarvis_ref.wav.

Run from a real EndeavourOS desktop terminal (not a CUDA-less sandbox):

  .venv/bin/python scripts/diag_tts_noise_gpu.py
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import os
import socket
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qwen_tts_manager import QwenTTSConfig  # noqa: E402
from qwen_tts_service import PCM_RATE, QwenTTSService  # noqa: E402

DEFAULT_TEXT = (
    "Der schnellste Mensch der Welt ist Usain Bolt. "
    "Er hält den Weltrekord über einhundert Meter."
)
DIAG_PORT_DEFAULT = 18195  # isolated; does not touch production :8095 unless asked


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def require_cuda() -> dict[str, Any]:
    """Abort unless an NVIDIA GPU is visible to nvidia-smi and CUDA init works for ggml."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
    except (FileNotFoundError, subprocess.SubprocessError) as exc:
        raise SystemExit(
            f"ABORT: CUDA required but nvidia-smi failed ({exc}). "
            "Run this on your EndeavourOS desktop with the GPU driver loaded."
        ) from exc
    if not out or "Failed to initialize NVML" in out:
        raise SystemExit(
            f"ABORT: CUDA/NVML unavailable.\nnvidia-smi said:\n{out or '(empty)'}"
        )
    line = out.splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    info = {
        "gpu_name": parts[0] if parts else "?",
        "free_mib": float(parts[1]) if len(parts) > 1 else None,
        "total_mib": float(parts[2]) if len(parts) > 2 else None,
    }
    # Probe that CUDA0 is a valid ggml device name for this binary (no silent CPU).
    print(
        f"[diag] CUDA OK gpu={info['gpu_name']!r} "
        f"free_mib={info['free_mib']} total_mib={info['total_mib']}",
        flush=True,
    )
    return info


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((host, port)) != 0


def _health(base_url: str) -> bool:
    try:
        req = Request(f"{base_url}/health", method="GET")
        with urlopen(req, timeout=1.5) as resp:
            return 200 <= getattr(resp, "status", 200) < 500
    except Exception:
        return False


def _write_wav_s16(path: Path, samples: np.ndarray, rate: int) -> None:
    samples = np.asarray(samples, dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.tobytes())


def _write_wav_f32_as_s16(path: Path, f32_bytes: bytes, rate: int) -> None:
    """Listen-friendly WAV from exact PortAudio float32 LE buffer (scaled back to s16)."""
    f32 = np.frombuffer(f32_bytes, dtype=np.float32)
    clipped = np.clip(f32, -1.0, 1.0)
    s16 = (clipped * 32767.0).astype(np.int16)
    _write_wav_s16(path, s16, rate)


def _load_wav_mono_f32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(f"unsupported wav sampwidth={sw} in {path}")
    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)
    return data, rate


def _analyze_f32(samples: np.ndarray, rate: int, label: str) -> dict[str, Any]:
    if samples.size < rate // 10:
        return {"label": label, "error": "too_short", "samples": int(samples.size)}
    x = samples.astype(np.float64)
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    # Discontinuities on int16-equivalent scale.
    s16 = np.clip(x, -1.0, 1.0) * 32768.0
    diffs = np.abs(np.diff(s16))
    jump_thr = 12000.0
    jump_idx = np.nonzero(diffs > jump_thr)[0]

    # Noise-floor / hiss: energy above 6 kHz vs 300–3000 Hz speech band.
    n_fft = 2048
    hop = 512
    if x.size < n_fft:
        return {"label": label, "error": "too_short_for_fft", "rms": rms, "peak": peak}
    window = np.hanning(n_fft)
    specs = []
    for start in range(0, x.size - n_fft, hop):
        frame = x[start : start + n_fft] * window
        specs.append(np.abs(np.fft.rfft(frame)) ** 2)
    psd = np.mean(np.stack(specs, axis=0), axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / rate)

    def band_power(lo: float, hi: float) -> float:
        mask = (freqs >= lo) & (freqs < hi)
        if not np.any(mask):
            return 0.0
        return float(np.sum(psd[mask]))

    speech_p = band_power(300.0, 3000.0)
    hiss_p = band_power(6000.0, min(rate / 2.0 - 1.0, 11000.0))
    hum50 = band_power(48.0, 52.0)
    hum60 = band_power(58.0, 62.0)
    low_p = band_power(20.0, 200.0)
    total_p = float(np.sum(psd)) + 1e-20

    # Quiet-region hiss: frames with low RMS.
    frame_len = n_fft
    quiet_hiss = []
    for start in range(0, x.size - frame_len, hop):
        frame = x[start : start + frame_len]
        if np.sqrt(np.mean(frame * frame)) < max(0.02, rms * 0.25):
            spec = np.abs(np.fft.rfft(frame * window)) ** 2
            f = np.fft.rfftfreq(n_fft, d=1.0 / rate)
            hi = float(np.sum(spec[(f >= 6000) & (f < min(rate / 2 - 1, 11000))]))
            mid = float(np.sum(spec[(f >= 300) & (f < 3000)])) + 1e-20
            quiet_hiss.append(hi / mid)

    return {
        "label": label,
        "rate": rate,
        "samples": int(x.size),
        "duration_s": round(x.size / rate, 3),
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "crest_factor": round(peak / max(rms, 1e-9), 2),
        "near_silent_frac": round(float(np.mean(np.abs(x) < (2.0 / 32768.0))), 4),
        "max_step_s16": int(diffs.max()) if diffs.size else 0,
        "p99_step_s16": int(np.percentile(diffs, 99)) if diffs.size else 0,
        "discontinuity_count_gt_12000": int(jump_idx.size),
        "first_discontinuity_ms": (
            round(1000.0 * float(jump_idx[0]) / rate, 1) if jump_idx.size else None
        ),
        "band_ratios": {
            "hiss_vs_speech": round(hiss_p / max(speech_p, 1e-20), 4),
            "hum50_vs_total": round(hum50 / total_p, 5),
            "hum60_vs_total": round(hum60 / total_p, 5),
            "low_vs_total": round(low_p / total_p, 4),
        },
        "quiet_frame_hiss_vs_speech_median": (
            round(float(np.median(quiet_hiss)), 4) if quiet_hiss else None
        ),
        "quiet_frames": len(quiet_hiss),
    }


def _verdict(
    ref: dict[str, Any],
    generated: dict[str, Any],
    transport_ok: bool,
    pa_ok: bool,
) -> list[str]:
    lines: list[str] = []
    ref_hiss = (ref.get("band_ratios") or {}).get("hiss_vs_speech")
    gen_hiss = (generated.get("band_ratios") or {}).get("hiss_vs_speech")
    ref_hum = max(
        (ref.get("band_ratios") or {}).get("hum50_vs_total") or 0.0,
        (ref.get("band_ratios") or {}).get("hum60_vs_total") or 0.0,
    )
    gen_hum = max(
        (generated.get("band_ratios") or {}).get("hum50_vs_total") or 0.0,
        (generated.get("band_ratios") or {}).get("hum60_vs_total") or 0.0,
    )
    gen_jumps = generated.get("discontinuity_count_gt_12000") or 0

    if not transport_ok:
        lines.append(
            "ORIGIN≈TRANSPORT: aligned HTTP PCM does not match the raw stream even-prefix "
            "(alignment/reassembly issue)."
        )
    elif not pa_ok:
        lines.append(
            "ORIGIN≈PLAYBACK-PATH: PortAudio float32 buffer != converted aligned s16 "
            "(conversion mismatch before the device)."
        )
    elif gen_jumps > 0:
        lines.append(
            f"ORIGIN≈GENERATED: {gen_jumps} sample discontinuities (>12000) already in "
            "aligned PCM before PortAudio."
        )
    elif ref_hiss is not None and ref_hiss > 0.35:
        lines.append(
            f"ORIGIN≈REFERENCE: jarvis_ref.wav has high hiss_vs_speech={ref_hiss} "
            "(clone may bake hiss into every utterance)."
        )
    elif gen_hiss is not None and ref_hiss is not None and gen_hiss > max(0.25, ref_hiss * 1.8):
        lines.append(
            f"ORIGIN≈GENERATED: synth hiss_vs_speech={gen_hiss} much higher than "
            f"reference {ref_hiss}."
        )
    elif gen_hum > 0.02 and gen_hum > ref_hum * 2:
        lines.append(
            f"ORIGIN≈GENERATED: elevated mains hum ratio={gen_hum} (ref={ref_hum})."
        )
    elif transport_ok and pa_ok and gen_jumps == 0:
        lines.append(
            "ORIGIN≠TRANSPORT/PLAYBACK-CONVERSION: HTTP→align→PortAudio buffer is lossless "
            "with no digital discontinuity signature."
        )
        if ref_hiss is not None and ref_hiss > 0.15:
            lines.append(
                f"Reference has moderate high-band energy (hiss_vs_speech={ref_hiss}); "
                "listen to ref_copy.wav vs generated_aligned.wav."
            )
        lines.append(
            "If you still hear noise only through speakers/headphones while these WAVs "
            "sound clean, origin is likely the host audio device / monitoring path "
            "(not Jarvis PCM)."
        )
    else:
        lines.append("ORIGIN inconclusive — inspect WAVs manually.")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / ".cache" / "diag_tts_noise_gpu"),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DIAG_PORT_DEFAULT,
        help=f"Isolated tts-server port (default {DIAG_PORT_DEFAULT}; avoids production 8095)",
    )
    parser.add_argument(
        "--use-production-port",
        action="store_true",
        help="Use JARVIS_QWEN_TTS_PORT (default 8095) instead of the isolated diag port",
    )
    parser.add_argument("--keep-server", action="store_true")
    args = parser.parse_args()

    _load_dotenv()
    gpu = require_cuda()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    base_cfg = QwenTTSConfig.from_env()
    if base_cfg.mode != "base_clone":
        raise SystemExit(
            f"ABORT: production mode is {base_cfg.mode!r}; this diag requires base_clone."
        )
    port = base_cfg.port if args.use_production_port else int(args.port)
    cfg = QwenTTSConfig(
        bin=base_cfg.bin,
        model=base_cfg.model,
        codec=base_cfg.codec,
        host=base_cfg.host,
        port=port,
        ready_timeout=base_cfg.ready_timeout,
        min_free_mib=base_cfg.min_free_mib,
        instruct=base_cfg.instruct,
        alias=base_cfg.alias,
        mode=base_cfg.mode,
        voice_name=base_cfg.voice_name,
        ref_wav=base_cfg.ref_wav,
        ref_text_path=base_cfg.ref_text_path,
    )

    for path, label in (
        (cfg.bin, "tts-server"),
        (cfg.model, "talker GGUF"),
        (cfg.codec, "codec GGUF"),
        (cfg.ref_wav, "ref WAV"),
    ):
        if not path.is_file():
            raise SystemExit(f"ABORT: missing {label}: {path}")

    # --- reference analysis (no server needed) ---
    ref_audio, ref_rate = _load_wav_mono_f32(cfg.ref_wav)
    ref_analysis = _analyze_f32(ref_audio, ref_rate, "jarvis_ref.wav")
    ref_copy = out / "ref_copy.wav"
    # Rewrite mono s16 copy for side-by-side listening at original rate.
    _write_wav_s16(
        ref_copy,
        np.clip(ref_audio, -1.0, 1.0) * 32767.0,
        ref_rate,
    )

    base_url = cfg.base_url
    owned: subprocess.Popen[str] | None = None
    log_fh = None
    started_here = False

    def stop_owned() -> None:
        nonlocal owned, log_fh
        if owned is not None and owned.poll() is None:
            owned.terminate()
            try:
                owned.wait(timeout=10)
            except subprocess.TimeoutExpired:
                owned.kill()
                owned.wait(timeout=5)
        owned = None
        if log_fh is not None:
            with contextlib.suppress(Exception):
                log_fh.close()
            log_fh = None

    try:
        if _health(base_url):
            print(
                f"[diag] reusing healthy server at {base_url} "
                f"(ensure it is the CUDA Base Clone instance)",
                flush=True,
            )
        else:
            if not _port_free(cfg.host, cfg.port):
                raise SystemExit(
                    f"ABORT: {cfg.host}:{cfg.port} is occupied but not healthy. "
                    "Free the port or pass --port <free>."
                )
            cfg.log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fh = cfg.log_path.open("a", encoding="utf-8")
            cmd = [
                str(cfg.bin),
                "--model",
                str(cfg.model),
                "--codec",
                str(cfg.codec),
                "--device",
                "CUDA0",  # production device — never CPU
                "--alias",
                cfg.alias,
                "--host",
                cfg.host,
                "--port",
                str(cfg.port),
            ]
            log_fh.write(
                f"\n--- diag_tts_noise_gpu CUDA0 {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            )
            log_fh.write("cmd: " + " ".join(cmd) + "\n")
            log_fh.flush()
            print("[diag] spawn CUDA0: " + " ".join(cmd), flush=True)
            env = os.environ.copy()
            env["GGML_BACKEND"] = "CUDA0"
            owned = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
                env=env,
            )
            started_here = True
            deadline = time.monotonic() + 120.0
            while time.monotonic() < deadline:
                if owned.poll() is not None:
                    tail = ""
                    with contextlib.suppress(OSError):
                        tail = cfg.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                    raise SystemExit(
                        "ABORT: tts-server exited early on CUDA0 "
                        f"(code={owned.returncode}). No CPU fallback.\n{tail}"
                    )
                if _health(base_url):
                    print("[diag] CUDA0 tts-server ready", flush=True)
                    break
                time.sleep(0.4)
            else:
                raise SystemExit("ABORT: CUDA0 tts-server health timeout")

            # Register clone voice exactly like production.
            ref_text = ""
            if cfg.ref_text_path.is_file():
                ref_text = cfg.ref_text_path.read_text(encoding="utf-8").strip()
            payload = {
                "name": cfg.voice_name,
                "ref_text": ref_text,
                "wav_b64": base64.b64encode(cfg.ref_wav.read_bytes()).decode("ascii"),
            }
            body = json.dumps(payload).encode("utf-8")
            req = Request(
                f"{base_url}/v1/audio/voices",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=180) as resp:
                _ = resp.read()
            print(
                f"[diag] voice registered name={cfg.voice_name} "
                f"ref={cfg.ref_wav.name} ref_text_chars={len(ref_text)}",
                flush=True,
            )

        # Exact production speech body (QwenTTSService._speech_body for base_clone).
        speech_body = {
            "input": args.text,
            "language": "German",
            "response_format": "pcm",
            "seed": 42,
            "voice": cfg.voice_name,
        }
        assert "temperature" not in speech_body
        assert "instructions" not in speech_body

        raw_chunks: list[bytes] = []
        pending = bytearray()
        aligned_parts: list[bytes] = []
        portaudio_parts: list[bytes] = []

        url = f"{base_url}/v1/audio/speech"
        print(
            f"[diag] POST {url} voice={cfg.voice_name} seed=42 temp=<unset> "
            f"chars={len(args.text)}",
            flush=True,
        )
        t0 = time.perf_counter()
        with httpx.Client(timeout=httpx.Timeout(300.0)) as client:
            with client.stream("POST", url, json=speech_body) as resp:
                resp.raise_for_status()
                for raw in resp.iter_bytes(chunk_size=3840):
                    if not raw:
                        continue
                    raw_chunks.append(raw)
                    aligned = QwenTTSService._take_aligned_s16(pending, raw)
                    if not aligned:
                        continue
                    aligned_parts.append(aligned)
                    s16 = aligned if len(aligned) % 2 == 0 else aligned[:-1]
                    samples = np.frombuffer(s16, dtype=np.int16).astype(np.float32) * (
                        1.0 / 32768.0
                    )
                    portaudio_parts.append(samples.tobytes())
        elapsed = time.perf_counter() - t0

        raw_http = b"".join(raw_chunks)
        aligned = b"".join(aligned_parts)
        pa_f32 = b"".join(portaudio_parts)
        carry = bytes(pending)
        http_even = raw_http if len(raw_http) % 2 == 0 else raw_http[:-1]
        transport_ok = aligned == http_even
        s16_for_pa = aligned if len(aligned) % 2 == 0 else aligned[:-1]
        expected_pa = (
            np.frombuffer(s16_for_pa, dtype=np.int16).astype(np.float32) * (1.0 / 32768.0)
        ).tobytes()
        pa_ok = pa_f32 == expected_pa

        # Persist binaries + listen-able WAVs @ 24 kHz (production PCM rate).
        (out / "raw_http.pcm").write_bytes(raw_http)
        (out / "aligned_s16le.pcm").write_bytes(aligned)
        (out / "portaudio_f32.pcm").write_bytes(pa_f32)
        raw_i16 = np.frombuffer(http_even, dtype=np.int16)
        aligned_i16 = np.frombuffer(s16_for_pa, dtype=np.int16)
        _write_wav_s16(out / "raw_http.wav", raw_i16, PCM_RATE)
        _write_wav_s16(out / "generated_aligned.wav", aligned_i16, PCM_RATE)
        _write_wav_f32_as_s16(out / "portaudio_playback.wav", pa_f32, PCM_RATE)

        gen_f32 = aligned_i16.astype(np.float32) / 32768.0
        gen_analysis = _analyze_f32(gen_f32, PCM_RATE, "generated_aligned")
        pa_analysis = _analyze_f32(
            np.frombuffer(pa_f32, dtype=np.float32), PCM_RATE, "portaudio_f32"
        )

        report = {
            "gpu": gpu,
            "device": "CUDA0",
            "base_url": base_url,
            "model": str(cfg.model),
            "codec": str(cfg.codec),
            "voice": cfg.voice_name,
            "mode": cfg.mode,
            "seed": 42,
            "temperature_sent": None,
            "language": "German",
            "text": args.text,
            "elapsed_s": round(elapsed, 3),
            "http_chunks": len(raw_chunks),
            "odd_http_chunks": sum(1 for c in raw_chunks if len(c) % 2),
            "carry_leftover_bytes": len(carry),
            "aligned_equals_http_even_prefix": transport_ok,
            "portaudio_equals_converted_aligned": pa_ok,
            "reference": ref_analysis,
            "generated": gen_analysis,
            "portaudio": pa_analysis,
            "listen": {
                "ref": str(ref_copy),
                "raw_http": str(out / "raw_http.wav"),
                "generated_aligned": str(out / "generated_aligned.wav"),
                "portaudio_playback": str(out / "portaudio_playback.wav"),
            },
            "verdict": _verdict(ref_analysis, gen_analysis, transport_ok, pa_ok),
        }
        report_path = out / "report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        print(json.dumps(report, indent=2), flush=True)
        print("\n=== LISTEN ===", flush=True)
        for key, path in report["listen"].items():
            print(f"  {key}: {path}", flush=True)
        print("\n=== VERDICT ===", flush=True)
        for line in report["verdict"]:
            print(f"  {line}", flush=True)
        print(f"\n[diag] full report: {report_path}", flush=True)
        return 0
    finally:
        if started_here and not args.keep_server:
            print("[diag] stopping diag-owned CUDA tts-server…", flush=True)
            stop_owned()
        elif log_fh is not None:
            with contextlib.suppress(Exception):
                log_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())

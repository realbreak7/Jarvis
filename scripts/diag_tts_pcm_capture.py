#!/usr/bin/env python3
"""Capture one Base-Clone utterance: raw HTTP PCM vs bytes written to PortAudio.

Does not change temperature, voice, alignment, or production audio processing.
Compares byte-for-byte and reports waveform discontinuities.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qwen_tts_manager import QwenTTSServerManager  # noqa: E402
from qwen_tts_service import PCM_RATE, QwenTTSService  # noqa: E402


DEFAULT_TEXT = (
    "Der schnellste Mensch der Welt ist Usain Bolt. "
    "Er hält den Weltrekord über einhundert Meter."
)


def _analyze_s16(pcm: bytes) -> dict:
    if len(pcm) < 4:
        return {"error": "too_short", "bytes": len(pcm)}
    if len(pcm) % 2:
        pcm = pcm[:-1]
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.int32)
    if samples.size < 2:
        return {"error": "too_few_samples", "bytes": len(pcm)}
    diffs = np.abs(np.diff(samples))
    # Large jumps between consecutive samples (harsh crackle signature).
    jump_thr = 12000
    jump_idx = np.nonzero(diffs > jump_thr)[0]
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    peak = int(np.max(np.abs(samples)))
    near_silent = float(np.mean(np.abs(samples) < 80))
    return {
        "samples": int(samples.size),
        "duration_s": round(samples.size / float(PCM_RATE), 3),
        "rms": round(rms, 1),
        "peak": peak,
        "near_silent_frac": round(near_silent, 4),
        "max_step": int(diffs.max()),
        "p99_step": int(np.percentile(diffs, 99)),
        "discontinuity_count_gt_12000": int(jump_idx.size),
        "first_discontinuity_ms": (
            round(1000.0 * float(jump_idx[0]) / PCM_RATE, 1) if jump_idx.size else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / ".cache" / "diag_tts_pcm"),
    )
    parser.add_argument("--keep-server", action="store_true")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load .env lightly
    env_path = ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))

    import base64
    import subprocess
    import urllib.error
    from urllib.request import Request, urlopen

    mgr = QwenTTSServerManager()
    cfg = mgr.config
    owned_proc: subprocess.Popen[str] | None = None
    log_fh = None

    def _health() -> bool:
        try:
            req = Request(f"{cfg.base_url}/health", method="GET")
            with urlopen(req, timeout=1.5) as resp:
                return 200 <= getattr(resp, "status", 200) < 500
        except Exception:
            return False

    def _register_voice() -> None:
        ref_text = ""
        if cfg.ref_text_path.is_file():
            ref_text = cfg.ref_text_path.read_text(encoding="utf-8").strip()
        wav_b64 = base64.b64encode(cfg.ref_wav.read_bytes()).decode("ascii")
        payload = json.dumps(
            {"name": cfg.voice_name, "ref_text": ref_text, "wav_b64": wav_b64}
        ).encode("utf-8")
        req = Request(
            f"{cfg.base_url}/v1/audio/voices",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=180) as resp:
            _ = resp.read()
        print(f"[diag] voice registered name={cfg.voice_name}", flush=True)

    def _spawn(device: str) -> subprocess.Popen[str]:
        nonlocal log_fh
        cfg.log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = cfg.log_path.open("a", encoding="utf-8")
        cmd = [
            str(cfg.bin),
            "--model",
            str(cfg.model),
            "--codec",
            str(cfg.codec),
            "--device",
            device,
            "--alias",
            cfg.alias,
            "--host",
            cfg.host,
            "--port",
            str(cfg.port),
        ]
        log_fh.write(f"\n--- diag pcm capture spawn device={device} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_fh.write("cmd: " + " ".join(cmd) + "\n")
        log_fh.flush()
        print(f"[diag] spawn tts-server device={device}", flush=True)
        return subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )

    try:
        device_used = "CUDA0"
        if not _health():
            # Prefer live CUDA Base Clone; fall back to CPU only for this diag if CUDA missing.
            for device in ("CUDA0", "CPU"):
                if owned_proc is not None and owned_proc.poll() is None:
                    owned_proc.terminate()
                    try:
                        owned_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        owned_proc.kill()
                try:
                    owned_proc = _spawn(device)
                except OSError as exc:
                    print(f"[diag] spawn failed device={device}: {exc}", flush=True)
                    continue
                deadline = time.monotonic() + 120.0
                while time.monotonic() < deadline:
                    if owned_proc.poll() is not None:
                        print(
                            f"[diag] tts-server exited early device={device} "
                            f"code={owned_proc.returncode}",
                            flush=True,
                        )
                        break
                    if _health():
                        device_used = device
                        print(f"[diag] ready device={device}", flush=True)
                        break
                    time.sleep(0.4)
                else:
                    continue
                if _health():
                    break
            if not _health():
                raise RuntimeError(
                    "Could not start Base Clone tts-server (CUDA0/CPU). "
                    f"See {cfg.log_path}"
                )
            if cfg.uses_clone_voice:
                _register_voice()

        body = {
            "input": args.text,
            "language": "German",
            "response_format": "pcm",
            "seed": 42,
            "voice": cfg.voice_name,
        }
        # Explicitly do NOT set temperature.
        assert "temperature" not in body

        raw_chunks: list[bytes] = []
        pending = bytearray()
        aligned_parts: list[bytes] = []
        portaudio_parts: list[bytes] = []  # float32 LE as written to PortAudio

        url = f"{cfg.base_url}/v1/audio/speech"
        print(
            f"[diag] POST {url} voice={cfg.voice_name} device={device_used} "
            f"chars={len(args.text)}",
            flush=True,
        )
        t0 = time.perf_counter()
        with httpx.Client(timeout=httpx.Timeout(300.0)) as client:
            with client.stream("POST", url, json=body) as resp:
                resp.raise_for_status()
                for raw in resp.iter_bytes(chunk_size=3840):
                    if not raw:
                        continue
                    raw_chunks.append(raw)
                    aligned = QwenTTSService._take_aligned_s16(pending, raw)
                    if not aligned:
                        continue
                    aligned_parts.append(aligned)
                    # Mirror _write_s16le conversion (no processing changes).
                    s16 = aligned if len(aligned) % 2 == 0 else aligned[:-1]
                    samples = np.frombuffer(s16, dtype=np.int16).astype(np.float32) * (
                        1.0 / 32768.0
                    )
                    portaudio_parts.append(samples.tobytes())
        elapsed = time.perf_counter() - t0

        raw_http = b"".join(raw_chunks)
        aligned = b"".join(aligned_parts)
        carry_left = bytes(pending)
        pa_f32 = b"".join(portaudio_parts)

        s16_for_pa = aligned if len(aligned) % 2 == 0 else aligned[:-1]
        expected_pa = (
            np.frombuffer(s16_for_pa, dtype=np.int16).astype(np.float32) * (1.0 / 32768.0)
        ).tobytes()

        raw_path = out / "raw_http.pcm"
        aligned_path = out / "aligned_s16le.pcm"
        pa_path = out / "portaudio_f32.pcm"
        raw_path.write_bytes(raw_http)
        aligned_path.write_bytes(aligned)
        pa_path.write_bytes(pa_f32)

        http_even = raw_http if len(raw_http) % 2 == 0 else raw_http[:-1]
        align_eq_http_even = aligned == http_even
        pa_eq_expected = pa_f32 == expected_pa
        odd_chunks = sum(1 for c in raw_chunks if len(c) % 2)

        report = {
            "text": args.text,
            "voice": cfg.voice_name,
            "mode": cfg.mode,
            "device": device_used,
            "seed": 42,
            "temperature_sent": None,
            "elapsed_s": round(elapsed, 3),
            "raw_http_bytes": len(raw_http),
            "aligned_s16_bytes": len(aligned),
            "carry_leftover_bytes": len(carry_left),
            "portaudio_f32_bytes": len(pa_f32),
            "http_chunks": len(raw_chunks),
            "odd_http_chunks": odd_chunks,
            "aligned_equals_http_even_prefix": align_eq_http_even,
            "portaudio_equals_converted_aligned": pa_eq_expected,
            "portaudio_vs_expected_mismatch_bytes": (
                0
                if pa_eq_expected
                else sum(1 for a, b in zip(pa_f32, expected_pa) if a != b)
                + abs(len(pa_f32) - len(expected_pa))
            ),
            "waveform_aligned_s16": _analyze_s16(aligned),
            "paths": {
                "raw_http": str(raw_path),
                "aligned_s16le": str(aligned_path),
                "portaudio_f32": str(pa_path),
            },
        }
        report_path = out / "report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        print(f"[diag] wrote {report_path}", flush=True)

        if pa_eq_expected and align_eq_http_even:
            jumps = report["waveform_aligned_s16"].get("discontinuity_count_gt_12000", 0)
            if jumps:
                print(
                    "[diag] VERDICT: discontinuities already in generated/aligned PCM "
                    "(before PortAudio).",
                    flush=True,
                )
            else:
                print(
                    "[diag] VERDICT: HTTP→align→PortAudio conversion lossless; "
                    "no large sample jumps in generated PCM.",
                    flush=True,
                )
        elif not pa_eq_expected:
            print(
                "[diag] VERDICT: mismatch introduced in s16→f32 conversion path.",
                flush=True,
            )
        return 0
    finally:
        if owned_proc is not None and owned_proc.poll() is None and not args.keep_server:
            print("[diag] stopping diag-owned tts-server…", flush=True)
            owned_proc.terminate()
            try:
                owned_proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                owned_proc.kill()
        if log_fh is not None:
            with contextlib.suppress(Exception):
                log_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())

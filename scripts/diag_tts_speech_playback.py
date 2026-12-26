#!/usr/bin/env python3
"""Real end-to-end Qwen speech → CallbackPcmPlayer capture diagnostic.

Why verify_pcm_player_host WAVs click (not speech)
-------------------------------------------------
`scripts/verify_pcm_player_host.py` builds fragments as::

    np.full(28032, 0.05 * (i + 1), dtype=np.float32)

That is a DC step of constant amplitude per fragment — zero zero-crossings,
no formants, no envelope. When the DAC holds a flat sample then jumps to the
next DC level (or to silence at onset/offset), the ear hears a regular click /
thump. Continuity checks pass (bit-exact) but the WAV is not speech.

This script instead:
  - Aborts unless CUDA0 / nvidia-smi works
  - Spawns an isolated Base Clone Q4_K_M tts-server (default port 18196)
  - Registers production voice `jarvis`, seed=42, temperature omitted
  - Feeds ≥5 German sentences through SentenceStreamer → QwenTTSService
    (production response-level CallbackPcmPlayer lifecycle + prefetch)
  - Captures callback output non-blocking via JARVIS_TTS_PCM_CAPTURE_S
  - Compares capture to the exact float32 pushed into the player
  - Writes listen WAVs under .cache/diag_tts_speech_playback/

Completion wait (do not treat activate idle as done)
----------------------------------------------------
Production emits two different TTS_IDLE shapes:

  * activate → `_cancel_except` → `_drop_slots` → TTS_IDLE(request_id=None)
    when `_pending == 0`. This is cancellation/activation cleanup, not playback.
  * After the last fragment: idle-hold → `mark_end` → CallbackPcmPlayer drain
    (including device tail) → `_stop_pcm_player` → TTS_IDLE(request_id=R)

The harness arms only after TTS_GENERATING for R, requires feeding to finish,
requires the drain snapshot taken inside `_stop_pcm_player`, then accepts only
TTS_IDLE with request_id=R. Ignoring "the first idle" alone is not enough.

Do not touch production :8095. Does not modify production modules.

  cd /path/to/jarvis && \\
    JARVIS_TTS_PCM_CAPTURE_S=180 JARVIS_TTS_PCM_DIAG=1 \\
    .venv/bin/python scripts/diag_tts_speech_playback.py
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Capture must be configured before importing qwen_tts_service (module-level consts).
os.environ.setdefault("JARVIS_TTS_PCM_CAPTURE_S", "180")
os.environ.setdefault("JARVIS_TTS_PCM_DIAG", "1")

sys.path.insert(0, str(ROOT))

from qwen_tts_manager import QwenTTSConfig, QwenTTSServerManager  # noqa: E402
from qwen_tts_service import PCM_RATE, QwenTTSService  # noqa: E402
from tts_service import SentenceStreamer  # noqa: E402

DIAG_PORT_DEFAULT = 18196  # isolated; production stays on 8095

DEFAULT_TEXT = (
    "Die Wiedergabe muss wie natürliche Sprache klingen und darf nicht knacken. "
    "Zwischen den einzelnen Sätzen soll der Fluss erhalten bleiben. "
    "Der Callback-Player hält dabei eine einzige durchgehende Sitzung offen. "
    "Wir prüfen außerdem, dass das Ende nicht abgeschnitten wird. "
    "Zum Schluss bestätigen Drain und Idle den sauberen Abschluss der Antwort."
)

# Stage budgets (seconds). Real CUDA synthesis of five sentences is usually <60s.
TIMEOUT_SERVER_S = 180.0
TIMEOUT_FIRST_GENERATING_S = 30.0
TIMEOUT_FIRST_PCM_S = 60.0
TIMEOUT_RESPONSE_COMPLETE_S = 300.0


@dataclass
class DrainSnapshot:
    """PCM + player stats captured inside `_stop_pcm_player` (after mark_end+drain)."""

    capture: np.ndarray
    stats: dict[str, Any]
    at_mono: float


@dataclass
class ResponsePlaybackWaiter:
    """Arm on response speech; complete only after drain + final TTS_IDLE(request_id).

    Distinguishes activation/cancellation idle (request_id is None) from the
    response-level idle emitted by `_idle_when_finished` after mark_end + drain.
    """

    request_id: int
    min_fragments: int = 1
    statuses: list[tuple[str, int | None]] = field(default_factory=list)
    fragments_spoken: int = 0
    generating_count: int = 0
    activation_idle_count: int = 0
    final_idle_count: int = 0
    samples_pushed_total: int = 0
    failure: str | None = None
    drain: DrainSnapshot | None = None
    mark_end_seen: bool = False

    _armed: bool = field(default=False, init=False, repr=False)
    _feeding_done: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _first_generating: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _first_pcm: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _drain_ready: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _complete: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _failed: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def note_fragment_enqueued(self) -> None:
        with self._lock:
            self.fragments_spoken += 1

    def mark_feeding_done(self) -> None:
        self._feeding_done.set()
        self._maybe_complete()

    def note_pcm_pushed(self, n_samples: int) -> None:
        if n_samples <= 0:
            return
        with self._lock:
            self.samples_pushed_total += int(n_samples)
        self._first_pcm.set()

    def note_mark_end(self) -> None:
        self.mark_end_seen = True

    def note_drain_snapshot(self, capture: np.ndarray, stats: dict[str, Any]) -> None:
        snap = DrainSnapshot(
            capture=np.asarray(capture, dtype=np.float32).reshape(-1).copy(),
            stats=dict(stats),
            at_mono=time.monotonic(),
        )
        with self._lock:
            self.drain = snap
            if bool(stats.get("ended")):
                self.mark_end_seen = True
        self._drain_ready.set()
        self._maybe_complete()

    def on_status(self, status: str, request_id: int | None = None) -> None:
        with self._lock:
            self.statuses.append((status, request_id))
        print(f"[diag] status={status} request_id={request_id}", flush=True)

        if status == "TTS_GENERATING" and (
            request_id is None or request_id == self.request_id
        ):
            with self._lock:
                self.generating_count += 1
                self._armed = True
            self._first_generating.set()
            self._maybe_complete()
            return

        if status != "TTS_IDLE":
            return

        # Activation / cancel cleanup always uses request_id=None in production.
        if request_id is None:
            with self._lock:
                self.activation_idle_count += 1
            print(
                "[diag] ignore activation/cancel TTS_IDLE(request_id=None); "
                "waiting for response-level idle after mark_end+drain",
                flush=True,
            )
            return

        if request_id != self.request_id:
            print(
                f"[diag] ignore TTS_IDLE for other request_id={request_id} "
                f"(want {self.request_id})",
                flush=True,
            )
            return

        with self._lock:
            self.final_idle_count += 1
        print(
            f"[diag] response-level TTS_IDLE request_id={request_id} "
            f"armed={self._armed} feeding_done={self._feeding_done.is_set()} "
            f"drain_ready={self._drain_ready.is_set()}",
            flush=True,
        )
        self._maybe_complete()

    def on_failed(self, request_id: int | None, exc: BaseException) -> None:
        if request_id is not None and request_id != self.request_id:
            return
        self.failure = f"{type(exc).__name__}: {exc}"
        self._failed.set()
        self._complete.set()

    def _ready_for_complete(self) -> bool:
        with self._lock:
            armed = self._armed
            fragments = self.fragments_spoken
            drain = self.drain
            final_idles = self.final_idle_count
        if self._failed.is_set():
            return True
        if not self._feeding_done.is_set():
            return False
        if fragments < self.min_fragments:
            return False
        if not armed:
            return False
        if final_idles < 1:
            return False
        if not self._drain_ready.is_set() or drain is None:
            return False
        # mark_end is reflected as stats.ended after drain; require nonempty push.
        if not bool(drain.stats.get("ended")) and not self.mark_end_seen:
            return False
        if not bool(drain.stats.get("presented")):
            return False
        if int(drain.stats.get("samples_pushed", 0) or 0) <= 0:
            return False
        return True

    def _maybe_complete(self) -> None:
        if self._ready_for_complete():
            self._complete.set()

    def wait_stage(self, event: threading.Event, *, label: str, timeout: float) -> None:
        t0 = time.perf_counter()
        print(f"[diag] stage wait: {label} timeout={timeout:.0f}s", flush=True)
        if not event.wait(timeout):
            raise SystemExit(
                f"ABORT: timed out after {timeout:.0f}s waiting for {label}. "
                f"{self.diagnostics()}"
            )
        print(
            f"[diag] stage ok: {label} in {time.perf_counter() - t0:.3f}s",
            flush=True,
        )

    def wait_response_complete(self, *, timeout: float) -> DrainSnapshot:
        t0 = time.perf_counter()
        print(
            f"[diag] stage wait: response_complete "
            f"(feeding+GENERATING+mark_end+drain+TTS_IDLE rid={self.request_id}) "
            f"timeout={timeout:.0f}s",
            flush=True,
        )
        while not self._complete.wait(0.25):
            if time.perf_counter() - t0 >= timeout:
                raise SystemExit(
                    f"ABORT: timed out after {timeout:.0f}s waiting for "
                    f"response completion. {self.diagnostics()}"
                )
            # Progress breadcrumb every ~5s.
            elapsed = time.perf_counter() - t0
            if int(elapsed) % 5 == 0 and abs(elapsed - int(elapsed)) < 0.3:
                print(f"[diag] still waiting… {self.diagnostics()}", flush=True)
        if self.failure:
            raise SystemExit(f"ABORT: TTS failed: {self.failure}. {self.diagnostics()}")
        if self.drain is None:
            raise SystemExit(f"ABORT: complete without drain snapshot. {self.diagnostics()}")
        print(
            f"[diag] stage ok: response_complete in {time.perf_counter() - t0:.3f}s "
            f"pushed={self.drain.stats.get('samples_pushed')} "
            f"played={self.drain.stats.get('samples_played')} "
            f"presented={self.drain.stats.get('presented')}",
            flush=True,
        )
        return self.drain

    def diagnostics(self) -> str:
        with self._lock:
            drain = self.drain
            return (
                f"armed={self._armed} feeding_done={self._feeding_done.is_set()} "
                f"fragments={self.fragments_spoken}/{self.min_fragments} "
                f"generating={self.generating_count} "
                f"activation_idles={self.activation_idle_count} "
                f"final_idles={self.final_idle_count} "
                f"first_pcm={self._first_pcm.is_set()} "
                f"pcm_pushed={self.samples_pushed_total} "
                f"mark_end={self.mark_end_seen} "
                f"drain_ready={self._drain_ready.is_set()} "
                f"presented={None if drain is None else drain.stats.get('presented')} "
                f"statuses={self.statuses[-8:]}"
            )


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
            "Run on the EndeavourOS desktop with the GPU driver loaded."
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


def _write_wav(path: Path, audio: np.ndarray, rate: int = PCM_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    i16 = (np.clip(audio.astype(np.float64), -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(i16.tobytes())


def _silence_runs(
    audio: np.ndarray, *, thresh: float = 1e-4, min_run: int = 240
) -> list[dict[str, float | int]]:
    silent = np.abs(audio) < thresh
    runs: list[dict[str, float | int]] = []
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
                        "ms": round(length * 1000 / PCM_RATE, 1),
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
                    "ms": round(length * 1000 / PCM_RATE, 1),
                }
            )
    return runs


def _analyze_speech(audio: np.ndarray, rate: int, label: str) -> dict[str, Any]:
    x = audio.astype(np.float64)
    if x.size < rate // 5:
        return {"label": label, "error": "too_short", "samples": int(x.size)}
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    mean = float(np.mean(x))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x)))))
    # Envelope peaks for rhythmic click detection (~fragment cadence).
    win = max(1, int(rate * 0.01))
    env = np.abs(x)
    if env.size > win:
        kernel = np.ones(win, dtype=np.float64) / win
        smooth = np.convolve(env, kernel, mode="same")
    else:
        smooth = env
    thr = max(0.02, float(np.percentile(smooth, 90)) * 0.6)
    peaks = np.nonzero(
        (smooth[1:-1] > thr)
        & (smooth[1:-1] >= smooth[:-2])
        & (smooth[1:-1] >= smooth[2:])
    )[0] + 1
    peak_intervals_ms: list[float] = []
    if peaks.size >= 3:
        iv = np.diff(peaks.astype(np.float64)) * 1000.0 / rate
        mid = iv[(iv >= 80.0) & (iv <= 400.0)]
        peak_intervals_ms = [round(float(v), 1) for v in mid[:40]]
    regular_click_suspect = False
    if len(peak_intervals_ms) >= 8:
        arr = np.asarray(peak_intervals_ms, dtype=np.float64)
        cv = float(np.std(arr) / max(np.mean(arr), 1e-9))
        regular_click_suspect = cv < 0.12 and float(np.mean(arr)) < 250.0

    n_fft = 2048
    hop = 512
    window = np.hanning(n_fft)
    specs = []
    for start in range(0, max(0, x.size - n_fft), hop):
        frame = x[start : start + n_fft] * window
        specs.append(np.abs(np.fft.rfft(frame)) ** 2)
    if not specs:
        return {"label": label, "error": "too_short_for_fft", "rms": rms, "peak": peak}
    psd = np.mean(np.stack(specs, axis=0), axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / rate)

    def band(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return float(np.sum(psd[m])) if np.any(m) else 0.0

    speech_p = band(300.0, 3000.0)
    hiss_p = band(6000.0, min(rate / 2.0 - 1.0, 11000.0))
    low_p = band(20.0, 200.0)
    total = float(np.sum(psd)) + 1e-20
    dc_like = abs(mean) > 0.01 and zcr < 0.02
    speech_like = (
        rms > 0.01
        and peak > 0.05
        and zcr > 0.05
        and speech_p / total > 0.15
        and not dc_like
        and not regular_click_suspect
    )
    return {
        "label": label,
        "rate": rate,
        "samples": int(x.size),
        "duration_s": round(x.size / rate, 3),
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "mean": round(mean, 6),
        "zcr": round(zcr, 4),
        "speech_band_frac": round(speech_p / total, 4),
        "hiss_vs_speech": round(hiss_p / max(speech_p, 1e-20), 4),
        "low_vs_total": round(low_p / total, 4),
        "dc_like": dc_like,
        "regular_click_suspect": regular_click_suspect,
        "peak_interval_ms_sample": peak_intervals_ms[:12],
        "speech_like": speech_like,
    }


def _find_pcm_offset(expected: np.ndarray, capture: np.ndarray) -> int | None:
    """Locate where `expected` sits inside `capture` (onset silence + device tail).

    Quiet leading PCM in real Qwen speech is often below a fixed amplitude
    threshold, so "first sample above thresh" is the wrong onset detector.
    Prefer an exact peak-anchored match; fall back to a coarse max-err search.
    """
    exp = np.asarray(expected, dtype=np.float32).reshape(-1)
    cap = np.asarray(capture, dtype=np.float32).reshape(-1)
    if exp.size == 0 or cap.size < exp.size:
        return None

    peak_i = int(np.argmax(np.abs(exp)))
    peak_v = float(exp[peak_i])
    if abs(peak_v) < 1e-3:
        peak_i = int(np.argmax(np.abs(exp) > 1e-3)) if np.any(np.abs(exp) > 1e-3) else 0
        peak_v = float(exp[peak_i])

    # Candidate starts where capture matches the expected peak sample.
    candidates = np.flatnonzero(np.abs(cap - peak_v) <= 1e-5)
    for c_idx in candidates:
        start = int(c_idx) - peak_i
        if start < 0 or start + exp.size > cap.size:
            continue
        window = cap[start : start + exp.size]
        if float(np.max(np.abs(window - exp))) <= 1e-5:
            return start

    # Coarse fallback (diag lengths are ~seconds, not minutes).
    best_err = float("inf")
    best_start: int | None = None
    step = 64
    limit = cap.size - exp.size
    for start in range(0, limit + 1, step):
        err = float(np.max(np.abs(cap[start : start + exp.size] - exp)))
        if err < best_err:
            best_err = err
            best_start = start
            if err <= 1e-5:
                break
    if best_start is None or best_err > 1e-5:
        # Refine around the coarse best.
        if best_start is None:
            return None
        lo = max(0, best_start - step)
        hi = min(limit, best_start + step)
        for start in range(lo, hi + 1):
            err = float(np.max(np.abs(cap[start : start + exp.size] - exp)))
            if err <= 1e-5:
                return start
            if err < best_err:
                best_err = err
                best_start = start
        return best_start if best_err <= 1e-5 else None
    return best_start


def _compare_pcm(
    expected: np.ndarray,
    capture: np.ndarray,
    *,
    intentional_silent: int,
) -> dict[str, Any]:
    """Align pushed PCM inside callback capture; report sample counts and max error.

    Callback capture = onset silence + exact pushed speech + device-tail silence.
    Interior underrun silence (if any) shows up as a failed contiguous match.
    """
    exp = np.asarray(expected, dtype=np.float32).reshape(-1)
    cap = np.asarray(capture, dtype=np.float32).reshape(-1)
    if exp.size == 0 or cap.size == 0:
        return {
            "aligned_ok": False,
            "error": "empty",
            "expected_samples": int(exp.size),
            "capture_samples": int(cap.size),
        }

    start = _find_pcm_offset(exp, cap)
    if start is None:
        return {
            "aligned_ok": False,
            "error": "no_contiguous_match",
            "expected_samples": int(exp.size),
            "capture_samples": int(cap.size),
            "intentional_silent_samples": int(intentional_silent),
        }

    window = cap[start : start + exp.size]
    max_err = float(np.max(np.abs(window - exp)))
    tail = cap[start + exp.size :]
    onset = cap[:start]
    onset_silent = int(np.sum(np.abs(onset) < 1e-4))
    tail_silent = int(np.sum(np.abs(tail) < 1e-4))
    # Silence outside the matched window should account for player samples_silent
    # (onset prebuffer / gaps / device tail). Non-silent extras mean corruption.
    exterior_silent = int(np.sum(np.abs(onset) < 1e-4) + np.sum(np.abs(tail) < 1e-4))
    exterior_nonsilent = int(onset.size + tail.size - exterior_silent)
    unexplained_inserted = max(0, exterior_silent - int(intentional_silent))
    # Allow a few samples of numerical/device jitter outside the matched span.
    aligned_ok = (
        max_err <= 1e-5
        and exterior_nonsilent == 0
        and unexplained_inserted == 0
    )
    return {
        "aligned_ok": aligned_ok,
        "max_err": max_err,
        "matched_samples": int(exp.size),
        "expected_samples": int(exp.size),
        "capture_samples": int(cap.size),
        "capture_speech_samples": int(exp.size),
        "onset_silence_samples": int(start),
        "tail_samples": int(tail.size),
        "onset_near_silent_samples": onset_silent,
        "tail_near_silent_samples": tail_silent,
        "exterior_nonsilent_samples": exterior_nonsilent,
        "inserted_silence_samples": exterior_silent,
        "intentional_silent_samples": int(intentional_silent),
        "unexplained_inserted_silence": unexplained_inserted,
        "missing_samples": 0 if max_err <= 1e-5 else int(exp.size),
        "extra_samples": exterior_nonsilent,
        "alignment_offset": int(start),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / ".cache" / "diag_tts_speech_playback"),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DIAG_PORT_DEFAULT,
        help=f"Isolated tts-server port (default {DIAG_PORT_DEFAULT})",
    )
    parser.add_argument("--keep-server", action="store_true")
    parser.add_argument(
        "--inter-sentence-pause-ms",
        type=float,
        default=0.0,
        help=(
            "After each completed sentence (except the last), pause this many ms "
            "before feeding more text. Use ≥900 with hybrid_rest to exercise "
            "soft-flush (HOLD_MS/ring) before EOS flush_speech_chunks."
        ),
    )
    args = parser.parse_args()

    _load_dotenv()
    gpu = require_cuda()

    text = " ".join(args.text.split())
    sentence_ends = sum(text.count(ch) for ch in ".!?")
    if sentence_ends < 5:
        raise SystemExit(
            f"ABORT: need ≥5 complete sentences; found {sentence_ends} terminators."
        )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["XDG_STATE_HOME"] = str(out / "state")

    base_cfg = QwenTTSConfig.from_env()
    if base_cfg.mode != "base_clone":
        raise SystemExit(
            f"ABORT: production mode is {base_cfg.mode!r}; this diag requires base_clone."
        )

    port = int(args.port)
    if port == 8095:
        raise SystemExit("ABORT: refusing production port 8095; pick an isolated --port.")
    if not _port_free(base_cfg.host, port):
        raise SystemExit(
            f"ABORT: {base_cfg.host}:{port} occupied. Free it or pass --port <free>."
        )

    cfg = QwenTTSConfig(
        bin=base_cfg.bin,
        model=base_cfg.model,
        codec=base_cfg.codec,
        host=base_cfg.host,
        port=port,
        ready_timeout=max(base_cfg.ready_timeout, TIMEOUT_SERVER_S),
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

    request_id = 1
    waiter = ResponsePlaybackWaiter(request_id=request_id, min_fragments=2)
    manager = QwenTTSServerManager(cfg)
    pushed_parts: list[np.ndarray] = []

    service = QwenTTSService(manager, on_status=waiter.on_status)
    service.on_response_failed = waiter.on_failed

    orig_write = service._write_pcm_samples

    def _write_tracked(samples: np.ndarray, **kwargs: object) -> None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size:
            pushed_parts.append(arr.copy())
            waiter.note_pcm_pushed(arr.size)
        orig_write(samples, **kwargs)

    service._write_pcm_samples = _write_tracked  # type: ignore[method-assign]

    orig_stop_pcm = service._stop_pcm_player

    async def _stop_pcm_tracked() -> None:
        with service._pcm_lock:
            player = service._pcm_player
        stats: dict[str, Any] = {}
        capture = np.zeros(0, dtype=np.float32)
        if player is not None:
            st = player.stats()
            stats = {
                "samples_pushed": st.samples_pushed,
                "samples_played": st.samples_played,
                "samples_silent": st.samples_silent,
                "app_underruns": st.app_underruns,
                "active_underrun_frames": st.active_underrun_frames,
                "rebuffers": st.rebuffer_count,
                "pa_underflows": st.pa_underflows,
                "pa_status_flags": st.pa_status_flags,
                "presented": st.presented,
                "ended": st.ended,
                "primed": st.primed,
                "active": st.active,
            }
            capture = player.capture_copy()
            print(
                f"[diag] drain snapshot before stop: pushed={st.samples_pushed} "
                f"played={st.samples_played} silent={st.samples_silent} "
                f"ended={st.ended} presented={st.presented} "
                f"capture_samples={capture.size}",
                flush=True,
            )
        waiter.note_drain_snapshot(capture, stats)
        await orig_stop_pcm()

    service._stop_pcm_player = _stop_pcm_tracked  # type: ignore[method-assign]

    # Observe mark_end on the live player without changing pcm_player.py.
    # Hook after `_ensure_pcm_output` so both activate-prime and first-write paths attach.
    orig_ensure = service._ensure_pcm_output

    def _ensure_and_hook_mark_end() -> None:
        orig_ensure()
        with service._pcm_lock:
            player = service._pcm_player
        if player is None or getattr(player, "_diag_mark_end_hooked", False):
            return
        real_mark_end = player.mark_end

        def _mark_end_tracked() -> None:
            print("[diag] CallbackPcmPlayer.mark_end()", flush=True)
            waiter.note_mark_end()
            real_mark_end()

        player.mark_end = _mark_end_tracked  # type: ignore[method-assign]
        player._diag_mark_end_hooked = True  # type: ignore[attr-defined]

    service._ensure_pcm_output = _ensure_and_hook_mark_end  # type: ignore[method-assign]

    fragments: list[str] = []

    def _dispatch(frag: str) -> None:
        fragments.append(frag)
        ok = service.speak(frag, request_id=request_id)
        waiter.note_fragment_enqueued()
        print(
            f"[diag] fragment#{len(fragments)} ok={ok} chars={len(frag)} text={frag!r}",
            flush=True,
        )

    t0 = time.perf_counter()
    try:
        print(
            f"[diag] ensure_running isolated port={port} model={cfg.model.name} "
            f"voice={cfg.voice_name} device=CUDA0 timeout={TIMEOUT_SERVER_S:.0f}s",
            flush=True,
        )
        info = manager.ensure_running(
            on_status=lambda m: print(f"[diag] mgr: {m}", flush=True)
        )
        print(f"[diag] manager={info}", flush=True)
        if not manager.ready:
            raise SystemExit("ABORT: tts-server not ready on isolated port")

        service.set_enabled(True)
        print(
            f"[diag] activate request_id={request_id} "
            "(expect immediate TTS_IDLE None — must not complete waiter)",
            flush=True,
        )
        service.activate(request_id)
        # Give activate cancel a moment to emit its idle without racing feed.
        time.sleep(0.15)
        if waiter.activation_idle_count < 1:
            print(
                "[diag] note: no activation TTS_IDLE yet "
                f"(activation_idles={waiter.activation_idle_count})",
                flush=True,
            )
        if waiter._complete.is_set() and not waiter.failure:
            raise SystemExit(
                "ABORT: waiter completed on activate idle — race still present. "
                + waiter.diagnostics()
            )

        streamer = SentenceStreamer(_dispatch)
        pause_s = max(0.0, float(args.inter_sentence_pause_ms) / 1000.0)
        # Preserve original word spacing (critical for SentenceStreamer cuts). When
        # pause_s>0, pause after each sentence terminator so hybrid_rest soft-flush
        # can run before EOS flush_speech_chunks.
        words = text.split(" ")
        buf = ""
        for i, w in enumerate(words):
            buf += w + (" " if i + 1 < len(words) else "")
            ended = any(w.endswith(ch) for ch in ".!?…")
            if len(buf) >= 28 or i + 1 == len(words) or (pause_s > 0 and ended):
                streamer.feed(buf)
                buf = ""
                time.sleep(0.02)
                if pause_s > 0 and ended and i + 1 < len(words):
                    print(
                        f"[diag] inter-sentence pause {pause_s:.3f}s "
                        f"after word={w!r} (soft-flush window; no EOS flush yet)",
                        flush=True,
                    )
                    time.sleep(pause_s)
        streamer.flush()
        # hybrid_rest: synthesize buffered remainder as one unit after streamer EOS.
        flushed = service.flush_speech_chunks()
        print(f"[diag] flush_speech_chunks emitted={flushed}", flush=True)
        waiter.mark_feeding_done()
        print(
            f"[diag] feeding done fragments={len(fragments)} "
            f"sentence_terminators={sentence_ends}",
            flush=True,
        )
        if len(fragments) < 2:
            raise SystemExit(
                f"ABORT: need ≥2 SentenceStreamer fragments; got {len(fragments)}"
            )

        waiter.wait_stage(
            waiter._first_generating,
            label="first TTS_GENERATING",
            timeout=TIMEOUT_FIRST_GENERATING_S,
        )
        waiter.wait_stage(
            waiter._first_pcm,
            label="first PCM push into CallbackPcmPlayer",
            timeout=TIMEOUT_FIRST_PCM_S,
        )
        drain = waiter.wait_response_complete(timeout=TIMEOUT_RESPONSE_COMPLETE_S)

        # Keep the isolated server alive until every fragment finished and PCM drained.
        if not manager.ready:
            raise SystemExit(
                "ABORT: tts-server became unready before response completion"
            )

        expected = (
            np.concatenate(pushed_parts) if pushed_parts else np.zeros(0, dtype=np.float32)
        )
        capture = drain.capture
        last_stats = drain.stats
        intentional_silent = int(last_stats.get("samples_silent", 0) or 0)

        if expected.size == 0:
            raise SystemExit("ABORT: qwen_original PCM empty — synthesis never pushed")
        if capture.size == 0:
            raise SystemExit("ABORT: callback_capture PCM empty — player never drained")

        qwen_wav = out / "qwen_original.wav"
        capture_wav = out / "callback_capture.wav"
        _write_wav(qwen_wav, expected)
        _write_wav(capture_wav, capture)

        persisted = list((out / "state" / "jarvis").glob("pcm_capture_gen*.wav"))

        expected_analysis = _analyze_speech(expected, PCM_RATE, "qwen_original")
        capture_analysis = _analyze_speech(capture, PCM_RATE, "callback_capture")
        compare = _compare_pcm(
            expected, capture, intentional_silent=intentional_silent
        )

        thresh = 1e-4
        align_off = compare.get("alignment_offset")
        interior_gaps: list[dict[str, float | int]] = []
        if isinstance(align_off, int) and expected.size:
            matched = capture[align_off : align_off + expected.size]
            interior_gaps = _silence_runs(
                matched, thresh=thresh, min_run=int(PCM_RATE * 0.08)
            )

        truncated_tail = False
        if isinstance(align_off, int) and expected.size:
            tail_n = min(int(PCM_RATE * 0.2), expected.size)
            if tail_n > 0:
                exp_tail_rms = float(np.sqrt(np.mean(expected[-tail_n:] ** 2)))
                cap_tail = capture[align_off + expected.size - tail_n : align_off + expected.size]
                if cap_tail.size == tail_n:
                    cap_tail_rms = float(np.sqrt(np.mean(cap_tail**2)))
                    truncated_tail = (
                        exp_tail_rms > 0.01 and cap_tail_rms < exp_tail_rms * 0.15
                    )
                else:
                    truncated_tail = True

        nonempty_original = expected.size >= PCM_RATE // 5
        nonempty_capture = capture.size >= PCM_RATE // 5

        checks = {
            "nonempty_original": nonempty_original,
            "nonempty_capture": nonempty_capture,
            "speech_like_capture": bool(capture_analysis.get("speech_like")),
            "speech_like_original": bool(expected_analysis.get("speech_like")),
            "no_regular_click": not bool(capture_analysis.get("regular_click_suspect")),
            "no_dc_like": not bool(capture_analysis.get("dc_like")),
            "pcm_aligned": bool(compare.get("aligned_ok")),
            "no_pa_underflows": int(last_stats.get("pa_underflows", -1) or 0) == 0,
            "no_rebuffers": int(last_stats.get("rebuffers", -1) or 0) == 0,
            "presented": bool(last_stats.get("presented")),
            "mark_end_ended": bool(last_stats.get("ended")) or waiter.mark_end_seen,
            # Final idle must be the response-level one (rid=R), not activate None.
            "response_idle_not_activation": waiter.final_idle_count >= 1,
            "tts_idle": any(
                s == "TTS_IDLE" and rid == request_id for s, rid in waiter.statuses
            ),
            "no_truncated_tail": not truncated_tail,
            "fragments_ge_2": len(fragments) >= 2,
            "sentences_ge_5": sentence_ends >= 5,
            "no_unexplained_underruns": (
                int(last_stats.get("app_underruns", 0) or 0) == 0
                or int(compare.get("unexplained_inserted_silence", 0) or 0) == 0
            ),
        }

        ok = all(checks.values()) and not waiter.failure

        report = {
            "ok": ok,
            "gpu": gpu,
            "device": "CUDA0",
            "base_url": cfg.base_url,
            "model": str(cfg.model),
            "codec": str(cfg.codec),
            "voice": cfg.voice_name,
            "mode": cfg.mode,
            "seed": 42,
            "temperature_sent": None,
            "language": "German",
            "text": text,
            "sentence_terminators": sentence_ends,
            "fragments": fragments,
            "fragment_count": len(fragments),
            "statuses": [
                {"status": s, "request_id": rid} for s, rid in waiter.statuses
            ],
            "activation_idle_count": waiter.activation_idle_count,
            "final_idle_count": waiter.final_idle_count,
            "waiter": waiter.diagnostics(),
            "player_stats": last_stats,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "qwen_original": expected_analysis,
            "callback_capture": capture_analysis,
            "compare": compare,
            "interior_silence_runs_ge_80ms": interior_gaps,
            "truncated_tail": truncated_tail,
            "checks": checks,
            "listen": {
                "qwen_original": str(qwen_wav),
                "callback_capture": str(capture_wav),
                "persisted_captures": [str(p) for p in persisted],
            },
            "synthetic_click_explanation": (
                "verify_pcm_player_host uses np.full(..., constant_amplitude) DC blocks; "
                "DAC step edges sound like rhythmic clicks — not a speech quality test."
            ),
            "failure": waiter.failure,
            "smallest_fix_if_failed": None
            if ok
            else (
                "If pcm_aligned is false with unexplained_inserted_silence>0 or "
                "missing/extra samples: inspect CallbackPcmPlayer ring drain / "
                "mark_end timing in pcm_player.py + qwen_tts_service._idle_when_finished. "
                "If speech_like is false but qwen_original is speech_like: player "
                "corruption. If both not speech_like: Qwen generation / voice path. "
                "Do not change TTS voice/seed/temp to 'fix' playback."
            ),
        }
        report_path = out / "report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        print("\n=== LISTEN ===", flush=True)
        print(f"  callback_capture: {capture_wav}", flush=True)
        print(f"  qwen_original:    {qwen_wav}", flush=True)
        print(f"\n[diag] report: {report_path}", flush=True)
        print(f"[diag] PASS" if ok else "[diag] FAIL", flush=True)
        return 0 if ok else 1
    finally:
        with contextlib.suppress(Exception):
            service.stop()
        if not args.keep_server:
            print("[diag] stopping diag-owned CUDA tts-server…", flush=True)
            with contextlib.suppress(Exception):
                manager.stop_owned()


if __name__ == "__main__":
    raise SystemExit(main())

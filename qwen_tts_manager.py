"""Owned qwentts.cpp tts-server lifecycle for Jarvis.

Default path: Base 0.6B Q4 + cloned voice from a VoiceDesign reference WAV.
VoiceDesign alone cannot lock speaker identity across requests (no ref_spk_emb).

Starts only with Fast. Never runs alongside Big. Terminates only processes Jarvis started.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from process_attach import AttachedProcess

Status = Callable[[str], None] | None
OwnedProcess = subprocess.Popen[str] | AttachedProcess

ROOT = Path(__file__).resolve().parent
DEFAULT_BIN = ROOT / "eval_qwentts_cpp" / "qwentts.cpp" / "build" / "tts-server"
# Base supports POST /v1/audio/voices + ref_spk_emb; VoiceDesign does not.
DEFAULT_MODEL = ROOT / "eval_qwentts_cpp" / "models" / "qwen-talker-0.6b-base-Q4_K_M.gguf"
DEFAULT_CODEC = ROOT / "eval_qwentts_cpp" / "models" / "qwen-tokenizer-12hz-Q4_K_M.gguf"
DEFAULT_REF_WAV = ROOT / "assets" / "tts" / "jarvis_ref.wav"
DEFAULT_REF_TEXT = ROOT / "assets" / "tts" / "jarvis_ref.txt"
VRAM_RELEASE_TIMEOUT_S = 30.0
READY_TIMEOUT_S = 90.0
MIN_FREE_MIB_DEFAULT = 1024.0
DEFAULT_VOICE_NAME = "jarvis"


def _notify(callback: Status, message: str) -> None:
    if callback:
        callback(message)


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def require_loopback_host(host: str, *, name: str) -> str:
    """Local TTS has no auth. Refuse any non-loopback bind."""
    value = (host or "").strip() or "127.0.0.1"
    if value.lower() not in _LOOPBACK_HOSTS:
        raise ValueError(f"{name} must be a loopback address, not {value!r}")
    return value


def _expand(path: str | Path) -> Path:
    return Path(os.path.expanduser(str(path))).resolve()


def nvidia_free_mib() -> float | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        )
        return float(out.strip().splitlines()[0].strip())
    except (FileNotFoundError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def nvidia_used_mib() -> float | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        )
        return float(out.strip().splitlines()[0].strip())
    except (FileNotFoundError, subprocess.SubprocessError, ValueError, IndexError):
        return None


@dataclass(frozen=True)
class QwenTTSConfig:
    bin: Path
    model: Path
    codec: Path
    host: str
    port: int
    ready_timeout: float
    min_free_mib: float
    instruct: str
    alias: str
    # base_clone: register ref WAV once, synthesize with voice= (locks identity).
    # voice_design: legacy instruct-only path (speaker drifts per request).
    mode: str
    voice_name: str
    ref_wav: Path
    ref_text_path: Path

    @classmethod
    def from_env(cls) -> "QwenTTSConfig":
        instruct = os.getenv(
            "JARVIS_QWEN_TTS_INSTRUCT",
            "Adult male personal assistant. Midrange baritone leaning slightly toward tenor — "
            "not deep, not thin. Calm, warm, cultured, and quietly confident. Measured pace "
            "with natural pauses and clean diction. When speaking English: native British "
            "Received Pronunciation, understated and precise. When speaking German: native "
            "Standard German (Hochdeutsch), clear and natural. No gravel, no theatrical boom, "
            "no exaggerated masculinity, no cartoonish accent.",
        ).strip()
        mode = (os.getenv("JARVIS_QWEN_TTS_MODE", "base_clone") or "base_clone").strip().lower()
        if mode not in ("base_clone", "voice_design"):
            mode = "base_clone"
        return cls(
            bin=_expand(os.getenv("JARVIS_QWEN_TTS_BIN", str(DEFAULT_BIN))),
            model=_expand(os.getenv("JARVIS_QWEN_TTS_MODEL", str(DEFAULT_MODEL))),
            codec=_expand(os.getenv("JARVIS_QWEN_TTS_CODEC", str(DEFAULT_CODEC))),
            host=require_loopback_host(
                os.getenv("JARVIS_QWEN_TTS_HOST", "127.0.0.1"),
                name="JARVIS_QWEN_TTS_HOST",
            ),
            port=int(os.getenv("JARVIS_QWEN_TTS_PORT", "8095")),
            ready_timeout=float(os.getenv("JARVIS_QWEN_TTS_READY_TIMEOUT", str(READY_TIMEOUT_S))),
            min_free_mib=float(
                os.getenv("JARVIS_QWEN_TTS_MIN_FREE_MIB", str(MIN_FREE_MIB_DEFAULT))
            ),
            instruct=instruct,
            alias=(
                os.getenv("JARVIS_QWEN_TTS_ALIAS", "qwen3-tts-base-0.6b-q4").strip()
                or "qwen3-tts-base-0.6b-q4"
            ),
            mode=mode,
            voice_name=(
                os.getenv("JARVIS_QWEN_TTS_VOICE", DEFAULT_VOICE_NAME).strip() or DEFAULT_VOICE_NAME
            ),
            ref_wav=_expand(os.getenv("JARVIS_QWEN_TTS_REF_WAV", str(DEFAULT_REF_WAV))),
            ref_text_path=_expand(os.getenv("JARVIS_QWEN_TTS_REF_TEXT", str(DEFAULT_REF_TEXT))),
        )

    @property
    def uses_clone_voice(self) -> bool:
        return self.mode == "base_clone"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def log_path(self) -> Path:
        state = Path(
            os.getenv(
                "XDG_STATE_HOME",
                str(Path.home() / ".local" / "state"),
            )
        )
        return state / "jarvis" / "qwen-tts-server.log"


class QwenTTSServerManager:
    """Start / stop a single owned tts-server. Never kills foreign processes."""

    def __init__(self, config: QwenTTSConfig | None = None) -> None:
        self.config = config or QwenTTSConfig.from_env()
        self._process: OwnedProcess | None = None
        self._owned = False
        self._log_handle = None
        self._lock = threading.Lock()
        self._voice_registered = False

    @property
    def owned(self) -> bool:
        return self._owned

    @property
    def ready(self) -> bool:
        return self._owned and self._process is not None and self._process.poll() is None and self._health_ok()

    def probe(self) -> dict[str, object]:
        return {
            "reachable": self._health_ok(),
            "owned": self._owned,
            "ready": self.ready,
            "base_url": self.config.base_url,
            "pid": None if not self._process else self._process.pid,
        }

    def assert_files(self) -> None:
        if not self.config.bin.is_file():
            raise RuntimeError(f"qwen tts-server nicht gefunden: {self.config.bin}")
        if not os.access(self.config.bin, os.X_OK):
            raise RuntimeError(f"qwen tts-server nicht ausführbar: {self.config.bin}")
        if not self.config.model.is_file():
            raise RuntimeError(f"Qwen TTS Modell fehlt: {self.config.model}")
        if not self.config.codec.is_file():
            raise RuntimeError(f"Qwen TTS Codec fehlt: {self.config.codec}")
        if self.config.uses_clone_voice and not self.config.ref_wav.is_file():
            raise RuntimeError(
                f"Qwen TTS Referenzstimme fehlt (base_clone): {self.config.ref_wav}"
            )

    def ensure_vram_margin(self) -> None:
        free = nvidia_free_mib()
        if free is None:
            return  # cannot measure — do not block; host may lack NVML in sandbox
        if free < self.config.min_free_mib:
            raise RuntimeError(
                f"Zu wenig freier VRAM für Qwen TTS "
                f"({free:.0f} MiB < {self.config.min_free_mib:.0f} MiB)."
            )

    def ensure_running(self, on_status: Status = None) -> dict[str, object]:
        """Idempotent start. Raises on missing files, foreign port owner, or VRAM margin."""
        with self._lock:
            if self.ready:
                if self.config.uses_clone_voice and not self._voice_registered:
                    self._register_clone_voice(on_status)
                _notify(on_status, "Qwen TTS bereit")
                return {
                    "started": False,
                    "owned": True,
                    "voice": self.config.voice_name if self._voice_registered else None,
                    "mode": self.config.mode,
                    **self.probe(),
                }

            self.assert_files()

            if self._port_open() and not self._owned:
                adopted = self._adopt_if_compatible(on_status)
                if adopted is not None:
                    return adopted
                raise RuntimeError(
                    f"Port {self.config.port} ist belegt, aber nicht von Jarvis gestartet. "
                    "Fremde Prozesse werden nicht beendet."
                )

            if self._owned and self._process and self._process.poll() is not None:
                self._owned = False
                self._process = None
                self._voice_registered = False
                self._close_log()
            elif self._owned and self._process and self._process.poll() is None and not self._health_ok():
                # Ready-timeout left the owned server alive. Stop it before a second spawn.
                self._stop_owned_locked(on_status)

            self.ensure_vram_margin()
            _notify(on_status, "Starte Qwen TTS…")
            self._spawn(on_status)
            try:
                self._wait_ready(on_status)
            except Exception:
                self._stop_owned_locked(on_status)
                raise
            if self.config.uses_clone_voice:
                self._register_clone_voice(on_status)
            _notify(on_status, "Qwen TTS bereit")
            return {
                "started": True,
                "owned": True,
                "voice": self.config.voice_name if self._voice_registered else None,
                "mode": self.config.mode,
                **self.probe(),
            }

    def _register_clone_voice(self, on_status: Status = None) -> None:
        """Register the VoiceDesign reference WAV as a persistent Base clone voice."""
        cfg = self.config
        ref_text = ""
        if cfg.ref_text_path.is_file():
            ref_text = cfg.ref_text_path.read_text(encoding="utf-8").strip()
        wav_b64 = base64.b64encode(cfg.ref_wav.read_bytes()).decode("ascii")
        payload = {
            "name": cfg.voice_name,
            "ref_text": ref_text,
            "wav_b64": wav_b64,
        }
        body = json.dumps(payload).encode("utf-8")
        _notify(on_status, f"Registriere Stimme '{cfg.voice_name}'…")
        try:
            req = Request(
                f"{cfg.base_url}/v1/audio/voices",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=120) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                if not (200 <= getattr(resp, "status", 200) < 300):
                    raise RuntimeError(f"voice register HTTP {getattr(resp, 'status', '?')}: {raw}")
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            raise RuntimeError(f"Qwen TTS Stimme konnte nicht registriert werden: {detail}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"Qwen TTS Stimme konnte nicht registriert werden: {exc}") from exc
        self._voice_registered = True
        print(
            f"[jarvis-qwen-tts] voice registered name={cfg.voice_name} "
            f"ref={cfg.ref_wav.name} ref_text_chars={len(ref_text)}",
            flush=True,
        )
        _notify(on_status, f"Stimme '{cfg.voice_name}' registriert")

    def stop_owned(self, on_status: Status = None) -> None:
        """Stop only an owned child, then wait for port + optional VRAM drop."""
        with self._lock:
            self._stop_owned_locked(on_status)

    def _stop_owned_locked(self, on_status: Status = None) -> None:
        if not self._owned or not self._process:
            self._process = None
            self._owned = False
            self._voice_registered = False
            self._close_log()
            return
        used_before = nvidia_used_mib()
        process = self._process
        self._process = None
        self._owned = False
        self._voice_registered = False
        if process.poll() is None:
            _notify(on_status, "Beende Qwen TTS…")
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=5)
        self._close_log()
        deadline = time.monotonic() + VRAM_RELEASE_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._port_open():
                time.sleep(0.3)
                continue
            used = nvidia_used_mib()
            if used_before is None or used is None:
                time.sleep(0.5)
                break
            if used <= max(800.0, used_before - 800.0):
                break
            time.sleep(0.4)
        _notify(on_status, "Qwen TTS entladen")

    def shutdown(self) -> None:
        self.stop_owned(None)

    def _spawn(self, on_status: Status) -> None:
        cfg = self.config
        cfg.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self._log_handle is not None:
            self._close_log()
        self._log_handle = cfg.log_path.open("a", encoding="utf-8")
        cmd = [
            str(cfg.bin),
            "--model",
            str(cfg.model),
            "--codec",
            str(cfg.codec),
            "--device",
            "CUDA0",
            "--alias",
            cfg.alias,
            "--host",
            cfg.host,
            "--port",
            str(cfg.port),
        ]
        self._log_handle.write(
            f"\n--- jarvis qwen-tts spawn {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
        self._log_handle.write("cmd: " + " ".join(cmd) + "\n")
        self._log_handle.flush()
        print("[jarvis-qwen-tts] spawn", flush=True)
        _notify(on_status, "Starte tts-server…")
        env = os.environ.copy()
        env["GGML_BACKEND"] = "CUDA0"
        self._process = subprocess.Popen(
            cmd,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
            env=env,
        )
        self._owned = True

    def _wait_ready(self, on_status: Status) -> None:
        deadline = time.monotonic() + self.config.ready_timeout
        while time.monotonic() < deadline:
            if self._process and self._process.poll() is not None:
                raise RuntimeError(
                    f"tts-server beendete sich früh (exit {self._process.returncode}). "
                    f"Log: {self.config.log_path}"
                )
            if self._health_ok():
                return
            _notify(on_status, "Warte auf Qwen TTS…")
            time.sleep(0.4)
        raise RuntimeError(
            f"Qwen TTS nicht rechtzeitig bereit ({self.config.ready_timeout:.0f}s). "
            f"Log: {self.config.log_path}"
        )

    def _health_ok(self) -> bool:
        try:
            req = Request(f"{self.config.base_url}/health", method="GET")
            with urlopen(req, timeout=1.5) as resp:
                return 200 <= getattr(resp, "status", 200) < 500
        except (URLError, TimeoutError, OSError):
            return False

    def _port_open(self) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.4)
            return sock.connect_ex((self.config.host, self.config.port)) == 0

    def _adopt_if_compatible(self, on_status: Status = None) -> dict[str, object] | None:
        """Reuse a healthy orphan tts-server on our configured port when the model matches."""
        peers = self._find_peer_tts_pids()
        matched = [pid for pid in peers if self._pid_matches_model(pid, self.config.model)]
        if not matched or not self._health_ok():
            return None
        pid = matched[0]
        self._process = AttachedProcess(pid)
        self._owned = True
        self._voice_registered = False
        print(
            f"[jarvis-qwen-tts] adopted orphan pid={pid} port={self.config.port} "
            f"model={self.config.model.name}",
            flush=True,
        )
        _notify(on_status, f"Qwen TTS übernommen (pid {pid})")
        if self.config.uses_clone_voice:
            self._register_clone_voice(on_status)
        _notify(on_status, "Qwen TTS bereit")
        return {
            "started": False,
            "owned": True,
            "adopted": True,
            "voice": self.config.voice_name if self._voice_registered else None,
            "mode": self.config.mode,
            **self.probe(),
        }

    @staticmethod
    def _pid_matches_model(pid: int, model_path: Path) -> bool:
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            return False
        cmdline = raw.replace(b"\x00", b" ").decode("utf-8", "replace")
        return str(model_path) in cmdline or model_path.name in cmdline

    def _find_peer_tts_pids(self) -> list[int]:
        found: list[int] = []
        our_pid = self._process.pid if self._process and self._process.poll() is None else None
        try:
            out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True, timeout=3)
        except (FileNotFoundError, subprocess.SubprocessError):
            return found
        marker = f"--port {self.config.port}"
        for line in out.splitlines():
            text = line.strip()
            if "tts-server" not in text:
                continue
            if marker not in text and f"--port={self.config.port}" not in text:
                continue
            try:
                pid = int(text.split(None, 1)[0])
            except ValueError:
                continue
            if our_pid is not None and pid == our_pid:
                continue
            found.append(pid)
        return found

    def _close_log(self) -> None:
        if self._log_handle is not None:
            with contextlib.suppress(Exception):
                self._log_handle.close()
            self._log_handle = None

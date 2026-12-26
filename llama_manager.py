"""Owned llama-server lifecycle for Jarvis Fast/Big GGUF models.

Only one model occupies the GPU. Jarvis terminates only processes it started.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from lamq_manager import SmokeResult, evaluate_smoke_payload
from process_attach import AttachedProcess

Status = Callable[[str], None] | None
Slot = Literal["fast", "big"]
OwnedProcess = subprocess.Popen[str] | AttachedProcess

SMOKE_MAX_TOKENS = 16
SMOKE_PROMPT = "Reply with exactly: OK"
VRAM_RELEASE_TIMEOUT_S = 45.0
# Phase 2 exclusive peak on this GPU. Admission uses this plus headroom.
VISION_PEAK_MIB = 8104.0
VISION_HEADROOM_MIB = 1024.0
VISION_READY_TIMEOUT_S = 60.0

# Matching Qwen3.5-9B F16 projector. Confirmed by the isolated native-vision test.
FAST_MMPROJ_SHA256 = "2f7ce3652232b91c2220fad23f5b62d110f67e84bd5ed33a7d2bea82f8ee1d26"
FAST_MMPROJ_SIZE = 918165888
# Measured Fast + projector image peak on this RTX 5070. TTS still needs 1024 MiB after load.
NATIVE_FAST_MMPROJ_IMAGE_PEAK_MIB = 8474.0
TTS_RESERVE_MIB = 1024.0
NATIVE_VISION_UNAVAILABLE = (
    "Native Vision ist nicht verfügbar. Fast läuft nur mit Text. "
    "Qwen TTS und normale Sprache bleiben aktiv. "
    "Das separate Qwen3-VL-Modell wird nicht geladen."
)


def _notify(callback: Status, message: str) -> None:
    if callback:
        callback(message)


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def require_loopback_host(host: str, *, name: str) -> str:
    """Local model servers have no auth. Refuse any non-loopback bind."""
    value = (host or "").strip() or "127.0.0.1"
    if value.lower() not in _LOOPBACK_HOSTS:
        raise ValueError(f"{name} must be a loopback address, not {value!r}")
    return value


def _expand(path: str) -> Path:
    return Path(os.path.expanduser(path)).resolve()


def _default_bin() -> Path:
    return _expand(
        os.getenv(
            "JARVIS_LLAMA_BIN",
            "~/Models/llama.cpp-jarvis-cuda/build/bin/llama-server",
        )
    )


def _default_fast_model() -> Path:
    return _expand(
        os.getenv(
            "JARVIS_FAST_MODEL",
            "~/Models/JarvisModels/Base/Qwen3.5-9B.i1-Q5_K_M.gguf",
        )
    )


def _default_big_model() -> Path:
    # Shard 1 only — llama.cpp resolves -00002/-00003 beside it.
    return _expand(
        os.getenv(
            "JARVIS_BIG_MODEL",
            "~/Models/JarvisModels/Qwen4-35B-AB/models/original/"
            "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        )
    )


def _default_vision_model() -> Path:
    return _expand(
        os.getenv(
            "JARVIS_VISION_GGUF",
            "~/Models/JarvisModels/Vision/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
        )
    )


def _default_vision_mmproj() -> Path:
    return _expand(
        os.getenv(
            "JARVIS_VISION_MMPROJ",
            "~/Models/JarvisModels/Vision/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
        )
    )


def _fast_mmproj_disabled() -> bool:
    raw = (os.getenv("JARVIS_FAST_MMPROJ") or "").strip().lower()
    return raw in {"0", "off", "none", "false", "no"}


def _default_fast_mmproj() -> Path | None:
    if _fast_mmproj_disabled():
        return None
    raw = (os.getenv("JARVIS_FAST_MMPROJ") or "").strip()
    if raw:
        return _expand(raw)
    return _expand("~/Models/JarvisModels/Vision/mmproj-Qwen3.5-9B-F16.gguf")


@dataclass(frozen=True)
class SlotSpec:
    key: Slot
    model_path: Path
    ctx: int
    label: str


@dataclass(frozen=True)
class LlamaConfig:
    bin: Path
    host: str
    port: int
    temperature: float
    max_tokens: int
    ready_timeout: float
    fast: SlotSpec
    big: SlotSpec
    vision_model: Path | None = None
    vision_mmproj: Path | None = None
    vision_port: int = 8099
    vision_ctx: int = 4096
    fast_mmproj: Path | None = None

    @classmethod
    def from_env(cls) -> "LlamaConfig":
        from inference_backend import resolve_max_tokens, resolve_temperature

        host = require_loopback_host(
            os.getenv("JARVIS_LLAMA_HOST", os.getenv("JARVIS_INFERENCE_HOST", "127.0.0.1")),
            name="JARVIS_LLAMA_HOST",
        )
        port = int(os.getenv("JARVIS_LLAMA_PORT", os.getenv("JARVIS_INFERENCE_PORT", "8098")))
        fast_ctx = int(os.getenv("JARVIS_FAST_CONTEXT", "4096"))
        big_ctx = int(os.getenv("JARVIS_BIG_CONTEXT", "8192"))
        vision_ctx = int(os.getenv("JARVIS_VISION_CONTEXT", "4096"))
        return cls(
            bin=_default_bin(),
            host=host,
            port=port,
            temperature=resolve_temperature(),
            max_tokens=resolve_max_tokens(),
            ready_timeout=float(os.getenv("JARVIS_LLAMA_READY_TIMEOUT", "300")),
            fast=SlotSpec("fast", _default_fast_model(), max(1024, fast_ctx), "Fast"),
            big=SlotSpec("big", _default_big_model(), max(1024, big_ctx), "Big"),
            vision_model=_default_vision_model(),
            vision_mmproj=_default_vision_mmproj(),
            vision_port=int(os.getenv("JARVIS_VISION_PORT", "8099")),
            vision_ctx=max(1024, vision_ctx),
            fast_mmproj=_default_fast_mmproj(),
        )

    def slot(self, key: Slot) -> SlotSpec:
        return self.fast if key == "fast" else self.big

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def openai_base(self) -> str:
        return f"{self.base_url}/v1"

    @property
    def log_path(self) -> Path:
        override = os.getenv("JARVIS_LLAMA_LOG", "").strip()
        candidates = []
        if override:
            candidates.append(Path(os.path.expanduser(override)))
        candidates.extend(
            [
                Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
                / "jarvis"
                / "llama.log",
                Path(__file__).resolve().parent / ".cache" / "llama-server.log",
                Path("/tmp/jarvis-llama-server.log"),
            ]
        )
        # Prefer XDG state; sandboxes may deny ~/.local or ~/Models — try until one opens.
        errors: list[str] = []
        for path in candidates:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8"):
                    pass
                with contextlib.suppress(OSError):
                    os.chmod(path, 0o600)
                return path
            except OSError as error:
                errors.append(f"{path}: {error}")
        raise RuntimeError("Keine schreibbare llama.log: " + "; ".join(errors))


def build_server_cmd(
    bin_path: Path,
    spec: SlotSpec,
    host: str,
    port: int,
    mmproj: Path | None = None,
) -> list[str]:
    """Proven Fast/Big argv. Never pass -ot with --fit on."""
    cmd = [
        str(bin_path),
        "-m",
        str(spec.model_path),
        "--host",
        host,
        "--port",
        str(port),
        "-np",
        "1",
        "-c",
        str(spec.ctx),
        "--reasoning",
        "off",
        "-lv",
        "2",
    ]
    # --jinja: Qwen chat templates emit native OpenAI tool_calls for Fast and Big.
    if spec.key == "fast":
        cmd.extend(["-ngl", "99", "--jinja"])
        if mmproj is not None:
            cmd.extend(["--mmproj", str(mmproj)])
    else:
        cmd.extend(
            [
                "-ngl",
                "auto",
                "--fit",
                "on",
                "--fit-target",
                "1024",
                "--lazy-mode",
                "auto",
                "--jinja",
            ]
        )
    return cmd


def build_vision_cmd(bin_path: Path, model: Path, mmproj: Path, host: str, port: int, ctx: int) -> list[str]:
    """Exclusive Qwen3-VL argv. Full GPU offload, one slot, no thinking."""
    return [
        str(bin_path),
        "-m",
        str(model),
        "--mmproj",
        str(mmproj),
        "--host",
        host,
        "--port",
        str(port),
        "-np",
        "1",
        "-c",
        str(ctx),
        "-ngl",
        "99",
        "--jinja",
        "--reasoning",
        "off",
        "-lv",
        "2",
    ]


def validate_slot_files(spec: SlotSpec) -> None:
    path = spec.model_path
    if not path.is_file():
        raise RuntimeError(f"Modell fehlt: {path}")
    if spec.key == "big":
        # Expect ggml multi-shard naming beside shard 1.
        stem = path.name
        if "-00001-of-" not in stem:
            raise RuntimeError(f"Big-Modell muss Shard 1 sein (*-00001-of-*.gguf): {path}")
        suffix = stem.split("-00001-of-", 1)[1]
        total_s = suffix.split(".", 1)[0]
        try:
            total = int(total_s)
        except ValueError as error:
            raise RuntimeError(f"Ungültiger Shard-Name: {path.name}") from error
        for index in range(2, total + 1):
            shard = path.with_name(stem.replace("-00001-of-", f"-{index:05d}-of-"))
            if not shard.is_file():
                raise RuntimeError(f"Big-Shard fehlt: {shard}")


def _model_names(payload: object | None) -> set[str]:
    if not isinstance(payload, dict):
        if isinstance(payload, list):
            return {str(item.get("id") or item.get("name") or "") for item in payload if isinstance(item, dict)} - {""}
        return set()
    data = payload.get("data", payload)
    if not isinstance(data, list):
        return set()
    return {str(item.get("id") or item.get("name") or "") for item in data if isinstance(item, dict)} - {""}


def _nvidia_used_mib() -> float | None:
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


def _nvidia_free_mib() -> float | None:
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


def _nvidia_pid_used_mib(pid: int) -> float | None:
    """VRAM held by one PID. None means the measurement itself failed."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            if int(parts[0]) == int(pid):
                return float(parts[1])
        except ValueError:
            continue
    return 0.0


def vision_admission_free_mib() -> float:
    raw = (os.getenv("JARVIS_VISION_MIN_FREE_MIB") or "").strip()
    if raw:
        try:
            return max(VISION_PEAK_MIB, float(raw))
        except ValueError:
            pass
    return VISION_PEAK_MIB + VISION_HEADROOM_MIB


def native_vision_required_free_mib(current_used_mib: float | None) -> float:
    """Free VRAM still required before loading Fast with its projector.

    The measured image peak is 8474 MiB used. After that load the existing
    1024 MiB TTS gate must still fit.
    """
    used = 0.0 if current_used_mib is None else max(0.0, float(current_used_mib))
    additional = max(0.0, NATIVE_FAST_MMPROJ_IMAGE_PEAK_MIB - used)
    return additional + TTS_RESERVE_MIB


def verify_fast_mmproj(path: Path) -> str | None:
    """Return a German error when the projector is not the confirmed file."""
    if not path.is_file():
        return f"Vision-Projektor fehlt: {path}"
    try:
        size = path.stat().st_size
    except OSError as error:
        return f"Vision-Projektor unlesbar: {error}"
    if size != FAST_MMPROJ_SIZE:
        return f"Vision-Projektor hat die falsche Größe ({size} Bytes)."
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        return f"Vision-Projektor unlesbar: {error}"
    if digest.hexdigest() != FAST_MMPROJ_SHA256:
        return "Vision-Projektor stimmt nicht mit dem bestätigten Qwen3.5-Hash überein."
    return None


class LlamaServerManager:
    """Start / switch / stop a single owned llama-server (Fast or Big)."""

    def __init__(self, config: LlamaConfig | None = None) -> None:
        self.config = config or LlamaConfig.from_env()
        self._process: OwnedProcess | None = None
        self._owned = False
        self._slot: Slot | None = None
        self._model_id: str | None = None
        self._log_handle = None
        self._lock = asyncio.Lock()
        self._switch_gate = threading.Lock()
        self._lifecycle = threading.Lock()
        self._vision_process: subprocess.Popen[str] | None = None
        self._vision_log = None
        self._vision_lease = False
        self._vision_abort = threading.Event()
        self._vision_hooks: dict[str, Callable[..., Any]] = {}
        self._spawn_mmproj: Path | None = None
        self._force_text_fast = False
        self._native_vision_ready = False
        self._native_vision_status = NATIVE_VISION_UNAVAILABLE
        self._mmproj_verified: tuple[str, int, int] | None = None

    @property
    def owned(self) -> bool:
        return self._owned

    @property
    def active_slot(self) -> Slot | None:
        return self._slot

    @property
    def active_model_id(self) -> str | None:
        return self._model_id

    @property
    def active_context(self) -> int | None:
        if self._slot is None:
            return None
        return self.config.slot(self._slot).ctx

    @property
    def vision_lease_held(self) -> bool:
        return self._vision_lease

    @property
    def native_vision_ready(self) -> bool:
        return self._native_vision_ready

    @property
    def native_vision_status(self) -> str:
        return self._native_vision_status

    def bind_vision_hooks(
        self,
        *,
        pause_gpu: Callable[[Status], dict[str, Any]] | None = None,
        resume_gpu: Callable[[str | None, dict[str, Any], Status], None] | None = None,
        wait_idle: Callable[[], None] | None = None,
    ) -> None:
        """GUI registers TTS pause/restore. The manager stays the only model owner."""
        self._vision_hooks = {
            "pause_gpu": pause_gpu,
            "resume_gpu": resume_gpu,
            "wait_idle": wait_idle,
        }

    def request_vision_abort(self) -> None:
        self._vision_abort.set()
        # Native Vision runs on the Fast server. Cancel must not unload Fast.
        process = self._vision_process
        if process is not None and process.poll() is None:
            process.terminate()

    def probe(self) -> dict[str, object]:
        health = self._get_json("/health")
        models = self._get_json("/v1/models")
        names = sorted(_model_names(models))
        return {
            "reachable": health is not None or models is not None,
            "health": health,
            "model_ids": names,
            "slot": self._slot,
            "owned": self._owned,
            "active_model_id": self._model_id,
            "native_vision": self._native_vision_ready,
            "native_vision_status": self._native_vision_status,
            "fast_mmproj": None if self._spawn_mmproj is None else str(self._spawn_mmproj),
        }

    def smoke_body(self) -> dict[str, object]:
        model = self._model_id
        if not model:
            ids = self.probe().get("model_ids") or []
            model = ids[0] if isinstance(ids, list) and ids else "local"
        return {
            "model": model,
            "temperature": max(0.01, float(self.config.temperature)),
            "max_tokens": SMOKE_MAX_TOKENS,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": SMOKE_PROMPT}],
        }

    def smoke_completion(self) -> SmokeResult:
        from inference_flight import get_inference_flight

        body = self.smoke_body()
        request = Request(
            f"{self.config.openai_base}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer not-needed"},
            method="POST",
        )
        try:
            with get_inference_flight().sync_hold("smoke"):
                with urlopen(request, timeout=120.0) as response:
                    status = getattr(response, "status", 200)
                    raw = response.read().decode("utf-8", "replace")
        except HTTPError as error:
            detail = ""
            with contextlib.suppress(Exception):
                detail = error.read().decode("utf-8", "replace")[:400]
            lower = detail.lower()
            if "out of memory" in lower or ("cuda" in lower and "memory" in lower):
                kind = "CUDA OOM during smoke completion"
            elif error.code == 503 or "busy" in lower or "overloaded" in lower:
                kind = "model busy / server overloaded"
            else:
                kind = f"HTTP {error.code}"
            return SmokeResult(ok=False, error=f"{kind}: {detail or error}", http_status=error.code)
        except TimeoutError:
            return SmokeResult(ok=False, error="smoke completion timed out (120s)")
        except URLError as error:
            return SmokeResult(ok=False, error=f"server unreachable: {error}")
        except RuntimeError as error:
            return SmokeResult(ok=False, error=str(error))
        except (ValueError, OSError) as error:
            return SmokeResult(ok=False, error=f"smoke transport/parse error: {error}")

        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as error:
            return SmokeResult(
                ok=False,
                error=f"invalid JSON from server: {error}; body={raw[:200]!r}",
                http_status=status,
            )
        return evaluate_smoke_payload(payload, http_status=status)

    async def ensure_slot(self, slot: Slot, on_status: Status = None) -> dict[str, object]:
        """Load `slot`, switching exclusively if needed. Serializes concurrent callers."""
        if slot not in ("fast", "big"):
            raise ValueError(f"unknown slot {slot!r}")
        if self._vision_lease:
            raise RuntimeError(
                "Vision-Analyse läuft. Modellwechsel bleibt gesperrt, bis Fast oder Big wiederhergestellt ist."
            )
        acquire_task = asyncio.create_task(asyncio.to_thread(self._lifecycle.acquire, True, 2.0))
        try:
            acquired = await asyncio.shield(acquire_task)
        except asyncio.CancelledError:
            acquired = False
            with contextlib.suppress(Exception):
                acquired = await acquire_task
            if acquired:
                self._lifecycle.release()
            raise
        if not acquired:
            raise RuntimeError(
                "Vision-Analyse läuft. Modellwechsel bleibt gesperrt, bis Fast oder Big wiederhergestellt ist."
            )
        try:
            async with self._lock:
                if self._vision_lease:
                    raise RuntimeError(
                        "Vision-Analyse läuft. Modellwechsel bleibt gesperrt, bis Fast oder Big wiederhergestellt ist."
                    )
                return await self._ensure_slot_locked(slot, on_status)
        finally:
            self._lifecycle.release()

    async def _ensure_slot_locked(self, slot: Slot, on_status: Status) -> dict[str, object]:
        from inference_flight import get_inference_flight

        flight = get_inference_flight()
        same_slot_live = (
            self._owned
            and self._slot == slot
            and self._process is not None
            and self._process.poll() is None
            and self._port_open()
        )
        # Block stop/spawn/switch while a completion holds the flight; allow same-slot
        # reuse so cancel→immediate resend does not raise "Modellwechsel blockiert".
        if flight.holder and flight.holder not in ("smoke",) and not same_slot_live:
            raise RuntimeError(
                f"Modellwechsel blockiert — Inferenz aktiv ({flight.holder}). "
                "Warte auf Ende der Antwort."
            )

        spec = self.config.slot(slot)
        validate_slot_files(spec)

        if (
            self._owned
            and self._slot == slot
            and self._process
            and self._process.poll() is None
            and self._port_open()
        ):
            flight_busy = bool(flight.holder and flight.holder not in ("smoke",))
            if slot == "fast" and not flight_busy and self._fast_projector_mismatch():
                _notify(on_status, "Starte Fast mit dem passenden Vision-Projektor neu…")
                await asyncio.to_thread(self._stop_owned, on_status)
            else:
                names = _model_names(self._get_json("/v1/models"))
                if names:
                    self._model_id = sorted(names)[0]
                    self._refresh_native_vision()
                # Same-slot reuse under an active completion must not run smoke:
                # smoke_completion contends for InferenceFlight and can stall/fail
                # the in-flight answer (e.g. ensure_slot before voice turn 2).
                if flight.holder and flight.holder not in ("smoke",):
                    _notify(on_status, f"{spec.label}-Modell bereit")
                    return {
                        "started": False,
                        "switched": False,
                        "owned": True,
                        "slot": slot,
                        "model_id": self._model_id,
                        "context": spec.ctx,
                        "verified": True,
                    }
                last = await asyncio.to_thread(self.smoke_completion)
                if last.ok:
                    _notify(on_status, f"{spec.label}-Modell bereit")
                    return {
                        "started": False,
                        "switched": False,
                        "owned": True,
                        "slot": slot,
                        "model_id": self._model_id,
                        "context": spec.ctx,
                        "verified": True,
                    }

        if self._port_open() and not self._owned:
            adopted = await self._adopt_if_compatible(slot, on_status)
            if adopted is not None:
                if slot == "fast" and self._fast_projector_mismatch():
                    _notify(on_status, "Übernommenes Fast nutzt nicht den vorgesehenen Vision-Projektor. Starte neu…")
                    await asyncio.to_thread(self._stop_owned, on_status)
                else:
                    self._refresh_native_vision()
                    adopted["native_vision"] = self._native_vision_ready
                    adopted["native_vision_status"] = self._native_vision_status
                    return adopted
            elif self._port_open():
                raise RuntimeError(
                    f"Port {self.config.port} ist belegt, aber nicht von Jarvis gestartet. "
                    "Fremde Prozesse werden nicht beendet. "
                    f"Log: {self.config.log_path}"
                )

        switched = False
        if self._owned and self._slot != slot:
            _notify(on_status, f"Entlade {self.config.slot(self._slot).label}…")
            await asyncio.to_thread(self._stop_owned, on_status)
            switched = True
        elif self._owned and self._slot == slot and self._process and self._process.poll() is not None:
            await asyncio.to_thread(self._stop_owned, on_status)
        elif (
            self._owned
            and self._process is not None
            and self._process.poll() is None
            and not self._port_open()
        ):
            # A previous ready-timeout left this owned server alive but unusable.
            # Peer scan hides our own pid, so stop it before spawning a second GPU process.
            await asyncio.to_thread(self._stop_owned, on_status)

        if self._find_peer_llama_pids():
            raise RuntimeError(
                f"Anderer llama-server nutzt Port {self.config.port} oder lädt noch. "
                "Jarvis startet keinen zweiten Server und beendet fremde Prozesse nicht."
            )

        _notify(on_status, f"Lade {spec.label}-Modell…")
        result = await self._start_slot(spec, on_status)
        result["switched"] = switched
        result["started"] = True
        result["slot"] = slot
        result["context"] = spec.ctx
        return result

    async def _start_slot(self, spec: SlotSpec, on_status: Status) -> dict[str, object]:
        await asyncio.to_thread(self._spawn, spec, on_status)
        try:
            result = await self._wait_ready(spec, on_status)
        except RuntimeError:
            if spec.key != "fast" or self._spawn_mmproj is None or self._force_text_fast:
                await asyncio.to_thread(self._stop_owned, on_status)
                raise
            self._native_vision_ready = False
            self._native_vision_status = (
                NATIVE_VISION_UNAVAILABLE + " Der Projektor konnte nicht geladen werden."
            )
            _notify(on_status, self._native_vision_status)
            await asyncio.to_thread(self._stop_owned, on_status)
            self._force_text_fast = True
            try:
                await asyncio.to_thread(self._spawn, spec, on_status)
                result = await self._wait_ready(spec, on_status)
            finally:
                self._force_text_fast = False
        self._refresh_native_vision()
        if spec.key == "fast" and not self._native_vision_ready:
            _notify(on_status, self._native_vision_status)
        result["native_vision"] = self._native_vision_ready
        result["native_vision_status"] = self._native_vision_status
        return result

    async def _wait_ready(self, spec: SlotSpec, on_status: Status) -> dict[str, object]:
        deadline = time.monotonic() + self.config.ready_timeout
        last_smoke = SmokeResult(ok=False, error="smoke not attempted yet")
        while time.monotonic() < deadline:
            if self._process and self._process.poll() is not None:
                raise RuntimeError(
                    f"llama-server beendete sich früh (exit {self._process.returncode}). "
                    f"Log: {self.config.log_path}\n{self._tail_log()}"
                )
            if self._port_open():
                names = _model_names(self._get_json("/v1/models"))
                if names:
                    self._model_id = sorted(names)[0]
                    _notify(on_status, f"{spec.label} geladen — verifiziere Inferenz…")
                    last_smoke = await asyncio.to_thread(self.smoke_completion)
                    if last_smoke.ok:
                        _notify(on_status, f"{spec.label}-Modell bereit: {self._model_id}")
                        return {
                            "owned": True,
                            "verified": True,
                            "model_id": self._model_id,
                            **self.probe(),
                        }
                    _notify(on_status, f"Warte auf Inferenz… ({last_smoke.diagnostic})")
            else:
                _notify(on_status, f"Starte {spec.label} (llama-server)…")
            await asyncio.sleep(1.0)
        raise RuntimeError(
            f"{spec.label}-Modell nicht rechtzeitig bereit ({self.config.ready_timeout:.0f}s). "
            f"{last_smoke.diagnostic}. Log: {self.config.log_path}\n{self._tail_log()}"
        )

    def _spawn(self, spec: SlotSpec, on_status: Status) -> None:
        if not self._switch_gate.acquire(blocking=False):
            raise RuntimeError("Modellstart bereits aktiv.")
        try:
            binary = self.config.bin
            if not binary.is_file():
                raise RuntimeError(f"llama-server nicht gefunden: {binary}")
            validate_slot_files(spec)
            mmproj = self._select_fast_mmproj(on_status) if spec.key == "fast" else None
            cmd = build_server_cmd(binary, spec, self.config.host, self.config.port, mmproj=mmproj)
            self._spawn_mmproj = mmproj
            self._native_vision_ready = False
            self.config.log_path.parent.mkdir(parents=True, exist_ok=True)
            if self._log_handle is not None:
                self._close_log()
            self._log_handle = self.config.log_path.open("a", encoding="utf-8")
            self._log_handle.write(
                f"\n--- jarvis llama spawn {time.strftime('%Y-%m-%d %H:%M:%S')} slot={spec.key}\n"
            )
            self._log_handle.write("cmd: " + " ".join(cmd) + "\n")
            self._log_handle.flush()
            print(f"[jarvis-llama] spawn slot={spec.key} ctx={spec.ctx}", flush=True)
            _notify(on_status, f"Starte llama-server ({spec.label})…")
            self._process = subprocess.Popen(
                cmd,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            self._owned = True
            self._slot = spec.key
            self._model_id = None
        finally:
            self._switch_gate.release()

    def _stop_owned(self, on_status: Status = None) -> None:
        """Stop only an owned child, then wait for port + optional VRAM drop."""
        if not self._owned or not self._process:
            self._process = None
            self._owned = False
            self._slot = None
            self._model_id = None
            self._spawn_mmproj = None
            self._native_vision_ready = False
            self._close_log()
            return
        used_before = _nvidia_used_mib()
        process = self._process
        self._process = None
        self._owned = False
        prev_slot = self._slot
        self._slot = None
        self._model_id = None
        self._spawn_mmproj = None
        self._native_vision_ready = False
        if process.poll() is None:
            _notify(on_status, "Beende Modellprozess…")
            process.terminate()
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                process.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=5)
        self._close_log()
        deadline = time.monotonic() + VRAM_RELEASE_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._port_open():
                time.sleep(0.4)
                continue
            used = _nvidia_used_mib()
            if used_before is None or used is None:
                time.sleep(0.8)
                break
            # Wait until usage drops meaningfully or near idle baseline.
            if used <= max(800.0, used_before - 1500.0):
                break
            time.sleep(0.5)
        _notify(on_status, f"{prev_slot or 'Modell'} entladen")

    def shutdown(self) -> None:
        self.request_vision_abort()
        self._stop_vision(None)
        self._stop_owned(None)

    def _close_log(self) -> None:
        if self._log_handle is not None:
            with contextlib.suppress(Exception):
                self._log_handle.close()
            self._log_handle = None

    def _tail_log(self, lines: int = 40) -> str:
        path = self.config.log_path
        try:
            content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as error:
            return f"(llama.log unlesbar: {error})"
        if not content:
            return "(kein llama.log)"
        return "\n".join(content[-lines:])

    def _port_open(self) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.4)
            return sock.connect_ex((self.config.host, self.config.port)) == 0

    async def _adopt_if_compatible(self, slot: Slot, on_status: Status) -> dict[str, object] | None:
        """Reuse a healthy orphan llama-server on our configured port when the model matches.

        Prior Jarvis runs use start_new_session=True, so a restart leaves Fast on :8098 with
        no owner. Adopting avoids a false 'port belegt' failure without killing foreigners.
        """
        spec = self.config.slot(slot)
        peers = self._find_peer_llama_pids()
        matched = [pid for pid in peers if self._pid_matches_model(pid, spec.model_path)]
        if not matched:
            return None
        pid = matched[0]
        names = _model_names(self._get_json("/v1/models"))
        if not names:
            return None
        model_id = sorted(names)[0]
        if not self._model_id_matches(model_id, spec.model_path):
            return None
        self._model_id = model_id
        smoke = await asyncio.to_thread(self.smoke_completion)
        if not smoke.ok:
            self._model_id = None
            return None
        self._process = AttachedProcess(pid)
        self._owned = True
        self._slot = slot
        print(
            f"[jarvis-llama] adopted orphan pid={pid} slot={slot} "
            f"port={self.config.port} model={model_id}",
            flush=True,
        )
        _notify(on_status, f"{spec.label}-Modell übernommen (pid {pid})")
        return {
            "started": False,
            "switched": False,
            "owned": True,
            "adopted": True,
            "slot": slot,
            "model_id": self._model_id,
            "context": spec.ctx,
            "verified": True,
        }

    @staticmethod
    def _model_id_matches(model_id: str, model_path: Path) -> bool:
        text = (model_id or "").strip()
        if not text:
            return False
        if text == str(model_path) or text == model_path.name:
            return True
        try:
            return Path(text).resolve() == model_path.resolve()
        except OSError:
            return model_path.name in text

    @staticmethod
    def _pid_matches_model(pid: int, model_path: Path) -> bool:
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            return False
        cmdline = raw.replace(b"\x00", b" ").decode("utf-8", "replace")
        return str(model_path) in cmdline or model_path.name in cmdline

    def _find_peer_llama_pids(self) -> list[int]:
        """Other llama-server processes bound to our port (never killed)."""
        found: list[int] = []
        our_pid = self._process.pid if self._process and self._process.poll() is None else None
        try:
            out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True, timeout=3)
        except (FileNotFoundError, subprocess.SubprocessError):
            return found
        marker = f"--port {self.config.port}"
        for line in out.splitlines():
            text = line.strip()
            if "llama-server" not in text:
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

    def _projector_disabled(self) -> bool:
        return self.config.fast_mmproj is None or _fast_mmproj_disabled()

    def _mmproj_error(self, path: Path) -> str | None:
        try:
            stat = path.stat()
        except OSError:
            return verify_fast_mmproj(path)
        key = (str(path), int(stat.st_size), int(stat.st_mtime_ns))
        if self._mmproj_verified == key:
            return None
        error = verify_fast_mmproj(path)
        if error is None:
            self._mmproj_verified = key
        return error

    def _select_fast_mmproj(self, on_status: Status = None) -> Path | None:
        """Choose the Fast projector. Failure keeps text-only Fast and marks Vision unavailable."""
        if self._force_text_fast or self._projector_disabled():
            self._native_vision_ready = False
            self._native_vision_status = (
                "Native Vision ist deaktiviert. Fast läuft nur mit Text. "
                "Qwen TTS und normale Sprache bleiben aktiv."
                if self._projector_disabled() and not self._force_text_fast
                else self._native_vision_status
            )
            return None
        path = self.config.fast_mmproj
        if path is None:
            self._native_vision_status = NATIVE_VISION_UNAVAILABLE
            return None
        error = self._mmproj_error(path)
        if error:
            self._native_vision_ready = False
            self._native_vision_status = f"{NATIVE_VISION_UNAVAILABLE} {error}"
            _notify(on_status, self._native_vision_status)
            return None
        free = _nvidia_free_mib()
        used = _nvidia_used_mib()
        if free is None or used is None:
            self._native_vision_ready = False
            self._native_vision_status = (
                NATIVE_VISION_UNAVAILABLE
                + " Freier VRAM konnte nicht gemessen werden."
            )
            _notify(on_status, self._native_vision_status)
            return None
        needed = native_vision_required_free_mib(used)
        if free < needed:
            self._native_vision_ready = False
            self._native_vision_status = (
                NATIVE_VISION_UNAVAILABLE
                + f" Zu wenig freier VRAM für Fast mit Projektor ({free:.0f} MiB frei, benötigt {needed:.0f} MiB)."
            )
            _notify(on_status, self._native_vision_status)
            return None
        return path

    def _pid_has_mmproj(self, pid: int, mmproj: Path | None = None) -> bool:
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            return False
        cmdline = raw.replace(b"\x00", b" ").decode("utf-8", "replace")
        if "--mmproj" not in cmdline:
            return False
        if mmproj is None:
            return True
        return str(mmproj) in cmdline or mmproj.name in cmdline

    def _fast_projector_mismatch(self) -> bool:
        process = self._process
        pid = getattr(process, "pid", None)
        if not isinstance(pid, int):
            return False
        has = self._pid_has_mmproj(pid, self.config.fast_mmproj)
        if self._projector_disabled():
            return has
        if has:
            return False
        # Text-only Fast may be restarted with the projector when admission succeeds.
        return self._select_fast_mmproj() is not None

    def _refresh_native_vision(self) -> None:
        if self._slot != "fast":
            self._native_vision_ready = False
            return
        if self._spawn_mmproj is None:
            # An adopted server has no spawn record. Trust the live command line and /props.
            process = self._process
            pid = getattr(process, "pid", None)
            if isinstance(pid, int) and self._pid_has_mmproj(pid, self.config.fast_mmproj):
                self._spawn_mmproj = self.config.fast_mmproj
            else:
                self._native_vision_ready = False
                return
        props = self._get_json("/props")
        modalities = props.get("modalities") if isinstance(props, dict) else None
        vision = isinstance(modalities, dict) and modalities.get("vision") is True
        self._native_vision_ready = bool(vision)
        if vision:
            self._native_vision_status = "Native Vision ist aktiv."
        else:
            self._native_vision_status = (
                NATIVE_VISION_UNAVAILABLE
                + " Der Fast-Server meldet keine Bildverarbeitung."
            )

    def run_native_vision(self, infer, on_status: Status = None) -> Any:
        """Analyze one image on the Fast server. The requesting generation must already have ended."""
        from inference_flight import get_inference_flight

        flight = get_inference_flight()
        if flight.holder and flight.holder not in {"smoke"}:
            raise RuntimeError(
                f"Vision-Anfrage blockiert — Inferenz aktiv ({flight.holder})."
            )
        if not self._lifecycle.acquire(blocking=False):
            raise RuntimeError("Ein anderer Modellwechsel läuft bereits.")
        self._vision_lease = True
        self._vision_abort.clear()
        previous_slot = self._slot if self._owned else None
        restore_big = False
        try:
            if self._vision_abort.is_set():
                raise RuntimeError("Vision-Analyse wurde abgebrochen.")
            if previous_slot == "big":
                _notify(on_status, "Chat läuft auf Big. Lade Fast mit nativer Vision…")
                self._stop_owned(on_status)
                restore_big = True
                self._spawn(self.config.fast, on_status)
                if self._spawn_mmproj is None:
                    raise RuntimeError(self._native_vision_status or NATIVE_VISION_UNAVAILABLE)
                self._wait_ready_sync(self.config.fast, on_status)
            elif previous_slot != "fast" or not self._owned or not self._port_open():
                raise RuntimeError(NATIVE_VISION_UNAVAILABLE)
            self._refresh_native_vision()
            if not self._native_vision_ready or self._slot != "fast":
                raise RuntimeError(self._native_vision_status or NATIVE_VISION_UNAVAILABLE)
            if self._vision_abort.is_set():
                raise RuntimeError("Vision-Analyse wurde abgebrochen.")
            _notify(on_status, "Analysiere Screenshot mit Fast…")
            with flight.sync_hold("vision"):
                return infer(self.config.base_url)
        finally:
            restore_error: Exception | None = None
            try:
                if restore_big:
                    _notify(on_status, "Stelle Big wieder her…")
                    if self._owned:
                        self._stop_owned(on_status)
                    self._restore_slot_sync("big", on_status)
            except Exception as exc:  # noqa: BLE001
                restore_error = exc
            finally:
                self._vision_lease = False
                self._lifecycle.release()
            if restore_error is not None:
                raise restore_error

    def _wait_ready_sync(self, spec: SlotSpec, on_status: Status) -> None:
        deadline = time.monotonic() + self.config.ready_timeout
        last = SmokeResult(ok=False, error="smoke not attempted yet")
        while time.monotonic() < deadline:
            if self._vision_abort.is_set() and spec.key != "big":
                raise RuntimeError("Vision-Analyse wurde abgebrochen.")
            if self._process and self._process.poll() is not None:
                raise RuntimeError(
                    f"{spec.label}-Start fehlgeschlagen (exit {self._process.returncode})."
                )
            if self._port_open():
                names = _model_names(self._get_json("/v1/models"))
                if names:
                    self._model_id = sorted(names)[0]
                    last = self.smoke_completion()
                    if last.ok:
                        self._refresh_native_vision()
                        return
            time.sleep(0.4)
        raise RuntimeError(f"{spec.label} wurde nicht rechtzeitig bereit. {last.diagnostic}")

    def run_exclusive_vision(self, infer, on_status: Status = None) -> Any:
        """Legacy exclusive Qwen3-VL lease. Disabled unless JARVIS_VISION_LEGACY=1."""
        if (os.getenv("JARVIS_VISION_LEGACY") or "").strip() != "1":
            raise RuntimeError(
                "Das separate Qwen3-VL-Visionmodell wird im normalen Ablauf nicht geladen."
            )
        from inference_flight import get_inference_flight

        flight = get_inference_flight()
        if flight.holder and flight.holder not in {"smoke"}:
            raise RuntimeError(
                f"Vision-Wechsel blockiert — Inferenz aktiv ({flight.holder})."
            )
        if not self._lifecycle.acquire(blocking=False):
            raise RuntimeError("Ein anderer Modellwechsel läuft bereits.")
        self._vision_lease = True
        self._vision_abort.clear()
        previous_slot = self._slot if self._owned else None
        previous_owned = bool(self._owned and previous_slot in {"fast", "big"})
        hook_state: dict[str, Any] = {}
        paused = False
        restored = False
        try:
            self._preflight_vision_vram()
            wait_idle = self._vision_hooks.get("wait_idle")
            if callable(wait_idle):
                wait_idle()
            pause_gpu = self._vision_hooks.get("pause_gpu")
            if callable(pause_gpu):
                hook_state = pause_gpu(on_status) or {}
                paused = True
            if self._owned:
                _notify(on_status, "Entlade Textmodell für Vision…")
                self._stop_owned(on_status)
            self._admit_vision_vram()
            self._spawn_vision(on_status)
            self._wait_vision_ready(on_status)
            if self._vision_abort.is_set():
                raise RuntimeError("Vision-Analyse wurde abgebrochen.")
            base = f"http://{self.config.host}:{self.config.vision_port}"
            with flight.sync_hold("vision"):
                return infer(base)
        finally:
            release_error: Exception | None = None
            try:
                self._stop_vision(on_status)
                try:
                    self._confirm_vision_released()
                except Exception as exc:  # noqa: BLE001
                    release_error = exc
                still_loaded = (
                    self._owned
                    and self._slot == previous_slot
                    and self._process is not None
                    and self._process.poll() is None
                    and self._port_open()
                )
                restore_error: Exception | None = None
                if previous_owned and previous_slot in {"fast", "big"} and not still_loaded:
                    _notify(on_status, "Stelle vorheriges Modell wieder her…")
                    try:
                        self._restore_slot_sync(previous_slot, on_status)
                    except Exception as exc:  # noqa: BLE001
                        restore_error = exc
                resume_gpu = self._vision_hooks.get("resume_gpu")
                if paused and callable(resume_gpu):
                    resume_gpu(previous_slot, hook_state, on_status)
                restored = release_error is None and restore_error is None
                if restore_error is not None:
                    raise restore_error
                if release_error is not None:
                    raise release_error
            finally:
                self._vision_lease = False
                self._lifecycle.release()
                if not restored:
                    _notify(on_status, "Vision-Wiederherstellung unvollständig.")

    def _preflight_vision_vram(self) -> None:
        """Refuse before unloading Fast, Big, or TTS when even that cannot free enough VRAM."""
        free = _nvidia_free_mib()
        needed = vision_admission_free_mib()
        if free is None:
            raise RuntimeError(
                "Freier VRAM konnte nicht gemessen werden. Vision wird nicht geladen."
            )
        if free >= needed:
            return
        reclaim = 0.0
        known = False
        process = self._process if self._owned else None
        pid = getattr(process, "pid", None)
        if isinstance(pid, int):
            used = _nvidia_pid_used_mib(pid)
            if used is not None:
                reclaim = used
                known = True
        if known and free + reclaim < needed:
            raise RuntimeError(
                f"Zu wenig freier VRAM für Vision ({free:.0f} MiB frei, benötigt {needed:.0f} MiB). "
                "Das laufende Modell bleibt geladen. Andere Programme wurden nicht beendet."
            )

    def _admit_vision_vram(self) -> None:
        free = _nvidia_free_mib()
        needed = vision_admission_free_mib()
        if free is None:
            raise RuntimeError(
                "Freier VRAM konnte nicht gemessen werden. Vision wird nicht geladen."
            )
        if free < needed:
            raise RuntimeError(
                f"Zu wenig freier VRAM für Vision ({free:.0f} MiB frei, benötigt {needed:.0f} MiB). "
                "Andere Programme wurden nicht beendet."
            )

    def _spawn_vision(self, on_status: Status) -> None:
        model = self.config.vision_model
        mmproj = self.config.vision_mmproj
        if model is None or not model.is_file():
            raise RuntimeError(f"Vision-Modell fehlt: {model}")
        if mmproj is None or not mmproj.is_file():
            raise RuntimeError(f"Vision-Projektor fehlt: {mmproj}")
        if not self.config.bin.is_file():
            raise RuntimeError(f"llama-server nicht gefunden: {self.config.bin}")
        if self._vision_port_open():
            raise RuntimeError(
                f"Port {self.config.vision_port} ist belegt. Fremde Prozesse werden nicht beendet."
            )
        cmd = build_vision_cmd(
            self.config.bin,
            model,
            mmproj,
            self.config.host,
            self.config.vision_port,
            self.config.vision_ctx,
        )
        log_path = self.config.log_path.with_name("llama-vision.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._vision_log = log_path.open("a", encoding="utf-8")
        self._vision_log.write(
            f"\n--- jarvis vision spawn {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
        self._vision_log.write("cmd: " + " ".join(cmd) + "\n")
        self._vision_log.flush()
        _notify(on_status, "Lade Vision-Modell…")
        self._vision_process = subprocess.Popen(
            cmd,
            stdout=self._vision_log,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )

    def _wait_vision_ready(self, on_status: Status) -> None:
        deadline = time.monotonic() + VISION_READY_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._vision_abort.is_set():
                raise RuntimeError("Vision-Analyse wurde abgebrochen.")
            process = self._vision_process
            if process is None or process.poll() is not None:
                raise RuntimeError("Vision-Server wurde vor der Bereitschaft beendet.")
            if self._vision_port_open() and self._vision_health_ok():
                _notify(on_status, "Vision-Modell bereit")
                return
            time.sleep(0.2)
        raise RuntimeError("Vision-Modell wurde nicht rechtzeitig bereit.")

    def _vision_health_ok(self) -> bool:
        url = f"http://{self.config.host}:{self.config.vision_port}/health"
        try:
            with urlopen(Request(url, headers={"Accept": "application/json"}), timeout=1.5) as response:
                return 200 <= getattr(response, "status", 200) < 300
        except (HTTPError, URLError, TimeoutError, OSError):
            return False

    def _vision_port_open(self) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.4)
            return sock.connect_ex((self.config.host, self.config.vision_port)) == 0

    def _stop_vision(self, on_status: Status = None) -> None:
        process = self._vision_process
        self._vision_process = None
        if process is not None and process.poll() is None:
            _notify(on_status, "Entlade Vision-Modell…")
            process.terminate()
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                process.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=5)
        if self._vision_log is not None:
            with contextlib.suppress(Exception):
                self._vision_log.close()
            self._vision_log = None
        deadline = time.monotonic() + VRAM_RELEASE_TIMEOUT_S
        while time.monotonic() < deadline and self._vision_port_open():
            time.sleep(0.3)

    def _confirm_vision_released(self) -> None:
        if self._vision_port_open():
            raise RuntimeError("Vision-Port ist nach dem Entladen noch offen.")
        if self._vision_process is not None and self._vision_process.poll() is None:
            raise RuntimeError("Vision-Prozess läuft nach dem Entladen weiter.")

    def _restore_slot_sync(self, slot: Slot, on_status: Status) -> None:
        """Reload Fast or Big after Vision. Caller already holds the lifecycle lock."""
        spec = self.config.slot(slot)
        validate_slot_files(spec)
        if self._port_open() and not self._owned:
            raise RuntimeError(
                f"Port {self.config.port} ist belegt, aber nicht von Jarvis gestartet. "
                "Fremde Prozesse werden nicht beendet."
            )
        self._spawn(spec, on_status)
        deadline = time.monotonic() + self.config.ready_timeout
        last = SmokeResult(ok=False, error="smoke not attempted yet")
        while time.monotonic() < deadline:
            if self._vision_abort.is_set():
                # Abort must not skip restoration. Keep waiting for the restored model.
                pass
            if self._process and self._process.poll() is not None:
                raise RuntimeError(
                    f"{spec.label}-Wiederherstellung fehlgeschlagen (exit {self._process.returncode})."
                )
            if self._port_open():
                names = _model_names(self._get_json("/v1/models"))
                if names:
                    self._model_id = sorted(names)[0]
                    last = self.smoke_completion()
                    if last.ok:
                        self._refresh_native_vision()
                        _notify(on_status, f"{spec.label}-Modell wiederhergestellt")
                        return
            time.sleep(0.5)
        raise RuntimeError(
            f"{spec.label} wurde nach Vision nicht wiederhergestellt. {last.diagnostic}"
        )

    def _get_json(self, path: str) -> object | None:
        url = path if path.startswith("http") else f"{self.config.base_url}{path}"
        if path.startswith("/v1/"):
            url = f"{self.config.base_url}{path}"
        elif path.startswith("/"):
            url = f"{self.config.base_url}{path}"
        request = Request(url, headers={"Accept": "application/json"})
        try:
            with urlopen(request, timeout=3.0) as response:
                return json.loads(response.read().decode("utf-8", "replace"))
        except (HTTPError, URLError, TimeoutError, ValueError, OSError):
            return None


def preset_to_slot(preset: str) -> Slot:
    """Core/voice/fast → Fast; chat/reasoning → Big."""
    key = (preset or "fast").strip().lower()
    if key in {"reasoning", "big", "chat", "reasoner", "writing"}:
        return "big"
    return "fast"

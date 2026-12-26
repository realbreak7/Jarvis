"""Legacy LookAtMyQuant (`lamq serve`) lifecycle helpers.

Not the product text path (that is ``llama_manager.LlamaServerManager``).
Kept for ``SmokeResult`` / ``evaluate_smoke_payload`` shared with llama smoke
and for old benches/scripts. Do not wire this into ``gui.py``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

Status = Callable[[str], None] | None

# Tiny readiness completion. Thinking must be off: with max_tokens≤8 Inkling spends the
# entire budget on reasoning_content and returns empty content (false "keine Completion").
SMOKE_MAX_TOKENS = 16
SMOKE_PROMPT = "Reply with exactly: OK"


@dataclass(frozen=True)
class SmokeResult:
    """Outcome of a readiness completion — never treat empty content as success."""

    ok: bool
    content: str = ""
    reasoning: str = ""
    finish_reason: str | None = None
    error: str | None = None
    http_status: int | None = None

    @property
    def diagnostic(self) -> str:
        if self.ok:
            return f"ok content={self.content!r} finish={self.finish_reason}"
        parts = [self.error or "unknown failure"]
        if self.http_status is not None:
            parts.append(f"http={self.http_status}")
        if self.finish_reason:
            parts.append(f"finish_reason={self.finish_reason}")
        if self.reasoning.strip() and not self.content.strip():
            parts.append(
                "reasoning_only="
                + repr(self.reasoning.strip()[:120])
                + " (generation ran but content was empty — often max_tokens exhausted by thinking)"
            )
        elif self.content == "" and not self.reasoning.strip():
            parts.append("empty message content and reasoning")
        return "; ".join(parts)


def _notify(callback: Status, message: str) -> None:
    if callback:
        callback(message)


def _default_lamq_bin() -> Path:
    return Path(os.path.expanduser(
        os.getenv("JARVIS_LAMQ_BIN", "~/Models/LookAtMyQuant/.venv/bin/lamq")
    ))


def _lamq_project_root(bin_path: Path) -> Path:
    """Resolve LookAtMyQuant project root from `.../LookAtMyQuant/.venv/bin/lamq`."""
    resolved = bin_path.expanduser().resolve()
    # lamq → bin → .venv → LookAtMyQuant
    if len(resolved.parents) >= 3 and resolved.parent.name == "bin" and resolved.parents[1].name == ".venv":
        return resolved.parents[2]
    return Path.home() / "Models" / "LookAtMyQuant"


@dataclass(frozen=True)
class LamqConfig:
    bin: Path
    model: str
    device: str
    host: str
    port: int
    context: int
    max_tokens: int
    temperature: float
    reasoning_effort: str
    model_id: str
    drafter: str
    prompt_cache: int
    ready_timeout: float
    cwd: Path
    cuda_global_kv: str
    cuda_shared_loop_kv: bool
    cuda_global_kv_plan: str = ""
    prefill_chunk: int | None = None
    cuda_kv_vram_cells: int | None = None

    @classmethod
    def from_env(cls) -> "LamqConfig":
        from inference_backend import resolve_max_tokens, resolve_temperature

        host = os.getenv("JARVIS_LAMQ_HOST", "127.0.0.1").strip() or "127.0.0.1"
        port = int(os.getenv("JARVIS_LAMQ_PORT", os.getenv("JARVIS_INFERENCE_PORT", "8098")))
        model = os.getenv("JARVIS_LAMQ_MODEL", "8.9GB").strip() or "8.9GB"
        model_id = os.getenv("JARVIS_INFERENCE_MODEL", model).strip() or model
        bin_path = _default_lamq_bin()
        cwd_override = os.getenv("JARVIS_LAMQ_CWD", "").strip()
        cwd = Path(os.path.expanduser(cwd_override)) if cwd_override else _lamq_project_root(bin_path)
        shared = os.getenv("JARVIS_LAMQ_CUDA_SHARED_LOOP_KV", "1").strip().lower() in ("1", "true", "yes")
        # Empty → do not set LAMQ_CUDA_GLOBAL_KV (LAMQ default fp16). Set q4_0/q8_0 after host A/B
        # (scripts/vram_ab_probe.py); sliding-window rings stay fp16 regardless.
        global_kv = os.getenv("JARVIS_LAMQ_CUDA_GLOBAL_KV", "").strip()
        plan = os.getenv("JARVIS_LAMQ_CUDA_GLOBAL_KV_PLAN", "").strip()
        prefill_raw = os.getenv("JARVIS_LAMQ_PREFILL_CHUNK", "").strip()
        prefill = int(prefill_raw) if prefill_raw else None
        cells_raw = os.getenv("JARVIS_LAMQ_CUDA_KV_VRAM_CELLS", "").strip()
        cells = int(cells_raw) if cells_raw else None
        return cls(
            bin=bin_path,
            model=model,
            device=os.getenv("JARVIS_LAMQ_DEVICE", "cuda:0").strip() or "cuda:0",
            host=host,
            port=port,
            context=int(os.getenv("JARVIS_LAMQ_CONTEXT", "8192")),
            # Server default is 8192; pin serve + client to the same cap (KV = prompt+limit).
            max_tokens=resolve_max_tokens(),
            # Non-zero avoids Triton GreedyDecodeGraph double-KV OOM on 12 GB (see docs/INFERENCE_VRAM_DIAGNOSIS.md).
            temperature=resolve_temperature(),
            reasoning_effort=os.getenv("JARVIS_LAMQ_REASONING_EFFORT", "medium").strip() or "medium",
            model_id=model_id,
            drafter=os.getenv("JARVIS_LAMQ_DRAFTER", "").strip(),
            # Default 0: in-GPU prompt KV snapshots clone full state and starve 12 GB cards.
            prompt_cache=int(os.getenv("JARVIS_LAMQ_PROMPT_CACHE", "0")),
            ready_timeout=float(os.getenv("JARVIS_LAMQ_READY_TIMEOUT", "300")),
            cwd=cwd,
            cuda_global_kv=global_kv,
            cuda_shared_loop_kv=shared,
            cuda_global_kv_plan=plan,
            prefill_chunk=prefill,
            cuda_kv_vram_cells=cells,
        )

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def openai_base(self) -> str:
        return f"{self.base_url}/v1"

    @property
    def log_path(self) -> Path:
        return Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "jarvis" / "lamq.log"


class LamqServerManager:
    """Start / reuse / stop the local Inkling OpenAI-compatible server."""

    def __init__(self, config: LamqConfig | None = None) -> None:
        self.config = config or LamqConfig.from_env()
        self._process: subprocess.Popen[str] | None = None
        self._owned = False
        self._log_handle = None

    @property
    def owned(self) -> bool:
        return self._owned

    def probe(self) -> dict[str, object]:
        """Return health/models snapshot. Never starts a process."""
        health = self._get_json("/health")
        models = self._get_json("/v1/models")
        names = _model_names(models)
        return {
            "reachable": health is not None or models is not None,
            "health": health,
            "model_ids": sorted(names),
            "has_expected_model": self.config.model_id in names,
        }

    def is_correct_instance(self) -> bool:
        snapshot = self.probe()
        return bool(snapshot["reachable"] and snapshot["has_expected_model"])

    def smoke_body(self) -> dict[str, object]:
        """Request body for readiness verification (shared with tests)."""
        smoke_temp = self.config.temperature if self.config.temperature > 0 else 0.01
        return {
            "model": self.config.model_id,
            "stream": False,
            # Keep tiny: same non-greedy temp path as chat, without thinking-token burn.
            "max_tokens": min(SMOKE_MAX_TOKENS, self.config.max_tokens),
            "temperature": smoke_temp,
            "reasoning_effort": "none",
            # Critical: without this, Inkling fills max_tokens with reasoning_content only.
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": SMOKE_PROMPT}],
        }

    def smoke_generate(self) -> bool:
        """True only when a non-empty assistant content string is returned."""
        return self.smoke_completion().ok

    def smoke_completion(self) -> SmokeResult:
        """Minimal non-stream completion — `/v1/models` alone is not enough.

        Requires non-empty `message.content`. Reasoning-only or empty bodies fail with
        a precise diagnostic (never silently treated as ready).
        """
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
            # InferenceFlight acquire timeout, etc.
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

    async def ensure_ready(self, on_status: Status = None) -> dict[str, object]:
        """Reuse a correct live server or start an owned one, then verify inference."""
        if self.is_correct_instance():
            _notify(on_status, "LookAtMyQuant bereits aktiv — prüfe Inferenz...")
            # Busy/503 is normal while CUDA graphs warm; retry like the owned-spawn path.
            # Permanent smoke failures (empty/reasoning-only) still fail after the deadline.
            return await self._wait_for_smoke(
                on_status,
                started=False,
                owned=False,
                loading_note="Warte auf Inferenz-Bereitschaft (bestehender Server)...",
            )

        if self._port_open():
            raise RuntimeError(
                f"Port {self.config.port} antwortet, aber Modell "
                f"'{self.config.model_id}' fehlt. Jarvis startet keinen zweiten Server "
                f"und beendet fremde Prozesse nicht. "
                f"Prüfe {self.config.log_path}."
            )

        # Another lamq serve for this port may still be loading (port not bound yet).
        # Spawning a second copy races CUDA/VRAM and leaves ConnectionRefused + INITIALIZING.
        peer = self._find_peer_serve_pids()
        if peer:
            _notify(
                on_status,
                f"LookAtMyQuant lädt bereits (pid {', '.join(str(p) for p in peer)}) — warte...",
            )
            return await self._wait_for_smoke(
                on_status,
                started=False,
                owned=False,
                loading_note="Warte auf bestehenden LookAtMyQuant-Start...",
            )

        await asyncio.to_thread(self._spawn, on_status)
        return await self._wait_for_smoke(
            on_status,
            started=True,
            owned=True,
            loading_note="Lade primäre Intelligenz...",
            require_owned_process=True,
        )

    async def _wait_for_smoke(
        self,
        on_status: Status,
        *,
        started: bool,
        owned: bool,
        loading_note: str,
        require_owned_process: bool = False,
    ) -> dict[str, object]:
        deadline = time.monotonic() + self.config.ready_timeout
        listed = False
        last_smoke = SmokeResult(ok=False, error="smoke not attempted yet")
        closed_streak = 0
        while time.monotonic() < deadline:
            if require_owned_process and self._process and self._process.poll() is not None:
                raise RuntimeError(
                    f"lamq serve beendete sich früh (exit {self._process.returncode}). "
                    f"Endpoint {self.config.openai_base} blieb unerreichbar. "
                    f"Letzte Logzeilen:\n{self._tail_log()}"
                )
            # Peer-wait path: loader vanished without ever binding the port.
            if not require_owned_process and not owned and not self._port_open():
                peers = self._find_peer_serve_pids()
                if not peers and not self.is_correct_instance():
                    closed_streak += 1
                    if closed_streak >= 4:
                        raise RuntimeError(
                            f"Kein LookAtMyQuant auf Port {self.config.port} "
                            f"({self.config.openai_base}). Prozess verschwunden während des Ladevorgangs. "
                            f"Log: {self.config.log_path}\n{self._tail_log()}"
                        )
                else:
                    closed_streak = 0
            else:
                closed_streak = 0
            if self.is_correct_instance():
                listed = True
                _notify(on_status, "Modell geladen — verifiziere Inferenz...")
                last_smoke = await asyncio.to_thread(self.smoke_completion)
                if last_smoke.ok:
                    _notify(on_status, f"Modell bereit: {self.config.model_id}")
                    return {"started": started, "owned": owned, "verified": True, **self.probe()}
                _notify(on_status, f"Warte auf Inferenz-Bereitschaft... ({last_smoke.diagnostic})")
            else:
                _notify(on_status, loading_note)
            await asyncio.sleep(1.5)
        if listed:
            detail = f"Inference-Smoke fehlgeschlagen: {last_smoke.diagnostic}."
        else:
            detail = (
                f"Modell erschien nicht in /v1/models "
                f"(Port {'offen' if self._port_open() else 'zu'})."
            )
        raise RuntimeError(
            f"LookAtMyQuant nicht rechtzeitig bereit ({self.config.ready_timeout:.0f}s). "
            f"{detail} Log: {self.config.log_path}\n{self._tail_log()}"
        )

    def shutdown(self) -> None:
        """Terminate only an owned child. External servers are left alone."""
        if not self._owned or not self._process:
            self._process = None
            self._owned = False
            self._close_log()
            return
        process = self._process
        self._process = None
        self._owned = False
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=3)
        self._close_log()

    def _spawn(self, on_status: Status) -> None:
        binary = self.config.bin.expanduser()
        if not binary.is_file():
            raise RuntimeError(f"lamq nicht gefunden: {binary}")
        if not self.config.cwd.is_dir():
            raise RuntimeError(f"LAMQ Arbeitsverzeichnis fehlt: {self.config.cwd}")
        command = [
            str(binary),
            "serve",
            self.config.model,
            "--device",
            self.config.device,
            "--host",
            self.config.host,
            "--port",
            str(self.config.port),
            "--context",
            str(self.config.context),
            "--max-tokens",
            str(self.config.max_tokens),
            "--temp",
            str(self.config.temperature),
            "--reasoning-effort",
            self.config.reasoning_effort,
            "--model-id",
            self.config.model_id,
        ]
        if self.config.drafter:
            command.extend(["--drafter", self.config.drafter])
        if self.config.prompt_cache > 0:
            command.extend(["--prompt-cache", str(self.config.prompt_cache)])
        if self.config.prefill_chunk is not None:
            # Controls sliding-window ring size: sw_cap = min(capacity, window + max(prefill_chunk, 1)).
            command.extend(["--prefill-chunk", str(self.config.prefill_chunk)])
        _notify(on_status, "Starte LookAtMyQuant...")
        self.config.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self._log_handle is not None:
            self._close_log()
        self._log_handle = self.config.log_path.open("a", encoding="utf-8")
        self._log_handle.write(f"\n--- jarvis spawn {time.strftime('%Y-%m-%d %H:%M:%S')} cwd={self.config.cwd}\n")
        self._log_handle.write("cmd: " + " ".join(command) + "\n")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        # Expandable segments reduce allocator fragmentation after failed mid-size allocs.
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        # Optional CUDA ThinkCap overlay (Jarvis-maintained runtime_cuda patches).
        overlay = Path(__file__).resolve().parent / "lamq_overlay"
        if overlay.is_dir() and (overlay / "runtime_cuda").is_dir():
            previous = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = str(overlay) + (os.pathsep + previous if previous else "")
            self._log_handle.write(f"PYTHONPATH overlay={overlay}\n")
        if self.config.cuda_shared_loop_kv:
            env["LAMQ_CUDA_SHARED_LOOP_KV"] = "1"
        else:
            env.pop("LAMQ_CUDA_SHARED_LOOP_KV", None)
        if self.config.cuda_global_kv:
            env["LAMQ_CUDA_GLOBAL_KV"] = self.config.cuda_global_kv
        else:
            env.pop("LAMQ_CUDA_GLOBAL_KV", None)
        if self.config.cuda_global_kv_plan:
            env["LAMQ_CUDA_GLOBAL_KV_PLAN"] = self.config.cuda_global_kv_plan
        else:
            env.pop("LAMQ_CUDA_GLOBAL_KV_PLAN", None)
        if self.config.cuda_kv_vram_cells is not None:
            env["LAMQ_CUDA_KV_VRAM_CELLS"] = str(self.config.cuda_kv_vram_cells)
        else:
            env.pop("LAMQ_CUDA_KV_VRAM_CELLS", None)
        kv_note = (
            f"env LAMQ_CUDA_GLOBAL_KV={env.get('LAMQ_CUDA_GLOBAL_KV', '')!r} "
            f"SHARED_LOOP={env.get('LAMQ_CUDA_SHARED_LOOP_KV', '0')!r} "
            f"PLAN={env.get('LAMQ_CUDA_GLOBAL_KV_PLAN', '')!r} "
            f"KV_VRAM_CELLS={env.get('LAMQ_CUDA_KV_VRAM_CELLS', '')!r} "
            f"prefill_chunk={self.config.prefill_chunk!r}"
        )
        self._log_handle.write(kv_note + "\n")
        self._log_handle.flush()
        print(f"[jarvis-lamq] spawn {kv_note}", flush=True)
        # Prefer the LookAtMyQuant venv interpreter already baked into the lamq shebang.
        self._process = subprocess.Popen(
            command,
            cwd=str(self.config.cwd),
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
            env=env,
        )
        self._owned = True

    def _close_log(self) -> None:
        if self._log_handle is not None:
            with contextlib.suppress(Exception):
                self._log_handle.close()
            self._log_handle = None

    def _tail_log(self, lines: int = 40) -> str:
        path = self.config.log_path
        if not path.is_file():
            return "(kein lamq.log)"
        try:
            content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as error:
            return f"(lamq.log unlesbar: {error})"
        return "\n".join(content[-lines:])

    def _port_open(self) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.4)
            return sock.connect_ex((self.config.host, self.config.port)) == 0

    def _find_peer_serve_pids(self) -> list[int]:
        """PIDs of other `lamq serve ... --port <ours>` processes (still loading or live)."""
        port_flag = str(self.config.port)
        found: list[int] = []
        proc = Path("/proc")
        if not proc.is_dir():
            return found
        own = self._process.pid if self._process is not None else None
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if own is not None and pid == own:
                continue
            try:
                raw = (entry / "cmdline").read_bytes()
            except OSError:
                continue
            if not raw:
                continue
            parts = [p.decode("utf-8", "replace") for p in raw.split(b"\0") if p]
            if len(parts) < 3:
                continue
            text = " ".join(parts)
            if "lamq" not in text or "serve" not in text:
                continue
            if f"--port {port_flag}" not in text and f"--port={port_flag}" not in text:
                # cmdline may split --port / value
                try:
                    idx = parts.index("--port")
                except ValueError:
                    continue
                if idx + 1 >= len(parts) or parts[idx + 1] != port_flag:
                    continue
            found.append(pid)
        return found

    def _get_json(self, path: str) -> object | None:
        request = Request(f"{self.config.base_url}{path}", headers={"Accept": "application/json"})
        try:
            with urlopen(request, timeout=3.0) as response:
                return json.loads(response.read().decode("utf-8", "replace"))
        except (HTTPError, URLError, TimeoutError, ValueError, OSError):
            return None


def _model_names(payload: object | None) -> set[str]:
    if not isinstance(payload, dict):
        return set()
    models = payload.get("data", [])
    if not isinstance(models, list):
        return set()
    names: set[str] = set()
    for item in models:
        if isinstance(item, dict):
            name = str(item.get("id") or item.get("name") or "").strip()
            if name:
                names.add(name)
    return names


def evaluate_smoke_payload(payload: object, *, http_status: int | None = None) -> SmokeResult:
    """Accept only non-empty assistant content. Expose reasoning-only failures clearly."""
    if not isinstance(payload, dict):
        return SmokeResult(ok=False, error="response is not a JSON object", http_status=http_status)
    if error := payload.get("error"):
        message = error.get("message", error) if isinstance(error, dict) else error
        return SmokeResult(ok=False, error=f"server error object: {message}", http_status=http_status)
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return SmokeResult(ok=False, error="response has no choices", http_status=http_status)
    choice = choices[0] if isinstance(choices[0], dict) else None
    if choice is None:
        return SmokeResult(ok=False, error="first choice is not an object", http_status=http_status)
    finish = choice.get("finish_reason")
    finish_s = str(finish) if finish is not None else None
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    content = str(message.get("content") or "")
    reasoning = str(
        message.get("reasoning_content")
        or message.get("reasoning")
        or message.get("thinking")
        or ""
    )
    if content.strip():
        return SmokeResult(
            ok=True,
            content=content.strip(),
            reasoning=reasoning,
            finish_reason=finish_s,
            http_status=http_status,
        )
    if reasoning.strip():
        return SmokeResult(
            ok=False,
            content="",
            reasoning=reasoning,
            finish_reason=finish_s,
            error="reasoning-only response (empty content)",
            http_status=http_status,
        )
    return SmokeResult(
        ok=False,
        content="",
        reasoning="",
        finish_reason=finish_s,
        error="empty completion content",
        http_status=http_status,
    )

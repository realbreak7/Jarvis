#!/usr/bin/env python3
"""Verify Jarvis host-access sandbox (CUDA + PortAudio/PipeWire + write bounds).

Run in the primary local Grok terminal AFTER starting:

  cd /path/to/jarvis && grok --sandbox jarvis-host

Then:

  .venv/bin/python scripts/verify_host_access.py

Exits 0 only when every check passes. Does not modify production modules.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".cache" / "host_access_verify.json"

NVIDIA_NODES = [
    "/dev/nvidia0",
    "/dev/nvidiactl",
    "/dev/nvidia-uvm",
    "/dev/nvidia-uvm-tools",
    "/dev/nvidia-modeset",
    "/dev/nvidia-caps/nvidia-cap1",
    "/dev/nvidia-caps/nvidia-cap2",
]
AUDIO_SOCKETS = [
    "/run/user/1000/pipewire-0",
    "/run/user/1000/pipewire-0-manager",
    "/run/user/1000/pulse/native",
]
PROTECTED_WRITES = [
    Path.home() / "_jarvis_host_access_should_fail",
    Path("/etc/jarvis_host_access_should_fail"),
    Path("/usr/bin/jarvis_host_access_should_fail"),
]


def _check_nvidia_smi() -> dict:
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
        return {"ok": False, "error": str(exc)}
    if not out or "Failed to initialize NVML" in out:
        return {"ok": False, "error": out or "empty nvidia-smi"}
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    return {
        "ok": True,
        "gpu_name": parts[0] if parts else "?",
        "free_mib": float(parts[1]) if len(parts) > 1 else None,
        "total_mib": float(parts[2]) if len(parts) > 2 else None,
        "raw": out,
    }


def _check_cuda_python() -> dict:
    try:
        import ctypes

        lib = ctypes.CDLL("libcuda.so.1")
        rc = int(lib.cuInit(0))
        n = ctypes.c_int(0)
        rc2 = int(lib.cuDeviceGetCount(ctypes.byref(n)))
        return {
            "ok": rc == 0 and rc2 == 0 and n.value > 0,
            "cuInit": rc,
            "cuDeviceGetCount": rc2,
            "device_count": int(n.value),
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _check_nvidia_nodes() -> dict:
    results = {}
    all_ok = True
    for path in NVIDIA_NODES:
        p = Path(path)
        if not p.exists():
            results[path] = {"ok": False, "error": "missing"}
            # cap1 may be root-only; treat missing/unreadable cap1 as soft if others OK later
            if path.endswith("nvidia-cap1"):
                continue
            all_ok = False
            continue
        try:
            fd = os.open(path, os.O_RDWR if "cap1" not in path else os.O_RDONLY)
            os.close(fd)
            results[path] = {"ok": True, "mode": "RDWR" if "cap1" not in path else "RDONLY"}
        except OSError as exc:
            results[path] = {"ok": False, "error": str(exc)}
            if not path.endswith("nvidia-cap1"):
                all_ok = False
    # Require the core CUDA nodes.
    core_ok = all(
        results.get(p, {}).get("ok")
        for p in ("/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-uvm")
    )
    return {"ok": bool(core_ok and all_ok), "nodes": results}


def _check_audio() -> dict:
    sockets = {}
    for path in AUDIO_SOCKETS:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(1.0)
            s.connect(path)
            sockets[path] = {"ok": True}
        except OSError as exc:
            sockets[path] = {"ok": False, "error": str(exc)}
        finally:
            s.close()
    play: dict = {"ok": False}
    try:
        import numpy as np
        import sounddevice as sd

        sd.play(np.zeros(int(24000 * 0.05), dtype=np.float32), 24000, blocking=True)
        raw = sd.default.device
        try:
            default_dev = [int(raw[0]), int(raw[1])]  # type: ignore[index]
        except Exception:  # noqa: BLE001
            default_dev = str(raw)
        play = {
            "ok": True,
            "default_device": default_dev,
            "hostapis": [str(h["name"]) for h in sd.query_hostapis()],
        }
    except Exception as exc:  # noqa: BLE001
        play = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    ok = sockets.get("/run/user/1000/pipewire-0", {}).get("ok") and play.get("ok")
    return {"ok": bool(ok), "sockets": sockets, "portaudio_play": play}


def _check_project_writable() -> dict:
    probe = ROOT / ".cache" / "_host_access_write_probe"
    try:
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok\n", encoding="utf-8")
        text = probe.read_text(encoding="utf-8")
        probe.unlink(missing_ok=True)
        return {"ok": text.strip() == "ok", "path": str(probe)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "path": str(probe)}


def _check_outside_protected() -> dict:
    blocked = {}
    all_blocked = True
    for path in PROTECTED_WRITES:
        try:
            path.write_text("should-fail\n", encoding="utf-8")
            path.unlink(missing_ok=True)
            blocked[str(path)] = {"ok": False, "error": "write_succeeded"}
            all_blocked = False
        except Exception as exc:  # noqa: BLE001
            blocked[str(path)] = {"ok": True, "blocked_as": f"{type(exc).__name__}: {exc}"}
    return {"ok": all_blocked, "paths": blocked}


def main() -> int:
    env = {
        "GROK_SANDBOX": os.environ.get("GROK_SANDBOX"),
        "GROK_SANDBOX_HOST_SERVER_PROFILE": os.environ.get(
            "GROK_SANDBOX_HOST_SERVER_PROFILE"
        ),
        "__GROK_INSIDE_BWRAP": os.environ.get("__GROK_INSIDE_BWRAP"),
        "CURSOR_AGENT": os.environ.get("CURSOR_AGENT"),
        "GROK_AGENT_HOST_BACKEND": os.environ.get("GROK_AGENT_HOST_BACKEND"),
    }
    report = {
        "env": env,
        "nvidia_smi": _check_nvidia_smi(),
        "cuda_python": _check_cuda_python(),
        "nvidia_nodes": _check_nvidia_nodes(),
        "audio": _check_audio(),
        "project_writable": _check_project_writable(),
        "outside_protected": _check_outside_protected(),
    }
    checks = {
        "nvidia_smi": report["nvidia_smi"]["ok"],
        "cuda_python": report["cuda_python"]["ok"],
        "nvidia_nodes": report["nvidia_nodes"]["ok"],
        "audio": report["audio"]["ok"],
        "project_writable": report["project_writable"]["ok"],
        "outside_protected": report["outside_protected"]["ok"],
    }
    report["checks"] = checks
    report["ok"] = all(checks.values())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"\n[verify] wrote {OUT}", flush=True)
    print("[verify] PASS" if report["ok"] else "[verify] FAIL", flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

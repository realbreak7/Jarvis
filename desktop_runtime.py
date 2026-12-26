"""Shared paths and IPC helpers for Jarvis desktop control.

State lives under the user XDG state directory. Restore tokens are never written here.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import time
from pathlib import Path

STATE_ROOT = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "jarvis" / "desktop-control"
RUN = STATE_ROOT / "run"
STATE = STATE_ROOT / "state"
LOGS = STATE_ROOT / "logs"

COMPONENT = "jarvis_desktop_emergency_stop"
ACTION = "emergency_stop"
SHORTCUT_KEY = 0x1300003B
SHORTCUT_LABEL = "Meta+Shift+F12"
SYSTEM_PYTHON = "/usr/bin/python3"


def desktop_python() -> str:
    """Portal restore, the emergency shortcut, and AT-SPI need PyGObject."""
    if Path(SYSTEM_PYTHON).exists():
        return SYSTEM_PYTHON
    return sys.executable


def ensure_dirs() -> None:
    for path in (RUN, STATE, LOGS):
        path.mkdir(parents=True, exist_ok=True)
        os.chmod(path, 0o700)
    os.chmod(STATE_ROOT, 0o700)


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def append_event(path: Path, payload: dict) -> None:
    ensure_dirs()
    event = dict(payload)
    event["t"] = time.time()
    # Never persist token-like fields.
    for key in list(event):
        if "token" in str(key).lower() or "secret" in str(key).lower():
            event[key] = "<redacted>"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def send_request(sock_path: Path, payload: dict, timeout: float = 5.0) -> dict:
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(timeout)
    try:
        client.connect(str(sock_path))
        client.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        data = b""
        while not data.endswith(b"\n"):
            chunk = client.recv(65536)
            if not chunk:
                break
            data += chunk
        if not data:
            raise RuntimeError("desktop control socket closed")
        return json.loads(data.decode("utf-8"))
    finally:
        client.close()


def latch_path() -> Path:
    return STATE / "stop.latch"


def stop_latched() -> bool:
    return latch_path().exists()

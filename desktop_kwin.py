"""KWin window list, active window, and activation for KDE Wayland.

AT-SPI on this host misses some applications and does not expose a reliable
active frame. KWin DBus and a one-shot script provide the compositor view.
"""
from __future__ import annotations

import json
import secrets
import subprocess
import time
from typing import Any

from desktop_runtime import STATE, ensure_dirs

KWIN = "org.kde.KWin"
RUNNER = "/WindowsRunner"
SCRIPTING = "/Scripting"


def _busctl(*args: str, timeout: float = 4.0) -> Any:
    proc = subprocess.run(
        ["busctl", "--user", "--json=short", *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or "KWin-Abfrage fehlgeschlagen").strip()[:300])
    text = (proc.stdout or "").strip()
    if not text:
        return None
    return json.loads(text)


def _plain(value: Any) -> Any:
    if isinstance(value, dict) and "data" in value and "type" in value:
        return _plain(value["data"])
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


def _uuid_from_match(match_id: str) -> str:
    text = str(match_id or "")
    if "_{" in text:
        return "{" + text.split("_{", 1)[1]
    return text


def list_windows(limit: int = 30) -> list[dict[str, Any]]:
    payload = _busctl("call", KWIN, RUNNER, "org.kde.krunner1", "Match", "s", "")
    rows = _plain(payload)
    if isinstance(rows, list) and rows and isinstance(rows[0], list):
        rows = rows[0]
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, list) or len(row) < 2:
            continue
        match_id = str(row[0])
        title = str(row[1] or "").strip()
        uuid = _uuid_from_match(match_id)
        if not title or uuid in seen:
            continue
        seen.add(uuid)
        info = window_info(uuid)
        found.append(
            {
                "id": uuid,
                "match_id": match_id,
                "title": title,
                "app": info.get("resourceClass") or info.get("resourceName") or "",
                "pid": info.get("pid"),
                "x": info.get("x"),
                "y": info.get("y"),
                "width": info.get("width"),
                "height": info.get("height"),
                "minimized": bool(info.get("minimized")),
            }
        )
        if len(found) >= limit:
            break
    return found


def window_info(uuid: str) -> dict[str, Any]:
    payload = _busctl("call", KWIN, "/KWin", "org.kde.KWin", "getWindowInfo", "s", uuid)
    data = _plain(payload)
    if isinstance(data, list) and data:
        data = data[0]
    return data if isinstance(data, dict) else {}


def active_window() -> dict[str, Any] | None:
    ensure_dirs()
    mark = "JARVIS_ACTIVE_" + secrets.token_hex(4)
    plugin = "jarvis-" + secrets.token_hex(4)
    script = STATE / f"{plugin}.js"
    script.write_text(
        "var w = workspace.activeWindow;\n"
        "if (w) { print('" + mark + " ' + w.internalId + ' || ' + w.caption); }\n"
        "else { print('" + mark + " none'); }\n",
        encoding="utf-8",
    )
    try:
        loaded = _busctl("call", KWIN, SCRIPTING, "org.kde.kwin.Scripting", "loadScript", "ss", str(script), plugin)
        script_id = _plain(loaded)
        if isinstance(script_id, list):
            script_id = script_id[0]
        _busctl("call", KWIN, f"{SCRIPTING}/Script{int(script_id)}", "org.kde.kwin.Script", "run")
        line = _await_mark(mark)
    finally:
        subprocess.run(
            ["busctl", "--user", "call", KWIN, SCRIPTING, "org.kde.kwin.Scripting", "unloadScript", "s", plugin],
            check=False,
            capture_output=True,
            text=True,
            timeout=4,
        )
        script.unlink(missing_ok=True)
    if not line or line.endswith(" none"):
        return None
    body = line.split(mark, 1)[1].strip()
    uuid, _, caption = body.partition(" || ")
    uuid = uuid.strip()
    info = window_info(uuid) if uuid.startswith("{") else {}
    return {
        "id": uuid,
        "title": caption.strip() or str(info.get("caption") or ""),
        "app": info.get("resourceClass") or info.get("resourceName") or "",
        "active": True,
        "focused": True,
    }


def activate_window(query: str) -> dict[str, Any]:
    needle = (query or "").strip().lower()
    if not needle:
        return {"ok": False, "error": "Fenstername fehlt."}
    windows = list_windows()
    exact = [window for window in windows if str(window.get("title") or "").lower() == needle]
    partial = [
        window
        for window in windows
        if needle in f"{window.get('app') or ''} {window.get('title') or ''}".lower()
    ]
    if len(exact) == 1:
        chosen = exact[0]
    elif len(partial) == 1:
        chosen = partial[0]
    elif len(partial) > 1:
        return {
            "ok": False,
            "needs_clarification": True,
            "candidates": [window.get("title") for window in partial],
            "error": "Mehrere Fenster passen. Bitte den genauen Fenstertitel nennen.",
        }
    else:
        chosen = None
    if chosen is None:
        return {"ok": False, "error": f"Kein Fenster für {query!r} gefunden.", "windows": [w["title"] for w in windows]}
    before = active_window()
    _busctl("call", KWIN, RUNNER, "org.kde.krunner1", "Run", "ss", str(chosen["match_id"]), "")
    time.sleep(0.35)
    after = active_window()
    verified = bool(after) and (
        after.get("id") == chosen.get("id") or needle in f"{after.get('app') or ''} {after.get('title') or ''}".lower()
    )
    return {
        "ok": verified,
        "verified": verified,
        "method": "kwin",
        "before": before,
        "target": {"id": chosen.get("id"), "title": chosen.get("title"), "app": chosen.get("app")},
        "active_window": after,
        "error": None if verified else "Fensteraktivierung wurde nicht bestätigt.",
    }


def _await_mark(mark: str) -> str:
    deadline = time.time() + 2.0
    while time.time() < deadline:
        proc = subprocess.run(
            ["journalctl", "--user", "-n", "40", "--no-pager", "-o", "cat"],
            check=False,
            capture_output=True,
            text=True,
            timeout=4,
        )
        for line in reversed((proc.stdout or "").splitlines()):
            if mark in line:
                return line.strip()
        time.sleep(0.05)
    return ""

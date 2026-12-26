"""AT-SPI helpers for semantic desktop targeting.

KDE on this host does not convert accessibility bounds into reliable screen
coordinates. Prefer named actions. Pointer coordinates stay a separate path.

Jarvis itself runs in a venv without PyGObject. AT-SPI calls therefore use the
system Python when `gi` is unavailable in the current interpreter.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SYSTEM_PYTHON = "/usr/bin/python3"


def _needs_system_python() -> bool:
    if sys.executable == SYSTEM_PYTHON:
        return False
    try:
        import gi  # noqa: F401
    except ImportError:
        return Path(SYSTEM_PYTHON).exists()
    return False


def _system_call(command: str, argument: str = "") -> Any:
    proc = subprocess.run(
        [SYSTEM_PYTHON, str(Path(__file__).resolve()), command, argument],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or "AT-SPI helper failed").strip()[:400])
    return json.loads(proc.stdout)


def _atspi():
    import gi

    gi.require_version("Atspi", "2.0")
    from gi.repository import Atspi

    Atspi.init()
    return Atspi


def list_windows(limit: int = 40) -> list[dict[str, Any]]:
    if _needs_system_python():
        return list(_system_call("list", str(limit)))
    Atspi = _atspi()
    desktop = Atspi.get_desktop(0)
    found: list[dict[str, Any]] = []
    for index in range(desktop.get_child_count()):
        app = desktop.get_child_at_index(index)
        if app is None:
            continue
        try:
            app_name = app.get_name() or ""
        except Exception:
            continue
        try:
            count = app.get_child_count()
        except Exception:
            continue
        for child_index in range(count):
            frame = app.get_child_at_index(child_index)
            if frame is None:
                continue
            try:
                role = frame.get_role_name() or ""
                title = frame.get_name() or ""
                states = frame.get_state_set()
                active = bool(states.contains(Atspi.StateType.ACTIVE))
                focused = bool(states.contains(Atspi.StateType.FOCUSED))
            except Exception:
                continue
            if role not in {"frame", "dialog", "window"} and not title:
                continue
            found.append(
                {
                    "app": app_name,
                    "title": title,
                    "role": role,
                    "active": active,
                    "focused": focused,
                }
            )
            if len(found) >= limit:
                return found
    return found


def active_window() -> dict[str, Any] | None:
    windows = list_windows()
    for window in windows:
        if window.get("active") or window.get("focused"):
            return window
    return None


def _walk(node, depth: int, limit: int, hits: list, needle: str) -> None:
    if node is None or depth > 12 or len(hits) >= limit:
        return
    try:
        name = node.get_name() or ""
        role = node.get_role_name() or ""
    except Exception:
        return
    if needle and needle in name.lower():
        actions: list[str] = []
        try:
            action = node.get_action_iface()
            if action is not None:
                for index in range(action.get_n_actions()):
                    actions.append(action.get_action_name(index) or "")
        except Exception:
            actions = []
        hits.append({"node": node, "name": name, "role": role, "actions": actions})
    try:
        count = node.get_child_count()
    except Exception:
        return
    for index in range(count):
        try:
            _walk(node.get_child_at_index(index), depth + 1, limit, hits, needle)
        except Exception:
            continue


def _ordered_apps(Atspi) -> list:
    desktop = Atspi.get_desktop(0)
    ordered = []
    for index in range(desktop.get_child_count()):
        app = desktop.get_child_at_index(index)
        if app is None:
            continue
        try:
            active = False
            for child_index in range(app.get_child_count()):
                frame = app.get_child_at_index(child_index)
                if frame and frame.get_state_set().contains(Atspi.StateType.ACTIVE):
                    active = True
                    break
            ordered.append((0 if active else 1, app))
        except Exception:
            ordered.append((1, app))
    ordered.sort(key=lambda item: item[0])
    return [app for _, app in ordered]


def find_named(name: str, limit: int = 8) -> list[dict[str, Any]]:
    if _needs_system_python():
        return list(_system_call("find", name))
    needle = (name or "").strip().lower()
    if not needle:
        return []
    Atspi = _atspi()
    hits: list[dict[str, Any]] = []
    raw_hits: list[dict[str, Any]] = []
    for app in _ordered_apps(Atspi):
        _walk(app, 0, limit, raw_hits, needle)
        if len(raw_hits) >= limit:
            break
    for hit in raw_hits:
        hits.append({"name": hit["name"], "role": hit["role"], "actions": hit["actions"]})
    return hits


def find_named_controls(name: str, limit: int = 32) -> list[dict[str, Any]]:
    """Exact-name controls with app, parent window, and screen bounds."""
    if _needs_system_python():
        return list(_system_call("controls", name))
    needle = (name or "").strip().lower()
    if not needle:
        return []
    Atspi = _atspi()
    found: list[dict[str, Any]] = []
    for app in _ordered_apps(Atspi):
        _walk_controls(app, app, 0, limit, found, needle, Atspi)
        if len(found) >= limit:
            break
    return found


def _walk_controls(node, app, depth: int, limit: int, hits: list, needle: str, Atspi) -> None:
    if node is None or depth > 12 or len(hits) >= limit:
        return
    try:
        name = node.get_name() or ""
        role = node.get_role_name() or ""
    except Exception:
        return
    if needle and name.strip().lower() == needle:
        window_name, app_name = _parent_window(node, app)
        hits.append(
            {
                "name": name,
                "role": role,
                "app": app_name,
                "window": window_name,
                "bounds": _screen_bounds(node, Atspi),
            }
        )
    try:
        count = node.get_child_count()
    except Exception:
        return
    for index in range(count):
        try:
            _walk_controls(node.get_child_at_index(index), app, depth + 1, limit, hits, needle, Atspi)
        except Exception:
            continue


def _parent_window(node, app) -> tuple[str, str]:
    app_name = ""
    try:
        app_name = str(app.get_name() or "")
    except Exception:
        app_name = ""
    current = node
    for _ in range(16):
        if current is None:
            break
        try:
            role = (current.get_role_name() or "").strip().lower()
            name = str(current.get_name() or "")
        except Exception:
            break
        if role in {"frame", "window", "dialog", "alert", "file chooser"}:
            return name, app_name
        try:
            current = current.get_parent()
        except Exception:
            break
    return "", app_name


def _screen_bounds(node, Atspi) -> list[int] | None:
    try:
        component = node.get_component_iface()
        if component is None:
            return None
        rect = component.get_extents(Atspi.CoordType.SCREEN)
        width = int(rect.width)
        height = int(rect.height)
        if width <= 1 or height <= 1:
            return None
        left = int(rect.x)
        top = int(rect.y)
        return [left, top, left + width, top + height]
    except Exception:
        return None


def invoke_named(name: str) -> dict[str, Any]:
    if _needs_system_python():
        return dict(_system_call("invoke", name))
    needle = (name or "").strip().lower()
    if not needle:
        return {"ok": False, "error": "element name missing"}
    Atspi = _atspi()
    raw_hits: list[dict[str, Any]] = []
    for app in _ordered_apps(Atspi):
        _walk(app, 0, 12, raw_hits, needle)
        if raw_hits and any(hit["name"].lower() == needle and hit["actions"] for hit in raw_hits):
            break
    if not raw_hits:
        return {"ok": False, "error": f"Kein Element namens {name!r} gefunden."}
    # Prefer exact name, then actionable nodes.
    raw_hits.sort(key=lambda hit: (hit["name"].lower() != needle, 0 if hit["actions"] else 1))
    chosen = raw_hits[0]
    node = chosen["node"]
    preferred = ("click", "press", "activate", "jump", "open")
    try:
        action = node.get_action_iface()
    except Exception:
        action = None
    if action is None or action.get_n_actions() < 1:
        try:
            component = node.get_component_iface()
            if component is not None and component.grab_focus():
                return {
                    "ok": True,
                    "method": "focus",
                    "name": chosen["name"],
                    "role": chosen["role"],
                    "verified": False,
                }
        except Exception:
            pass
        return {
            "ok": False,
            "error": f"Element {chosen['name']!r} hat keine ausführbare Aktion und keine nutzbaren Bildschirmkoordinaten.",
            "name": chosen["name"],
            "role": chosen["role"],
        }
    chosen_index = 0
    for index in range(action.get_n_actions()):
        action_name = (action.get_action_name(index) or "").lower()
        if action_name in preferred:
            chosen_index = index
            break
    invoked = bool(action.do_action(chosen_index))
    return {
        "ok": invoked,
        "method": "atspi_action",
        "action": action.get_action_name(chosen_index),
        "name": chosen["name"],
        "role": chosen["role"],
        "verified": False,
        "error": None if invoked else "AT-SPI Aktion wurde nicht ausgeführt.",
    }


def focus_window(query: str) -> dict[str, Any]:
    if _needs_system_python():
        return dict(_system_call("focus", query))
    needle = (query or "").strip().lower()
    if not needle:
        return {"ok": False, "error": "Fenstername fehlt."}
    Atspi = _atspi()
    chosen = None
    for app in _ordered_apps(Atspi):
        try:
            app_name = app.get_name() or ""
            count = app.get_child_count()
        except Exception:
            continue
        for child_index in range(count):
            frame = app.get_child_at_index(child_index)
            if frame is None:
                continue
            try:
                title = frame.get_name() or ""
                role = frame.get_role_name() or ""
            except Exception:
                continue
            blob = f"{app_name} {title}".lower()
            if needle not in blob:
                continue
            if role not in {"frame", "dialog", "window"} and not title:
                continue
            chosen = (frame, app_name, title, role)
            break
        if chosen:
            break
    if chosen is None:
        return {"ok": False, "error": f"Kein Fenster für {query!r} gefunden."}
    frame, app_name, title, role = chosen
    focused = False
    try:
        component = frame.get_component_iface()
        if component is not None:
            focused = bool(component.grab_focus())
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc), "app": app_name, "title": title}
    if not focused:
        try:
            action = frame.get_action_iface()
            if action is not None:
                for index in range(action.get_n_actions()):
                    action_name = (action.get_action_name(index) or "").lower()
                    if action_name in {"activate", "click", "press"}:
                        focused = bool(action.do_action(index))
                        break
        except Exception:
            focused = False
    return {
        "ok": focused,
        "method": "atspi_focus",
        "app": app_name,
        "title": title,
        "role": role,
        "error": None if focused else "Fenster konnte nicht aktiviert werden.",
    }


def _main(argv: list[str]) -> int:
    if len(argv) < 2:
        return 2
    command = argv[1]
    argument = argv[2] if len(argv) > 2 else ""
    if command == "list":
        payload: Any = list_windows(int(argument or "40"))
    elif command == "find":
        payload = find_named(argument)
    elif command == "controls":
        payload = find_named_controls(argument)
    elif command == "invoke":
        payload = invoke_named(argument)
    elif command == "focus":
        payload = focus_window(argument)
    else:
        return 2
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))

#!/usr/bin/env python3
"""KDE Wayland shortcuts for Jarvis. Does not own Meta+Shift+F12."""
from __future__ import annotations

import os
import signal
import socket
import sys
from pathlib import Path

COMPONENT = "jarvis_shortcuts"
OPEN_COMPONENT = "jarvis.desktop"
# Qt key codes.
KEY_F2 = 0x01000031
KEY_F3 = 0x01000032
KEY_F4 = 0x01000033
KEY_F5 = 0x01000034
KEY_PGUP = 0x01000016
LABELS = {
    KEY_F2: "F2",
    KEY_F3: "F3",
    KEY_F4: "F4",
    KEY_F5: "F5",
    KEY_PGUP: "PgUp",
}
RUNTIME_ACTIONS = (
    ("fast", KEY_F2, "Jarvis", "Zu Fast wechseln"),
    ("big", KEY_F3, "Jarvis", "Zu Big wechseln"),
    ("overlay", KEY_F5, "Jarvis", "Overlay öffnen oder schließen"),
)
PGUP_ACTION = ("interrupt", KEY_PGUP, "Jarvis", "Aktive Aufgabe abbrechen")


def shortcut_owners(accel, key: int) -> list[tuple[str, str]]:
    """Return (action, component) pairs that already own this key."""
    rows = accel.getGlobalShortcutsByKey(key)
    owners: list[tuple[str, str]] = []
    for row in rows or []:
        owners.append((str(row[0]), str(row[2])))
    return owners


def conflict_for(accel, key: int, component: str) -> str:
    """Describe a foreign owner. Empty when the key is free or already ours."""
    foreign = [
        f"{action} ({owner})"
        for action, owner in shortcut_owners(accel, key)
        if owner != component
    ]
    if not foreign:
        return ""
    label = LABELS.get(key, hex(key))
    return f"{label} is already used by {', '.join(foreign)}"


def _notify(sock_path: str, message: str) -> None:
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        client.settimeout(1.0)
        client.connect(sock_path)
        client.sendall(message.encode("utf-8") + b"\n")
    finally:
        client.close()


def _accel():
    import dbus
    import dbus.mainloop.glib

    dbus.mainloop.glib.DBusGMainLoop(set_as_default=True)
    bus = dbus.SessionBus()
    accel = dbus.Interface(
        bus.get_object("org.kde.kglobalaccel", "/kglobalaccel"),
        "org.kde.KGlobalAccel",
    )
    return dbus, bus, accel


def _bind(dbus, accel, component: str, action: str, friendly: str, description: str, key: int) -> str:
    conflict = conflict_for(accel, key, component)
    if conflict:
        return conflict
    action_id = [component, action, friendly, description]
    accel.doRegister(action_id)
    assigned = accel.setShortcut(action_id, [dbus.Int32(key)], dbus.UInt32(6))
    keys = [int(item) for item in (assigned or [])]
    if key not in keys:
        return f"{LABELS.get(key, hex(key))} was not assigned"
    return ""


def register_open_shortcut() -> str:
    """Bind F4 to the Jarvis desktop entry. Refuse a foreign owner."""
    try:
        dbus, _bus, accel = _accel()
    except Exception as exc:  # noqa: BLE001
        return f"F4 unavailable: {exc}"
    conflict = conflict_for(accel, KEY_F4, OPEN_COMPONENT)
    if conflict:
        return conflict
    error = _bind(dbus, accel, OPEN_COMPONENT, "_launch", "Jarvis", "Jarvis öffnen", KEY_F4)
    if error:
        return error
    try:
        _persist_open_shortcut()
    except OSError:
        # KDE already stores the service shortcut after setShortcut.
        pass
    return "registered F4"


def _persist_open_shortcut() -> None:
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "kglobalshortcutsrc"
    text = config.read_text(encoding="utf-8") if config.exists() else ""
    header = f"[services][{OPEN_COMPONENT}]"
    block = f"{header}\n_launch=F4,none,Jarvis öffnen\n"
    if header in text:
        lines = text.splitlines()
        out: list[str] = []
        index = 0
        while index < len(lines):
            if lines[index] == header:
                out.append(header)
                out.append("_launch=F4,none,Jarvis öffnen")
                index += 1
                while index < len(lines) and not lines[index].startswith("["):
                    if not lines[index].startswith("_launch="):
                        out.append(lines[index])
                    index += 1
                continue
            out.append(lines[index])
            index += 1
        config.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
        return
    suffix = "" if not text or text.endswith("\n") else "\n"
    config.write_text(text + suffix + "\n" + block, encoding="utf-8")


def unregister_legacy_interrupt() -> None:
    """Drop the previous Jarvis interrupt binding if this session still holds it."""
    try:
        _dbus, bus, accel = _accel()
    except Exception:
        return
    action_id = ["jarvis_interrupt", "interrupt", "Jarvis", "Jarvis stoppen"]
    try:
        accel.unRegister(action_id)
    except Exception:
        pass
    try:
        component = bus.get_object("org.kde.kglobalaccel", "/component/jarvis_interrupt")
        component.cleanUp(dbus_interface="org.kde.kglobalaccel.Component")
    except Exception:
        pass


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] == "--register-open":
        status = register_open_shortcut()
        print(status, flush=True)
        return 0 if status.startswith("registered ") else 1
    if len(sys.argv) == 2 and sys.argv[1] == "--unregister-legacy":
        unregister_legacy_interrupt()
        print("legacy interrupt removed", flush=True)
        return 0
    if len(sys.argv) != 2:
        print("usage: interrupt_shortcut.py SOCKET|--register-open|--unregister-legacy", file=sys.stderr)
        return 2
    sock_path = sys.argv[1]
    try:
        from gi.repository import GLib
    except Exception as exc:  # noqa: BLE001
        print(f"dbus_unavailable: {exc}", file=sys.stderr)
        return 1
    try:
        dbus, bus, accel = _accel()
    except Exception as exc:  # noqa: BLE001
        print(f"dbus_unavailable: {exc}", file=sys.stderr)
        return 1

    bound: list[str] = []
    problems: list[str] = []
    for action, key, friendly, description in RUNTIME_ACTIONS:
        error = _bind(dbus, accel, COMPONENT, action, friendly, description, key)
        if error:
            problems.append(error)
        else:
            bound.append(LABELS[key])

    pgup_armed = False

    def set_pgup(armed: bool) -> None:
        nonlocal pgup_armed
        action, key, friendly, description = PGUP_ACTION
        action_id = [COMPONENT, action, friendly, description]
        if armed and not pgup_armed:
            error = _bind(dbus, accel, COMPONENT, action, friendly, description, key)
            if error:
                print(error, file=sys.stderr, flush=True)
                return
            pgup_armed = True
            print("armed PgUp", flush=True)
        elif not armed and pgup_armed:
            try:
                accel.setShortcut(action_id, [], dbus.UInt32(6))
                accel.unRegister(action_id)
            except Exception as exc:  # noqa: BLE001
                print(f"PgUp release failed: {exc}", file=sys.stderr, flush=True)
            pgup_armed = False
            print("released PgUp", flush=True)

    component = dbus.Interface(
        bus.get_object("org.kde.kglobalaccel", f"/component/{COMPONENT}"),
        "org.kde.kglobalaccel.Component",
    )

    def pressed(component_name, shortcut, _timestamp) -> None:
        if str(component_name) != COMPONENT:
            return
        name = str(shortcut)
        if name not in {"fast", "big", "interrupt", "overlay"}:
            return
        if name == "interrupt" and not pgup_armed:
            return
        try:
            _notify(sock_path, name)
        except OSError as exc:
            print(f"shortcut notify failed: {exc}", file=sys.stderr)

    component.connect_to_signal("globalShortcutPressed", pressed)
    loop = GLib.MainLoop()

    def _quit(*_args) -> None:
        loop.quit()

    def _stdin(_source, _condition) -> bool:
        line = sys.stdin.readline()
        if not line:
            loop.quit()
            return False
        command = line.strip()
        if command == "arm-pgup":
            set_pgup(True)
        elif command == "disarm-pgup":
            set_pgup(False)
        return True

    signal.signal(signal.SIGTERM, _quit)
    signal.signal(signal.SIGINT, _quit)
    GLib.io_add_watch(sys.stdin, GLib.IO_IN | GLib.IO_HUP, _stdin)
    status = "registered " + " ".join(bound) if bound else "registered none"
    if problems:
        status += " | " + " | ".join(problems)
    print(status, flush=True)
    loop.run()
    set_pgup(False)
    for action, _key, friendly, description in RUNTIME_ACTIONS:
        try:
            accel.unRegister([COMPONENT, action, friendly, description])
        except Exception:
            pass
    try:
        component.cleanUp()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Independent desktop emergency-stop watchdog.

This process owns Meta+Shift+F12. Stop does not depend on the actor, MCP,
or the Jarvis event loop remaining responsive.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from desktop_runtime import (
    ACTION,
    COMPONENT,
    LOGS,
    RUN,
    SHORTCUT_KEY,
    SHORTCUT_LABEL,
    STATE,
    append_event,
    desktop_python,
    ensure_dirs,
    read_json,
    send_request,
    write_json,
)

ROOT = Path(__file__).resolve().parent
ACTOR = ROOT / "desktop_actor.py"
INPUT_OPS = {"move_click", "move", "scroll", "type_text", "key", "hold_shift", "release_all"}


def _foreign_shortcut_owner(accel) -> str:
    """Return a foreign owner of Meta+Shift+F12, or empty if free or already ours."""
    try:
        rows = accel.getGlobalShortcutsByKey(SHORTCUT_KEY)
    except Exception:
        rows = []
    foreign = []
    for row in rows or []:
        action = str(row[0])
        component = str(row[2])
        if component != COMPONENT or action != ACTION:
            foreign.append(f"{action} ({component})")
    return ", ".join(foreign)


class ShortcutBinder:
    def __init__(self, on_stop):
        self.on_stop = on_stop
        self.registered = False
        self.error = None
        self._bus = None
        self._loop = None

    def start(self) -> None:
        try:
            import dbus
            import dbus.mainloop.glib
            from gi.repository import GLib
        except Exception as exc:  # noqa: BLE001
            self.error = f"dbus_unavailable: {exc}"
            return
        try:
            dbus.mainloop.glib.DBusGMainLoop(set_as_default=True)
            bus = dbus.SessionBus()
            accel = dbus.Interface(
                bus.get_object("org.kde.kglobalaccel", "/kglobalaccel"),
                "org.kde.KGlobalAccel",
            )
            action_id = [COMPONENT, ACTION, "Jarvis desktop emergency stop", "Stop desktop control"]
            foreign = _foreign_shortcut_owner(accel)
            if foreign:
                self.error = f"{SHORTCUT_LABEL} is not available"
                return
            # A leftover binding of this same component is not a conflict.
            # KDE can report the key unavailable after a previous watchdog exit.
            accel.doRegister(action_id)
            accel.setShortcut(action_id, [SHORTCUT_KEY], dbus.UInt32(6))
            component = dbus.Interface(
                bus.get_object("org.kde.kglobalaccel", f"/component/{COMPONENT}"),
                "org.kde.kglobalaccel.Component",
            )
            component.connect_to_signal("globalShortcutPressed", self._pressed)
            self._bus = bus
            self._accel = accel
            self._action_id = action_id
            self._loop = GLib.MainLoop()
            thread = threading.Thread(target=self._loop.run, name="shortcut-loop", daemon=True)
            thread.start()
            self.registered = True
        except Exception as exc:  # noqa: BLE001
            self.error = f"shortcut_register_failed: {exc}"

    def _pressed(self, component, shortcut, _timestamp):
        if str(component) == COMPONENT and str(shortcut) == ACTION:
            self.on_stop("global_shortcut")

    def stop(self) -> None:
        if self._loop is not None:
            self._loop.quit()
        if self.registered:
            try:
                self._accel.unRegister(self._action_id)
            except Exception:
                pass
            try:
                import dbus

                component = dbus.Interface(
                    self._bus.get_object("org.kde.kglobalaccel", f"/component/{COMPONENT}"),
                    "org.kde.kglobalaccel.Component",
                )
                component.cleanUp()
            except Exception:
                pass
            self.registered = False


class Watchdog:
    def __init__(self):
        ensure_dirs()
        self.sock_path = RUN / "watchdog.sock"
        self.latch_path = STATE / "stop.latch"
        self.status_path = STATE / "watchdog_status.json"
        self.authorized = False
        self.generation = 0
        self.stopped = self.latch_path.exists()
        self.stop_reason = self.latch_path.read_text(encoding="utf-8").strip() if self.stopped else None
        self.stop_epoch = 1 if self.stopped else 0
        self.actor: subprocess.Popen | None = None
        self.last_stop = {}
        self.shortcut = ShortcutBinder(self.request_stop)
        self._lock = threading.Lock()

    def publish(self) -> None:
        actor_alive = self.actor is not None and self.actor.poll() is None
        write_json(
            self.status_path,
            {
                "authorized": self.authorized,
                "generation": self.generation,
                "stopped": self.stopped or self.latch_path.exists(),
                "stop_reason": self.stop_reason,
                "actor_pid": None if self.actor is None else self.actor.pid,
                "actor_alive": actor_alive,
                "shortcut_registered": self.shortcut.registered,
                "stop_epoch": self.stop_epoch,
                "shortcut": SHORTCUT_LABEL,
                "shortcut_error": self.shortcut.error,
                "last_stop": self.last_stop,
            },
        )

    def notify(self, text: str) -> dict:
        try:
            proc = subprocess.run(
                ["notify-send", "--app-name=Jarvis", "Desktop-Steuerung gestoppt", text],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            return {"attempted": True, "returncode": proc.returncode, "stderr": (proc.stderr or "")[:300]}
        except Exception as exc:  # noqa: BLE001
            return {"attempted": True, "error": str(exc)}

    def _kill_pidfile(self, path: Path) -> None:
        try:
            pid = int(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return
        deadline = time.time() + 1.0
        while time.time() < deadline:
            try:
                os.kill(pid, 0)
            except OSError:
                return
            time.sleep(0.05)
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

    def start_actor(self) -> dict:
        if self.latch_path.exists() or self.stopped or not self.authorized:
            return {"ok": False, "error": "fresh_authorization_required"}
        if self.actor is not None and self.actor.poll() is None:
            return {"ok": True, "pid": self.actor.pid, "already_running": True}
        actor_sock = RUN / "actor.sock"
        if actor_sock.exists():
            actor_sock.unlink()
        self._actor_log = open(LOGS / "actor_stdout.txt", "a", encoding="utf-8")
        self.actor = subprocess.Popen(
            [desktop_python(), str(ACTOR)],
            stdout=self._actor_log,
            stderr=self._actor_log,
            cwd=str(ROOT),
        )
        deadline = time.time() + 5
        while time.time() < deadline:
            if actor_sock.exists():
                self.publish()
                return {"ok": True, "pid": self.actor.pid}
            if self.actor.poll() is not None:
                return {"ok": False, "error": "actor_exited"}
            time.sleep(0.05)
        return {"ok": False, "error": "actor_socket_timeout"}

    def reap_exited_actor(self) -> dict | None:
        """Latch input if an authorized actor exited, including after a grant revoke."""
        if self.latch_path.exists() or self.stopped or not self.authorized:
            return None
        if self.actor is None or self.actor.poll() is None:
            return None
        reason = "actor_exited"
        session = read_json(STATE / "actor_session.json", {})
        closed = str(session.get("closed_by") or "").strip()
        if closed:
            reason = closed
        return self.request_stop(reason)

    def forward(self, payload: dict) -> dict:
        if self.latch_path.exists() or self.stopped or not self.authorized:
            return {"ok": False, "error": "input_rejected_until_reauthorization"}
        if self.actor is None or self.actor.poll() is not None:
            self.reap_exited_actor()
            if self.latch_path.exists() or self.stopped or not self.authorized:
                return {"ok": False, "error": "input_rejected_until_reauthorization"}
            return {"ok": False, "error": "actor_not_running"}
        try:
            return send_request(RUN / "actor.sock", payload, timeout=45)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"actor_unreachable: {exc}"}

    def request_stop(self, reason: str) -> dict:
        with self._lock:
            if self.stopped and self.last_stop and self.latch_path.exists():
                return {"ok": True, "already_stopped": True, **self.last_stop}
            self.stopped = True
            self.authorized = False
            self.stop_reason = reason
            self.stop_epoch += 1
            self.latch_path.write_text(reason + "\n", encoding="utf-8")
            actor_pid = None if self.actor is None else self.actor.pid
            term_sent = False
            killed = False
            if self.actor is not None and self.actor.poll() is None:
                try:
                    send_request(RUN / "actor.sock", {"op": "release_all"}, timeout=1.0)
                except Exception:
                    pass
                self.actor.send_signal(signal.SIGTERM)
                term_sent = True
                try:
                    self.actor.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    self.actor.kill()
                    self.actor.wait(timeout=2)
                    killed = True
            actor_sock = RUN / "actor.sock"
            if actor_sock.exists():
                actor_sock.unlink()
            self._kill_pidfile(RUN / "mcp.pid")
            session = {
                "portal_open": False,
                "eis_open": False,
                "held_keys": [],
                "held_buttons": [],
                "queued": 0,
                "closed_by": "watchdog_stop",
                "pid": actor_pid,
            }
            write_json(STATE / "actor_session.json", session)
            notify = self.notify("Eingaben sind gesperrt, bis die Desktop-Steuerung erneut ausdrücklich aktiviert wird.")
            self.last_stop = {
                "reason": reason,
                "actor_pid": actor_pid,
                "sigterm_sent": term_sent,
                "sigkill_sent": killed,
                "portal_open": False,
                "eis_open": False,
                "held_keys": [],
                "held_buttons": [],
                "queued": 0,
                "notify": notify,
                "stopped_at": time.time(),
            }
            append_event(LOGS / "watchdog_events.jsonl", {"kind": "stop", **self.last_stop})
            self.publish()
            return {"ok": True, **self.last_stop}

    def handle(self, request: dict) -> dict:
        op = request.get("op")
        if op == "status":
            self.publish()
            return {
                "ok": True,
                "watchdog": read_json(self.status_path, {}),
                "session": read_json(STATE / "actor_session.json", {}),
                "latched": self.latch_path.exists(),
            }
        if op == "authorize":
            with self._lock:
                if self.actor is not None and self.actor.poll() is None:
                    return {"ok": False, "error": "stop_before_reauthorization"}
                expected = request.get("stop_epoch")
                if expected is not None and int(expected) != self.stop_epoch:
                    return {"ok": False, "error": "stop_during_authorization"}
                self.generation += 1
                self.authorized = True
                self.stopped = False
                self.stop_reason = None
                if self.latch_path.exists():
                    self.latch_path.unlink()
                self.publish()
                append_event(LOGS / "watchdog_events.jsonl", {"kind": "authorize", "generation": self.generation})
                return {"ok": True, "generation": self.generation, "stop_epoch": self.stop_epoch}
        if op == "start_actor":
            return self.start_actor()
        if op in INPUT_OPS or op == "status_actor":
            payload = dict(request)
            if op == "status_actor":
                payload["op"] = "status"
            return self.forward(payload)
        if op == "stop":
            return self.request_stop(str(request.get("reason") or "ipc"))
        if op == "shutdown":
            if not self.stopped:
                self.request_stop("watchdog_shutdown")
            self.shortcut.stop()
            return {"ok": True, "shutdown": True}
        return {"ok": False, "error": "unknown_op"}

    def serve(self) -> int:
        if self.sock_path.exists():
            self.sock_path.unlink()
        # Keep an existing stop latch. Restart must not re-arm input.
        self.shortcut.start()
        self.publish()
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(self.sock_path))
        os.chmod(self.sock_path, 0o600)
        server.listen(16)
        server.settimeout(0.5)
        (RUN / "watchdog.pid").write_text(str(os.getpid()), encoding="utf-8")
        append_event(
            LOGS / "watchdog_events.jsonl",
            {"kind": "watchdog_started", "pid": os.getpid(), "shortcut": self.shortcut.registered, "latched": self.latch_path.exists()},
        )
        shutdown = threading.Event()

        def serve_conn(conn: socket.socket) -> None:
            with conn:
                raw = b""
                while not raw.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    raw += chunk
                if not raw:
                    return
                request = {}
                try:
                    request = json.loads(raw.decode("utf-8"))
                    reply = self.handle(request)
                except Exception as exc:  # noqa: BLE001
                    reply = {"ok": False, "error": str(exc)}
                try:
                    conn.sendall((json.dumps(reply) + "\n").encode("utf-8"))
                except OSError:
                    pass
                if request.get("op") == "shutdown":
                    shutdown.set()

        try:
            while not shutdown.is_set():
                try:
                    conn, _ = server.accept()
                except socket.timeout:
                    self.reap_exited_actor()
                    continue
                threading.Thread(target=serve_conn, args=(conn,), daemon=True).start()
        finally:
            self.shortcut.stop()
            server.close()
            if self.sock_path.exists():
                self.sock_path.unlink()
        return 0


def main() -> int:
    return Watchdog().serve()


if __name__ == "__main__":
    raise SystemExit(main())

"""Desktop-control session manager.

Observation uses computer-use-mcp. Input uses the persistent Jarvis portal
session and the independent watchdog. A restore token never arms input by itself.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from desktop_a11y import find_named, focus_window, invoke_named
from desktop_a11y import active_window as atspi_active_window
from desktop_a11y import list_windows as atspi_list_windows
from desktop_kwin import activate_window as kwin_activate
from desktop_kwin import active_window as kwin_active_window
from desktop_kwin import list_windows as kwin_list_windows
from desktop_mcp import DesktopMcpClient, DesktopMcpError
from desktop_runtime import LOGS, RUN, STATE, desktop_python, ensure_dirs, read_json, send_request, stop_latched
from desktop_token import portal_grant_status
from desktop_token import present as token_present

ROOT = Path(__file__).resolve().parent
WATCHDOG = ROOT / "desktop_watchdog.py"

_EXPLICIT = (
    "desktop",
    "bildschirm",
    "monitor",
    "monitore",
    "anzeige",
    "fenster",
    "kwrite",
    "browser",
    "öffne",
    "oeffne",
    "klick",
    "tippe",
    "schreib",
    "scroll",
    "screenshot",
    "maus",
    "tastatur",
    "anwendung",
    "programm",
    "aktiviert",
    "aktiviere",
    "aktivieren",
    "steuerung",
    "starte",
    "starten",
    "finde",
    "finden",
    "installiert",
    "verfügbar",
    "verfuegbar",
    "projekt",
    "pdf",
    "suche",
    "suchen",
    "ordner",
    "datei",
    "dokument",
    "einstellung",
    "website",
    "wechsel",
)

_CONFIRM_WORDS = ("bestätige", "bestaetige", "ja, ", "ja.", "mach das", "führen aus", "fuehren aus", "confirmed")
_DANGEROUS = (
    "lösch",
    "loesch",
    "delete",
    "überschreib",
    "ueberschreib",
    "overwrite",
    "senden",
    "send",
    "email",
    "e-mail",
    "kauf",
    "zahl",
    "passwort",
    "password",
    "veröffentlich",
    "veroeffentlich",
    "publish",
    "sudo",
)


def list_windows(limit: int = 40) -> list[dict[str, Any]]:
    try:
        windows = kwin_list_windows(limit)
        if windows:
            return windows
    except Exception:
        pass
    return atspi_list_windows(limit)


def active_window() -> dict[str, Any] | None:
    try:
        window = kwin_active_window()
        if window:
            return window
    except Exception:
        pass
    return atspi_active_window()


class DesktopSession:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.mcp = DesktopMcpClient()
        self.watchdog_proc: subprocess.Popen[str] | None = None
        self.input_armed = False
        self.last_observation = ""
        self.active: dict[str, Any] | None = None
        self.turn_seq = 0
        self.stop_turn_seq = 0
        self.turn_started_at = 0.0
        self.user_prompt = ""
        self.bound_turn: Any = None
        self.last_vision: dict[str, Any] | None = None
        self._vision_image: bytes | None = None
        self.cancel_seq = 0
        self.turn_cancel_seq = 0
        self.cancelled_turn: Any = None
        self._action_busy = False

    def begin_turn(self, prompt: str) -> None:
        self.turn_seq += 1
        self.turn_started_at = time.time()
        self.user_prompt = prompt or ""
        self.turn_cancel_seq = self.cancel_seq
        # Keep a visual proposal for one confirmation turn. The click gate
        # still rejects it when the current screenshot no longer matches.
        if self.last_vision is not None:
            age = int(self.last_vision.get("turn_age") or 0) + 1
            if age > 1:
                self.last_vision = None
                self._vision_image = None
            else:
                self.last_vision["turn_age"] = age
        if stop_latched():
            self.input_armed = False

    def _interrupted(self) -> bool:
        return self.cancel_seq != self.turn_cancel_seq

    def request_interrupt(self) -> None:
        """Drop queued desktop work immediately and release input if a task is active."""
        self.cancel_seq += 1
        self.cancelled_turn = self.bound_turn
        busy = self.input_armed or self._action_busy
        self.input_armed = False
        if not busy:
            return

        def _stop() -> None:
            try:
                self.stop_input("user_interrupt")
            except Exception:
                pass

        threading.Thread(target=_stop, name="jarvis-desktop-interrupt", daemon=True).start()

    def _cancelled_result(self) -> dict[str, Any]:
        return {"ok": False, "cancelled": True, "error": "Abgebrochen."}

    def _stop_blocks_this_turn(self) -> bool:
        if not stop_latched():
            return False
        try:
            from desktop_runtime import latch_path

            latched_at = latch_path().stat().st_mtime
        except OSError:
            return True
        # A stop during the current user turn cannot be bypassed by retry or reconnect.
        return latched_at >= self.turn_started_at

    def explicit_request(self, prompt: str | None = None) -> bool:
        text = (prompt if prompt is not None else self.user_prompt).lower()
        return any(token in text for token in _EXPLICIT)

    def user_confirmed(self) -> bool:
        text = self.user_prompt.lower()
        return any(token in text for token in _CONFIRM_WORDS)

    def dangerous(self, *parts: str) -> bool:
        blob = " ".join(parts).lower()
        return any(token in blob for token in _DANGEROUS)

    def ensure_watchdog(self) -> None:
        ensure_dirs()
        sock = RUN / "watchdog.sock"
        if sock.exists():
            try:
                send_request(sock, {"op": "status"}, timeout=1.5)
                return
            except Exception:
                pass
        self._watchdog_log = open(LOGS / "watchdog_stdout.txt", "a", encoding="utf-8")
        self.watchdog_proc = subprocess.Popen(
            [desktop_python(), str(WATCHDOG)],
            stdout=self._watchdog_log,
            stderr=self._watchdog_log,
            cwd=str(ROOT),
        )
        deadline = time.time() + 5
        while time.time() < deadline:
            if sock.exists():
                try:
                    send_request(sock, {"op": "status"}, timeout=1.5)
                    return
                except Exception:
                    pass
            if self.watchdog_proc.poll() is not None:
                raise RuntimeError("Notfall-Stopp-Watchdog konnte nicht starten.")
            time.sleep(0.05)
        raise RuntimeError("Notfall-Stopp-Watchdog antwortet nicht.")

    def ensure_mcp(self) -> None:
        if not self.mcp.running:
            self.mcp.start(LOGS)
            (RUN / "mcp.pid").write_text(str(self.mcp.process.pid), encoding="utf-8")

    def status(self) -> dict[str, Any]:
        watchdog = {}
        if (RUN / "watchdog.sock").exists():
            try:
                watchdog = send_request(RUN / "watchdog.sock", {"op": "status"}, timeout=2)
            except Exception as exc:  # noqa: BLE001
                watchdog = {"ok": False, "error": str(exc)}
        try:
            windows = list_windows()
            active = active_window()
        except Exception as exc:  # noqa: BLE001
            windows = []
            active = {"error": str(exc)}
        self.active = active if isinstance(active, dict) else None
        grant = portal_grant_status()
        monitors = _public_monitors(_list_monitors())
        return {
            "ok": True,
            "input_armed": self.input_armed and not stop_latched() and bool(grant.get("granted")),
            "stop_latched": stop_latched(),
            "token_present": token_present(),
            "portal_grant": grant.get("permission"),
            "portal_granted": bool(grant.get("granted")),
            "portal_grant_readable": bool(grant.get("readable")),
            "monitors": monitors,
            "mcp_running": self.mcp.running,
            "watchdog": watchdog.get("watchdog") if isinstance(watchdog, dict) else {},
            "active_window": None if not isinstance(active, dict) else {"title": active.get("title"), "app": active.get("app")},
            "windows": [str(window.get("title") or "") for window in windows if window.get("title")][:20],
            "visual_limitation": (
                "KWin und AT-SPI bleiben der bevorzugte Beobachtungsweg. "
                "Reicht das nicht, liest desktop_vision den Screenshot eines Monitors oder beider Monitore."
            ),
        }

    def inspect(self, mode: str, query: str = "", screenshot: bool = False, monitor: str = "") -> dict[str, Any]:
        if not self.explicit_request():
            return {"ok": False, "error": "Desktop-Beobachtung braucht eine ausdrückliche Nutzeranfrage."}
        if mode == "monitors":
            monitors = _public_monitors(_list_monitors())
            if not monitors:
                return {"ok": False, "error": "Keine Monitore gefunden.", "monitors": []}
            bericht = "Monitore: " + "; ".join(
                f"{item['name']} {item['width']}x{item['height']} bei {item['x']},{item['y']}" for item in monitors
            )
            return {"ok": True, "monitors": monitors, "bericht": bericht, "input_armed": False}
        try:
            self.ensure_mcp()
        except DesktopMcpError as exc:
            return {"ok": False, "error": str(exc)}
        if mode == "status":
            status = self.status()
            try:
                from system_awareness import desktop_snapshot

                snap = desktop_snapshot()
                status["active_window"] = snap.get("active_window")
                status["open_windows"] = snap.get("open_windows")
                status["running"] = snap.get("running")
                status["observed_at"] = snap.get("observed_at")
            except Exception as exc:  # noqa: BLE001
                status["snapshot_error"] = str(exc)
            return status
        if mode == "windows":
            result = self.mcp.call("list_desktop", {"scope": "windows", "desktop": "foreground", "limit": 40})
            self.last_observation = result.get("text") or ""
            windows = list_windows()
            compact = [str(window.get("title") or "") for window in windows if window.get("title")]
            if not compact:
                compact = _compact_windows(result.get("text") or "")
            active = active_window()
            active_title = None if not active else active.get("title")
            bericht = "Offene Fenster: " + "; ".join(compact[:20]) + ". "
            bericht += f"Aktives Fenster: {active_title}." if active_title else "Aktives Fenster: nicht ermittelt."
            return {
                "ok": bool(windows or result.get("ok")),
                "open_windows": compact[:20],
                "active_window": None if not active else {"title": active.get("title"), "app": active.get("app")},
                "bericht": bericht,
                "input_armed": False,
                "note": "Das sind die gerade offenen Fenster, nicht die Liste installierter Programme.",
            }
        if mode == "applications":
            from system_awareness import default_application, find_applications, refresh_applications

            refresh_applications()
            from system_awareness import search_terms

            asked = " ".join((query or self.user_prompt or "").split())
            specific = bool(search_terms(asked))
            hits = find_applications(asked, limit=30 if specific else 40)
            if "pdf" in asked.lower():
                default = default_application("application/pdf")
            else:
                default = None
            if specific and not hits:
                listing = find_applications("", limit=40)
                bericht = f"Keine installierte Anwendung für {asked!r} gefunden."
                if default:
                    bericht += f" PDF-Standard: {default.get('name')}."
                return {
                    "ok": True,
                    "applications": listing,
                    "missing": asked,
                    "default_pdf": default,
                    "bericht": bericht + " Installiert: " + "; ".join(item["name"] for item in listing[:20]),
                }
            bericht = "Installiert: " + "; ".join(item["name"] for item in hits[:20])
            if default:
                bericht += f". PDF-Standard: {default.get('name')}."
            return {
                "ok": True,
                "applications": hits,
                "default_pdf": default,
                "bericht": bericht,
            }
        if mode == "resources":
            from system_awareness import find_files

            hits = find_files(query, limit=8)
            if not hits:
                hits = find_resources(query)
            if not hits:
                return {
                    "ok": False,
                    "error": f"Keine passende Datei oder keinen Ordner für {query!r} gefunden.",
                    "resources": [],
                }
            return {
                "ok": True,
                "resources": hits,
                "bericht": "Gefunden: " + "; ".join(item["path"] for item in hits[:5]),
            }
        if mode == "window" and any(word in (query or "").lower() for word in ("aktiv", "active", "fokus", "vordergrund")):
            return self.inspect("windows")
        if mode == "window":
            target = self._resolve_target(query)
            if target is None:
                return {
                    "ok": False,
                    "error": "Kein passendes Fenster gefunden.",
                    "windows": [str(window.get("title") or "") for window in list_windows() if window.get("title")][:20],
                }
            view = "both" if screenshot else "accessibility"
            result = self.mcp.call(
                "observe",
                {
                    "target": target,
                    "view": view,
                    "accessibility": {"scope": "interactive", "limits": {"max_nodes": 180, "text_limit": 200}},
                },
                timeout_s=60,
            )
            self.last_observation = result.get("text") or ""
            self.active = {"target": target, "query": query}
            return {
                "ok": result.get("ok"),
                "target": target,
                "observation": _clip(result.get("text") or "", 1400),
                "screenshot": result.get("screenshot_meta") or {"screenshot": False},
                "visual_limitation": (
                    "Der Screenshot bleibt intern. Für Bildinhalt desktop_vision nutzen, "
                    "wenn KWin und AT-SPI nicht reichen."
                    if screenshot
                    else None
                ),
            }
        return {"ok": False, "error": f"Unbekannter inspect-Modus: {mode}"}

    def start_input(self) -> dict[str, Any]:
        if not self.explicit_request():
            return {"ok": False, "error": "Desktop-Eingabe braucht eine ausdrückliche Nutzeranfrage."}
        if self._stop_blocks_this_turn():
            self.input_armed = False
            return {
                "ok": False,
                "error": "Notfall-Stopp ist aktiv. Desktop-Eingabe bleibt gesperrt, bis eine neue ausdrückliche Aktivierung erfolgt.",
            }
        grant = portal_grant_status()
        if not grant.get("readable"):
            self.input_armed = False
            return {
                "ok": False,
                "error": "Die RemoteDesktop-Berechtigung konnte nicht geprüft werden. Desktop-Eingabe bleibt gesperrt.",
            }
        self.ensure_watchdog()
        try:
            watch = send_request(RUN / "watchdog.sock", {"op": "status"}, timeout=3)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"Desktop-Watchdog ist nicht erreichbar: {exc}"}
        watchdog = watch.get("watchdog") if isinstance(watch, dict) else {}
        if not isinstance(watchdog, dict) or not watchdog.get("shortcut_registered"):
            self.input_armed = False
            return {
                "ok": False,
                "error": "Notfall-Stopp Meta+Shift+F12 ist nicht registriert. Desktop-Eingabe bleibt gesperrt.",
            }
        reused = self._reuse_authorized_input()
        if reused is not None:
            return reused
        auth = send_request(
            RUN / "watchdog.sock",
            {"op": "authorize", "stop_epoch": int(watchdog.get("stop_epoch") or 0)},
            timeout=5,
        )
        if not auth.get("ok"):
            return {"ok": False, "error": _german_error(auth.get("error"))}
        if stop_latched() or self._interrupted():
            self.input_armed = False
            return {"ok": False, "error": "Desktop-Sitzung wurde während der Aktivierung gestoppt."}
        started = send_request(RUN / "watchdog.sock", {"op": "start_actor"}, timeout=8)
        if not started.get("ok"):
            return {"ok": False, "error": _german_error(started.get("error"))}
        deadline = time.time() + 25
        last = {}
        while time.time() < deadline:
            if stop_latched() or self._interrupted():
                self.input_armed = False
                return {"ok": False, "cancelled": self._interrupted(), "error": "Desktop-Sitzung wurde während der Aktivierung gestoppt."}
            last = send_request(RUN / "watchdog.sock", {"op": "status_actor"}, timeout=3)
            session = (last.get("session") or {}) if isinstance(last, dict) else {}
            if session.get("phase") == "eis_ready":
                ready_grant = portal_grant_status()
                if not ready_grant.get("granted"):
                    continue
                self.input_armed = True
                return {
                    "ok": True,
                    "phase": "eis_ready",
                    "restore_attempted": ((session.get("persist") or {}).get("restore_attempted")),
                    "regions": session.get("regions") or [],
                    "portal_granted": True,
                    "message": "Desktop-Eingabe ist aktiv. Notfall-Stopp: Meta+Shift+F12.",
                }
            if session.get("phase") in {"denied", "closed"}:
                return {"ok": False, "error": session.get("error") or "Portal-Sitzung wurde nicht gestartet."}
            time.sleep(0.2)
        return {"ok": False, "error": "Desktop-Eingabe wurde nicht rechtzeitig bereit.", "last": _public_session(last)}

    def _reuse_authorized_input(self) -> dict[str, Any] | None:
        """Keep an already authorized live session. Re-authorize only when none is active."""
        if stop_latched():
            return None
        grant = portal_grant_status()
        if not grant.get("granted"):
            return None
        try:
            status = send_request(RUN / "watchdog.sock", {"op": "status"}, timeout=2)
        except Exception:
            return None
        watchdog = status.get("watchdog") if isinstance(status, dict) else {}
        session = status.get("session") if isinstance(status, dict) else {}
        if not isinstance(watchdog, dict) or not isinstance(session, dict):
            return None
        if status.get("latched") or watchdog.get("stopped") or not watchdog.get("authorized"):
            return None
        if not watchdog.get("actor_alive") or session.get("phase") != "eis_ready":
            return None
        self.input_armed = True
        return {
            "ok": True,
            "phase": "eis_ready",
            "reused": True,
            "regions": session.get("regions") or [],
            "message": "Desktop-Eingabe ist aktiv. Notfall-Stopp: Meta+Shift+F12.",
        }

    def _named_click_blocked(self) -> dict[str, Any] | None:
        """AT-SPI clicks activate controls. They still need the desktop grant."""
        grant = portal_grant_status()
        if not grant.get("readable"):
            return {
                "ok": False,
                "error": "Die RemoteDesktop-Berechtigung konnte nicht geprüft werden. Desktop-Eingabe bleibt gesperrt.",
            }
        if not grant.get("granted"):
            return {
                "ok": False,
                "error": "Die RemoteDesktop-Freigabe fehlt oder wurde widerrufen. Neue Desktop-Eingabe braucht eine erneute Freigabe.",
            }
        return None

    def _revoke_blocks_input(self) -> dict[str, Any] | None:
        grant = portal_grant_status()
        if grant.get("granted"):
            return None
        self.input_armed = False
        if grant.get("readable"):
            try:
                self.stop_input("grant_revoked")
            except Exception:
                pass
            error = (
                "Die RemoteDesktop-Freigabe fehlt oder wurde widerrufen. "
                "Neue Desktop-Eingabe braucht eine erneute Freigabe."
            )
        else:
            error = "Die RemoteDesktop-Berechtigung konnte nicht geprüft werden. Keine weitere Eingabe."
        return {"ok": False, "error": error, "portal_grant": grant.get("permission")}

    def stop_input(self, reason: str = "user_stop") -> dict[str, Any]:
        self.input_armed = False
        self.stop_turn_seq = self.turn_seq
        if (RUN / "watchdog.sock").exists():
            try:
                result = send_request(RUN / "watchdog.sock", {"op": "stop", "reason": reason}, timeout=5)
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "error": str(exc)}
        else:
            result = {"ok": True, "already_stopped": True}
        try:
            self.mcp.stop()
        except Exception:
            pass
        return {"ok": bool(result.get("ok", True)), "stopped": True, "reason": reason}

    def control(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        action = (action or "").strip().lower()
        if action == "stop":
            return self.stop_input("user_stop")
        if action == "start":
            return self.start_input()
        if self._interrupted():
            return self._cancelled_result()
        if not self.explicit_request():
            return {"ok": False, "error": "Desktop-Aktion braucht eine ausdrückliche Nutzeranfrage."}
        target_text = " ".join(str(args.get(key) or "") for key in ("target", "text", "keys", "name"))
        if self.dangerous(action, target_text) and not (args.get("confirm") and self.user_confirmed()):
            return {
                "ok": False,
                "needs_confirmation": True,
                "error": "Diese Aktion kann erhebliche Folgen haben. Bitte ausdrücklich bestätigen.",
            }
        if action in {"launch", "open", "activate"} or (action == "click" and args.get("name")):
            if self._stop_blocks_this_turn():
                return {
                    "ok": False,
                    "error": "Notfall-Stopp ist aktiv. Desktop-Aktionen bleiben gesperrt, bis eine neue ausdrückliche Aktivierung erfolgt.",
                }
        if action == "launch":
            return self._run_action(lambda: self._launch(str(args.get("name") or args.get("target") or "")))
        if action == "open":
            return self._run_action(
                lambda: self._open(str(args.get("path") or args.get("target") or args.get("name") or ""))
            )
        if action == "activate":
            return self._run_action(lambda: self._activate(str(args.get("target") or args.get("name") or "")))
        if action == "click" and args.get("name"):
            blocked = self._named_click_blocked()
            if blocked is not None:
                return blocked
            return self._run_action(lambda: self._semantic_click(str(args.get("name"))))
        if action in {"click", "move", "scroll", "type", "key"}:
            return self._run_action(lambda: self._input_action(action, args))
        return {"ok": False, "error": f"Unbekannte Desktop-Aktion: {action}"}

    def _run_action(self, fn: Any) -> dict[str, Any]:
        self._action_busy = True
        try:
            if self._interrupted():
                return self._cancelled_result()
            result = fn()
            if self._interrupted():
                return self._cancelled_result()
            return result
        except DesktopMcpError as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            self._action_busy = False

    def _launch(self, name: str) -> dict[str, Any]:
        if not name:
            return {"ok": False, "error": "Anwendungsname fehlt."}
        self.ensure_mcp()
        desktop_id = _desktop_id(name)
        if not desktop_id:
            listed = self.mcp.call("list_desktop", {"scope": "applications", "limit": 200})
            desktop_id = _match_desktop_id(name, listed.get("text") or "")
        if not desktop_id:
            return {"ok": False, "error": f"Keine installierte Anwendung für {name!r} gefunden."}
        before = {(window.get("title"), window.get("app")) for window in list_windows()}
        launched = self.mcp.call("launch_application", {"desktop_id": desktop_id, "desktop": "foreground"})
        matched = _wait_for_windows(before, _launch_needles(name, desktop_id), self._interrupted)
        if self._interrupted():
            return self._cancelled_result()
        verified = bool(launched.get("ok")) and bool(matched)
        return {
            "ok": verified,
            "verified": verified,
            "desktop_id": desktop_id,
            "launch": _clip(launched.get("text") or ""),
            "verified_windows": matched[:8],
            "error": None if verified else "Start wurde angefordert, aber kein passendes Fenster wurde bestätigt.",
        }

    def _open(self, target: str) -> dict[str, Any]:
        target = (target or "").strip()
        if not target:
            return {"ok": False, "error": "Ziel fehlt."}
        if target.startswith(("http://", "https://")):
            from url_safety import validate_public_http_url

            checked = validate_public_http_url(target)
            if not checked.ok:
                return {"ok": False, "error": checked.error or "URL ist nicht erlaubt."}
            return self._xdg_open(checked.url, needles=_browser_needles())
        path = resolve_resource(target)
        if path is None:
            launched = self._launch(target)
            if launched.get("ok") or "Keine installierte Anwendung" not in str(launched.get("error") or ""):
                return launched
            return {"ok": False, "error": f"{target!r} wurde weder als Datei, Ordner noch als Anwendung gefunden."}
        if not _path_allowed(path):
            return {"ok": False, "error": "Dieser Pfad darf nicht geöffnet werden."}
        return self._xdg_open(str(path), needles=[path.name, path.stem])

    def _xdg_open(self, target: str, *, needles: list[str]) -> dict[str, Any]:
        opener = shutil.which("xdg-open")
        if not opener:
            return {"ok": False, "error": "xdg-open ist nicht verfügbar."}
        before_windows = list_windows()
        before = {(window.get("title"), window.get("app")) for window in before_windows}
        before_active = active_window() or {}
        try:
            subprocess.Popen(
                [opener, target],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as exc:
            return {"ok": False, "error": f"Öffnen fehlgeschlagen: {exc}"}
        matched = _wait_for_windows(before, needles, self._interrupted)
        if self._interrupted():
            return self._cancelled_result()
        active = active_window() or {}
        active_changed = (active.get("title"), active.get("app")) != (
            before_active.get("title"),
            before_active.get("app"),
        )
        titles = " ".join(
            str(window.get("title") or "")
            for window in ([active] if active else []) + list(matched)
        ).lower()
        failed_window = any(word in titles for word in ("fehler", "error", "konnte nicht"))
        verified = (bool(matched) or active_changed) and not failed_window
        return {
            "ok": verified,
            "verified": verified,
            "opened": target,
            "verified_windows": matched[:8],
            "active_window": {"title": active.get("title"), "app": active.get("app")} if active else None,
            "error": None if verified else (
                "Öffnen wurde angefordert, aber das Fenster meldet einen Fehler."
                if failed_window
                else "Öffnen wurde angefordert, aber kein passendes Fenster wurde bestätigt."
            ),
        }

    def _semantic_click(self, name: str) -> dict[str, Any]:
        before = find_named(name)
        result = invoke_named(name)
        time.sleep(0.3)
        if self._interrupted():
            return self._cancelled_result()
        after = find_named(name)
        active = active_window()
        verified = bool(result.get("ok")) and bool(after or active)
        result["before"] = before
        result["after"] = after
        result["active_window"] = active
        result["verified"] = verified
        result["ok"] = verified
        if not verified:
            result["error"] = result.get("error") or "Element wurde nicht bestätigt aktiviert."
        return result

    def _activate(self, query: str) -> dict[str, Any]:
        prompt = self.user_prompt.lower()
        titled = [
            str(window.get("title") or "")
            for window in list_windows()
            if window.get("title") and str(window.get("title")).lower() in prompt
        ]
        # A window title mentioned elsewhere in the prompt must not replace the requested app.
        if len(titled) == 1 and (not query or query.lower() in titled[0].lower()):
            query = titled[0]
        if not query:
            return {"ok": False, "error": "Fenstername fehlt."}
        before = active_window()
        try:
            activated = kwin_activate(query)
        except Exception as exc:  # noqa: BLE001
            activated = {"ok": False, "error": str(exc)}
        if activated.get("ok") or activated.get("needs_clarification"):
            activated["before"] = before
            if activated.get("ok") and isinstance(activated.get("active_window"), dict):
                activated["bericht"] = f"Aktives Fenster: {activated['active_window'].get('title')}."
            return activated
        focused = focus_window(query)
        time.sleep(0.25)
        if self._interrupted():
            return self._cancelled_result()
        after = active_window()
        blob = ""
        if isinstance(after, dict):
            blob = f"{after.get('app') or ''} {after.get('title') or ''}".lower()
        verified = bool(focused.get("ok")) and query.lower() in blob
        if verified:
            return {
                "ok": True,
                "verified": True,
                "before": before,
                "focus": focused,
                "active_window": after,
            }
        if not verified:
            # MCP activate is a second path when AT-SPI focus did not become the active window.
            try:
                self.ensure_mcp()
                target = self._resolve_target(query)
                if target is not None:
                    activated = self.mcp.call("activate_window", {"target": target, "action": "activate"})
                    time.sleep(0.25)
                    if self._interrupted():
                        return self._cancelled_result()
                    after = active_window()
                    blob = ""
                    if isinstance(after, dict):
                        blob = f"{after.get('app') or ''} {after.get('title') or ''}".lower()
                    verified = bool(activated.get("ok")) and query.lower() in blob
                    focused["mcp"] = _clip(activated.get("text") or "", 400)
            except Exception as exc:  # noqa: BLE001
                focused["mcp_error"] = str(exc)
        return {
            "ok": verified,
            "verified": verified,
            "before": before,
            "focus": focused,
            "active_window": after,
            "error": None if verified else "Fensteraktivierung wurde nicht bestätigt.",
        }

    def _input_action(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        if action in {"click", "move", "scroll"} and (args.get("x") is None or args.get("y") is None):
            return {"ok": False, "error": "Für diese Aktion fehlen Bildschirmkoordinaten x und y."}
        if action == "click" and self.last_vision is None:
            return {
                "ok": False,
                "error": "Ein Koordinatenklick braucht zuerst desktop_vision. Es wird nicht geklickt.",
            }
        if action in {"click", "move", "scroll"} and self.last_vision is not None:
            blocked = self._vision_click_guard(float(args["x"]), float(args["y"]), action)
            if blocked is not None:
                return blocked
        if action == "type" and not str(args.get("text") or ""):
            return {"ok": False, "error": "Für die Texteingabe fehlt der Text."}
        if action == "key" and not str(args.get("keys") or ""):
            return {"ok": False, "error": "Für die Tastenkombination fehlt keys."}
        if self._stop_blocks_this_turn():
            self.input_armed = False
            return {
                "ok": False,
                "error": "Notfall-Stopp ist aktiv. Desktop-Eingabe bleibt gesperrt, bis eine neue ausdrückliche Aktivierung erfolgt.",
            }
        if stop_latched() or not self.input_armed:
            started = self.start_input()
            if not started.get("ok"):
                return started
        if self._interrupted():
            return self._cancelled_result()
        if stop_latched():
            return {"ok": False, "error": "Notfall-Stopp ist aktiv. Keine weitere Eingabe."}
        blocked = self._revoke_blocks_input()
        if blocked is not None:
            return blocked
        payload: dict[str, Any]
        if action == "click":
            payload = {"op": "move_click", "x": float(args["x"]), "y": float(args["y"])}
        elif action == "move":
            payload = {"op": "move", "x": float(args["x"]), "y": float(args["y"])}
        elif action == "scroll":
            payload = {
                "op": "scroll",
                "x": float(args["x"]),
                "y": float(args["y"]),
                "direction": str(args.get("direction") or "down"),
                "steps": int(args.get("steps") or 1),
            }
        elif action == "type":
            payload = {"op": "type_text", "text": str(args.get("text") or "")}
        else:
            payload = {"op": "key", "keys": str(args.get("keys") or "")}
        try:
            result = send_request(RUN / "watchdog.sock", payload, timeout=45)
        except Exception as exc:  # noqa: BLE001
            self.input_armed = False
            return {"ok": False, "error": _german_error(exc), "stopped": stop_latched()}
        if not result.get("ok"):
            blocked = self._revoke_blocks_input()
            if blocked is not None:
                return blocked
            self.input_armed = not stop_latched() and self.input_armed
            if result.get("error") == "actor_not_running" and not stop_latched():
                self.input_armed = False
            return {"ok": False, "error": _german_error(result.get("error")), "stopped": stop_latched()}
        blocked = self._revoke_blocks_input()
        if blocked is not None:
            return blocked
        verification = self._verify_after_input(action, args, result)
        verified = bool(verification.get("ok"))
        return {
            "ok": verified,
            "sent": True,
            "action": action,
            "result": result,
            "verification": verification,
            "verified": verified,
            "error": None if verified else "Aktion wurde gesendet, das Ergebnis aber nicht bestätigt.",
        }

    def _verify_after_input(self, action: str, args: dict[str, Any], result: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            if action == "move":
                reported = result or {}
                same = (
                    reported.get("x") is not None
                    and reported.get("y") is not None
                    and abs(float(reported["x"]) - float(args["x"])) < 0.51
                    and abs(float(reported["y"]) - float(args["y"])) < 0.51
                )
                return {"ok": same, "x": reported.get("x"), "y": reported.get("y")}
            active = active_window()
            observation = ""
            observed_ok = False
            if not self.mcp.running:
                self.ensure_mcp()
            target = None
            if self.active and self.active.get("target"):
                target = self.active["target"]
            elif isinstance(active, dict):
                query = str(active.get("title") or active.get("app") or "")
                target = self._resolve_target(query) if query else None
            if target is not None:
                observed = self.mcp.call(
                    "observe",
                    {"target": target, "view": "accessibility", "accessibility": {"scope": "interactive"}},
                    timeout_s=30,
                )
                observed_ok = bool(observed.get("ok"))
                observation = _clip(observed.get("text") or "", 1200)
                self.active = {"target": target}
            text = str(args.get("text") or "")
            title = str((active or {}).get("title") or "")
            seen = bool(text) and (text in observation or text in title)
            if action == "type":
                ok = seen
            else:
                ok = observed_ok or active is not None
            return {
                "ok": ok,
                "active_window": active,
                "typed_text_seen": seen if action == "type" else None,
                "observation": observation,
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}

    def capture_for_vision(self, query: str = "", monitor: str = "") -> dict[str, Any]:
        """Capture one local monitor screenshot for Vision.

        Image bytes stay in memory and are not returned to the text model.
        MCP is used only for accessibility text. A new portal screenshot grant
        is not requested. Each call takes a fresh desktop capture.
        """
        if not self.explicit_request():
            return {"ok": False, "error": "Desktop-Beobachtung braucht eine ausdrückliche Nutzeranfrage."}
        active = _window_with_geometry(active_window())
        target = self._resolve_vision_target(query, active)
        observation = self._vision_hints(target)
        try:
            desktop = _capture_desktop_png()
            monitors = _list_monitors()
            cropped = _crop_requested_monitor(desktop, monitors, active, monitor)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"Screenshot wurde nicht erfasst: {exc}"}
        self.last_observation = observation
        if target is not None:
            self.active = {"target": target, "query": query}
        return {
            "ok": True,
            "captured_at": time.time(),
            "image": cropped["image"],
            "mime": "image/png",
            "observation": observation,
            "target": target,
            "active_window": active,
            "origin_x": cropped["origin_x"],
            "origin_y": cropped["origin_y"],
            "monitor_name": cropped["monitor_name"],
            "survey": bool(cropped.get("survey")),
            "monitors": _public_monitors(monitors),
            "capture_width": cropped["width"],
            "capture_height": cropped["height"],
            "windows": [
                {
                    "title": window.get("title"),
                    "app": window.get("app"),
                    "x": window.get("x"),
                    "y": window.get("y"),
                    "width": window.get("width"),
                    "height": window.get("height"),
                }
                for window in list_windows()
            ],
        }

    def _resolve_vision_target(self, query: str, active: dict[str, Any] | None) -> dict[str, str] | None:
        """Resolve an MCP window for hints. An unmatched query falls back to the active window."""
        try:
            self.ensure_mcp()
        except Exception:
            return None
        candidates = [query]
        if isinstance(active, dict):
            candidates.extend([str(active.get("title") or ""), str(active.get("app") or "")])
        candidates.append("")
        seen: set[str] = set()
        for candidate in candidates:
            key = candidate.strip()
            if key in seen:
                continue
            seen.add(key)
            try:
                target = self._resolve_target(key)
            except Exception:
                return None
            if target is not None:
                return target
        return None

    def _vision_hints(self, target: dict[str, str] | None) -> str:
        if target is None:
            return ""
        try:
            observed = self.mcp.call(
                "observe",
                {
                    "target": target,
                    "view": "accessibility",
                    "accessibility": {"scope": "interactive", "limits": {"max_nodes": 180, "text_limit": 200}},
                },
                timeout_s=20,
            )
        except Exception:
            return ""
        return str(observed.get("text") or "")

    def remember_vision(self, result: dict[str, Any], image: bytes | None = None) -> None:
        stored = dict(result)
        stored["turn_age"] = 0
        stored.pop("click_safe", None)
        self.last_vision = stored
        self._vision_image = image

    def _vision_click_guard(self, x: float, y: float, action: str) -> dict[str, Any] | None:
        vision = self.last_vision or {}
        if vision.get("survey") or vision.get("click_blocked"):
            if action == "click":
                return {
                    "ok": False,
                    "error": "Die Übersicht beider Monitore autorisiert keinen Klick. Es wird nicht geklickt.",
                }
        if action != "click":
            space = vision.get("coordinate_space") or {}
            monitor = space.get("monitor") or {}
            if space.get("reliable") and monitor:
                left = float(monitor.get("x") or 0)
                top = float(monitor.get("y") or 0)
                right = left + float(monitor.get("width") or 0)
                bottom = top + float(monitor.get("height") or 0)
                if not (left <= x <= right and top <= y <= bottom):
                    return {"ok": False, "error": "Koordinate liegt außerhalb des analysierten Monitors."}
            return None
        # Model click_safe and model confidence never authorize a click.
        space = vision.get("coordinate_space") or {}
        if not vision.get("screenshot_id") or not space.get("reliable"):
            return {"ok": False, "error": "Vision-Ziel ist unvollständig oder die Koordinaten sind nicht zuverlässig. Es wird nicht geklickt."}
        try:
            captured_at = float(vision.get("captured_at"))
        except (TypeError, ValueError):
            return {"ok": False, "error": "Vision-Ziel hat keine Aufnahmezeit. Es wird nicht geklickt."}
        age = time.time() - captured_at
        if captured_at <= 0 or age < -5 or age > 1800:
            return {"ok": False, "error": "Der analysierte Screenshot ist veraltet. Es wird nicht geklickt."}
        image = self._vision_image
        if not image:
            return {"ok": False, "error": "Der analysierte Screenshot fehlt. Es wird nicht geklickt."}
        from vision_ground import screenshot_id

        if screenshot_id(image) != str(vision.get("screenshot_id") or ""):
            return {"ok": False, "error": "Die Screenshot-Identität stimmt nicht. Es wird nicht geklickt."}
        source = vision.get("source_image") or {}
        if not source.get("width") or not source.get("height"):
            return {"ok": False, "error": "Vision-Ziel hat keine Screenshot-Größe. Es wird nicht geklickt."}
        space_w = int(space.get("image_width") or 0)
        space_h = int(space.get("image_height") or 0)
        if not space_w or not space_h or space_w != int(source["width"]) or space_h != int(source["height"]):
            return {"ok": False, "error": "Screenshot-Größe und Koordinatenraum stimmen nicht überein. Es wird nicht geklickt."}
        monitor = space.get("monitor") or {}
        if monitor:
            left = float(monitor.get("x") or 0)
            top = float(monitor.get("y") or 0)
            right = left + float(monitor.get("width") or 0)
            bottom = top + float(monitor.get("height") or 0)
            if not (left <= x <= right and top <= y <= bottom):
                return {"ok": False, "error": "Koordinate liegt außerhalb des analysierten Monitors."}
        from vision_coords import point_in_box

        matched: dict[str, Any] | None = None
        for element in vision.get("elements") or []:
            if not isinstance(element, dict):
                continue
            box = ((element.get("box") or {}).get("desktop")) or []
            center = element.get("center") or {}
            if len(box) != 4 or not center:
                continue
            if point_in_box(x, y, box, margin=8) or (
                abs(float(center.get("x", -9999)) - x) <= 12 and abs(float(center.get("y", -9999)) - y) <= 12
            ):
                matched = element
                break
        if matched is None:
            return {"ok": False, "error": "Klickpunkt gehört zu keinem vorgeschlagenen Vision-Ziel. Es wird nicht geklickt."}
        if matched.get("text_uncertain") or not str(matched.get("label") or "").strip():
            return {"ok": False, "error": "Das Vision-Ziel ist unsicher oder unbeschriftet. Es wird nicht geklickt."}
        if not self._prompt_allows_vision_label(str(matched.get("label") or "")):
            return {
                "ok": False,
                "error": "Das angeforderte Element wurde nicht zuverlässig gefunden. Es wird nicht geklickt.",
            }
        stale = self._vision_target_stale(matched)
        if stale:
            return {"ok": False, "error": stale}
        if matched.get("grounded"):
            return None
        if self.user_confirmed():
            return None
        return {
            "ok": False,
            "needs_confirmation": True,
            "error": (
                "Das Ziel ist nur durch Vision vorgeschlagen und nicht unabhängig bestätigt. "
                "Bitte den Klick ausdrücklich bestätigen. Es wurde nicht geklickt."
            ),
        }

    def _prompt_allows_vision_label(self, label: str) -> bool:
        from vision_ground import labels_match, normalize_label

        prompt = normalize_label(self.user_prompt)
        wanted = normalize_label(label)
        if not wanted:
            return False
        if wanted in prompt or labels_match(self.user_prompt, label):
            return True
        # A named button request must match the proposed label. Do not click a neighbor.
        if "button" in prompt or "knopf" in prompt or "schaltflaeche" in prompt or "schaltfläche" in self.user_prompt.casefold():
            return False
        return True

    def _vision_target_stale(self, element: dict[str, Any]) -> str | None:
        vision = self.last_vision or {}
        if vision.get("survey") or vision.get("click_blocked"):
            return "Die Übersicht beider Monitore autorisiert keinen Klick. Es wird nicht geklickt."
        before = self._vision_image
        box = ((element.get("box") or {}).get("image")) or []
        if not before or len(box) != 4:
            return "Der analysierte Screenshot fehlt. Es wird nicht geklickt."
        active = _window_with_geometry(active_window())
        remembered = vision.get("active_window") or {}
        if isinstance(active, dict) and isinstance(remembered, dict):
            if str(remembered.get("title") or "") and str(active.get("title") or "") != str(remembered.get("title") or ""):
                return "Das aktive Fenster hat sich seit dem Screenshot geändert. Es wird nicht geklickt."
        try:
            desktop = _capture_desktop_png()
            monitors = _list_monitors()
            remembered_monitor = str((vision.get("coordinate_space") or {}).get("monitor_name") or vision.get("monitor_name") or "")
            cropped = _crop_requested_monitor(desktop, monitors, active, remembered_monitor)
        except Exception:
            return "Der aktuelle Screenshot konnte nicht geprüft werden. Es wird nicht geklickt."
        space = vision.get("coordinate_space") or {}
        if int(cropped.get("origin_x") or 0) != int(space.get("origin_x") or 0) or int(cropped.get("origin_y") or 0) != int(space.get("origin_y") or 0):
            return "Der Screenshot-Ursprung hat sich geändert. Es wird nicht geklickt."
        from vision_ground import region_changed

        if region_changed(before, cropped["image"], [int(v) for v in box]):
            return "Der Bildschirm hat sich seit dem Screenshot geändert. Es wird nicht geklickt."
        return None

    def _resolve_target(self, query: str) -> dict[str, str] | None:
        listed = self.mcp.call("list_desktop", {"scope": "windows", "desktop": "foreground", "limit": 50})
        text = listed.get("text") or ""
        chosen = None
        for line in text.splitlines():
            if "window_instance_id=" not in line or "app_instance_id=" not in line:
                continue
            if query and query.lower() not in line.lower():
                continue
            app_id = _field(line, "app_instance_id")
            win_id = _field(line, "window_instance_id")
            if app_id and win_id:
                chosen = {"app_instance_id": app_id, "window_instance_id": win_id}
                if query:
                    break
        return chosen

    def shutdown(self) -> None:
        try:
            self.stop_input("jarvis_shutdown")
        except Exception:
            pass
        if self.watchdog_proc and self.watchdog_proc.poll() is None:
            try:
                send_request(RUN / "watchdog.sock", {"op": "shutdown"}, timeout=3)
            except Exception:
                self.watchdog_proc.terminate()
        self.watchdog_proc = None


_SESSION: DesktopSession | None = None
_SESSION_LOCK = threading.Lock()


def desktop_request(prompt: str) -> bool:
    text = (prompt or "").lower()
    return any(token in text for token in _EXPLICIT)


def get_session() -> DesktopSession:
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            _SESSION = DesktopSession()
        return _SESSION


def shutdown_session() -> None:
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is not None:
            _SESSION.shutdown()
            _SESSION = None


def _compact_windows(text: str) -> list[str]:
    lines = []
    for line in (text or "").splitlines():
        if "window_instance_id=" not in line:
            continue
        title = line.split("|", 1)[0].strip()
        if title:
            lines.append(title[:120])
        if len(lines) >= 20:
            break
    return lines


def _clip(text: str, limit: int = 1400) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[:limit] + "\n[gekürzt]"


def _list_monitors() -> list[dict[str, Any]]:
    try:
        output = subprocess.check_output(["kscreen-doctor", "-o"], text=True, timeout=4)
    except (FileNotFoundError, subprocess.SubprocessError):
        return []
    output = re.sub(r"\x1b\[[0-9;]*m", "", output)
    monitors: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in output.splitlines():
        header = re.match(r"Output:\s+\d+\s+(\S+)", line)
        if header:
            if current and current.get("width"):
                monitors.append(current)
            current = {"name": header.group(1)}
            continue
        if current is None:
            continue
        geo = re.search(r"Geometry:\s+(-?\d+),(-?\d+)\s+(\d+)x(\d+)", line)
        if geo:
            current["x"] = int(geo.group(1))
            current["y"] = int(geo.group(2))
            current["width"] = int(geo.group(3))
            current["height"] = int(geo.group(4))
    if current and current.get("width"):
        monitors.append(current)
    return monitors


def _capture_desktop_png() -> bytes:
    """Capture the current desktop locally. The temporary file is deleted immediately."""
    handle, path = tempfile.mkstemp(prefix="jarvis-vision-", suffix=".png")
    os.close(handle)
    try:
        subprocess.check_call(
            ["spectacle", "-b", "-n", "-f", "-o", path],
            timeout=15,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        data = Path(path).read_bytes()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError("Lokaler Screenshot ist kein PNG.")
    return data


def _png_size(data: bytes) -> tuple[int, int]:
    if len(data) < 24:
        raise RuntimeError("Screenshot-Größe fehlt.")
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    if width <= 0 or height <= 0:
        raise RuntimeError("Screenshot-Größe fehlt.")
    return width, height


def _window_with_geometry(window: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(window, dict):
        return window
    if window.get("width") and window.get("height"):
        return window
    window_id = str(window.get("id") or "")
    title = str(window.get("title") or "")
    for item in list_windows():
        if window_id and str(item.get("id") or "") == window_id:
            merged = dict(window)
            merged.update(item)
            return merged
        if title and str(item.get("title") or "") == title:
            merged = dict(window)
            merged.update(item)
            return merged
    return window


def _monitor_for_window(monitors: list[dict[str, Any]], window: dict[str, Any] | None) -> dict[str, Any] | None:
    if not monitors:
        return None
    if isinstance(window, dict) and window.get("width") and window.get("height"):
        center_x = float(window.get("x") or 0) + float(window.get("width") or 0) / 2
        center_y = float(window.get("y") or 0) + float(window.get("height") or 0) / 2
        for monitor in monitors:
            left = float(monitor.get("x") or 0)
            top = float(monitor.get("y") or 0)
            right = left + float(monitor.get("width") or 0)
            bottom = top + float(monitor.get("height") or 0)
            if left <= center_x < right and top <= center_y < bottom:
                return monitor
    if len(monitors) == 1:
        return monitors[0]
    return None


def _public_monitors(monitors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    public = []
    for monitor in monitors:
        public.append(
            {
                "name": str(monitor.get("name") or ""),
                "x": int(monitor.get("x") or 0),
                "y": int(monitor.get("y") or 0),
                "width": int(monitor.get("width") or 0),
                "height": int(monitor.get("height") or 0),
            }
        )
    return public


def _desktop_geometry(monitors: list[dict[str, Any]]) -> tuple[int, int, int, int]:
    left = min(int(item.get("x") or 0) for item in monitors)
    top = min(int(item.get("y") or 0) for item in monitors)
    right = max(int(item.get("x") or 0) + int(item.get("width") or 0) for item in monitors)
    bottom = max(int(item.get("y") or 0) + int(item.get("height") or 0) for item in monitors)
    return left, top, right - left, bottom - top


def _requested_monitor_name(requested: str, monitors: list[dict[str, Any]]) -> str:
    text = (requested or "").strip()
    lowered = text.lower()
    if not lowered:
        return ""
    if lowered in {"both", "alle", "beide", "beiden"} or "beide" in lowered or "beiden monitor" in lowered:
        return "both"
    for monitor in monitors:
        name = str(monitor.get("name") or "")
        if name and name.lower() == lowered:
            return name
        if name and name.lower() in lowered.split():
            return name
    if lowered in {"dp-2", "dp-3"} or "dp-2" in lowered or "dp-3" in lowered:
        wanted = "DP-2" if "dp-2" in lowered else "DP-3"
        for monitor in monitors:
            if str(monitor.get("name") or "") == wanted:
                return wanted
        raise RuntimeError(f"Monitor {wanted} wurde nicht gefunden.")
    return ""


def _crop_monitor(
    desktop: bytes,
    monitors: list[dict[str, Any]],
    monitor: dict[str, Any],
) -> dict[str, Any]:
    width, height = _png_size(desktop)
    left, top, desk_w, desk_h = _desktop_geometry(monitors)
    mon_w = int(monitor["width"])
    mon_h = int(monitor["height"])
    if width == mon_w and height == mon_h and len(monitors) == 1:
        image = desktop
    elif width == desk_w and height == desk_h:
        crop = {
            "x": int(monitor["x"]) - left,
            "y": int(monitor["y"]) - top,
            "width": mon_w,
            "height": mon_h,
        }
        from desktop_vision import crop_png

        image = crop_png(desktop, crop)
    else:
        raise RuntimeError(
            f"Screenshot {width}x{height} passt nicht zur Desktop-Geometrie {desk_w}x{desk_h}."
        )
    cropped_w, cropped_h = _png_size(image)
    if cropped_w != mon_w or cropped_h != mon_h:
        raise RuntimeError("Monitorausschnitt hat nicht die erwartete Größe.")
    return {
        "image": image,
        "origin_x": int(monitor["x"]),
        "origin_y": int(monitor["y"]),
        "monitor_name": str(monitor.get("name") or ""),
        "width": cropped_w,
        "height": cropped_h,
        "survey": False,
    }


def _crop_active_monitor(
    desktop: bytes,
    monitors: list[dict[str, Any]],
    window: dict[str, Any] | None,
) -> dict[str, Any]:
    monitor = _monitor_for_window(monitors, window)
    if monitor is None:
        raise RuntimeError("Monitor des aktiven Fensters ist nicht eindeutig.")
    return _crop_monitor(desktop, monitors, monitor)


def _crop_requested_monitor(
    desktop: bytes,
    monitors: list[dict[str, Any]],
    window: dict[str, Any] | None,
    requested: str = "",
) -> dict[str, Any]:
    if not monitors:
        raise RuntimeError("Keine Monitore gefunden.")
    wanted = _requested_monitor_name(requested, monitors)
    if wanted == "both":
        width, height = _png_size(desktop)
        left, top, desk_w, desk_h = _desktop_geometry(monitors)
        if width != desk_w or height != desk_h:
            raise RuntimeError(
                f"Screenshot {width}x{height} passt nicht zur Desktop-Geometrie {desk_w}x{desk_h}."
            )
        return {
            "image": desktop,
            "origin_x": left,
            "origin_y": top,
            "monitor_name": "both",
            "width": width,
            "height": height,
            "survey": True,
        }
    if wanted:
        for monitor in monitors:
            if str(monitor.get("name") or "") == wanted:
                return _crop_monitor(desktop, monitors, monitor)
        raise RuntimeError(f"Monitor {wanted} wurde nicht gefunden.")
    return _crop_active_monitor(desktop, monitors, window)


def _field(line: str, key: str) -> str:
    marker = key + "="
    if marker not in line:
        return ""
    rest = line.split(marker, 1)[1]
    return rest.split()[0].strip()


def _application_dirs() -> list[Path]:
    data_home = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    dirs = [data_home / "applications"]
    raw = os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share"
    dirs.extend(Path(item) / "applications" for item in raw.split(":") if item)
    return dirs


def _desktop_entries() -> list[tuple[str, str, str]]:
    entries: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for directory in _application_dirs():
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.desktop")):
            if path.name in seen:
                continue
            seen.add(path.name)
            name = path.stem
            hidden = False
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for line in text.splitlines():
                if line.startswith("Name=") and name == path.stem:
                    name = line.split("=", 1)[1].strip() or name
                elif line.startswith("NoDisplay=") and line.split("=", 1)[1].strip().lower() == "true":
                    hidden = True
                elif line.startswith("Hidden=") and line.split("=", 1)[1].strip().lower() == "true":
                    hidden = True
            if not hidden:
                entries.append((path.name, name, path.stem))
    return entries


def _default_browser_id() -> str:
    candidates = [
        Path.home() / ".config" / "mimeapps.list",
        Path("/usr/share/applications/mimeapps.list"),
    ]
    for path in candidates:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if line.startswith("x-scheme-handler/http=") or line.startswith("x-scheme-handler/https="):
                value = line.split("=", 1)[1].split(";")[0].strip()
                if value.endswith(".desktop"):
                    return value
    for desktop_id, name, stem in _desktop_entries():
        blob = f"{desktop_id} {name} {stem}".lower()
        if "browser" in blob or stem in {"firefox", "chromium", "chrome", "brave"}:
            return desktop_id
    return ""


def _desktop_id(name: str) -> str:
    key = name.strip()
    if not key:
        return ""
    if key.lower() in {"browser", "webbrowser", "standardbrowser"}:
        return _default_browser_id()
    if key.endswith(".desktop"):
        return key
    try:
        from system_awareness import find_applications

        hits = find_applications(key, limit=3)
        if len(hits) == 1:
            return str(hits[0].get("desktop_id") or "")
        exact = [item for item in hits if str(item.get("name") or "").lower() == key.lower()]
        if len(exact) == 1:
            return str(exact[0].get("desktop_id") or "")
    except Exception:
        pass
    needle = key.lower().replace(" ", "")
    best = ""
    best_score = 0
    for desktop_id, label, stem in _desktop_entries():
        hay_id = desktop_id.lower()
        hay_label = label.lower()
        hay_stem = stem.lower()
        aliases = {
            "systemeinstellungen": "systemsettings",
            "einstellungen": "systemsettings",
            "dateimanager": "dolphin",
        }
        alias = aliases.get(needle, "")
        score = 0
        if needle in {hay_label.replace(" ", ""), hay_stem, hay_id.removesuffix(".desktop")} or alias in {hay_stem, hay_id.removesuffix(".desktop")}:
            score = 3
        elif alias and alias in {hay_stem, hay_id.removesuffix(".desktop")}:
            score = 2
        elif key.lower() == hay_label or key.lower() in hay_label.split():
            score = 1
        if score > best_score:
            best = desktop_id
            best_score = score
    return best


def _launch_needles(name: str, desktop_id: str) -> list[str]:
    needles = [name, Path(desktop_id).stem]
    for entry_id, label, stem in _desktop_entries():
        if entry_id == desktop_id:
            needles.extend([label, stem])
            break
    return [item for item in needles if item]


def _browser_needles() -> list[str]:
    desktop_id = _default_browser_id()
    if not desktop_id:
        return ["firefox", "chromium", "chrome", "brave"]
    return _launch_needles(Path(desktop_id).stem, desktop_id)


def _path_allowed(path: Path, *, roots: list[Path] | None = None) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return False
    if any(part in {".ssh", ".gnupg"} for part in resolved.parts):
        return False
    allowed_roots = roots or [Path.home()]
    for root in allowed_roots:
        try:
            base = root.resolve()
        except OSError:
            continue
        if resolved == base or base in resolved.parents:
            return True
    return False


def _resource_roots() -> list[Path]:
    home = Path.home()
    names = ("Dokumente", "Documents", "Downloads", "Desktop", "Schreibtisch", "Bilder", "Pictures")
    roots = [home / name for name in names if (home / name).is_dir()]
    return roots or [home]


def find_resources(query: str, *, roots: list[Path] | None = None, limit: int = 8) -> list[dict[str, Any]]:
    needle = (query or "").strip().lower()
    if not needle:
        return []
    want_pdf = "pdf" in needle
    hits: list[tuple[int, float, Path]] = []
    scanned = 0
    deadline = time.time() + 2.5
    for root in roots or _resource_roots():
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            if time.time() > deadline or scanned > 20000:
                break
            dirnames[:] = [
                name
                for name in dirnames
                if not name.startswith(".") and name not in {"node_modules", "__pycache__", "vendor"}
            ]
            current = Path(dirpath)
            candidates = [current / name for name in filenames]
            if needle in current.name.lower() and current != root:
                candidates.append(current)
            for path in candidates:
                scanned += 1
                label = path.name.lower()
                if want_pdf and path.suffix.lower() != ".pdf":
                    continue
                if not want_pdf and needle not in label:
                    continue
                if not _path_allowed(path, roots=roots or _resource_roots()):
                    continue
                try:
                    mtime = path.stat().st_mtime
                except OSError:
                    continue
                rank = 2 if path.is_dir() and needle in {path.name.lower(), path.stem.lower()} else 1
                if path.is_dir():
                    rank += 1
                hits.append((rank, mtime, path))
    hits.sort(key=lambda item: (item[0], item[1]), reverse=True)
    results = []
    seen: set[str] = set()
    for _rank, mtime, path in hits:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        results.append(
            {
                "path": key,
                "name": path.name,
                "kind": "folder" if path.is_dir() else "file",
                "mtime": int(mtime),
            }
        )
        if len(results) >= limit:
            break
    return results


def resolve_resource(target: str) -> Path | None:
    raw = (target or "").strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    if candidate.exists() and _path_allowed(candidate):
        return candidate.resolve()
    home_candidate = Path.home() / raw
    if home_candidate.exists() and _path_allowed(home_candidate):
        return home_candidate.resolve()
    cleaned = re.sub(
        r"\b(mein|meine|meinen|der|die|das|den|ordner|projektordner|datei|dokument|letzte|letzten)\b",
        " ",
        raw.lower(),
    )
    cleaned = " ".join(cleaned.replace("-", " ").replace("_", " ").split())
    hits: list[dict[str, Any]] = []
    try:
        from system_awareness import find_files

        hits = find_files(raw, limit=8)
    except Exception:
        hits = []
    if not hits:
        hits = find_resources(cleaned or raw, limit=8)
    if "ordner" in raw.lower() or "projekt" in raw.lower() or "folder" in raw.lower():
        folders = [item for item in hits if item.get("kind") in {"folder", "dir"}]
        if folders:
            hits = folders
    if "pdf" in raw.lower():
        pdfs = [item for item in hits if str(item.get("path") or "").lower().endswith(".pdf") or item.get("suffix") == ".pdf"]
        if pdfs:
            hits = pdfs
    if not hits:
        return None
    if len(hits) > 1 and int(hits[0].get("score") or 0) == int(hits[1].get("score") or 0):
        return None
    path = Path(hits[0]["path"])
    return path if path.exists() and _path_allowed(path) else None


def _wait_for_windows(
    before: set[tuple[Any, Any]],
    needles: list[str],
    interrupted: Any,
    timeout_s: float = 4.0,
) -> list[dict[str, Any]]:
    deadline = time.time() + timeout_s
    lowered = [needle.lower() for needle in needles if needle]
    while time.time() < deadline:
        if interrupted():
            return []
        named = []
        for window in list_windows():
            blob = f"{window.get('app') or ''} {window.get('title') or ''}".lower()
            if any(needle in blob for needle in lowered):
                named.append(window)
        if named:
            return named
        time.sleep(0.25)
    return []


def _match_desktop_id(name: str, listing: str) -> str:
    needle = name.strip().lower()
    for line in listing.splitlines():
        if needle and needle in line.lower() and ".desktop" in line:
            for part in line.replace(",", " ").split():
                if part.endswith(".desktop"):
                    return part
    if needle in {"browser", "webbrowser"}:
        for candidate in ("firefox.desktop", "chromium.desktop", "org.mozilla.firefox.desktop"):
            if candidate in listing:
                return candidate
    return ""


def _german_error(error: Any) -> str:
    text = str(error or "unbekannter Fehler")
    mapping = {
        "fresh_authorization_required": "Desktop-Eingabe ist nicht aktiviert.",
        "input_rejected_until_reauthorization": "Eingabe ist nach dem Notfall-Stopp gesperrt.",
        "actor_not_running": "Die Eingabesitzung läuft nicht.",
        "stopped": "Desktop-Steuerung wurde gestoppt.",
        "stop_during_authorization": "Notfall-Stopp während der Aktivierung. Desktop-Eingabe bleibt gesperrt.",
        "stop_before_reauthorization": "Eingabe ist noch aktiv. Zuerst stoppen, dann erneut freigeben.",
    }
    return mapping.get(text, text)


def _public_session(payload: dict[str, Any]) -> dict[str, Any]:
    session = payload.get("session") if isinstance(payload, dict) else {}
    if not isinstance(session, dict):
        return {}
    return {
        "phase": session.get("phase"),
        "error": session.get("error"),
        "portal_open": session.get("portal_open"),
        "eis_open": session.get("eis_open"),
    }

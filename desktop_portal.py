#!/usr/bin/env python3
"""Persistent XDG RemoteDesktop session client for Jarvis desktop control.

Uses Registry app id `jarvis`, persist_mode=2, and a private restore token.
Restore tokens are never logged.
"""
from __future__ import annotations

import os
import secrets
import threading
import time
from typing import Any

import desktop_token as persist_token

PORTAL = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
DEVICE_KEYBOARD = 1
DEVICE_POINTER = 2
SOURCE_MONITOR = 1
PERSIST_UNTIL_REVOKED = 2
CURSOR_EMBEDDED = 2
CURSOR_HIDDEN = 1


class PortalError(RuntimeError):
    pass


def _token(prefix: str) -> str:
    return f"jarvis{prefix}{secrets.token_hex(8)}"


def _sender_token(bus) -> str:
    unique = bus.get_unique_name()
    return unique[1:].replace(".", "_")


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if hasattr(value, "unpack"):
        try:
            return _plain(value.unpack())
        except Exception:
            return value
    return value


class PersistentPortal:
    def __init__(self) -> None:
        self.bus = None
        self.session_path = None
        self.closed = threading.Event()
        self.cancel = threading.Event()
        self._loop = None
        self._loop_thread = None
        self._request_path = None
        self.devices = 0
        self.streams: list[dict] = []
        self.restore_attempted = False
        self.restore_token_saved = False
        self.pipewire_remote = False
        self.app_id_registered = False
        self._claimed_token: str | None = None
        self._start_completed = False

    def _ensure_bus(self) -> None:
        if self.bus is not None:
            return
        import dbus
        import dbus.mainloop.glib
        from gi.repository import GLib

        dbus.mainloop.glib.DBusGMainLoop(set_as_default=True)
        self.bus = dbus.SessionBus()
        self._loop = GLib.MainLoop()
        self._loop_thread = threading.Thread(target=self._loop.run, name="portal-loop", daemon=True)
        self._loop_thread.start()

    def register_app_id(self) -> None:
        self._ensure_bus()
        import dbus

        registry = dbus.Interface(
            self.bus.get_object(PORTAL, PORTAL_PATH),
            "org.freedesktop.host.portal.Registry",
        )
        registry.Register(persist_token.APP_ID, dbus.Dictionary({}, signature="sv"))
        self.app_id_registered = True

    def _portal(self, interface: str):
        import dbus

        return dbus.Interface(self.bus.get_object(PORTAL, PORTAL_PATH), interface)

    def _request(self, interface: str, method: str, signature: str, args: list, timeout: float) -> dict:
        import dbus
        from gi.repository import GLib

        handle_token = _token("req")
        sender = _sender_token(self.bus)
        expected = f"/org/freedesktop/portal/desktop/request/{sender}/{handle_token}"
        outcome: dict[str, Any] = {}
        done = threading.Event()

        def on_response(response, results):
            outcome["response"] = int(response)
            outcome["results"] = _plain(results)
            done.set()

        match = self.bus.add_signal_receiver(
            on_response,
            signal_name="Response",
            dbus_interface="org.freedesktop.portal.Request",
            path=expected,
        )
        self._request_path = expected
        if not signature.endswith("a{sv}"):
            raise PortalError(f"{method} options missing")
        call_args = list(args)
        options = dict(call_args[-1])
        options["handle_token"] = handle_token
        call_args[-1] = dbus.Dictionary(options, signature="sv")
        try:
            returned = getattr(self._portal(interface), method)(*call_args, signature=signature)
            returned_path = str(returned)
            if returned_path != expected:
                match.remove()
                match = self.bus.add_signal_receiver(
                    on_response,
                    signal_name="Response",
                    dbus_interface="org.freedesktop.portal.Request",
                    path=returned_path,
                )
                self._request_path = returned_path
            deadline = time.time() + timeout
            while not done.wait(0.1):
                if self.cancel.is_set() or self.closed.is_set():
                    self._close_request()
                    raise PortalError(f"{method} cancelled")
                if time.time() >= deadline:
                    self._close_request()
                    raise PortalError(f"{method} timed out")
            if outcome.get("response") != 0:
                raise PortalError(f"{method} was not approved")
            results = outcome.get("results") or {}
            if not isinstance(results, dict):
                raise PortalError(f"{method} returned an unexpected result")
            return results
        finally:
            try:
                match.remove()
            except Exception:
                pass
            self._request_path = None
            _ = GLib

    def _close_request(self) -> None:
        if not self._request_path or self.bus is None:
            return
        try:
            import dbus

            request = dbus.Interface(
                self.bus.get_object(PORTAL, self._request_path),
                "org.freedesktop.portal.Request",
            )
            request.Close()
        except Exception:
            pass

    def _watch_session(self) -> None:
        def on_closed():
            self.closed.set()

        self.bus.add_signal_receiver(
            on_closed,
            signal_name="Closed",
            dbus_interface="org.freedesktop.portal.Session",
            path=self.session_path,
        )

    def start(self, timeout: float = 180.0) -> dict:
        import dbus

        self.register_app_id()
        remote = self._portal("org.freedesktop.portal.RemoteDesktop")
        screencast = self._portal("org.freedesktop.portal.ScreenCast")
        props = dbus.Interface(self.bus.get_object(PORTAL, PORTAL_PATH), "org.freedesktop.DBus.Properties")
        version = int(props.Get("org.freedesktop.portal.RemoteDesktop", "version"))
        if version < 2:
            raise PortalError(f"RemoteDesktop portal version {version} cannot persist")
        devices_available = int(props.Get("org.freedesktop.portal.RemoteDesktop", "AvailableDeviceTypes"))
        if devices_available & (DEVICE_KEYBOARD | DEVICE_POINTER) != (DEVICE_KEYBOARD | DEVICE_POINTER):
            raise PortalError("keyboard and pointer are not both available")
        cursor_modes = int(props.Get("org.freedesktop.portal.ScreenCast", "AvailableCursorModes"))
        cursor_mode = CURSOR_EMBEDDED if cursor_modes & CURSOR_EMBEDDED else CURSOR_HIDDEN

        session_token = _token("session")
        sender = _sender_token(self.bus)
        expected_session = f"/org/freedesktop/portal/desktop/session/{sender}/{session_token}"
        created = self._request(
            "org.freedesktop.portal.RemoteDesktop",
            "CreateSession",
            "a{sv}",
            [{"session_handle_token": session_token}],
            timeout=15,
        )
        session_handle = str(created.get("session_handle") or "")
        if session_handle != expected_session:
            raise PortalError("portal returned an unexpected session handle")
        self.session_path = session_handle
        self._watch_session()

        grant = persist_token.portal_grant_status()
        claimed = persist_token.claim()
        self._claimed_token = claimed
        # A stored restore token is not enough. Silent restore needs the portal grant.
        allow_restore = persist_token.silent_restore_allowed(bool(claimed), grant)
        self.restore_attempted = allow_restore
        select_options = {
            "types": dbus.UInt32(DEVICE_KEYBOARD | DEVICE_POINTER),
            "persist_mode": dbus.UInt32(PERSIST_UNTIL_REVOKED),
        }
        if allow_restore:
            select_options["restore_token"] = claimed
        try:
            self._request(
                "org.freedesktop.portal.RemoteDesktop",
                "SelectDevices",
                "oa{sv}",
                [dbus.ObjectPath(self.session_path), select_options],
                timeout=15,
            )
            self._request(
                "org.freedesktop.portal.ScreenCast",
                "SelectSources",
                "oa{sv}",
                [
                    dbus.ObjectPath(self.session_path),
                    {
                        "types": dbus.UInt32(SOURCE_MONITOR),
                        "multiple": False,
                        "cursor_mode": dbus.UInt32(cursor_mode),
                    },
                ],
                timeout=15,
            )
            started = self._request(
                "org.freedesktop.portal.RemoteDesktop",
                "Start",
                "osa{sv}",
                [dbus.ObjectPath(self.session_path), "", {}],
                timeout=timeout,
            )
        except Exception:
            if claimed and not self._start_completed:
                # Start did not finish, so the claimed token may still be unused.
                try:
                    persist_token.save(claimed)
                except Exception:
                    pass
            self.close()
            raise

        self._start_completed = True
        self.devices = int(started.get("devices") or 0)
        streams = started.get("streams") or []
        self.streams = []
        for item in streams:
            if isinstance(item, (list, tuple)) and item:
                props = item[1] if len(item) > 1 and isinstance(item[1], dict) else {}
                self.streams.append(
                    {
                        "node_id_present": True,
                        "has_mapping_id": "mapping_id" in props,
                        "has_size": "size" in props,
                    }
                )
        replacement = started.get("restore_token")
        if isinstance(replacement, str) and replacement:
            persist_token.save(replacement)
            self.restore_token_saved = True
        elif claimed:
            # The previous token was consumed and no replacement arrived.
            self.restore_token_saved = False
        self._claimed_token = None

        if self.devices & (DEVICE_KEYBOARD | DEVICE_POINTER) != (DEVICE_KEYBOARD | DEVICE_POINTER):
            self.close()
            raise PortalError("keyboard and pointer were not both granted")
        if not self.streams:
            self.close()
            raise PortalError("screen-capture stream was not granted")

        pipewire_fd = screencast.OpenPipeWireRemote(
            dbus.ObjectPath(self.session_path),
            dbus.Dictionary({}, signature="sv"),
        )
        raw_pw = int(pipewire_fd.take()) if hasattr(pipewire_fd, "take") else int(pipewire_fd)
        os.close(raw_pw)
        self.pipewire_remote = True

        eis_fd = remote.ConnectToEIS(
            dbus.ObjectPath(self.session_path),
            dbus.Dictionary({}, signature="sv"),
        )
        raw_eis = int(eis_fd.take()) if hasattr(eis_fd, "take") else int(eis_fd)
        return {
            "eis_fd": raw_eis,
            "devices": self.devices,
            "stream_count": len(self.streams),
            "pipewire_remote": self.pipewire_remote,
            "restore_attempted": self.restore_attempted,
            "restore_token_saved": self.restore_token_saved,
            "app_id": persist_token.APP_ID,
            "persist_mode": PERSIST_UNTIL_REVOKED,
        }

    def close(self) -> None:
        self.cancel.set()
        self._close_request()
        if self.session_path and self.bus is not None:
            try:
                import dbus

                session = dbus.Interface(
                    self.bus.get_object(PORTAL, self.session_path),
                    "org.freedesktop.portal.Session",
                )
                session.Close()
            except Exception:
                pass
        self.session_path = None
        self.closed.set()
        if self._loop is not None:
            try:
                self._loop.quit()
            except Exception:
                pass
            self._loop = None

    def public_status(self) -> dict:
        return {
            "app_id": persist_token.APP_ID,
            "app_id_registered": self.app_id_registered,
            "persist_mode": PERSIST_UNTIL_REVOKED,
            "session_open": bool(self.session_path) and not self.closed.is_set(),
            "devices": self.devices,
            "stream_count": len(self.streams),
            "pipewire_remote": self.pipewire_remote,
            "restore_attempted": self.restore_attempted,
            "restore_token_saved": self.restore_token_saved,
            "token_present": persist_token.present(),
            "portal_grant": persist_token.portal_grant_status().get("permission"),
            "portal_granted": bool(persist_token.portal_grant_status().get("granted")),
        }

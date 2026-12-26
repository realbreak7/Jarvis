#!/usr/bin/env python3
"""RemoteDesktop portal + libei actor for Jarvis desktop control.

Supervised by the independent watchdog. Restore tokens are never logged.
"""
from __future__ import annotations

import ctypes
import json
import mmap
import os
import select
import signal
import socket
import threading
import time
from pathlib import Path

from desktop_portal import PersistentPortal
from desktop_runtime import LOGS, RUN, STATE, append_event, ensure_dirs, write_json
from desktop_token import portal_grant_status

OEFFIS_DEVICE_KEYBOARD = 1 << 0
OEFFIS_DEVICE_POINTER = 1 << 1
OEFFIS_EVENT_CONNECTED_TO_EIS = 1
OEFFIS_EVENT_CLOSED = 2
OEFFIS_EVENT_DISCONNECTED = 3

EI_DEVICE_CAP_POINTER = 1 << 0
EI_DEVICE_CAP_POINTER_ABSOLUTE = 1 << 1
EI_DEVICE_CAP_KEYBOARD = 1 << 2
EI_DEVICE_CAP_SCROLL = 1 << 4
EI_DEVICE_CAP_BUTTON = 1 << 5

EI_EVENT_CONNECT = 1
EI_EVENT_DISCONNECT = 2
EI_EVENT_SEAT_ADDED = 3
EI_EVENT_DEVICE_ADDED = 5
EI_EVENT_DEVICE_REMOVED = 6
EI_EVENT_DEVICE_PAUSED = 7
EI_EVENT_DEVICE_RESUMED = 8

BTN_LEFT = 0x110
KEY_LEFTSHIFT = 42
XKB_KEYMAP_FORMAT_TEXT_V1 = 1
XKB_KEY_UP = 0
XKB_KEY_DOWN = 1


def _load():
    ei = ctypes.CDLL("libei.so.1")
    xkb = ctypes.CDLL("libxkbcommon.so.0")

    ei.ei_new_sender.restype = ctypes.c_void_p
    ei.ei_new_sender.argtypes = [ctypes.c_void_p]
    ei.ei_configure_name.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    ei.ei_setup_backend_fd.restype = ctypes.c_int
    ei.ei_setup_backend_fd.argtypes = [ctypes.c_void_p, ctypes.c_int]
    ei.ei_get_fd.restype = ctypes.c_int
    ei.ei_get_fd.argtypes = [ctypes.c_void_p]
    ei.ei_dispatch.argtypes = [ctypes.c_void_p]
    ei.ei_get_event.restype = ctypes.c_void_p
    ei.ei_get_event.argtypes = [ctypes.c_void_p]
    ei.ei_event_unref.restype = ctypes.c_void_p
    ei.ei_event_unref.argtypes = [ctypes.c_void_p]
    ei.ei_event_get_type.restype = ctypes.c_int
    ei.ei_event_get_type.argtypes = [ctypes.c_void_p]
    ei.ei_event_get_seat.restype = ctypes.c_void_p
    ei.ei_event_get_seat.argtypes = [ctypes.c_void_p]
    ei.ei_event_get_device.restype = ctypes.c_void_p
    ei.ei_event_get_device.argtypes = [ctypes.c_void_p]
    ei.ei_seat_ref.restype = ctypes.c_void_p
    ei.ei_seat_ref.argtypes = [ctypes.c_void_p]
    ei.ei_seat_unref.restype = ctypes.c_void_p
    ei.ei_seat_unref.argtypes = [ctypes.c_void_p]
    ei.ei_seat_bind_capabilities.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    ei.ei_device_ref.restype = ctypes.c_void_p
    ei.ei_device_ref.argtypes = [ctypes.c_void_p]
    ei.ei_device_unref.restype = ctypes.c_void_p
    ei.ei_device_unref.argtypes = [ctypes.c_void_p]
    ei.ei_device_has_capability.restype = ctypes.c_bool
    ei.ei_device_has_capability.argtypes = [ctypes.c_void_p, ctypes.c_int]
    ei.ei_device_get_name.restype = ctypes.c_char_p
    ei.ei_device_get_name.argtypes = [ctypes.c_void_p]
    ei.ei_device_get_region.restype = ctypes.c_void_p
    ei.ei_device_get_region.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    ei.ei_device_get_region_at.restype = ctypes.c_void_p
    ei.ei_device_get_region_at.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
    ei.ei_region_get_x.restype = ctypes.c_uint32
    ei.ei_region_get_x.argtypes = [ctypes.c_void_p]
    ei.ei_region_get_y.restype = ctypes.c_uint32
    ei.ei_region_get_y.argtypes = [ctypes.c_void_p]
    ei.ei_region_get_width.restype = ctypes.c_uint32
    ei.ei_region_get_width.argtypes = [ctypes.c_void_p]
    ei.ei_region_get_height.restype = ctypes.c_uint32
    ei.ei_region_get_height.argtypes = [ctypes.c_void_p]
    ei.ei_device_keyboard_get_keymap.restype = ctypes.c_void_p
    ei.ei_device_keyboard_get_keymap.argtypes = [ctypes.c_void_p]
    ei.ei_keymap_get_type.restype = ctypes.c_int
    ei.ei_keymap_get_type.argtypes = [ctypes.c_void_p]
    ei.ei_keymap_get_size.restype = ctypes.c_size_t
    ei.ei_keymap_get_size.argtypes = [ctypes.c_void_p]
    ei.ei_keymap_get_fd.restype = ctypes.c_int
    ei.ei_keymap_get_fd.argtypes = [ctypes.c_void_p]
    ei.ei_device_start_emulating.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    ei.ei_device_stop_emulating.argtypes = [ctypes.c_void_p]
    ei.ei_device_frame.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    ei.ei_device_pointer_motion_absolute.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
    ei.ei_device_button_button.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_bool]
    ei.ei_device_keyboard_key.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_bool]
    ei.ei_device_scroll_discrete.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    ei.ei_device_scroll_stop.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_bool]
    ei.ei_now.restype = ctypes.c_uint64
    ei.ei_now.argtypes = [ctypes.c_void_p]
    ei.ei_disconnect.argtypes = [ctypes.c_void_p]
    ei.ei_unref.restype = ctypes.c_void_p
    ei.ei_unref.argtypes = [ctypes.c_void_p]

    xkb.xkb_context_new.restype = ctypes.c_void_p
    xkb.xkb_context_new.argtypes = [ctypes.c_int]
    xkb.xkb_keymap_new_from_string.restype = ctypes.c_void_p
    xkb.xkb_keymap_new_from_string.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    xkb.xkb_keymap_min_keycode.restype = ctypes.c_uint32
    xkb.xkb_keymap_min_keycode.argtypes = [ctypes.c_void_p]
    xkb.xkb_keymap_max_keycode.restype = ctypes.c_uint32
    xkb.xkb_keymap_max_keycode.argtypes = [ctypes.c_void_p]
    xkb.xkb_state_new.restype = ctypes.c_void_p
    xkb.xkb_state_new.argtypes = [ctypes.c_void_p]
    xkb.xkb_state_update_key.restype = ctypes.c_int
    xkb.xkb_state_update_key.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int]
    xkb.xkb_state_key_get_utf8.restype = ctypes.c_int
    xkb.xkb_state_key_get_utf8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    return ei, xkb


class RealSession:
    def __init__(self):
        self.ei_lib, self.xkb = _load()
        self.status_path = STATE / "actor_session.json"
        self.event_path = LOGS / "actor_events.jsonl"
        self.latch_path = STATE / "stop.latch"
        self.phase = "starting"
        self.error = None
        self.portal_open = False
        self.eis_open = False
        self.held_keys: set[int] = set()
        self.held_buttons: set[int] = set()
        self.regions: list[dict] = []
        self.devices: list[dict] = []
        self.event_types: list[str] = []
        self.portal = None
        self.portal_status = None
        self.ei = None
        self._portal_thread = None
        self.keyboard = None
        self.pointer = None
        self.scroller = None
        self.keymap_text = None
        self.sequence = 1
        self.emulating: set[int] = set()
        self._device_ptrs: dict[int, ctypes.c_void_p] = {}
        self._grant_seen = False
        self._ready_at = 0.0
        self._next_grant_check = 0.0
        self.closed_by = None
        self._publish()

    def stopped(self) -> bool:
        return self.latch_path.exists() or self.phase in {"stopped", "denied", "closed"}

    def _publish(self) -> None:
        write_json(
            self.status_path,
            {
                "mode": "real",
                "phase": self.phase,
                "error": self.error,
                "portal_open": self.portal_open,
                "eis_open": self.eis_open,
                "held_keys": sorted(self.held_keys),
                "held_buttons": sorted(self.held_buttons),
                "queued": 0,
                "regions": self.regions,
                "devices": self.devices,
                "eis_events": self.event_types[-20:],
                "keymap_loaded": bool(self.keymap_text),
                "pid": os.getpid(),
                "closed_by": self.closed_by,
                "persist": self.portal.public_status() if self.portal is not None else self.portal_status,
            },
        )

    def note(self, kind: str, **payload) -> None:
        append_event(self.event_path, {"kind": kind, **payload})

    def start_portal(self) -> None:
        self.portal = PersistentPortal()
        self.phase = "waiting_for_portal_approval"
        self.portal_open = True
        self.note("portal_requested", devices=3, persist_mode=2, app_id="jarvis")
        self._publish()
        self._portal_thread = threading.Thread(target=self._portal_worker, name="portal-start", daemon=True)
        self._portal_thread.start()

    def _portal_worker(self) -> None:
        try:
            result = self.portal.start()
            if self.stopped():
                self.portal.close()
                return
            self.note(
                "portal_started",
                devices=result["devices"],
                stream_count=result["stream_count"],
                pipewire_remote=result["pipewire_remote"],
                restore_attempted=result["restore_attempted"],
                restore_token_saved=result["restore_token_saved"],
                app_id=result["app_id"],
                persist_mode=result["persist_mode"],
            )
            self._connect_eis(result["eis_fd"])
        except Exception as exc:  # noqa: BLE001
            text = str(exc)
            self.error = text
            self.phase = "denied" if "not approved" in text or "cancelled" in text else "closed"
            self.note("portal_failed", error=text)
            self.close("portal_failed")

    def pump_oeffis(self) -> None:
        if self.portal and self.portal.closed.is_set() and self.phase not in {"stopped", "denied", "closed"}:
            self.error = "portal session closed"
            self.phase = "closed"
            self.note("portal_closed")
            self.close("portal_closed")
            return
        self.pump_grant()

    def pump_grant(self) -> None:
        if self.phase != "eis_ready":
            return
        now = time.time()
        if now < self._next_grant_check:
            return
        self._next_grant_check = now + 1.0
        status = portal_grant_status()
        if not status.get("readable"):
            # Fail closed: an unreadable grant must not keep typing alive.
            if self._grant_seen or (self._ready_at and now - self._ready_at >= 3.0):
                self.error = "portal grant unreadable"
                self.note("grant_unreadable", permission=status.get("permission"))
                self.close("grant_unreadable")
            return
        if status.get("granted"):
            self._grant_seen = True
            return
        if self._grant_seen or (self._ready_at and now - self._ready_at >= 3.0):
            self.error = "portal grant revoked"
            self.note("grant_revoked", permission=status.get("permission"))
            self.close("grant_revoked")

    def _connect_eis(self, fd: int) -> None:
        if fd < 0:
            raise RuntimeError("ConnectToEIS failed")
        self.ei = self.ei_lib.ei_new_sender(None)
        if not self.ei:
            os.close(fd)
            raise RuntimeError("ei_new_sender failed")
        self.ei_lib.ei_configure_name(self.ei, b"jarvis-desktop-control")
        rc = self.ei_lib.ei_setup_backend_fd(self.ei, fd)
        if rc != 0:
            raise RuntimeError(f"ei_setup_backend_fd failed: {rc}")
        self.eis_open = True
        self.phase = "eis_handshake"
        self.note("eis_fd_connected", fd_ok=True)
        self._publish()

    def pump_ei(self) -> None:
        if not self.ei:
            return
        self.ei_lib.ei_dispatch(self.ei)
        while True:
            event = self.ei_lib.ei_get_event(self.ei)
            if not event:
                break
            try:
                self._handle_ei(event)
            finally:
                self.ei_lib.ei_event_unref(event)
        self._maybe_ready()

    def _handle_ei(self, event) -> None:
        kind = self.ei_lib.ei_event_get_type(event)
        names = {
            EI_EVENT_CONNECT: "EI_EVENT_CONNECT",
            EI_EVENT_DISCONNECT: "EI_EVENT_DISCONNECT",
            EI_EVENT_SEAT_ADDED: "EI_EVENT_SEAT_ADDED",
            EI_EVENT_DEVICE_ADDED: "EI_EVENT_DEVICE_ADDED",
            EI_EVENT_DEVICE_REMOVED: "EI_EVENT_DEVICE_REMOVED",
            EI_EVENT_DEVICE_PAUSED: "EI_EVENT_DEVICE_PAUSED",
            EI_EVENT_DEVICE_RESUMED: "EI_EVENT_DEVICE_RESUMED",
        }
        label = names.get(kind, f"EI_EVENT_{kind}")
        self.event_types.append(label)
        if kind == EI_EVENT_CONNECT:
            self.note("eis_connect")
        elif kind == EI_EVENT_DISCONNECT:
            self.error = "EIS disconnected"
            self.note("eis_disconnect")
            self.close("eis_disconnect")
        elif kind == EI_EVENT_SEAT_ADDED:
            seat = self.ei_lib.ei_event_get_seat(event)
            self.ei_lib.ei_seat_bind_capabilities(
                seat,
                EI_DEVICE_CAP_POINTER,
                EI_DEVICE_CAP_POINTER_ABSOLUTE,
                EI_DEVICE_CAP_KEYBOARD,
                EI_DEVICE_CAP_SCROLL,
                EI_DEVICE_CAP_BUTTON,
                None,
            )
            self.note("eis_seat_bound")
        elif kind == EI_EVENT_DEVICE_ADDED:
            device = self.ei_lib.ei_event_get_device(event)
            self._remember_device(device, resumed=False)
        elif kind == EI_EVENT_DEVICE_RESUMED:
            device = self.ei_lib.ei_event_get_device(event)
            self._remember_device(device, resumed=True)
            self._start_emulating(device)
        elif kind == EI_EVENT_DEVICE_PAUSED:
            device = self.ei_lib.ei_event_get_device(event)
            self.note("eis_device_paused", name=self._device_name(device))
        elif kind == EI_EVENT_DEVICE_REMOVED:
            device = self.ei_lib.ei_event_get_device(event)
            key = int(device) if device else 0
            stored = self._device_ptrs.pop(key, None)
            if stored:
                self.ei_lib.ei_device_unref(stored)
            if self.keyboard and int(self.keyboard) == key:
                self.keyboard = None
            if self.pointer and int(self.pointer) == key:
                self.pointer = None
            if self.scroller and int(self.scroller) == key:
                self.scroller = None
            self.note("eis_device_removed", name=self._device_name(device))
        self._publish()

    def _device_name(self, device) -> str | None:
        if not device:
            return None
        raw = self.ei_lib.ei_device_get_name(device)
        return raw.decode("utf-8", "replace") if raw else None

    def _remember_device(self, device, resumed: bool) -> None:
        if not device:
            return
        key = int(device)
        if key not in self._device_ptrs:
            self._device_ptrs[key] = self.ei_lib.ei_device_ref(device)
        device = self._device_ptrs[key]
        caps = {
            "pointer": bool(self.ei_lib.ei_device_has_capability(device, EI_DEVICE_CAP_POINTER)),
            "absolute": bool(self.ei_lib.ei_device_has_capability(device, EI_DEVICE_CAP_POINTER_ABSOLUTE)),
            "keyboard": bool(self.ei_lib.ei_device_has_capability(device, EI_DEVICE_CAP_KEYBOARD)),
            "button": bool(self.ei_lib.ei_device_has_capability(device, EI_DEVICE_CAP_BUTTON)),
            "scroll": bool(self.ei_lib.ei_device_has_capability(device, EI_DEVICE_CAP_SCROLL)),
        }
        regions = []
        index = 0
        while True:
            region = self.ei_lib.ei_device_get_region(device, index)
            if not region:
                break
            regions.append(
                {
                    "x": int(self.ei_lib.ei_region_get_x(region)),
                    "y": int(self.ei_lib.ei_region_get_y(region)),
                    "width": int(self.ei_lib.ei_region_get_width(region)),
                    "height": int(self.ei_lib.ei_region_get_height(region)),
                }
            )
            index += 1
        info = {"name": self._device_name(device), "caps": caps, "regions": regions, "resumed": resumed}
        self.devices = [item for item in self.devices if item.get("name") != info["name"] or item.get("caps") != caps]
        self.devices.append(info)
        if regions:
            self.regions = regions
        if resumed and caps["keyboard"] and self.keyboard is None:
            self.keyboard = device
            self._load_keymap(device)
        if resumed and caps["absolute"] and caps["button"] and self.pointer is None:
            self.pointer = device
        if resumed and caps["scroll"] and getattr(self, "scroller", None) is None:
            self.scroller = device
        self.note("eis_device", device=info)

    def _load_keymap(self, device) -> None:
        keymap = self.ei_lib.ei_device_keyboard_get_keymap(device)
        if not keymap:
            return
        if self.ei_lib.ei_keymap_get_type(keymap) != 1:
            return
        size = int(self.ei_lib.ei_keymap_get_size(keymap))
        fd = self.ei_lib.ei_keymap_get_fd(keymap)
        if fd < 0 or size <= 0:
            return
        mapped = mmap.mmap(fd, size, access=mmap.ACCESS_READ)
        try:
            self.keymap_text = mapped[:size].split(b"\x00", 1)[0].decode("utf-8", "replace")
        finally:
            mapped.close()
        self.note("eis_keymap", bytes=size)

    def _start_emulating(self, device) -> None:
        key = int(device)
        if key in self.emulating:
            return
        self.ei_lib.ei_device_start_emulating(device, self.sequence)
        self.sequence += 1
        self.emulating.add(key)
        self.note("eis_start_emulating", name=self._device_name(device), sequence=self.sequence - 1)

    def _maybe_ready(self) -> None:
        if self.phase in {"stopped", "denied", "closed"}:
            return
        if self.ei and self.keyboard and self.pointer and self.keymap_text and "EI_EVENT_CONNECT" in self.event_types:
            if self.phase != "eis_ready":
                self.phase = "eis_ready"
                self._ready_at = time.time()
                self.note("eis_ready", regions=self.regions, devices=self.devices)
                self._publish()

    def _frame(self, device) -> None:
        self.ei_lib.ei_device_frame(device, self.ei_lib.ei_now(self.ei))

    def _require_ready(self) -> None:
        self.pump_oeffis()
        self.pump_ei()
        self.pump_grant()
        if self.stopped() or self.phase != "eis_ready":
            raise RuntimeError(self.error or f"input unavailable in phase {self.phase}")

    def point_in_region(self, x: float, y: float) -> bool:
        if not self.pointer:
            return False
        return bool(self.ei_lib.ei_device_get_region_at(self.pointer, float(x), float(y)))

    def move_click(self, x: float, y: float) -> dict:
        self._require_ready()
        if not self.point_in_region(x, y):
            raise RuntimeError(f"point {x},{y} is outside EIS regions {self.regions}")
        self.ei_lib.ei_device_pointer_motion_absolute(self.pointer, float(x), float(y))
        self._frame(self.pointer)
        self.note("emit", event={"type": "move", "x": x, "y": y})
        time.sleep(0.05)
        if self.stopped():
            raise RuntimeError("stopped")
        self.ei_lib.ei_device_button_button(self.pointer, BTN_LEFT, True)
        self.held_buttons.add(BTN_LEFT)
        self._frame(self.pointer)
        self._publish()
        self.note("emit", event={"type": "button", "name": "left", "state": "down"})
        time.sleep(0.04)
        self.ei_lib.ei_device_button_button(self.pointer, BTN_LEFT, False)
        self.held_buttons.discard(BTN_LEFT)
        self._frame(self.pointer)
        self._publish()
        self.note("emit", event={"type": "button", "name": "left", "state": "up"})
        return {"ok": True, "x": x, "y": y}

    def move_pointer(self, x: float, y: float) -> dict:
        self._require_ready()
        if not self.point_in_region(x, y):
            raise RuntimeError(f"point {x},{y} is outside EIS regions {self.regions}")
        self.ei_lib.ei_device_pointer_motion_absolute(self.pointer, float(x), float(y))
        self._frame(self.pointer)
        self.note("emit", event={"type": "move", "x": x, "y": y})
        return {"ok": True, "x": x, "y": y}

    def scroll(self, x: float, y: float, direction: str, steps: int = 1) -> dict:
        self._require_ready()
        if not self.point_in_region(x, y):
            raise RuntimeError(f"point {x},{y} is outside EIS regions {self.regions}")
        device = self.scroller or self.pointer
        if device is None:
            raise RuntimeError("scroll device unavailable")
        self.ei_lib.ei_device_pointer_motion_absolute(self.pointer, float(x), float(y))
        self._frame(self.pointer)
        count = max(1, min(20, int(steps)))
        dx = dy = 0
        if direction == "up":
            dy = -1
        elif direction == "down":
            dy = 1
        elif direction == "left":
            dx = -1
        elif direction == "right":
            dx = 1
        else:
            raise RuntimeError("scroll direction must be up, down, left, or right")
        for _ in range(count):
            if self.stopped():
                raise RuntimeError("stopped")
            self.ei_lib.ei_device_scroll_discrete(device, int(dx), int(dy))
            self._frame(device)
        self.ei_lib.ei_device_scroll_stop(device, True, True)
        self._frame(device)
        self.note("emit", event={"type": "scroll", "direction": direction, "steps": count, "x": x, "y": y})
        return {"ok": True, "direction": direction, "steps": count, "x": x, "y": y}

    def _utf8(self, state, keycode: int) -> str:
        buf = ctypes.create_string_buffer(16)
        size = self.xkb.xkb_state_key_get_utf8(state, keycode, buf, 16)
        if size <= 0:
            return ""
        return buf.value.decode("utf-8", "replace")

    def _lookup_char(self, char: str) -> tuple[int, bool]:
        if not self.keymap_text:
            raise RuntimeError("EIS keymap missing")
        context = self.xkb.xkb_context_new(0)
        keymap = self.xkb.xkb_keymap_new_from_string(
            context, self.keymap_text.encode("utf-8"), XKB_KEYMAP_FORMAT_TEXT_V1, 0
        )
        if not keymap:
            raise RuntimeError("xkb keymap parse failed")
        state = self.xkb.xkb_state_new(keymap)
        minimum = int(self.xkb.xkb_keymap_min_keycode(keymap))
        maximum = int(self.xkb.xkb_keymap_max_keycode(keymap))
        for keycode in range(minimum, maximum + 1):
            if self._utf8(state, keycode) == char:
                return keycode - 8, False
        shift = KEY_LEFTSHIFT + 8
        self.xkb.xkb_state_update_key(state, shift, XKB_KEY_DOWN)
        for keycode in range(minimum, maximum + 1):
            if keycode == shift:
                continue
            if self._utf8(state, keycode) == char:
                return keycode - 8, True
        raise RuntimeError(f"no keymap entry for {char!r}")

    def _key(self, code: int, down: bool) -> None:
        if self.stopped():
            raise RuntimeError("stopped")
        self.ei_lib.ei_device_keyboard_key(self.keyboard, int(code), bool(down))
        if down:
            self.held_keys.add(int(code))
        else:
            self.held_keys.discard(int(code))
        self._frame(self.keyboard)
        self._publish()
        self.note("emit", event={"type": "key", "code": int(code), "state": "down" if down else "up"})

    def type_text(self, text: str, pace_s: float = 0.03) -> dict:
        self._require_ready()
        typed = []
        for char in text:
            # A long type request blocks the actor loop, so grant loss must be
            # checked between characters instead of only at request start.
            self._next_grant_check = 0.0
            self.pump_grant()
            if self.stopped():
                raise RuntimeError(self.error or "stopped")
            code, shifted = self._lookup_char(char)
            if code < 0:
                raise RuntimeError(f"invalid evdev code for {char!r}")
            if shifted:
                self._key(KEY_LEFTSHIFT, True)
            self._key(code, True)
            self._key(code, False)
            if shifted:
                self._key(KEY_LEFTSHIFT, False)
            typed.append(char)
            time.sleep(max(0.0, float(pace_s)))
        return {"ok": True, "typed": "".join(typed)}

    _NAMED_KEYS = {
        "esc": 1,
        "escape": 1,
        "return": 28,
        "enter": 28,
        "tab": 15,
        "backspace": 14,
        "space": 57,
        "left": 105,
        "right": 106,
        "up": 103,
        "down": 108,
        "delete": 111,
        "home": 102,
        "end": 107,
        "pageup": 104,
        "pagedown": 109,
    }
    _MODIFIERS = {
        "shift": 42,
        "ctrl": 29,
        "control": 29,
        "alt": 56,
        "meta": 125,
        "super": 125,
    }

    def press_keys(self, keys: str) -> dict:
        self._require_ready()
        parts = [part.strip().lower() for part in str(keys).replace("+", " ").split() if part.strip()]
        if not parts:
            raise RuntimeError("keys are required")
        modifiers = [self._MODIFIERS[part] for part in parts if part in self._MODIFIERS]
        normals = [part for part in parts if part not in self._MODIFIERS]
        if len(normals) != 1:
            raise RuntimeError("shortcut must contain exactly one non-modifier key")
        name = normals[0]
        if name in self._NAMED_KEYS:
            code = self._NAMED_KEYS[name]
        elif len(name) == 1:
            code, shifted = self._lookup_char(name)
            if shifted:
                modifiers.append(KEY_LEFTSHIFT)
        else:
            raise RuntimeError(f"unsupported key {name}")
        for mod in modifiers:
            self._key(mod, True)
        self._key(code, True)
        self._key(code, False)
        for mod in reversed(modifiers):
            self._key(mod, False)
        self.note("emit", event={"type": "shortcut", "keys": keys})
        return {"ok": True, "keys": keys}

    def hold_shift(self) -> dict:
        self._require_ready()
        self._key(KEY_LEFTSHIFT, True)
        return {"ok": True, "held_keys": sorted(self.held_keys)}

    def release_all(self) -> list[dict]:
        released = []
        if self.ei and self.keyboard:
            for code in sorted(self.held_keys):
                try:
                    self.ei_lib.ei_device_keyboard_key(self.keyboard, int(code), False)
                    self._frame(self.keyboard)
                    released.append({"type": "key", "code": code, "state": "up"})
                except Exception as exc:  # noqa: BLE001
                    self.note("release_failed", error=str(exc), code=code)
        if self.ei and self.pointer:
            for button in sorted(self.held_buttons):
                try:
                    self.ei_lib.ei_device_button_button(self.pointer, int(button), False)
                    self._frame(self.pointer)
                    released.append({"type": "button", "code": button, "state": "up"})
                except Exception as exc:  # noqa: BLE001
                    self.note("release_failed", error=str(exc), button=button)
        self.held_keys.clear()
        self.held_buttons.clear()
        for event in released:
            self.note("release", event=event)
        self._publish()
        return released

    def close(self, reason: str) -> None:
        if self.phase == "stopped" and not self.portal_open and not self.eis_open:
            return
        self.release_all()
        if self.ei:
            for device in list(self._device_ptrs.values()):
                try:
                    if int(device) in self.emulating:
                        self.ei_lib.ei_device_stop_emulating(device)
                except Exception:
                    pass
            try:
                self.ei_lib.ei_disconnect(self.ei)
            except Exception:
                pass
            try:
                self.ei_lib.ei_unref(self.ei)
            except Exception:
                pass
            self.ei = None
        self.keyboard = None
        self.pointer = None
        self.scroller = None
        self.emulating.clear()
        self._device_ptrs.clear()
        if self.portal:
            try:
                self.portal.cancel.set()
                self.portal.close()
            except Exception:
                pass
            try:
                self.portal_status = self.portal.public_status()
            except Exception:
                pass
            self.portal = None
        self.eis_open = False
        self.portal_open = False
        if self.phase not in {"denied", "closed"}:
            self.phase = "stopped"
        self.closed_by = reason
        self.note("session_closed", reason=reason)
        self._publish()

    def fds(self) -> list[int]:
        found = []
        if self.ei:
            fd = self.ei_lib.ei_get_fd(self.ei)
            if fd >= 0:
                found.append(fd)
        return found


def real_actor_main() -> int:
    ensure_dirs()
    session = RealSession()
    stopping = {"flag": False}

    def request_stop(signum, _frame):
        stopping["flag"] = True
        session.note("signal", signal=signum)

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    sock_path = RUN / "actor.sock"
    if sock_path.exists():
        sock_path.unlink()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    os.chmod(sock_path, 0o600)
    server.listen(8)
    server.setblocking(False)
    session.note("actor_started", mode="real", pid=os.getpid())
    session.start_portal()

    def should_stop() -> bool:
        return stopping["flag"] or session.latch_path.exists()

    try:
        while not should_stop() and session.phase not in {"denied", "closed", "stopped"}:
            watched = [server.fileno(), *session.fds()]
            try:
                readable, _, _ = select.select(watched, [], [], 0.1)
            except InterruptedError:
                continue
            try:
                session.pump_oeffis()
                session.pump_ei()
            except Exception as exc:  # noqa: BLE001
                session.error = str(exc)
                session.note("actor_error", error=str(exc))
                session.close("actor_error")
                break
            if server.fileno() not in readable:
                continue
            try:
                conn, _ = server.accept()
            except BlockingIOError:
                continue
            with conn:
                conn.settimeout(2)
                raw = b""
                while not raw.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    raw += chunk
                if not raw:
                    continue
                request = json.loads(raw.decode("utf-8"))
                op = request.get("op")
                try:
                    if should_stop() or op == "reject_probe":
                        reply = {"ok": False, "error": "stopped"}
                    elif op == "status":
                        session.pump_oeffis()
                        session.pump_ei()
                        reply = {"ok": True, "session": json.loads(session.status_path.read_text(encoding="utf-8"))}
                    elif op == "move_click":
                        reply = session.move_click(float(request["x"]), float(request["y"]))
                    elif op == "move":
                        reply = session.move_pointer(float(request["x"]), float(request["y"]))
                    elif op == "scroll":
                        reply = session.scroll(
                            float(request["x"]),
                            float(request["y"]),
                            str(request.get("direction") or ""),
                            int(request.get("steps") or 1),
                        )
                    elif op == "type_text":
                        reply = session.type_text(str(request.get("text") or ""), float(request.get("pace_s", 0.03)))
                    elif op == "key":
                        reply = session.press_keys(str(request.get("keys") or ""))
                    elif op == "hold_shift":
                        reply = session.hold_shift()
                    elif op == "release_all":
                        reply = {"ok": True, "released": session.release_all()}
                    else:
                        reply = {"ok": False, "error": "unknown_op"}
                except Exception as exc:  # noqa: BLE001
                    reply = {"ok": False, "error": str(exc), "phase": session.phase}
                try:
                    conn.sendall((json.dumps(reply) + "\n").encode("utf-8"))
                except OSError:
                    pass
    finally:
        session.close("actor_exit")
        server.close()
        if sock_path.exists():
            sock_path.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(real_actor_main())

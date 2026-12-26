"""F5 Dynamic-Island overlay. Observes Bridge state; never starts voice or desktop input."""
from __future__ import annotations

import json
import math
import os
import secrets
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

# Jarvis chrome. Cyan only — no amber/orange accents.
_BG = QColor(5, 6, 7, 236)
_CYAN = QColor(0x19, 0xD3, 0xE6)
_CYAN_SOFT = QColor(0xAE, 0xF4, 0xFF)
_INK = QColor(0xE8, 0xF2, 0xF5)
_MUTED = QColor(0x8F, 0xA0, 0xA8)
_PAD = 16
_PILL_H = 46
_TOP = 12
_FOLLOW_MS = 750
_TOGGLE_GAP_S = 0.18

PHASES = {
    "idle": ("bereit", "Bereit", 178),
    "boot": ("boot", "Startet", 196),
    "listening": ("listen", "Hört zu", 268),
    "transcribing": ("process", "Verarbeitet", 252),
    "thinking": ("process", "Denkt", 228),
    "speaking": ("speak", "Spricht", 268),
    "error": ("error", "Fehler", 200),
}
_MAX_PILL_W = max(width for _kind, _label, width in PHASES.values())


def island_phase(state: str) -> dict[str, Any]:
    """Map a Bridge state to the overlay phase, label, and pill width."""
    key = str(state or "idle").strip().lower() or "idle"
    kind, label, width = PHASES.get(key, PHASES["idle"])
    return {"state": key if key in PHASES else "idle", "kind": kind, "label": label, "width": width}


def island_level(kind: str, stt_level: float, tts_level: float) -> float:
    """Listening follows the microphone. Speaking follows TTS. Other phases stay quiet."""
    if kind == "listen":
        level = stt_level
    elif kind == "speak":
        level = tts_level
    else:
        return 0.0
    try:
        value = float(level)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, value))


def island_origin(screen: tuple[int, int, int, int], win_w: int, win_h: int, top: int = _TOP) -> tuple[int, int]:
    """Horizontal center at the top of one monitor rectangle (x, y, w, h)."""
    sx, sy, sw, _sh = screen
    x = int(sx) + max(0, (int(sw) - int(win_w)) // 2)
    y = int(sy) + int(top)
    return x, y


def active_output_name() -> str:
    """KWin's current output. Qt cursor position is unreliable on this Wayland session."""
    try:
        proc = subprocess.run(
            ["busctl", "--user", "call", "org.kde.KWin", "/KWin", "org.kde.KWin", "activeOutputName"],
            check=False,
            capture_output=True,
            text=True,
            timeout=0.4,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return ""
    text = (proc.stdout or "").strip()
    if proc.returncode != 0 or not text:
        return ""
    # busctl prints: s "DP-2"
    if '"' in text:
        return text.split('"', 2)[1].strip()
    parts = text.split()
    return parts[-1].strip('"') if parts else ""


def _safe_window_id(value: str) -> str:
    text = str(value or "").strip()
    if text.startswith("{") and text.endswith("}") and all(ch.isalnum() or ch in "-{}" for ch in text):
        return text
    return ""


def active_window_id() -> str:
    """Return the focused KWin window id so the overlay can give focus back."""
    if os.environ.get("JARVIS_ISLAND_PIN", "1").strip() in {"0", "false", "False"}:
        return ""
    runtime = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "jarvis"
    runtime.mkdir(parents=True, exist_ok=True)
    mark = "JARVIS_FOCUS_" + secrets.token_hex(3)
    plugin = "jarvis-focus-" + secrets.token_hex(3)
    script = runtime / f"{plugin}.js"
    script.write_text(
        "var w = workspace.activeWindow;\n"
        "if (w) print('" + mark + " ' + w.internalId);\n"
        "else print('" + mark + " none');\n",
        encoding="utf-8",
    )
    try:
        loaded = subprocess.run(
            [
                "busctl", "--user", "--json=short", "call", "org.kde.KWin", "/Scripting",
                "org.kde.kwin.Scripting", "loadScript", "ss", str(script), plugin,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=1.2,
        )
        if loaded.returncode != 0:
            return ""
        payload = json.loads(loaded.stdout or "{}")
        script_id = payload.get("data", [None])[0] if isinstance(payload, dict) else None
        if script_id is None:
            return ""
        subprocess.run(
            ["busctl", "--user", "call", "org.kde.KWin", f"/Scripting/Script{int(script_id)}", "org.kde.kwin.Script", "run"],
            check=False,
            capture_output=True,
            text=True,
            timeout=1.2,
        )
        deadline = time.time() + 1.2
        while time.time() < deadline:
            journal = subprocess.run(
                ["journalctl", "--user", "-n", "30", "--no-pager", "-o", "cat"],
                check=False,
                capture_output=True,
                text=True,
                timeout=1.0,
            )
            for line in reversed((journal.stdout or "").splitlines()):
                if mark in line:
                    body = line.split(mark, 1)[1].strip()
                    return "" if body == "none" else _safe_window_id(body)
            time.sleep(0.04)
        return ""
    except (FileNotFoundError, subprocess.SubprocessError, OSError, ValueError, json.JSONDecodeError):
        return ""
    finally:
        subprocess.run(
            ["busctl", "--user", "call", "org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting", "unloadScript", "s", plugin],
            check=False,
            capture_output=True,
            text=True,
            timeout=1.0,
        )
        script.unlink(missing_ok=True)


def pin_island_geometry(
    x: int,
    y: int,
    width: int,
    height: int,
    restore_focus: bool = False,
    restore_id: str = "",
) -> str:
    """Place the small Jarvis tool window. Wayland ignores Qt move() for this overlay."""
    if os.environ.get("JARVIS_ISLAND_PIN", "1").strip() in {"0", "false", "False"}:
        return ""
    # KWin cannot open scripts from XDG_RUNTIME_DIR on this host; the state dir is readable.
    runtime = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "jarvis"
    runtime.mkdir(parents=True, exist_ok=True)
    mark = "JARVIS_ISLAND_" + secrets.token_hex(3)
    plugin = "jarvis-island-" + secrets.token_hex(3)
    script = runtime / f"{plugin}.js"
    restore = "true" if restore_focus else "false"
    target = _safe_window_id(restore_id)
    script.write_text(
        "var wins = workspace.windowList();\n"
        "var island = null;\n"
        "var prev = null;\n"
        "for (var i = 0; i < wins.length; i++) {\n"
        "  var w = wins[i];\n"
        "  if (String(w.resourceClass || '') === 'jarvis' && w.height < 140 && w.width < 480) island = w;\n"
        "  if ('" + target + "' && String(w.internalId) === '" + target + "') prev = w;\n"
        "}\n"
        "if (!island) { print('" + mark + " missing'); }\n"
        "else {\n"
        "  island.keepAbove = true;\n"
        "  island.skipTaskbar = true;\n"
        "  island.skipSwitcher = true;\n"
        f"  island.frameGeometry = {{x: {int(x)}, y: {int(y)}, width: {int(width)}, height: {int(height)}}};\n"
        "  if (" + restore + " && prev && prev !== island) workspace.activeWindow = prev;\n"
        "  print('" + mark + " ' + island.x + ' ' + island.y + ' ' + island.keepAbove);\n"
        "}\n",
        encoding="utf-8",
    )
    try:
        loaded = subprocess.run(
            [
                "busctl", "--user", "--json=short", "call", "org.kde.KWin", "/Scripting",
                "org.kde.kwin.Scripting", "loadScript", "ss", str(script), plugin,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=1.2,
        )
        if loaded.returncode != 0:
            return ""
        payload = json.loads(loaded.stdout or "{}")
        script_id = payload.get("data", [None])[0] if isinstance(payload, dict) else None
        if script_id is None:
            return ""
        subprocess.run(
            ["busctl", "--user", "call", "org.kde.KWin", f"/Scripting/Script{int(script_id)}", "org.kde.kwin.Script", "run"],
            check=False,
            capture_output=True,
            text=True,
            timeout=1.2,
        )
        deadline = time.time() + 1.2
        while time.time() < deadline:
            journal = subprocess.run(
                ["journalctl", "--user", "-n", "30", "--no-pager", "-o", "cat"],
                check=False,
                capture_output=True,
                text=True,
                timeout=1.0,
            )
            for line in reversed((journal.stdout or "").splitlines()):
                if mark in line:
                    return line.strip()
            time.sleep(0.04)
        return ""
    except (FileNotFoundError, subprocess.SubprocessError, OSError, ValueError, json.JSONDecodeError):
        return ""
    finally:
        subprocess.run(
            ["busctl", "--user", "call", "org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting", "unloadScript", "s", plugin],
            check=False,
            capture_output=True,
            text=True,
            timeout=1.0,
        )
        script.unlink(missing_ok=True)


def screen_rect_for_output(name: str = "") -> tuple[int, int, int, int]:
    """Return (x, y, w, h) for a named Qt screen, else the primary screen."""
    screens = list(QGuiApplication.screens() or [])
    chosen = None
    wanted = (name or "").strip()
    if wanted:
        for screen in screens:
            if screen.name() == wanted:
                chosen = screen
                break
    if chosen is None:
        chosen = QGuiApplication.primaryScreen()
    if chosen is None and screens:
        chosen = screens[0]
    if chosen is None:
        return (0, 0, 1280, 720)
    geo = chosen.geometry()
    return (geo.x(), geo.y(), geo.width(), geo.height())


class IslandOverlay(QWidget):
    """Frameless always-on-top island. Toggle with F5; click raises the main window."""

    def __init__(self, on_activate: Callable[[], None] | None = None) -> None:
        super().__init__(None)
        self._on_activate = on_activate
        self._state = "idle"
        self._stt_level = 0.0
        self._tts_level = 0.0
        self._phase_t = 0.0
        self._width = float(PHASES["idle"][2])
        self._last_toggle = 0.0
        self._output = ""
        self.setObjectName("jarvisIsland")
        self.setWindowTitle("Jarvis")
        self.setWindowFlags(
            Qt.Tool
            | Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WA_AlwaysStackOnTop, True)
        self.setFocusPolicy(Qt.NoFocus)
        self._tick = QTimer(self)
        self._tick.setInterval(33)
        self._tick.timeout.connect(self._on_tick)
        self._follow = QTimer(self)
        self._follow.setInterval(_FOLLOW_MS)
        self._follow.timeout.connect(self._follow_output)
        self._restore_focus = False
        self._restore_id = ""
        self.resize(_MAX_PILL_W + _PAD * 2, _PILL_H + _PAD * 2)
        self.hide()

    def toggle(self) -> None:
        now = time.monotonic()
        if now - self._last_toggle < _TOGGLE_GAP_S:
            return
        self._last_toggle = now
        if self.isVisible():
            self.close_island()
            return
        self.open_island()

    def open_island(self) -> None:
        self._output = active_output_name()
        self._restore_id = active_window_id()
        self._restore_focus = bool(self._restore_id)
        self._place()
        self.show()
        self.raise_()
        self._tick.start()
        self._follow.start()
        QTimer.singleShot(40, self._pin_now)
        QTimer.singleShot(180, self._pin_now)
        self.update()

    def close_island(self) -> None:
        self._tick.stop()
        self._follow.stop()
        self.hide()

    def shutdown(self) -> None:
        self.close_island()
        self.close()

    def set_bridge_state(self, state: str) -> None:
        phase = island_phase(state)
        self._state = str(phase["state"])
        if phase["kind"] != "listen":
            self._stt_level = 0.0
        if phase["kind"] != "speak":
            self._tts_level = 0.0
        self.update()

    def set_audio_level(self, source: str, level: float) -> None:
        try:
            value = max(0.0, min(1.0, float(level)))
        except (TypeError, ValueError):
            value = 0.0
        if source == "stt":
            self._stt_level = value
        elif source == "tts":
            self._tts_level = value
        if self.isVisible():
            self.update()

    def apply_bridge_event(self, event: str, payload: Any) -> None:
        data = payload
        if isinstance(payload, str):
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                return
        if not isinstance(data, dict):
            return
        if event == "state":
            self.set_bridge_state(str(data.get("state") or "idle"))
        elif event == "audio":
            self.set_audio_level(str(data.get("source") or ""), data.get("level") or 0.0)

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton and self._on_activate is not None:
            self._on_activate()
        event.accept()

    def _on_tick(self) -> None:
        self._phase_t += 0.033
        target = float(island_phase(self._state)["width"])
        self._width += (target - self._width) * 0.28
        if abs(target - self._width) < 0.4:
            self._width = target
        if self.isVisible():
            self.update()

    def _follow_output(self) -> None:
        if not self.isVisible():
            return
        name = active_output_name()
        if name and name != self._output:
            self._output = name
            self._place()

    def _place(self) -> None:
        rect = screen_rect_for_output(self._output or active_output_name())
        x, y = island_origin(rect, self.width(), self.height())
        self.move(QPoint(x, y))
        self._pin_at(x, y)

    def _pin_now(self) -> None:
        if not self.isVisible():
            return
        rect = screen_rect_for_output(self._output or active_output_name())
        x, y = island_origin(rect, self.width(), self.height())
        self._pin_at(x, y)

    def _pin_at(self, x: int, y: int) -> None:
        if not self.isVisible():
            return
        result = pin_island_geometry(
            x,
            y,
            self.width(),
            self.height(),
            restore_focus=self._restore_focus,
            restore_id=self._restore_id,
        )
        if result and "missing" not in result:
            self._restore_focus = False

    def paintEvent(self, _event: Any) -> None:  # noqa: N802
        phase = island_phase(self._state)
        kind = str(phase["kind"])
        level = island_level(kind, self._stt_level, self._tts_level)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        pill_w = int(round(self._width))
        pill = QRect((self.width() - pill_w) // 2, _PAD, pill_w, _PILL_H)
        radius = _PILL_H / 2

        glow = QPainterPath()
        glow.addRoundedRect(pill.adjusted(-6, -5, 6, 7), radius + 6, radius + 6)
        pulse = 0.10 + 0.06 * (0.5 + 0.5 * math.sin(self._phase_t * (3.2 if kind != "bereit" else 1.4)))
        if kind in {"listen", "speak"}:
            pulse += 0.10 * level
        painter.fillPath(glow, QColor(0x19, 0xD3, 0xE6, int(255 * min(0.28, pulse))))

        body = QPainterPath()
        body.addRoundedRect(pill, radius, radius)
        painter.fillPath(body, _BG)
        rim = QPen(QColor(0x19, 0xD3, 0xE6, 150 if kind == "bereit" else 210))
        rim.setWidthF(1.2)
        painter.setPen(rim)
        painter.drawPath(body)

        # Faceted J mark — same cyan identity as the Core lattice, kept small.
        mark = QRect(pill.x() + 12, pill.y() + 11, 24, 24)
        painter.setPen(QPen(_CYAN, 1.4))
        painter.setBrush(QColor(0x19, 0xD3, 0xE6, 28))
        hexagon = QPainterPath()
        cx, cy, r = mark.center().x(), mark.center().y(), 10
        for i in range(6):
            angle = math.radians(-90 + i * 60)
            point = QPoint(int(cx + r * math.cos(angle)), int(cy + r * math.sin(angle)))
            if i == 0:
                hexagon.moveTo(point)
            else:
                hexagon.lineTo(point)
        hexagon.closeSubpath()
        painter.drawPath(hexagon)
        painter.setPen(_CYAN_SOFT)
        font = QFont("IBM Plex Sans", 9)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(mark, Qt.AlignCenter, "J")

        title = QFont("IBM Plex Sans", 10)
        title.setLetterSpacing(QFont.AbsoluteSpacing, 1.6)
        title.setBold(True)
        painter.setFont(title)
        painter.setPen(_INK)
        painter.drawText(QRect(pill.x() + 42, pill.y() + 6, 92, 18), Qt.AlignVCenter | Qt.AlignLeft, "JARVIS")

        status = QFont("IBM Plex Sans", 9)
        painter.setFont(status)
        painter.setPen(_CYAN_SOFT if kind != "bereit" else _MUTED)
        painter.drawText(QRect(pill.x() + 42, pill.y() + 23, 110, 16), Qt.AlignVCenter | Qt.AlignLeft, str(phase["label"]))

        self._paint_meter(painter, pill, kind, level)
        painter.end()

    def _paint_meter(self, painter: QPainter, pill: QRect, kind: str, level: float) -> None:
        right = pill.right() - 16
        mid = pill.center().y()
        if kind in {"listen", "speak"}:
            bars = 5
            gap = 4
            bar_w = 3
            total = bars * bar_w + (bars - 1) * gap
            x0 = right - total
            painter.setPen(Qt.NoPen)
            for i in range(bars):
                wave = 0.35 + 0.65 * abs(math.sin(self._phase_t * (7.5 if kind == "listen" else 5.2) + i * 0.7))
                height = 6 + int(16 * max(0.12, level) * wave)
                color = _CYAN_SOFT if kind == "speak" else _CYAN
                painter.setBrush(color)
                painter.drawRoundedRect(x0 + i * (bar_w + gap), mid - height // 2, bar_w, height, 1.4, 1.4)
            return
        if kind == "process":
            painter.setPen(Qt.NoPen)
            for i in range(3):
                travel = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(self._phase_t * 4.0 - i * 0.9))
                painter.setBrush(QColor(0x19, 0xD3, 0xE6, int(80 + 150 * travel)))
                painter.drawEllipse(QPoint(right - 28 + i * 12, mid), 3, 3)
            return
        if kind == "boot":
            painter.setPen(QPen(_CYAN, 1.6))
            painter.setBrush(Qt.NoBrush)
            span = int((self._phase_t * 180) % 360)
            painter.drawArc(right - 18, mid - 8, 16, 16, span * 16, 110 * 16)
            return
        # Idle / error: one quiet cyan point.
        painter.setPen(Qt.NoPen)
        painter.setBrush(_CYAN if kind != "error" else _CYAN_SOFT)
        painter.drawEllipse(QPoint(right - 6, mid), 3, 3)

"""F5 island overlay: state mapping, monitor placement, and shortcut wiring."""

from __future__ import annotations

import os
import threading
import time
import unittest
from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtWidgets import QApplication

from gui import InterruptShortcut
from island_overlay import (
    IslandOverlay,
    island_level,
    island_origin,
    island_phase,
)

ROOT = Path(__file__).resolve().parents[1]
DP3 = (0, 0, 1440, 2560)
DP2 = (1440, 499, 2560, 1440)


class IslandPhaseTests(unittest.TestCase):
    def test_voice_phases_stay_visually_distinct(self) -> None:
        listen = island_phase("listening")
        process = island_phase("transcribing")
        think = island_phase("thinking")
        speak = island_phase("speaking")
        self.assertEqual(listen["kind"], "listen")
        self.assertEqual(process["kind"], "process")
        self.assertEqual(think["kind"], "process")
        self.assertEqual(speak["kind"], "speak")
        self.assertNotEqual(listen["label"], speak["label"])
        self.assertNotEqual(listen["label"], process["label"])
        self.assertEqual(island_phase("idle")["label"], "Bereit")

    def test_levels_follow_the_active_source_only(self) -> None:
        self.assertEqual(island_level("listen", 0.7, 0.2), 0.7)
        self.assertEqual(island_level("speak", 0.7, 0.2), 0.2)
        self.assertEqual(island_level("process", 0.9, 0.9), 0.0)
        self.assertEqual(island_level("bereit", 1.0, 1.0), 0.0)


class IslandPlacementTests(unittest.TestCase):
    def test_centered_on_both_host_monitors(self) -> None:
        width, height = 300, 78
        x3, y3 = island_origin(DP3, width, height)
        x2, y2 = island_origin(DP2, width, height)
        self.assertEqual(y3, 12)
        self.assertEqual(y2, 499 + 12)
        self.assertEqual(x3, (1440 - width) // 2)
        self.assertEqual(x2, 1440 + (2560 - width) // 2)
        self.assertGreaterEqual(x3, 0)
        self.assertLessEqual(x3 + width, 1440)
        self.assertGreaterEqual(x2, 1440)
        self.assertLessEqual(x2 + width, 1440 + 2560)


class IslandShortcutContractTests(unittest.TestCase):
    def test_f5_binds_overlay_without_touching_emergency_stop(self) -> None:
        shortcut = (ROOT / "interrupt_shortcut.py").read_text(encoding="utf-8")
        gui = (ROOT / "gui.py").read_text(encoding="utf-8")
        overlay = (ROOT / "island_overlay.py").read_text(encoding="utf-8")
        self.assertIn("KEY_F5", shortcut)
        self.assertIn('"overlay"', shortcut)
        self.assertIn("overlayToggleRequested", gui)
        self.assertIn("IslandOverlay", gui)
        self.assertIn("pin_island_geometry", overlay)
        self.assertIn("active_window_id", overlay)
        self.assertIn("keepAbove", overlay)
        self.assertNotIn("toggleVoice", overlay)
        self.assertNotIn("desktop_control", overlay)
        self.assertNotIn("KEY_F12", shortcut)
        watchdog = (ROOT / "desktop_watchdog.py").read_text(encoding="utf-8")
        self.assertIn("Meta+Shift+F12", (ROOT / "desktop_runtime.py").read_text(encoding="utf-8"))
        self.assertIn("emergency stop", watchdog)

    def test_overlay_dispatch_does_not_start_voice(self) -> None:
        seen: list[str] = []
        shortcut = InterruptShortcut(
            lambda: seen.append("interrupt"),
            lambda _status: None,
            lambda: seen.append("fast"),
            lambda: seen.append("big"),
            lambda: seen.append("overlay"),
        )
        shortcut.dispatch("overlay")
        shortcut.dispatch("fast")
        self.assertEqual(seen, ["overlay", "fast"])


class _OverlayHost(QObject):
    overlayToggleRequested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.overlay = IslandOverlay()
        self.overlayToggleRequested.connect(self.overlay.toggle)
        self.voice_started = False

    @Slot()
    def toggleVoice(self) -> None:
        self.voice_started = True


class IslandWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ["JARVIS_ISLAND_PIN"] = "0"
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self) -> None:
        overlay = getattr(self, "overlay", None)
        if overlay is not None:
            overlay.shutdown()

    def test_toggle_opens_and_closes_without_starting_voice(self) -> None:
        host = _OverlayHost()
        self.overlay = host.overlay
        host.overlayToggleRequested.emit()
        self.app.processEvents()
        self.assertTrue(host.overlay.isVisible())
        host.overlay.set_bridge_state("listening")
        host.overlay.set_audio_level("stt", 0.6)
        self.assertEqual(host.overlay._state, "listening")
        host.overlay.set_bridge_state("speaking")
        host.overlay.set_audio_level("tts", 0.4)
        self.assertEqual(host.overlay._state, "speaking")
        # Second toggle must wait out the duplicate-press guard.
        time.sleep(0.2)
        host.overlayToggleRequested.emit()
        self.app.processEvents()
        self.assertFalse(host.overlay.isVisible())
        self.assertFalse(host.voice_started)

    def test_background_toggle_lands_on_qt_thread(self) -> None:
        host = _OverlayHost()
        self.overlay = host.overlay
        worker = threading.Thread(target=host.overlayToggleRequested.emit, name="jarvis-overlay-test")
        worker.start()
        deadline = time.monotonic() + 2.0
        while not host.overlay.isVisible() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        worker.join(timeout=1.0)
        self.assertTrue(host.overlay.isVisible())
        self.assertFalse(host.voice_started)


if __name__ == "__main__":
    unittest.main()

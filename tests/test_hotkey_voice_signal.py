"""Thread-sichere Hotkey→toggleVoice-Anbindung ohne vollständigen Bridge-Start."""

from __future__ import annotations

import threading
import time
import unittest

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtWidgets import QApplication

from gui import GlobalHotkey


class _VoiceHost(QObject):
    """Minimaler Spiegel der Bridge-Hotkey-Verdrahtung."""

    voiceToggleRequested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.threads: list[int] = []
        self.voice_active = False
        self.voiceToggleRequested.connect(self.toggleVoice)

    @Slot()
    def toggleVoice(self) -> None:
        self.calls += 1
        self.threads.append(threading.get_ident())
        self.voice_active = not self.voice_active


class HotkeyVoiceSignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_signal_aus_hintergrundthread_ruft_toggle_auf_hauptthread(self) -> None:
        host = _VoiceHost()
        main_thread = threading.get_ident()

        def fire() -> None:
            host.voiceToggleRequested.emit()
            host.voiceToggleRequested.emit()

        worker = threading.Thread(target=fire, name="jarvis-hotkey-test")
        worker.start()
        deadline = time.monotonic() + 2.0
        while host.calls < 2 and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        worker.join(timeout=1.0)

        self.assertEqual(host.calls, 2)
        self.assertFalse(host.voice_active)  # an → aus
        self.assertTrue(host.threads)
        self.assertTrue(all(thread_id == main_thread for thread_id in host.threads))

    def test_global_hotkey_callback_loest_dieselbe_signal_kette_aus(self) -> None:
        host = _VoiceHost()
        hotkey = GlobalHotkey(
            host.voiceToggleRequested.emit,
            lambda: None,
            lambda: None,
            lambda _status: None,
        )
        hotkey.on_voice()  # direkter Callback wie vom pynput-Listener
        hotkey.on_voice()

        deadline = time.monotonic() + 2.0
        while host.calls < 2 and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)

        self.assertEqual(host.calls, 2)
        self.assertFalse(host.voice_active)

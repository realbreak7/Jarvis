"""Central interrupt: phrases, desktop cancel generation, and stop controls."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from desktop_session import DesktopSession
from gui import Bridge

ROOT = Path(__file__).resolve().parents[1]


class InterruptPhraseTests(unittest.TestCase):
    def test_stop_phrases(self) -> None:
        self.assertTrue(Bridge._is_voice_stop_phrase("Okay, reicht"))
        self.assertTrue(Bridge._is_voice_stop_phrase("Jarvis, stopp"))
        self.assertTrue(Bridge._is_voice_stop_phrase("Jarvis stop"))
        self.assertTrue(Bridge._is_voice_stop_phrase("Javis. Stopp."))
        self.assertTrue(Bridge._is_hard_stop_phrase("Jarvis, stopp!"))
        self.assertFalse(Bridge._is_hard_stop_phrase("Okay, reicht"))
        self.assertFalse(Bridge._is_voice_stop_phrase("Öffne Discord"))
        self.assertTrue(Bridge._contains_stop_phrase("ähm Jarvis stopp bitte"))
        self.assertFalse(Bridge._contains_stop_phrase("Öffne Discord"))
        self.assertTrue(Bridge._stop_listen_accepts("Ja, wiss. Stopp."))
        self.assertTrue(Bridge._stop_listen_accepts("Okay, reicht."))
        self.assertFalse(Bridge._stop_listen_accepts("Der Mond ist ein felsiger Himmelskörper"))

    def test_barge_transcript_becomes_the_next_request(self) -> None:
        interrupted: list[str | None] = []
        started: list[str] = []
        bridge = SimpleNamespace(
            _stop_listen=True,
            _pending_barge_listen=True,
            _voice_session=True,
            _presentation_open=False,
            _active_stream_id=None,
            _tts_active=False,
            state="listening",
            voice=_Voice(),
            _voice_latency=SimpleNamespace(mark=lambda *_a, **_k: None),
            _stt_cold=False,
            voice_queue=[],
        )
        bridge._is_voice_stop_phrase = Bridge._is_voice_stop_phrase
        bridge._is_hard_stop_phrase = Bridge._is_hard_stop_phrase
        bridge._is_presentation_dismiss = Bridge._is_presentation_dismiss
        bridge._interrupt_current = lambda message: interrupted.append(message)
        bridge.set_state = lambda state: setattr(bridge, "state", state)
        bridge._enqueue_voice_chunk = lambda text: started.append(text)
        bridge._schedule_voice_resume = lambda: None
        Bridge._voice_transcript(bridge, "Wie ist das Wetter?")
        self.assertEqual(interrupted, [])
        self.assertEqual(started, ["Wie ist das Wetter?"])
        bridge._pending_barge_listen = True
        Bridge._voice_transcript(bridge, "Jarvis, stopp.")
        self.assertEqual(interrupted, [])
        self.assertEqual(started, ["Wie ist das Wetter?"])


class _Voice:
    mode = "idle"
    _last_finalize_meta: dict = {}

    def start(self, **_kwargs) -> None:
        self.mode = "listen"

    def stop(self, **_kwargs) -> None:
        self.mode = "idle"


class DesktopCancelTests(unittest.TestCase):
    def test_interrupt_blocks_the_cancelled_turn_until_a_new_turn(self) -> None:
        session = DesktopSession()
        session.begin_turn("Öffne KWrite")
        session.bound_turn = "turn-1"
        session.request_interrupt()
        self.assertTrue(session._interrupted())
        blocked = session.control("launch", {"name": "KWrite"})
        self.assertTrue(blocked.get("cancelled"))
        session.begin_turn("Öffne KWrite")
        self.assertFalse(session._interrupted())

    def test_late_tool_from_cancelled_turn_is_rejected(self) -> None:
        from desktop_tools import _bind_turn
        from web_tools import ToolContext

        session_prompt = "Öffne KWrite"
        ctx = ToolContext(extra={"user_prompt": session_prompt, "desktop_turn": "turn-late"})
        self.assertTrue(_bind_turn(ctx))
        from desktop_session import get_session

        get_session().request_interrupt()
        self.assertFalse(_bind_turn(ctx))


class CancelledPlaybackTests(unittest.TestCase):
    def test_qwen_cancel_blocks_late_pcm_reopen(self) -> None:
        import threading
        from unittest.mock import MagicMock

        from qwen_tts_service import QwenTTSService

        service = object.__new__(QwenTTSService)
        service._stopped = False
        service._pcm_player = None
        service._pcm_lock = threading.Lock()
        service._pcm_allowed = True
        service._output_gen = 1
        service._request_lock = threading.Lock()
        service._active_request = 6
        service._chunk_grouper = MagicMock()
        service._release_chunk_hold_after_enqueue = False
        service._loop = MagicMock()
        service._cancel_future = None
        opened: list[str] = []
        service._ensure_pcm_output = lambda: opened.append("open")
        service._halt_pcm_output = lambda: opened.append("halt")
        def _drop_coro(coro, _loop):
            coro.close()
            return MagicMock()

        with patch("qwen_tts_service.asyncio.run_coroutine_threadsafe", side_effect=_drop_coro):
            QwenTTSService.cancel(service, 6, wait=False)
        self.assertFalse(service._pcm_allowed)
        self.assertIsNone(service._active_request)
        self.assertIn("halt", opened)
        self.assertEqual(service._output_gen, 2)


class StopControlContractTests(unittest.TestCase):
    def test_chat_and_core_expose_stop(self) -> None:
        html = (ROOT / "assets" / "app.html").read_text(encoding="utf-8")
        frontend = (ROOT / "assets" / "js" / "app.js").read_text(encoding="utf-8")
        bridge = (ROOT / "gui.py").read_text(encoding="utf-8")
        self.assertIn('id="chatStop"', html)
        self.assertIn('id="coreStop"', html)
        self.assertIn("bridge?.cancelStream()", frontend)
        self.assertIn('"jarvis", "javis", "jarwis"', bridge)
        self.assertIn("def cancelStream", bridge)
        shortcut = (ROOT / "interrupt_shortcut.py").read_text(encoding="utf-8")
        self.assertNotIn("Meta+Shift+F11", shortcut)
        self.assertIn("KEY_PGUP", shortcut)
        self.assertIn("KEY_F2", shortcut)
        self.assertIn("KEY_F3", shortcut)
        self.assertIn("KEY_F5", shortcut)
        self.assertIn("overlay", shortcut)
        watchdog = (ROOT / "desktop_watchdog.py").read_text(encoding="utf-8")
        self.assertIn("Meta+Shift+F12", (ROOT / "desktop_runtime.py").read_text(encoding="utf-8"))
        self.assertIn("emergency stop", watchdog)


if __name__ == "__main__":
    unittest.main()

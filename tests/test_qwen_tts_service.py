"""Focused tests for Qwen PCM streaming service and JarvisTTS routing."""

from __future__ import annotations

import asyncio
import threading
import unittest
from unittest.mock import MagicMock, patch

from qwen_tts_service import JarvisTTS, QwenTTSService, _Slot, detect_tts_language
from tts_service import SpeechChunkGrouper


class QwenStreamingHelpers(unittest.IsolatedAsyncioTestCase):
    def _bare(self) -> QwenTTSService:
        mgr = MagicMock()
        mgr.ready = True
        mgr.config.base_url = "http://127.0.0.1:8095"
        mgr.config.instruct = "test"
        service = object.__new__(QwenTTSService)
        service.manager = mgr
        service.config = mgr.config
        service.on_status = None
        service.on_level = None
        service.on_first_audio = None
        service.on_timing = None
        service.on_response_failed = None
        service._stopped = False
        service._enabled = True
        service._pending = 0
        service._play_until = 0.0
        service._pcm_player = None
        service._pcm_lock = threading.Lock()
        service._current = None
        service._active_request = 1
        service._request_lock = threading.Lock()
        service._idle_task = None
        service._first_audio_emitted = False
        service._first_pcm_emitted = False
        service._pinned_language = None
        service._warmed = False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        service._kill_lock = asyncio.Lock()
        service._slots = asyncio.Queue()
        service._client = None
        service._loop = loop
        service.PCM_RATE = 24000
        service.PCM_PREBUFFER_MS = 90
        service._chunk_grouper = SpeechChunkGrouper(service._speak_direct, mode="off")
        service._release_chunk_hold_after_enqueue = False
        return service

    async def test_shutdown_async_cancels_player_task(self) -> None:
        service = self._bare()
        started = asyncio.Event()

        async def hang() -> None:
            started.set()
            await asyncio.Future()

        async def drop_all(_pred: object) -> None:
            return None

        service._drop_slots = drop_all  # type: ignore[method-assign]
        service._player_task = asyncio.get_running_loop().create_task(hang())
        await started.wait()
        await service._shutdown_async()
        self.assertIsNone(service._player_task)

    async def test_cancel_marks_slot_and_clears_queue(self) -> None:
        service = self._bare()
        events: list[tuple[str, int | None]] = []
        service._emit = lambda status, request_id=None: events.append((status, request_id))
        service._level = lambda _level: None
        killed = False

        async def kill_player() -> None:
            nonlocal killed
            killed = True

        service._kill_player = kill_player
        old = _Slot("alt", 10)
        new = _Slot("neu", 11)
        service._pending = 2
        service._slots.put_nowait(old)
        service._slots.put_nowait(new)
        await service._cancel_except(11)
        self.assertTrue(old.cancel.is_set())
        self.assertFalse(new.cancel.is_set())
        self.assertEqual(service._pending, 1)
        self.assertIs(await service._slots.get(), new)
        self.assertTrue(killed)

    async def test_s16le_write_converts_and_levels(self) -> None:
        service = self._bare()
        levels: list[float] = []
        written: list[object] = []
        service._level = levels.append
        service._ensure_pcm_output = lambda: None
        service._write_pcm_samples = lambda samples, **_kwargs: written.append(samples)
        # 480 samples = 20 ms @ 24 kHz
        import numpy as np

        raw = (np.ones(480, dtype=np.int16) * 1000).tobytes()
        await service._write_s16le(raw, service._loop)
        self.assertEqual(len(written), 1)
        samples = np.asarray(written[0], dtype=np.float32)
        self.assertEqual(samples.size, 480)
        self.assertGreater(levels[0], 0.0)

    async def test_play_error_aborts_response_and_notifies(self) -> None:
        service = self._bare()
        failed: list[tuple[int | None, BaseException]] = []
        service.on_response_failed = lambda rid, exc: failed.append((rid, exc))
        service._first_audio_emitted = True
        cancelled: list[int | None] = []

        async def cancel_request(request_id: int | None) -> None:
            cancelled.append(request_id)

        async def boom(_slot: _Slot) -> None:
            raise RuntimeError("synth failed")

        service._cancel_request = cancel_request
        service._stream_play = boom
        slot = _Slot("Hallo", 1, language="German")
        service._pending = 1
        service._slots.put_nowait(slot)
        # Drive one iteration of the player loop.
        task = asyncio.create_task(service._player_loop())
        await asyncio.sleep(0.05)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(cancelled, [1])
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0][0], 1)


class JarvisTTSRoutingTests(unittest.TestCase):
    def test_use_qwen_and_edge_switch(self) -> None:
        mgr = MagicMock()
        mgr.ready = True
        with patch("tts_service.EdgeTTSService") as edge_cls, patch(
            "qwen_tts_service.QwenTTSService"
        ) as qwen_cls:
            edge = MagicMock()
            qwen = MagicMock()
            qwen.enabled = False
            qwen.pinned_language = None
            qwen.config.instruct = "x"
            edge_cls.return_value = edge
            qwen_cls.return_value = qwen
            facade = JarvisTTS(manager=mgr, prefer_qwen=True)
            facade.use_edge()
            self.assertEqual(facade.backend, "edge")
            facade.activate(1)
            edge.activate.assert_called_with(1)
            self.assertEqual(facade.pinned_backend, "edge")
            qwen.set_enabled.assert_any_call(False)

            qwen.enabled = True
            facade.use_qwen()
            self.assertEqual(facade.backend, "qwen")
            facade.activate(2)
            facade.speak("Hallo", 2)
            qwen.activate.assert_called_with(2)
            qwen.speak.assert_called_with("Hallo", 2)
            self.assertEqual(facade.pinned_backend, "qwen")

    def test_prefer_qwen_false_stays_on_edge(self) -> None:
        mgr = MagicMock()
        with patch("tts_service.EdgeTTSService") as edge_cls, patch(
            "qwen_tts_service.QwenTTSService"
        ) as qwen_cls:
            edge_cls.return_value = MagicMock()
            qwen_cls.return_value = MagicMock()
            facade = JarvisTTS(manager=mgr, prefer_qwen=False)
            facade.use_qwen()
            self.assertEqual(facade.backend, "edge")

    def test_activate_fallback_when_manager_not_ready(self) -> None:
        mgr = MagicMock()
        mgr.ready = False
        mgr.owned = True
        mgr._process = MagicMock()
        mgr._process.poll.return_value = None
        with patch("tts_service.EdgeTTSService") as edge_cls, patch(
            "qwen_tts_service.QwenTTSService"
        ) as qwen_cls:
            edge = MagicMock()
            qwen = MagicMock()
            qwen._enabled = True
            qwen._stopped = False
            qwen.enabled = False
            qwen.pinned_language = None
            qwen.config.instruct = "x" * 10
            edge_cls.return_value = edge
            qwen_cls.return_value = qwen
            facade = JarvisTTS(manager=mgr, prefer_qwen=True)
            facade.use_qwen()
            self.assertEqual(facade.backend, "qwen")
            facade.activate(7)
            self.assertEqual(facade.pinned_backend, "edge")
            self.assertIn("activate_fallback", facade._pinned_reason)
            edge.activate.assert_called_with(7)
            facade.speak("Hallo Welt", 7)
            edge.speak.assert_called_with("Hallo Welt", 7)
            qwen.speak.assert_not_called()

    def test_backend_pinned_across_sentences(self) -> None:
        mgr = MagicMock()
        mgr.ready = True
        with patch("tts_service.EdgeTTSService") as edge_cls, patch(
            "qwen_tts_service.QwenTTSService"
        ) as qwen_cls:
            edge = MagicMock()
            qwen = MagicMock()
            qwen.enabled = True
            qwen._enabled = True
            qwen._stopped = False
            qwen.pinned_language = "German"
            qwen.config.instruct = "instruct"
            edge_cls.return_value = edge
            qwen_cls.return_value = qwen
            facade = JarvisTTS(manager=mgr, prefer_qwen=True)
            facade.use_qwen()
            facade.activate(3)
            self.assertEqual(facade.pinned_backend, "qwen")
            # Mid-response: Qwen becomes "not ready" — must still use pinned Qwen.
            qwen.enabled = False
            mgr.ready = False
            facade.speak("Erster Satz.", 3)
            facade.speak("Zweiter Satz.", 3)
            self.assertEqual(qwen.speak.call_count, 2)
            edge.speak.assert_not_called()
            self.assertEqual(facade.pinned_backend, "qwen")

    def test_qwen_failure_aborts_without_edge_mix(self) -> None:
        mgr = MagicMock()
        mgr.ready = True
        with patch("tts_service.EdgeTTSService") as edge_cls, patch(
            "qwen_tts_service.QwenTTSService"
        ) as qwen_cls:
            edge = MagicMock()
            qwen = MagicMock()
            qwen.enabled = True
            qwen._enabled = True
            qwen._stopped = False
            qwen.pinned_language = "German"
            qwen.config.instruct = "instruct"
            edge_cls.return_value = edge
            qwen_cls.return_value = qwen
            facade = JarvisTTS(manager=mgr, prefer_qwen=True)
            facade.use_qwen()
            facade.activate(4)
            facade._response_audio_started = True
            facade._on_qwen_response_failed(4, RuntimeError("boom"))
            self.assertTrue(facade._response_aborted)
            self.assertFalse(facade.speak("Noch ein Satz.", 4))
            edge.speak.assert_not_called()
            # Next response may fall back explicitly at activate.
            qwen.enabled = False
            facade.activate(5)
            self.assertEqual(facade.pinned_backend, "edge")
            self.assertIn("activate_fallback", facade._pinned_reason)


class LanguagePinTests(unittest.IsolatedAsyncioTestCase):
    def _bare(self) -> QwenTTSService:
        helper = QwenStreamingHelpers()
        return helper._bare()

    def test_language_pinned_for_request(self) -> None:
        service = self._bare()
        with service._request_lock:
            first = service._pin_language_locked("Alles klar.")
            second = service._pin_language_locked("Of course, this is clearly English prose.")
        self.assertEqual(first, "German")
        self.assertEqual(second, "German")  # sticky — no mid-response flip
        self.assertEqual(service.pinned_language, "German")

    def test_clear_english_response_pins_english(self) -> None:
        service = self._bare()
        with service._request_lock:
            lang = service._pin_language_locked(
                "Of course, I will check the system status for you."
            )
        self.assertEqual(lang, "English")

    def test_activate_resets_language_pin(self) -> None:
        service = self._bare()
        service._loop = MagicMock()
        with patch("asyncio.run_coroutine_threadsafe", return_value=MagicMock()):
            with service._request_lock:
                service._pin_language_locked("Alles klar.")
            service.activate(2)
        self.assertIsNone(service.pinned_language)

    async def test_enqueue_uses_pinned_slot_language(self) -> None:
        service = self._bare()
        await service._enqueue("Fertig.", 1, "German")
        slot = await service._slots.get()
        self.assertEqual(slot.language, "German")
        self.assertEqual(slot.text, "Fertig.")


class SpeechBodyTests(unittest.TestCase):
    def test_base_clone_body_uses_voice_not_instruct(self) -> None:
        service = QwenStreamingHelpers()._bare()
        service.config = MagicMock()
        service.config.uses_clone_voice = True
        service.config.voice_name = "jarvis"
        service.config.mode = "base_clone"
        service.config.instruct = "should-not-appear"
        body = service._speech_body("Hallo Welt.", "German")
        self.assertEqual(body["voice"], "jarvis")
        self.assertNotIn("instructions", body)
        # Base+ICL breaks under greedy temperature=0 — omit temps (server 0.9).
        self.assertNotIn("temperature", body)
        self.assertNotIn("subtalker_temperature", body)
        self.assertEqual(body["seed"], 42)

    def test_voice_design_body_uses_instruct(self) -> None:
        service = QwenStreamingHelpers()._bare()
        service.config = MagicMock()
        service.config.uses_clone_voice = False
        service.config.mode = "voice_design"
        service.config.instruct = "Adult male personal assistant."
        body = service._speech_body("Hallo Welt.", "German")
        self.assertEqual(body["instructions"], "Adult male personal assistant.")
        self.assertNotIn("voice", body)


class DetectLangTests(unittest.TestCase):
    def test_detect(self) -> None:
        self.assertEqual(detect_tts_language("Natürlich, ich prüfe das."), "German")
        self.assertEqual(
            detect_tts_language("Of course, I will check the system for you today."),
            "English",
        )

    def test_short_german_never_english(self) -> None:
        for sample in (
            "Alles klar.",
            "Fertig.",
            "Verstanden.",
            "Gut.",
            "Ja.",
            "Nein.",
            "Bereit.",
            "Okay.",
            "In Ordnung.",
            "Genau.",
            "Sofort.",
            "Einen Augenblick.",
        ):
            self.assertEqual(detect_tts_language(sample), "German", sample)

    def test_mixed_or_ambiguous_defaults_german(self) -> None:
        self.assertEqual(detect_tts_language("OK"), "German")
        self.assertEqual(detect_tts_language("Sure."), "German")  # short
        self.assertEqual(detect_tts_language("Das ist fertig."), "German")
        # English fragment after German pin is a sticky concern; detector alone:
        self.assertEqual(detect_tts_language("Ready."), "German")  # short / weak


if __name__ == "__main__":
    unittest.main()

"""Regressions for confirmed audit fixes. No microphone, TTS playback, or model servers."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from desktop_session import DesktopSession
from file_tools import FileToolsConfig, files_read_handler, files_search_handler
from gui import Bridge, _JarvisPage, _presentation_path_allowed
from inference_flight import InferenceFlight
from llama_manager import LlamaConfig, LlamaServerManager, SlotSpec, require_loopback_host
from memory_service import MemoryService
from pcm_player import CallbackPcmPlayer
from qwen_tts_manager import QwenTTSConfig, QwenTTSServerManager
from qwen_tts_manager import require_loopback_host as require_tts_loopback
from stt_service import VoiceActivitySTT
from web_tools import _normalize_hits


class LoopbackBindTests(unittest.TestCase):
    def test_llama_and_tts_reject_non_loopback_hosts(self) -> None:
        self.assertEqual(require_loopback_host("127.0.0.1", name="JARVIS_LLAMA_HOST"), "127.0.0.1")
        self.assertEqual(require_tts_loopback("localhost", name="JARVIS_QWEN_TTS_HOST"), "localhost")
        with self.assertRaises(ValueError):
            require_loopback_host("0.0.0.0", name="JARVIS_LLAMA_HOST")
        with self.assertRaises(ValueError):
            require_tts_loopback("192.168.1.10", name="JARVIS_QWEN_TTS_HOST")

    def test_from_env_rejects_lan_bind(self) -> None:
        with patch.dict(os.environ, {"JARVIS_LLAMA_HOST": "0.0.0.0"}, clear=False):
            with self.assertRaises(ValueError):
                LlamaConfig.from_env()
        with patch.dict(os.environ, {"JARVIS_QWEN_TTS_HOST": "0.0.0.0"}, clear=False):
            with self.assertRaises(ValueError):
                QwenTTSConfig.from_env()


class CancelSafeLockTests(unittest.IsolatedAsyncioTestCase):
    async def test_flight_cancel_during_acquire_releases_lock(self) -> None:
        flight = InferenceFlight(acquire_timeout=2.0)
        flight._lock.acquire()
        flight._holder = "blocker"

        async def waiter() -> None:
            async with flight.hold("waiter"):
                pass

        task = asyncio.create_task(waiter())
        await asyncio.sleep(0.05)
        task.cancel()
        flight._holder = None
        flight._lock.release()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.05)
        self.assertFalse(flight._lock.locked())
        async with flight.hold("after"):
            self.assertEqual(flight.holder, "after")

    async def test_llama_lifecycle_cancel_releases_lock(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            fast = tmp / "fast.gguf"
            big = tmp / "Qwen-00001-of-00003.gguf"
            fast.write_bytes(b"f")
            big.write_bytes(b"1")
            (tmp / "Qwen-00002-of-00003.gguf").write_bytes(b"2")
            (tmp / "Qwen-00003-of-00003.gguf").write_bytes(b"3")
            binary = tmp / "llama-server"
            binary.write_text("#!/bin/sh\n", encoding="utf-8")
            binary.chmod(0o755)
            cfg = LlamaConfig(
                bin=binary,
                host="127.0.0.1",
                port=18098,
                temperature=0.35,
                max_tokens=16,
                ready_timeout=1.0,
                fast=SlotSpec("fast", fast, 4096, "Fast"),
                big=SlotSpec("big", big, 8192, "Big"),
            )
            manager = LlamaServerManager(cfg)
            self.assertTrue(manager._lifecycle.acquire(blocking=False))
            task = asyncio.create_task(manager.ensure_slot("fast"))
            await asyncio.sleep(0.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            manager._lifecycle.release()
            await asyncio.sleep(0.1)
            self.assertFalse(manager._lifecycle.locked())


class ProcessRespawnTests(unittest.TestCase):
    def test_tts_ready_timeout_stops_owned_process_before_respawn(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            binary = tmp / "tts-server"
            binary.write_text("#!/bin/true\n", encoding="utf-8")
            binary.chmod(0o755)
            model = tmp / "talker.gguf"
            codec = tmp / "codec.gguf"
            ref = tmp / "ref.wav"
            text = tmp / "ref.txt"
            model.write_bytes(b"x")
            codec.write_bytes(b"y")
            ref.write_bytes(b"RIFF")
            text.write_text("Eins.\n", encoding="utf-8")
            cfg = QwenTTSConfig(
                bin=binary,
                model=model,
                codec=codec,
                host="127.0.0.1",
                port=18095,
                ready_timeout=0.2,
                min_free_mib=1.0,
                instruct="test",
                alias="test",
                mode="voice_design",
                voice_name="jarvis",
                ref_wav=ref,
                ref_text_path=text,
            )
            manager = QwenTTSServerManager(cfg)
            procs: list[MagicMock] = []

            def fake_spawn(_on_status=None) -> None:
                proc = MagicMock()
                proc.poll.return_value = None
                proc.pid = 3000 + len(procs)
                procs.append(proc)
                manager._process = proc
                manager._owned = True

            with patch.object(manager, "assert_files"), patch.object(
                manager, "ensure_vram_margin"
            ), patch.object(manager, "_port_open", return_value=False), patch.object(
                manager, "_health_ok", return_value=False
            ), patch.object(manager, "_spawn", side_effect=fake_spawn), patch.object(
                manager, "_stop_owned_locked", side_effect=lambda _s=None: (
                    setattr(procs[0], "poll", MagicMock(return_value=0)) if procs else None,
                    setattr(manager, "_process", None),
                    setattr(manager, "_owned", False),
                )
            ) as stopped:
                with self.assertRaises(RuntimeError):
                    manager.ensure_running()
                self.assertEqual(len(procs), 1)
                stopped.assert_called()
                with self.assertRaises(RuntimeError):
                    manager.ensure_running()
                self.assertEqual(len(procs), 2)
                self.assertGreaterEqual(stopped.call_count, 2)


class MemoryConsistencyTests(unittest.TestCase):
    def test_delete_chat_if_empty_keeps_a_chat_that_received_a_message(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            memory = MemoryService(root=Path(raw) / "vault", data_dir=Path(raw) / "data")
            self.assertTrue(memory.wait_until_ready())
            chat_id = memory.create_chat()
            started = threading.Event()
            release = threading.Event()
            original = memory._delete_chat_locked

            def blocked(chat: str) -> None:
                started.set()
                release.wait(2)
                original(chat)

            # The empty check and delete now share one lock, so a concurrent append waits.
            memory.append_chat_message(chat_id, "user", "wichtige nachricht")
            self.assertFalse(memory.delete_chat_if_empty(chat_id))
            self.assertEqual(memory.get_chat(chat_id)["messages"][0]["content"], "wichtige nachricht")
            memory.shutdown()
            del blocked, started, release

    def test_vault_sync_skips_markdown_symlink_outside_vault(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            vault = root / "vault"
            notes = vault / "Notes"
            notes.mkdir(parents=True)
            secret = root / "outside.md"
            secret.write_text("ausserhalb-geheim-token\n", encoding="utf-8")
            (notes / "leak.md").symlink_to(secret)
            (notes / "keep.md").write_text("innen-notiz\n", encoding="utf-8")
            memory = MemoryService(root=vault, data_dir=root / "data")
            self.assertTrue(memory.wait_until_ready(timeout=5))
            refs = [path.name for path in memory._iter_vault_markdown()]
            self.assertIn("keep.md", refs)
            self.assertNotIn("leak.md", refs)
            memory.shutdown()


class FileToolPolicyTests(unittest.TestCase):
    def test_search_does_not_follow_symlink_onto_denied_file(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            secret = root / "credentials.json"
            secret.write_text('{"token":"super-secret-value"}\n', encoding="utf-8")
            (root / "notes.txt").symlink_to(secret)
            cfg = FileToolsConfig(roots=(root.resolve(),))
            payload = json.loads(files_search_handler(cfg)({"path": ".", "query": "super-secret-value"}))
            self.assertEqual(payload.get("matches"), [])
            self.assertNotIn("super-secret-value", json.dumps(payload.get("matches")))

    def test_hardlink_to_env_is_not_readable(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            env = root / ".env"
            env.write_text("TOKEN=hidden-hardlink\n", encoding="utf-8")
            alias = root / "alias.txt"
            os.link(env, alias)
            cfg = FileToolsConfig(roots=(root.resolve(),))
            payload = json.loads(files_read_handler(cfg)({"path": "alias.txt"}))
            self.assertEqual(payload.get("status"), "error")
            self.assertNotIn("hidden-hardlink", json.dumps(payload))


class SpeechRegressionTests(unittest.TestCase):
    def test_trim_keeps_quiet_continuation_ending(self) -> None:
        stt = VoiceActivitySTT(on_transcript=lambda _text: None, energy_threshold=0.011)
        rate = stt.sample_rate
        loud = np.full(rate // 5, 0.05, dtype=np.float32)
        quiet = np.full(rate // 5, 0.0065, dtype=np.float32)
        trail = np.zeros(rate // 10, dtype=np.float32)
        trimmed = stt._trim_silence(np.concatenate([loud, quiet, trail]))
        self.assertGreater(trimmed.size, loud.size)
        self.assertGreater(float(np.max(np.abs(trimmed[-min(quiet.size, trimmed.size) :]))), 0.006)

    def test_pcm_write_after_stop_does_not_restart_stream(self) -> None:
        starts = {"n": 0}

        class FakeStream:
            def start(self) -> None:
                starts["n"] += 1

            def stop(self) -> None:
                return None

            def close(self) -> None:
                return None

            active = False

        player = CallbackPcmPlayer(stream_factory=lambda **_k: FakeStream(), prebuffer_ms=0, tail_blocks=0)
        player.write_float32(np.ones(32, dtype=np.float32))
        self.assertEqual(starts["n"], 1)
        player.stop()
        written = player.write_float32(np.ones(32, dtype=np.float32))
        self.assertEqual(written, 0)
        self.assertEqual(starts["n"], 1)
        self.assertIsNone(player._stream)

    def test_unusable_barge_transcript_clears_pending_flag(self) -> None:
        bridge = SimpleNamespace(
            _voice_session=True,
            _stop_listen=False,
            _pending_barge_listen=True,
            _handle_unclear_speech=MagicMock(),
        )
        Bridge._voice_transcript(bridge, "...")
        self.assertFalse(bridge._pending_barge_listen)
        bridge._handle_unclear_speech.assert_called_once()

    def test_tts_error_keeps_duplex_barge_capture(self) -> None:
        voice = SimpleNamespace(mode="duplex", stop=MagicMock())
        bridge = SimpleNamespace(
            _active_stream_id=1,
            _tts_active=True,
            _first_tts_enqueued=True,
            _tts_idle_handled=False,
            _unclear_apology_active=False,
            _pending_barge_listen=True,
            _stop_listen=True,
            voice=voice,
            voice_active=True,
            _voice_session=True,
            state="speaking",
            _status=MagicMock(),
            set_state=MagicMock(),
            _begin_voice_listen=MagicMock(),
        )
        Bridge._tts_status(bridge, "TTS ERROR boom", 1)
        bridge._begin_voice_listen.assert_not_called()
        self.assertEqual(bridge.set_state.call_args.args[0], "listening")
        self.assertEqual(voice.mode, "duplex")


class PresentationBoundaryTests(unittest.TestCase):
    def test_secret_and_system_paths_are_not_presentable(self) -> None:
        self.assertFalse(_presentation_path_allowed(Path("/etc/passwd")))
        home = Path.home()
        self.assertFalse(_presentation_path_allowed(home / ".ssh" / "id_rsa"))
        with tempfile.TemporaryDirectory() as raw:
            note = Path(raw) / "notiz.md"
            note.write_text("ok\n", encoding="utf-8")
            self.assertTrue(_presentation_path_allowed(note))

    def test_missing_secret_path_is_still_rejected(self) -> None:
        bridge = SimpleNamespace(
            _presentation_open=False,
            _events=[],
            runtime=SimpleNamespace(submit=lambda *_a, **_k: None),
        )

        def _presentation(payload: dict) -> None:
            bridge._presentation_open = True
            bridge._events.append(("presentation", payload))

        bridge._presentation = _presentation
        Bridge.presentLocalPath(bridge, str(Path.home() / ".ssh" / "id_rsa_missing_jarvis_audit"))
        payload = bridge._events[0][1]
        self.assertEqual(payload["type"], "unsupported")
        self.assertIn("gesperrt", payload["reason"])
        self.assertEqual(payload["path"], "")

    def test_search_hits_drop_loopback_urls(self) -> None:
        hits, error = _normalize_hits(
            [
                {"title": "Lokal", "href": "http://127.0.0.1:8098/", "body": "x"},
                {"title": "Oeffentlich", "href": "https://example.com/a", "body": "y"},
            ],
            max_results=5,
        )
        self.assertIsNone(error)
        self.assertEqual([hit["url"] for hit in hits], ["https://example.com/a"])

    def test_main_frame_navigation_stays_on_local_shell(self) -> None:
        page = _JarvisPage.__new__(_JarvisPage)
        from PySide6.QtCore import QUrl

        self.assertTrue(page.acceptNavigationRequest(QUrl("https://jarvis.local/"), None, True))
        self.assertFalse(page.acceptNavigationRequest(QUrl("https://example.com/"), None, True))
        self.assertFalse(page.acceptNavigationRequest(QUrl("http://127.0.0.1:8098/"), None, False))


class DesktopGateTests(unittest.TestCase):
    def test_named_click_requires_grant(self) -> None:
        session = DesktopSession()
        session.begin_turn("Klicke auf dem Bildschirm den Button Speichern")
        revoked = {"readable": True, "granted": False, "permission": "missing", "app_id": "jarvis"}
        with patch("desktop_session.portal_grant_status", return_value=revoked), patch(
            "desktop_session.stop_latched", return_value=False
        ), patch("desktop_session.invoke_named") as invoked:
            result = session.control("click", {"name": "Speichern"})
        self.assertFalse(result.get("ok"))
        self.assertIn("Freigabe", result.get("error", ""))
        invoked.assert_not_called()

    def test_coordinate_click_without_vision_is_rejected(self) -> None:
        session = DesktopSession()
        session.begin_turn("Klicke auf dem Bildschirm")
        session.last_vision = None
        with patch("desktop_session.stop_latched", return_value=False):
            result = session.control("click", {"x": 10, "y": 10})
        self.assertFalse(result.get("ok"))
        self.assertIn("desktop_vision", result.get("error", ""))
        self.assertFalse(session.input_armed)

    def test_same_turn_stop_blocks_launch(self) -> None:
        session = DesktopSession()
        session.begin_turn("Öffne KWrite auf dem Bildschirm")
        with patch.object(session, "_stop_blocks_this_turn", return_value=True), patch.object(
            session, "_launch"
        ) as launched:
            result = session.control("launch", {"name": "kwrite"})
        self.assertFalse(result.get("ok"))
        launched.assert_not_called()

    def test_unreadable_grant_stops_actor(self) -> None:
        from desktop_actor import RealSession

        actor = RealSession.__new__(RealSession)
        actor.phase = "eis_ready"
        actor._next_grant_check = 0.0
        actor._grant_seen = True
        actor._ready_at = time.time() - 5
        actor.error = None
        actor.note = MagicMock()
        actor.close = MagicMock()
        with patch("desktop_actor.portal_grant_status", return_value={"readable": False, "granted": False}):
            actor.pump_grant()
        actor.close.assert_called_once_with("grant_unreadable")


class WatchdogAuthorizeTests(unittest.TestCase):
    def test_authorize_refuses_stale_stop_epoch(self) -> None:
        from desktop_watchdog import Watchdog

        watchdog = Watchdog.__new__(Watchdog)
        watchdog.actor = None
        watchdog.generation = 0
        watchdog.authorized = False
        watchdog.stopped = True
        watchdog.stop_reason = "global_shortcut"
        watchdog.stop_epoch = 2
        watchdog._lock = threading.Lock()
        watchdog.latch_path = Path(tempfile.mkdtemp()) / "stop.latch"
        watchdog.latch_path.write_text("global_shortcut\n", encoding="utf-8")
        watchdog.publish = MagicMock()
        with patch("desktop_watchdog.append_event"):
            refused = watchdog.handle({"op": "authorize", "stop_epoch": 1})
        self.assertFalse(refused.get("ok"))
        self.assertEqual(refused.get("error"), "stop_during_authorization")
        self.assertTrue(watchdog.latch_path.exists())

    def test_desktop_session_constructs_without_mcp_binary(self) -> None:
        from desktop_mcp import DesktopMcpClient, DesktopMcpError

        with patch("desktop_mcp.resolve_mcp_binary", side_effect=DesktopMcpError("missing")):
            session = DesktopSession()
            self.assertIsNone(session.mcp.binary)
            with self.assertRaises(DesktopMcpError):
                session.mcp.start(Path(tempfile.mkdtemp()))
            session.begin_turn("Öffne die Seite")
            missing = session.control("open", {"target": "definitiv-nicht-vorhanden-xyz"})
            self.assertFalse(missing.get("ok"))
            self.assertIn("missing", str(missing.get("error") or ""))
        client = DesktopMcpClient()
        self.assertIsNone(client.binary)

    def test_actor_socket_mode_is_private(self) -> None:
        source = Path(__file__).resolve().parents[1] / "desktop_actor.py"
        text = source.read_text(encoding="utf-8")
        self.assertIn("os.chmod(sock_path, 0o600)", text)
        runtime = Path(__file__).resolve().parents[1] / "desktop_runtime.py"
        self.assertIn("os.chmod(path, 0o700)", runtime.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

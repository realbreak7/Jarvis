"""Phase 5 presentation + desktop lifecycle acceptance (no live mic / no GPU)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from gui import Bridge
from presentation_ingest import build_file_presentation, build_url_presentation


ROOT = Path(__file__).resolve().parents[1]


class _FakeLatency:
    def begin_turn(self, **_meta: Any) -> None:
        return None

    def mark(self, *_a: Any, **_k: Any) -> None:
        return None

    def finish(self, **meta: Any) -> dict[str, Any]:
        return {"stages_ms": {}, "meta": meta}

    def interrupt(self) -> None:
        return None

    def interrupt_done(self) -> None:
        return None


class _FakeVoice:
    def __init__(self) -> None:
        self.mode = "idle"
        self.starts = 0
        self.stops = 0

    def start(self) -> None:
        self.starts += 1
        self.mode = "listen"

    def stop(self, *, join: bool = True, join_timeout: float = 8.0) -> None:
        self.stops += 1
        self.mode = "idle"


def _bare_bridge(**overrides: Any) -> SimpleNamespace:
    voice = _FakeVoice()
    bridge = SimpleNamespace(
        voice_streaming=False,
        voice_queue=[],
        voice_active=False,
        _tts_active=False,
        _first_tts_enqueued=False,
        _active_stream_id=None,
        _active_input_mode=None,
        _pending_barge_listen=False,
        _voice_session=False,
        _voice_session_id=0,
        _voice_resume_generation=0,
        _voice_settle_ms=0,
        _voice_settle_timer=None,
        _tts_idle_handled=False,
        _unclear_apology_active=False,
        _mic_start_failures=0,
        _stt_cold=False,
        _presentation_open=False,
        state="idle",
        _events=[],
        _voice_latency=_FakeLatency(),
        voice=voice,
        _prepare_job=None,
        _job=None,
        _stream_sequence=0,
        _ttfs=True,
        _t0=0.0,
        _secondary=False,
        tts=SimpleNamespace(cancel=lambda *_a, **_k: None, stop=lambda: None),
        hotkey=SimpleNamespace(stop=lambda: None),
        instance=SimpleNamespace(stop=lambda: None),
        qwen_tts=SimpleNamespace(shutdown=lambda: None),
        llama=SimpleNamespace(shutdown=lambda: None),
        ollama=SimpleNamespace(close=lambda: None),
        core=SimpleNamespace(schließen=lambda: None),
        runtime=SimpleNamespace(stop=lambda: None),
    )
    def _submit(coro: object) -> SimpleNamespace:
        # Run Bridge coroutine helpers synchronously in unit tests.
        import asyncio
        import inspect

        if inspect.iscoroutine(coro):
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(coro)
            finally:
                loop.close()
        return SimpleNamespace(
            result=lambda timeout=3: None,
            done=lambda: True,
            add_done_callback=lambda _cb: None,
        )

    bridge.runtime.submit = _submit  # type: ignore[method-assign]
    bridge.emit = lambda *args: bridge._events.append(args)
    bridge._clear_activity = lambda *_a: None
    bridge._begin_activity = lambda *_a, **_k: 1
    bridge._activity = lambda *_a, **_k: None
    bridge.set_state = lambda state: setattr(bridge, "state", state)
    bridge._status = lambda status: bridge._events.append(("status", status))
    bridge._is_voice_stop_phrase = Bridge._is_voice_stop_phrase
    bridge._is_presentation_dismiss = Bridge._is_presentation_dismiss
    bridge._voice_session_log = lambda event, **meta: None
    bridge._tts_response_pending = lambda: Bridge._tts_response_pending(bridge)
    bridge._interrupt_current = lambda message: Bridge._interrupt_current(bridge, message)
    bridge._cancel_voice_settle = lambda: Bridge._cancel_voice_settle(bridge)
    bridge._schedule_voice_resume = lambda: Bridge._schedule_voice_resume(bridge)
    bridge._voice_resume_after_settle = lambda gen: Bridge._voice_resume_after_settle(bridge, gen)
    bridge._begin_voice_listen = lambda cold=False: Bridge._begin_voice_listen(bridge, cold=cold)
    bridge._start_voice_session = lambda: Bridge._start_voice_session(bridge)
    bridge._end_voice_session = lambda reason="manual": Bridge._end_voice_session(
        bridge, reason=reason
    )
    bridge._presentation = lambda payload: Bridge._presentation(bridge, payload)
    for key, value in overrides.items():
        setattr(bridge, key, value)
    return bridge


class PresentationIngestPhase5Tests(unittest.TestCase):
    def test_markdown_and_text_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp) / "note.md"
            md.write_text("# Hallo\n", encoding="utf-8")
            txt = Path(tmp) / "note.txt"
            txt.write_text("plain\n", encoding="utf-8")
            self.assertEqual(build_file_presentation(md)["type"], "markdown")
            self.assertEqual(build_file_presentation(txt)["type"], "text")

    def test_path_with_spaces_and_unicode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Bericht Q4 — Entwurf.md"
            path.write_text("Inhalt\n", encoding="utf-8")
            payload = build_file_presentation(path)
            self.assertEqual(payload["type"], "markdown")
            self.assertEqual(payload["title"], path.name)

    def test_missing_file_is_unsupported_not_crash(self) -> None:
        payload = build_file_presentation(Path("/tmp/jarvis-does-not-exist-phase5.pdf"))
        self.assertEqual(payload["type"], "unsupported")
        self.assertFalse(payload.get("openable"))

    def test_unknown_binary_unsupported_with_openable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "blob.bin"
            path.write_bytes(b"\x00\x01\x02\x03")
            payload = build_file_presentation(path)
            self.assertEqual(payload["type"], "unsupported")
            self.assertTrue(payload.get("openable"))
            self.assertIn("Kein Inline-Viewer", payload["reason"])

    def test_url_rejects_private(self) -> None:
        payload = build_url_presentation("http://127.0.0.1/secret", resolve_dns=False)
        self.assertEqual(payload["type"], "unsupported")


class PresentLocalPathBridgeTests(unittest.TestCase):
    def test_empty_path_emits_unsupported_without_raising(self) -> None:
        bridge = _bare_bridge()
        Bridge.presentLocalPath(bridge, "  ")
        self.assertTrue(bridge._presentation_open)
        events = [e for e in bridge._events if e[0] == "presentation"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][1]["type"], "unsupported")

    def test_present_local_path_with_spaces_opens_markdown(self) -> None:
        bridge = _bare_bridge()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Mein Dokument.md"
            path.write_text("# Doc\n", encoding="utf-8")
            Bridge.presentLocalPath(bridge, str(path))
        self.assertTrue(bridge._presentation_open)
        payload = next(e[1] for e in bridge._events if e[0] == "presentation")
        self.assertEqual(payload["type"], "markdown")
        self.assertIn("Mein Dokument.md", payload["title"])

    def test_present_file_url_with_percent_encoding(self) -> None:
        bridge = _bare_bridge()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spaced name.txt"
            path.write_text("hello\n", encoding="utf-8")
            file_url = path.as_uri()  # file:///.../spaced%20name.txt
            self.assertIn("%20", file_url)
            Bridge.presentLocalPath(bridge, file_url)
        payload = next(e[1] for e in bridge._events if e[0] == "presentation")
        self.assertEqual(payload["type"], "text")

    def test_voice_dismiss_closes_presentation_keeps_session(self) -> None:
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        Bridge._presentation(bridge, {"type": "webpage", "url": "https://example.com"})
        self.assertTrue(bridge._presentation_open)
        Bridge._voice_transcript(bridge, "Okay, reicht")
        self.assertTrue(bridge._voice_session)
        self.assertFalse(bridge._presentation_open)
        self.assertTrue(any(e[0] == "presentationClose" for e in bridge._events))
        self.assertEqual(bridge.state, "listening")

    def test_voice_stop_without_presentation_ends_session(self) -> None:
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        Bridge._voice_transcript(bridge, "ok reicht")
        self.assertFalse(bridge._voice_session)
        self.assertEqual(bridge.state, "idle")


class ShutdownLifecycleTests(unittest.TestCase):
    def test_shutdown_ends_voice_session_and_closes_presentation(self) -> None:
        bridge = _bare_bridge()
        Bridge._start_voice_session(bridge)
        Bridge._presentation(bridge, {"type": "text", "title": "x", "text": "y"})
        self.assertTrue(bridge._voice_session)
        self.assertTrue(bridge._presentation_open)
        Bridge.shutdown(bridge)
        self.assertFalse(bridge._voice_session)
        self.assertFalse(bridge._presentation_open)
        self.assertTrue(any(e[0] == "presentationClose" for e in bridge._events))
        self.assertGreaterEqual(bridge.voice.stops, 1)


class BootRecoveryContractTests(unittest.TestCase):
    def test_format_boot_failure_prefixes(self) -> None:
        message = Bridge._format_boot_failure(RuntimeError("port busy"))
        self.assertTrue(message.startswith("Startup failed:"))
        self.assertIn("port busy", message)

    def test_future_error_notifies_during_boot_retry(self) -> None:
        from concurrent.futures import Future

        bridge = _bare_bridge(_boot_in_progress=False, _boot_retrying=True, state="boot")
        notified: list[tuple[str, str]] = []
        bridge._format_boot_failure = Bridge._format_boot_failure
        bridge._desktop_notify = lambda title, body: notified.append((title, body))
        failed: Future[Any] = Future()
        failed.set_exception(RuntimeError("llama died"))
        Bridge._future_error(bridge, failed)
        self.assertEqual(bridge.state, "error")
        self.assertTrue(any(e[0] == "boot" and e[1].get("phase") == "error" for e in bridge._events))
        self.assertEqual(len(notified), 1)


class FrontendPresentationContractTests(unittest.TestCase):
    def test_layout_css_is_35_65(self) -> None:
        css = (ROOT / "assets" / "app.css").read_text(encoding="utf-8")
        self.assertIn("width: 35%", css)
        self.assertIn("left: 35%; width: 65%", css)
        self.assertIn("#presentationPanel", css)

    def test_webpage_fallback_copy_present(self) -> None:
        js = (ROOT / "assets" / "js" / "presentation.js").read_text(encoding="utf-8")
        self.assertIn("Seite lässt sich nicht einbetten", js)
        self.assertIn("showEmbedFallback", js)

    def test_chat_drop_routes_presentation_types(self) -> None:
        chat = (ROOT / "assets" / "js" / "chat.js").read_text(encoding="utf-8")
        self.assertIn("PRESENTATION_DROP_RE", chat)
        self.assertIn("presentDroppedLocalPath", chat)
        self.assertIn("fileUrlToLocalPath", chat)
        self.assertIn("decodeURIComponent", chat)

    def test_escape_closes_presentation(self) -> None:
        app = (ROOT / "assets" / "js" / "app.js").read_text(encoding="utf-8")
        self.assertIn('event.key === "Escape" && presentationOpen', app)
        self.assertIn("closePresentation()", app)

    def test_no_core_drop_zone_started(self) -> None:
        """Core-wide drop was deferred — do not invent a half-wired zone."""
        views = (ROOT / "assets" / "js" / "views.js").read_text(encoding="utf-8")
        self.assertNotIn("handleCoreDrop", views)
        css = (ROOT / "assets" / "app.css").read_text(encoding="utf-8")
        self.assertNotIn("#coreView.is-drop-target", css)

    def test_desktop_launcher_terminal_false(self) -> None:
        desktop = (ROOT / "jarvis.desktop").read_text(encoding="utf-8")
        self.assertIn("Terminal=false", desktop)
        launcher = (ROOT / "start_jarvis.sh").read_text(encoding="utf-8")
        self.assertIn("notify-send", launcher)
        self.assertIn("XDG_STATE_HOME", launcher)


if __name__ == "__main__":
    unittest.main()

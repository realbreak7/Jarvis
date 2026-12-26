"""Desktop-control integration: registry, MCP lifecycle, stop latch, confirmation."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from desktop_mcp import DesktopMcpClient, _redact_content
from desktop_session import DesktopSession, desktop_request
from desktop_tools import desktop_control_handler, desktop_inspect_handler
from inference_backend import ToolCall
from tool_registry import default_registry
from web_tools import ToolContext


FAKE_MCP = r'''#!/usr/bin/env python3
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":req_id,"result":{"serverInfo":{"name":"fake-mcp","version":"0"},"capabilities":{}}}), flush=True)
    elif method == "notifications/initialized":
        continue
    elif method == "tools/call":
        name = (msg.get("params") or {}).get("name")
        text = "Desktop: foreground\nKWrite | app_instance_id=app-aaaaaaaaaaaaaaaa window_instance_id=win-bbbbbbbbbbbbbbbb"
        if name == "observe":
            text = "Observation ID: obs-cccccccccccccccc\nbutton name=\"Neu\""
        print(json.dumps({"jsonrpc":"2.0","id":req_id,"result":{"content":[{"type":"text","text":text}],"isError":False}}), flush=True)
    else:
        print(json.dumps({"jsonrpc":"2.0","id":req_id,"result":{}}), flush=True)
'''


class DesktopControlTests(unittest.IsolatedAsyncioTestCase):
    def test_tools_registered(self) -> None:
        names = {schema["function"]["name"] for schema in default_registry().schemas()}
        self.assertIn("desktop_inspect", names)
        self.assertIn("desktop_control", names)

    def test_desktop_request_detection(self) -> None:
        self.assertTrue(desktop_request("Was ist gerade auf meinem Bildschirm geöffnet?"))
        self.assertTrue(desktop_request("Öffne KWrite."))
        self.assertTrue(desktop_request("Starte VS Code und öffne dieses Projekt."))
        self.assertTrue(desktop_request("Finde meine letzte PDF und öffne sie."))
        self.assertTrue(desktop_request("Öffne die Systemeinstellungen."))
        self.assertTrue(desktop_request("Lies den Inhalt von Monitor DP-3."))
        self.assertFalse(desktop_request("Wie spät ist es?"))

    def test_resource_search_and_desktop_entry_resolution(self) -> None:
        from desktop_session import _desktop_id, find_resources, resolve_resource

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            older = root / "alt.pdf"
            newer = root / "neu.pdf"
            folder = root / "JarvisProjekt"
            older.write_bytes(b"%PDF-old")
            newer.write_bytes(b"%PDF-new")
            folder.mkdir()
            os.utime(older, (1_700_000_000, 1_700_000_000))
            os.utime(newer, (1_800_000_000, 1_800_000_000))
            pdfs = find_resources("letzte pdf", roots=[root])
            self.assertTrue(pdfs)
            self.assertEqual(pdfs[0]["name"], "neu.pdf")
            found = find_resources("JarvisProjekt", roots=[root])
            self.assertTrue(found)
            self.assertEqual(found[0]["kind"], "folder")
        self.assertTrue(_desktop_id("KWrite").endswith(".desktop"))
        self.assertEqual(_desktop_id("code"), "")
        self.assertTrue(_desktop_id("Systemeinstellungen").endswith(".desktop") or _desktop_id("systemsettings").endswith(".desktop"))
        missing = resolve_resource("/etc/passwd")
        self.assertIsNone(missing)

    def test_open_rejects_private_url_and_missing_target(self) -> None:
        session = DesktopSession()
        session.begin_turn("Öffne die Seite")
        blocked = session.control("open", {"target": "http://127.0.0.1/"})
        self.assertFalse(blocked.get("ok"))
        missing = session.control("open", {"target": "definitiv-nicht-vorhanden-xyz"})
        self.assertFalse(missing.get("ok"))

    def test_desktop_action_without_tool_is_not_treated_as_done(self) -> None:
        from llm_service import _desktop_action_needs_tool, _desktop_action_unconfirmed

        schemas = [{"function": {"name": "desktop_control"}}]
        self.assertTrue(_desktop_action_needs_tool("Öffne KWrite.", schemas, set()))
        self.assertFalse(_desktop_action_needs_tool("Öffne KWrite.", schemas, {"desktop_control"}))
        self.assertFalse(
            _desktop_action_needs_tool(
                "Welche Anwendungen sind installiert? Welche Anwendung öffnet PDFs?",
                schemas,
                set(),
            )
        )
        self.assertFalse(
            _desktop_action_needs_tool(
                "Korrigiere: PDFs öffne ich mit Okular.",
                schemas,
                set(),
            )
        )
        self.assertFalse(
            _desktop_action_needs_tool(
                "Mit welcher Anwendung soll ich PDFs öffnen?",
                schemas,
                set(),
            )
        )
        note = _desktop_action_unconfirmed([], "Ich habe KWrite geöffnet.", "Öffne KWrite.")
        self.assertIn("nicht bestätigt", note)
        from llm_service import _desktop_open_target

        self.assertEqual(_desktop_open_target("Öffne meinen Jarvis-Projektordner."), "meinen Jarvis-Projektordner")
        self.assertEqual(_desktop_open_target("Öffne KWrite und schreibe Hallo."), "")
        from llm_service import desktop_open_targets

        self.assertEqual(
            desktop_open_targets("Öffne KWrite und öffne außerdem den Jarvis-Projektordner."),
            ["KWrite", "den Jarvis-Projektordner"],
        )
        partial = _desktop_action_unconfirmed(
            [{"role": "tool", "content": '{"source":"desktop_control","verified":true}'}],
            "KWrite und der Projektordner sind geöffnet.",
            "Öffne KWrite und öffne außerdem den Jarvis-Projektordner.",
        )
        self.assertIn("nicht bestätigt", partial)

    def test_activate_does_not_switch_to_unrelated_title_in_prompt(self) -> None:
        session = DesktopSession()
        session.begin_turn("Öffne KWrite und schreibe diesen Text hinein: Jarvis Desktop Test")
        session.user_prompt = "Öffne KWrite und schreibe diesen Text hinein: Jarvis Desktop Test"
        chosen = []

        def fake_activate(query: str) -> dict:
            chosen.append(query)
            return {"ok": False, "error": "stop"}

        import desktop_session as ds

        original = ds.kwin_activate
        original_focus = ds.focus_window
        ds.kwin_activate = fake_activate
        ds.focus_window = lambda _query: {"ok": False}
        session.ensure_mcp = lambda: None
        session._resolve_target = lambda _query: None
        try:
            session._activate("KWrite")
        finally:
            ds.kwin_activate = original
            ds.focus_window = original_focus
        self.assertEqual(chosen, ["KWrite"])

    def test_desktop_correction_restores_verified_window(self) -> None:
        from llm_service import _desktop_correction

        messages = [{
            "role": "tool",
            "content": json.dumps({
                "source": "desktop_control",
                "bericht": "Offene Fenster: Konsole. Aktives Fenster: Konsole.",
                "active_window": {"title": "Konsole"},
            }),
        }]
        correction = _desktop_correction(messages, "Es ist YouTube aktiv.")
        self.assertIn("Konsole", correction)
        from llm_service import _shrink_tool_content

        shrunk = _shrink_tool_content(json.dumps({"bericht": "x" * 400, "active_window": {"title": "Konsole"}}))
        payload = json.loads(shrunk)
        self.assertEqual(payload["active_window"]["title"], "Konsole")

    def test_kwin_match_id_keeps_uuid(self) -> None:
        from desktop_kwin import _uuid_from_match

        self.assertEqual(_uuid_from_match("0_{8e23c358-a5d9-4c24-b0e8-78623a60ae65}"), "{8e23c358-a5d9-4c24-b0e8-78623a60ae65}")

    def test_desktop_python_uses_system_interpreter(self) -> None:
        from desktop_runtime import SYSTEM_PYTHON, desktop_python

        self.assertTrue(Path(SYSTEM_PYTHON).exists())
        self.assertEqual(desktop_python(), SYSTEM_PYTHON)

    def test_image_bytes_are_redacted(self) -> None:
        cleaned, meta = _redact_content([
            {"type": "image", "mimeType": "image/png", "data": "abcd" * 20},
            {"type": "text", "text": "Fenster"},
        ])
        blob = json.dumps(cleaned)
        self.assertNotIn("abcdabcd", blob)
        self.assertTrue(meta["screenshot"])
        self.assertIn("Fenster", blob)

    def test_mcp_lifecycle_with_fake_server(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "fake-mcp"
            binary.write_text(FAKE_MCP, encoding="utf-8")
            binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
            client = DesktopMcpClient(binary)
            client.start(Path(directory))
            self.assertTrue(client.running)
            listed = client.call("list_desktop", {"scope": "windows"})
            self.assertTrue(listed["ok"])
            self.assertIn("window_instance_id=", listed["text"])
            client.stop()
            self.assertFalse(client.running)

    def test_mcp_call_times_out(self) -> None:
        hang = FAKE_MCP.replace(
            'elif method == "tools/call":',
            'elif method == "tools/call":\n        import time; time.sleep(30)\n        continue\n    elif method == "unused":',
        )
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "hang-mcp"
            binary.write_text(hang, encoding="utf-8")
            binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
            client = DesktopMcpClient(binary)
            client.start(Path(directory))
            try:
                with self.assertRaises(Exception) as caught:
                    client.call("list_desktop", {"scope": "windows"}, timeout_s=0.4)
                self.assertIn("Timeout", str(caught.exception))
            finally:
                client.stop()

    async def test_inspect_requires_explicit_request(self) -> None:
        raw = desktop_inspect_handler(
            {"mode": "windows"},
            ToolContext(extra={"user_prompt": "Wie spät ist es?", "desktop_turn": "t1"}),
        )
        payload = json.loads(raw)
        self.assertFalse(payload["ok"])
        self.assertIn("ausdrückliche", payload["error"])

    async def test_type_verification_requires_seen_text(self) -> None:
        session = DesktopSession()
        session.begin_turn("Schreibe diesen Text in das Dokument")
        missing = session.control("type", {})
        self.assertFalse(missing["ok"])
        self.assertIn("Text", missing["error"])

        class _Proc:
            def poll(self):
                return None

        session.active = {"target": {"app_instance_id": "app-1", "window_instance_id": "win-1"}}
        session.mcp.process = _Proc()
        session.mcp.call = lambda *args, **kwargs: {"ok": True, "text": "editor ohne den gesuchten text"}
        unseen = session._verify_after_input("type", {"text": "JarvisProbe"})
        self.assertFalse(unseen["ok"])
        session.mcp.call = lambda *args, **kwargs: {"ok": True, "text": "editor JarvisProbe"}
        seen = session._verify_after_input("type", {"text": "JarvisProbe"})
        self.assertTrue(seen["ok"])
        moved = session._verify_after_input("move", {"x": 10, "y": 20}, {"x": 10, "y": 20})
        self.assertTrue(moved["ok"])
        missed = session._verify_after_input("move", {"x": 10, "y": 20}, {"x": 11, "y": 20})
        self.assertFalse(missed["ok"])

    async def test_dangerous_action_needs_confirmation(self) -> None:
        session = DesktopSession()
        session.begin_turn("Lösche die Datei auf dem Desktop")
        result = session.control("click", {"name": "Löschen"})
        self.assertTrue(result.get("needs_confirmation"))
        self.assertFalse(result.get("ok"))

    async def test_start_input_reuses_authorized_live_session(self) -> None:
        session = DesktopSession()
        session.begin_turn("Klicke auf dem Bildschirm den Button VISION TEST BUTTON")
        session.ensure_watchdog = lambda: None  # type: ignore[method-assign]
        calls: list[str] = []

        def fake_send(_sock, payload, timeout=5):
            calls.append(str(payload.get("op")))
            if payload.get("op") == "status":
                return {
                    "ok": True,
                    "latched": False,
                    "watchdog": {
                        "authorized": True,
                        "stopped": False,
                        "actor_alive": True,
                        "shortcut_registered": True,
                        "stop_epoch": 0,
                    },
                    "session": {"phase": "eis_ready", "regions": [{"x": 0, "y": 0, "width": 100, "height": 100}]},
                }
            raise AssertionError(f"unexpected op {payload.get('op')}")

        granted = {"readable": True, "granted": True, "permission": "yes", "app_id": "jarvis"}
        with patch("desktop_session.send_request", side_effect=fake_send), patch(
            "desktop_session.stop_latched", return_value=False
        ), patch("desktop_session.portal_grant_status", return_value=granted):
            result = session.start_input()
        self.assertTrue(result["ok"])
        self.assertTrue(result.get("reused"))
        self.assertTrue(session.input_armed)
        self.assertEqual(calls, ["status", "status"])

    async def test_revoked_grant_blocks_reuse_and_input(self) -> None:
        session = DesktopSession()
        session.begin_turn("Klicke auf dem Bildschirm den Button VISION TEST BUTTON")
        session.ensure_watchdog = lambda: None  # type: ignore[method-assign]
        session.input_armed = True
        revoked = {"readable": True, "granted": False, "permission": "missing", "app_id": "jarvis"}

        def fake_send(_sock, payload, timeout=5):
            if payload.get("op") == "status":
                return {
                    "ok": True,
                    "latched": False,
                    "watchdog": {"authorized": True, "stopped": False, "actor_alive": True},
                    "session": {"phase": "eis_ready", "regions": []},
                }
            if payload.get("op") == "stop":
                return {"ok": True}
            raise AssertionError(f"input must not be sent after revoke: {payload.get('op')}")

        with patch("desktop_session.send_request", side_effect=fake_send), patch(
            "desktop_session.stop_latched", return_value=False
        ), patch("desktop_session.portal_grant_status", return_value=revoked), patch.object(
            session, "stop_input", return_value={"ok": True}
        ) as stopped:
            reused = session._reuse_authorized_input()
            blocked = session.control("move", {"x": 10, "y": 10})
        self.assertIsNone(reused)
        self.assertFalse(blocked.get("ok"))
        self.assertIn("Freigabe", blocked.get("error", ""))
        self.assertFalse(session.input_armed)
        stopped.assert_called()

    async def test_unreadable_grant_refuses_start(self) -> None:
        session = DesktopSession()
        session.begin_turn("Klicke auf dem Bildschirm")
        unknown = {"readable": False, "granted": False, "permission": "unknown", "app_id": "jarvis"}
        with patch("desktop_session.stop_latched", return_value=False), patch(
            "desktop_session.portal_grant_status", return_value=unknown
        ):
            result = session.start_input()
        self.assertFalse(result["ok"])
        self.assertIn("nicht geprüft", result["error"])

    def test_emergency_shortcut_reclaims_own_binding(self) -> None:
        from desktop_watchdog import ACTION, COMPONENT, _foreign_shortcut_owner

        class Accel:
            def __init__(self, rows):
                self.rows = rows

            def getGlobalShortcutsByKey(self, _key):
                return self.rows

        self.assertEqual(_foreign_shortcut_owner(Accel([])), "")
        self.assertEqual(
            _foreign_shortcut_owner(Accel([(ACTION, "Stop", COMPONENT, "Jarvis")])),
            "",
        )
        foreign = _foreign_shortcut_owner(Accel([("show dashboard", "Dashboard", "plasmashell", "Plasma")]))
        self.assertIn("plasmashell", foreign)

    def test_silent_restore_requires_token_and_grant(self) -> None:
        from desktop_token import silent_restore_allowed

        granted = {"readable": True, "granted": True, "permission": "yes", "app_id": "jarvis"}
        missing = {"readable": True, "granted": False, "permission": "missing", "app_id": "jarvis"}
        denied = {"readable": True, "granted": False, "permission": "no", "app_id": "jarvis"}
        unknown = {"readable": False, "granted": False, "permission": "unknown", "app_id": "jarvis"}
        self.assertTrue(silent_restore_allowed(True, granted))
        self.assertFalse(silent_restore_allowed(False, granted))
        self.assertFalse(silent_restore_allowed(True, missing))
        self.assertFalse(silent_restore_allowed(True, denied))
        self.assertFalse(silent_restore_allowed(True, unknown))

    def test_watchdog_restart_keeps_existing_latch(self) -> None:
        from desktop_runtime import ensure_dirs, latch_path
        from desktop_watchdog import Watchdog

        ensure_dirs()
        previous = latch_path().read_text(encoding="utf-8") if latch_path().exists() else None
        latch_path().write_text("global_shortcut\n", encoding="utf-8")
        try:
            watchdog = Watchdog()
            self.assertTrue(watchdog.stopped)
            self.assertEqual(watchdog.stop_reason, "global_shortcut")
            self.assertFalse(watchdog.authorized)
            self.assertTrue(latch_path().exists())
            self.assertEqual(latch_path().read_text(encoding="utf-8").strip(), "global_shortcut")
            blocked = watchdog.start_actor()
            self.assertFalse(blocked.get("ok"))
            self.assertEqual(blocked.get("error"), "fresh_authorization_required")
        finally:
            if previous is None:
                if latch_path().exists():
                    latch_path().unlink()
            else:
                latch_path().write_text(previous, encoding="utf-8")

    def test_portal_grant_summary_hides_resource_ids(self) -> None:
        from desktop_token import portal_grant_status, summarize_remote_desktop_grants

        summary = summarize_remote_desktop_grants(
            [
                {"org.kde.konsole": ["yes"]},
                {"jarvis": ["yes"]},
            ]
        )
        self.assertEqual(summary["permission"], "yes")
        self.assertTrue(summary["granted"])
        self.assertNotIn("id", summary)
        missing = summarize_remote_desktop_grants([{"org.kde.konsole": ["yes"]}])
        self.assertEqual(missing["permission"], "missing")
        self.assertFalse(missing["granted"])
        live = portal_grant_status()
        self.assertIn(live.get("permission"), {"yes", "no", "missing", "unknown"})
        self.assertEqual(set(live), {"readable", "granted", "permission", "app_id"})

    def test_inspect_lists_monitors_without_arming_input(self) -> None:
        session = DesktopSession()
        session.begin_turn("Welche Monitore sind angeschlossen?")
        monitors = [
            {"name": "DP-3", "x": 0, "y": 0, "width": 1440, "height": 2560},
            {"name": "DP-2", "x": 1440, "y": 499, "width": 2560, "height": 1440},
        ]
        with patch("desktop_session._list_monitors", return_value=monitors):
            result = session.inspect("monitors")
        self.assertTrue(result["ok"])
        self.assertEqual([item["name"] for item in result["monitors"]], ["DP-3", "DP-2"])
        self.assertFalse(result["input_armed"])
        self.assertIn("DP-3", result["bericht"])

    async def test_missing_grant_blocks_start_reuse(self) -> None:
        session = DesktopSession()
        session.begin_turn("Klicke auf dem Bildschirm den Button VISION TEST BUTTON")
        session.ensure_watchdog = lambda: None  # type: ignore[method-assign]
        missing = {"readable": True, "granted": False, "permission": "missing", "app_id": "jarvis"}

        def fake_send(_sock, payload, timeout=5):
            if payload.get("op") == "status":
                return {
                    "ok": True,
                    "latched": False,
                    "watchdog": {"authorized": True, "stopped": False, "actor_alive": True},
                    "session": {"phase": "eis_ready", "regions": []},
                }
            raise AssertionError(f"missing grant must not reuse input: {payload.get('op')}")

        with patch("desktop_session.send_request", side_effect=fake_send), patch(
            "desktop_session.stop_latched", return_value=False
        ), patch("desktop_session.portal_grant_status", return_value=missing):
            reused = session._reuse_authorized_input()
        self.assertIsNone(reused)
        self.assertFalse(session.input_armed)

    def test_type_text_stops_between_characters_when_grant_disappears(self) -> None:
        from desktop_runtime import STATE
        import desktop_actor

        status_path = STATE / "actor_session.json"
        previous = status_path.read_text(encoding="utf-8") if status_path.exists() else None
        from desktop_runtime import latch_path

        previous_latch = latch_path().read_text(encoding="utf-8") if latch_path().exists() else None
        if latch_path().exists():
            latch_path().unlink()
        try:
            with patch("desktop_actor._load", return_value=(object(), object())):
                session = desktop_actor.RealSession()
            session.phase = "eis_ready"
            session._require_ready = lambda: None  # type: ignore[method-assign]
            session._lookup_char = lambda _char: (30, False)  # type: ignore[method-assign]
            pressed: list[str] = []
            session._key = lambda _code, down: pressed.append("down" if down else "up")  # type: ignore[method-assign]

            def revoke_on_second_check() -> None:
                if session.pump_grant.call_count >= 2:  # type: ignore[attr-defined]
                    session.error = "portal grant revoked"
                    session.phase = "stopped"

            session.pump_grant = MagicMock(side_effect=revoke_on_second_check)  # type: ignore[method-assign]
            with self.assertRaises(RuntimeError):
                session.type_text("AB", pace_s=0)
            self.assertEqual(pressed, ["down", "up"])
            self.assertGreaterEqual(session.pump_grant.call_count, 2)  # type: ignore[attr-defined]
        finally:
            if previous is None:
                if status_path.exists():
                    status_path.unlink()
            else:
                status_path.write_text(previous, encoding="utf-8")
            if previous_latch is None:
                if latch_path().exists():
                    latch_path().unlink()
            else:
                latch_path().write_text(previous_latch, encoding="utf-8")

    def test_watchdog_latches_when_authorized_actor_exits(self) -> None:
        from desktop_runtime import STATE, ensure_dirs, latch_path
        from desktop_watchdog import Watchdog

        ensure_dirs()
        previous = latch_path().read_text(encoding="utf-8") if latch_path().exists() else None
        status_path = STATE / "actor_session.json"
        previous_status = status_path.read_text(encoding="utf-8") if status_path.exists() else None
        if latch_path().exists():
            latch_path().unlink()
        status_path.write_text('{"closed_by": "grant_revoked"}\n', encoding="utf-8")
        try:
            watchdog = Watchdog()
            watchdog.authorized = True
            watchdog.stopped = False
            watchdog.actor = MagicMock(pid=4242, poll=lambda: 0)
            watchdog.notify = lambda _text: {"attempted": False}  # type: ignore[method-assign]
            result = watchdog.reap_exited_actor()
            self.assertTrue(result and result.get("ok"))
            self.assertEqual(result.get("reason"), "grant_revoked")
            self.assertTrue(latch_path().exists())
            self.assertEqual(latch_path().read_text(encoding="utf-8").strip(), "grant_revoked")
            self.assertFalse(watchdog.authorized)
            blocked = watchdog.forward({"op": "type_text", "text": "x"})
            self.assertFalse(blocked.get("ok"))
            self.assertEqual(blocked.get("error"), "input_rejected_until_reauthorization")
        finally:
            if previous is None:
                if latch_path().exists():
                    latch_path().unlink()
            else:
                latch_path().write_text(previous, encoding="utf-8")
            if previous_status is None:
                if status_path.exists():
                    status_path.unlink()
            else:
                status_path.write_text(previous_status, encoding="utf-8")

    async def test_failed_input_after_revoke_stops_and_latches(self) -> None:
        session = DesktopSession()
        session.begin_turn("Tippe in KWrite den Text JVDESK-LIVE-REVOKE")
        session.input_armed = True
        granted = {"readable": True, "granted": True, "permission": "yes", "app_id": "jarvis"}
        revoked = {"readable": True, "granted": False, "permission": "missing", "app_id": "jarvis"}
        grants = iter((granted, revoked, revoked))

        def fake_send(_sock, payload, timeout=5):
            if payload.get("op") == "type_text":
                return {"ok": False, "error": "portal grant revoked"}
            if payload.get("op") == "stop":
                return {"ok": True}
            raise AssertionError(f"unexpected op {payload.get('op')}")

        with patch("desktop_session.send_request", side_effect=fake_send), patch(
            "desktop_session.stop_latched", return_value=False
        ), patch("desktop_session.portal_grant_status", side_effect=lambda: next(grants)), patch.object(
            session, "stop_input", return_value={"ok": True}
        ) as stopped:
            result = session.control("type", {"text": "JVDESK-LIVE-REVOKE"})
        self.assertFalse(result.get("ok"))
        self.assertIn("Freigabe", result.get("error", ""))
        self.assertFalse(session.input_armed)
        stopped.assert_called()

    async def test_stop_latch_blocks_same_turn_restart(self) -> None:
        session = DesktopSession()
        session.begin_turn("Öffne KWrite und klicke auf Neu")
        from desktop_runtime import ensure_dirs, latch_path

        ensure_dirs()
        previous = latch_path().read_text(encoding="utf-8") if latch_path().exists() else None
        latch_path().write_text("global_shortcut\n", encoding="utf-8")
        try:
            result = session.start_input()
            self.assertFalse(result["ok"])
            self.assertIn("Notfall-Stopp", result["error"])
        finally:
            if previous is None:
                if latch_path().exists():
                    latch_path().unlink()
            else:
                latch_path().write_text(previous, encoding="utf-8")

    async def test_registry_execute_inspect_gate(self) -> None:
        registry = default_registry()
        result = await registry.execute(
            ToolCall(id="d1", name="desktop_inspect", arguments='{"mode":"status"}'),
            context=ToolContext(extra={"user_prompt": "nur eine Frage", "desktop_turn": "t2"}),
        )
        payload = json.loads(result)
        self.assertIn("error", payload)
        self.assertNotEqual(payload.get("ok"), True)


class DesktopSchemaTests(unittest.TestCase):
    def test_tool_messages_fit_active_context(self) -> None:
        from context_builder import ContextBudget
        from llm_service import LLMService

        service = LLMService()
        try:
            service.context_builder.budget = ContextBudget(context_limit=900, reserved_output=128, safety_margin=64)
            messages = [
                {"role": "system", "content": "Jarvis"},
                {"role": "tool", "tool_call_id": "1", "content": "Fenster " + ("x" * 5000)},
            ]
            service._fit_tool_messages(messages, None)
            self.assertLess(len(messages[1]["content"]), 5000)
            self.assertTrue(messages[1]["content"].endswith("…"))
        finally:
            service.memory.shutdown()

    def test_control_schema_rejects_unknown_action(self) -> None:
        from tool_registry import validate_tool_arguments
        from desktop_tools import CONTROL_PARAMETERS

        with self.assertRaises(ValueError):
            validate_tool_arguments(CONTROL_PARAMETERS, {"action": "sudo"})
        validate_tool_arguments(CONTROL_PARAMETERS, {"action": "activate", "target": "Konsole"})
        from desktop_tools import INSPECT_PARAMETERS
        from desktop_vision import VISION_PARAMETERS

        validate_tool_arguments(INSPECT_PARAMETERS, {"mode": "monitors"})
        validate_tool_arguments(VISION_PARAMETERS, {"question": "Was ist sichtbar?", "monitor": "both"})


if __name__ == "__main__":
    unittest.main()

"""Vision lease, coordinates, rollback, and desktop guards. No real GPU load."""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from desktop_session import DesktopSession
from inference_flight import reset_inference_flight_for_tests
from llama_manager import (
    LlamaConfig,
    LlamaServerManager,
    SlotSpec,
    build_server_cmd,
    build_vision_cmd,
    native_vision_required_free_mib,
    verify_fast_mmproj,
    vision_admission_free_mib,
)
from vision_coords import CoordinateError, build_transform, convert_box, convert_point, normalized_to_pixel
from vision_result import extract_json_object, validate_vision_payload
from vision_coords import ImageTransform


def _png(width: int, height: int) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + width.to_bytes(4, "big") + height.to_bytes(4, "big")


def _cfg(tmp: Path) -> LlamaConfig:
    fast = tmp / "fast.gguf"
    big = tmp / "Qwen-00001-of-00003.gguf"
    for path in (fast, big, tmp / "Qwen-00002-of-00003.gguf", tmp / "Qwen-00003-of-00003.gguf"):
        path.write_bytes(b"model")
    binary = tmp / "llama-server"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)
    vision = tmp / "vision.gguf"
    mmproj = tmp / "mmproj.gguf"
    vision.write_bytes(b"vision")
    mmproj.write_bytes(b"mmproj")
    return LlamaConfig(
        bin=binary,
        host="127.0.0.1",
        port=18098,
        temperature=0.35,
        max_tokens=1024,
        ready_timeout=2.0,
        fast=SlotSpec("fast", fast, 4096, "Fast"),
        big=SlotSpec("big", big, 8192, "Big"),
        vision_model=vision,
        vision_mmproj=mmproj,
        vision_port=18099,
        vision_ctx=4096,
    )


MONITORS = [
    {"name": "DP-2", "x": 0, "y": 0, "width": 1440, "height": 2560},
    {"name": "DP-3", "x": 1440, "y": 499, "width": 2560, "height": 1440},
]


class CoordinateTests(unittest.TestCase):
    def test_normalized_formula(self) -> None:
        self.assertEqual(normalized_to_pixel(500, 1920), 960)
        self.assertEqual(normalized_to_pixel(0, 1228), 0)
        self.assertEqual(normalized_to_pixel(1000, 1000), 1000)

    def test_rejects_values_outside_normalized_space(self) -> None:
        with self.assertRaises(CoordinateError):
            normalized_to_pixel(1001, 1920)

    def test_box_and_monitor_offset(self) -> None:
        transform = build_transform(
            image_width=2560,
            image_height=1440,
            monitors=MONITORS,
            capture_width=2560,
            capture_height=1440,
        )
        self.assertTrue(transform.reliable)
        self.assertEqual(transform.origin_x, 1440)
        self.assertEqual(transform.origin_y, 499)
        box = convert_box([583, 164, 795, 241], transform)
        self.assertEqual(box["image"][0], round(583 * 2560 / 1000))
        self.assertEqual(box["desktop"][0], box["image"][0] + 1440)
        self.assertEqual(box["desktop"][1], box["image"][1] + 499)
        center = box["center"]
        self.assertGreaterEqual(center["x"], 1440)
        self.assertLess(center["x"], 1440 + 2560)

    def test_scaled_screenshot(self) -> None:
        transform = build_transform(
            image_width=1280,
            image_height=720,
            monitors=[{"name": "DP-3", "x": 1440, "y": 499, "width": 2560, "height": 1440}],
            capture_width=1280,
            capture_height=720,
            monitor_name="DP-3",
        )
        point = convert_point(500, 500, transform)
        self.assertEqual(point["image_x"], 640)
        self.assertEqual(point["desktop_x"], 1440 + 1280)

    def test_crop_offset(self) -> None:
        transform = build_transform(
            image_width=2560,
            image_height=1440,
            monitors=MONITORS,
            crop={"x": 100, "y": 50, "width": 400, "height": 200},
            capture_width=2560,
            capture_height=1440,
        )
        point = convert_point(0, 0, transform)
        self.assertEqual(point["image_x"], 100)
        self.assertEqual(point["image_y"], 50)
        self.assertEqual(point["desktop_x"], 1540)
        self.assertEqual(point["desktop_y"], 549)

    def test_ambiguous_monitor_is_not_clickable(self) -> None:
        transform = build_transform(
            image_width=800,
            image_height=600,
            monitors=MONITORS,
            capture_width=800,
            capture_height=600,
        )
        self.assertFalse(transform.reliable)
        with self.assertRaises(CoordinateError):
            convert_point(10, 10, transform)


class VisionResultTests(unittest.TestCase):
    def _transform(self) -> ImageTransform:
        return build_transform(
            image_width=1920,
            image_height=1228,
            monitors=[{"name": "one", "x": 0, "y": 0, "width": 1920, "height": 1228}],
            capture_width=1920,
            capture_height=1228,
        )

    def test_validates_and_converts(self) -> None:
        payload = extract_json_object(
            '```json\n{"description":"Menü","answer":"Datei öffnen","visible_text":["Datei"],'
            '"elements":[{"label":"Datei öffnen","role":"button","box":[583,164,795,241],'
            '"confidence":0.91,"text_uncertain":false}],"uncertainty":""}\n```'
        )
        result = validate_vision_payload(payload, self._transform(), question="Wo ist Datei öffnen?")
        self.assertTrue(result["ok"])
        self.assertNotIn("click_safe", result)
        element = result["elements"][0]
        self.assertEqual(element["box"]["image"][0], round(583 * 1920 / 1000))
        self.assertIn("center", element)
        self.assertNotIn("click_safe", element)

    def test_model_pixel_claim_does_not_skip_rescale(self) -> None:
        payload = {
            "description": "UI",
            "answer": "box in pixels",
            "visible_text": [],
            "elements": [{"label": "OK", "box": [100, 100, 200, 200], "confidence": 0.9}],
            "uncertainty": "pixel coordinates",
        }
        result = validate_vision_payload(payload, self._transform())
        self.assertTrue(result["model_claimed_pixels"])
        self.assertEqual(result["elements"][0]["box"]["image"][0], round(100 * 1920 / 1000))

    def test_ambiguous_il1_stays_uncertain(self) -> None:
        payload = {
            "description": "Text",
            "answer": "I1",
            "visible_text": ["I1"],
            "elements": [{"label": "I1", "box": [10, 10, 40, 40], "confidence": 0.95, "click_safe": True}],
            "uncertainty": "",
            "click_safe": True,
        }
        result = validate_vision_payload(payload, self._transform(), question="Steht dort exakt Il1?")
        self.assertTrue(result["model_click_safe_ignored"])
        self.assertNotIn("click_safe", result)
        self.assertTrue(result["elements"][0]["text_uncertain"])

    def test_missing_box_is_rejected(self) -> None:
        payload = {
            "description": "UI",
            "answer": "Knopf",
            "elements": [{"label": "OK", "center": [10, 10], "confidence": 0.99, "click_safe": True}],
        }
        result = validate_vision_payload(payload, self._transform())
        self.assertEqual(result["elements"], [])
        self.assertTrue(result["rejected"])


class NativeVisionTests(unittest.TestCase):
    def test_fast_cmd_loads_projector_and_big_does_not(self) -> None:
        with TemporaryDirectory() as raw:
            cfg = _cfg(Path(raw))
            projector = Path(raw) / "mmproj-Qwen3.5-9B-F16.gguf"
            fast_cmd = build_server_cmd(cfg.bin, cfg.fast, cfg.host, cfg.port, mmproj=projector)
            self.assertIn("--mmproj", fast_cmd)
            self.assertEqual(fast_cmd[fast_cmd.index("--mmproj") + 1], str(projector))
            self.assertEqual(fast_cmd[fast_cmd.index("-ngl") + 1], "99")
            self.assertIn("--jinja", fast_cmd)
            big_cmd = build_server_cmd(cfg.bin, cfg.big, cfg.host, cfg.port, mmproj=projector)
            self.assertNotIn("--mmproj", big_cmd)
            self.assertNotIn("-ot", big_cmd)

    def test_legacy_vision_cmd_stays_isolated(self) -> None:
        with TemporaryDirectory() as raw:
            cfg = _cfg(Path(raw))
            cmd = build_vision_cmd(cfg.bin, cfg.vision_model, cfg.vision_mmproj, cfg.host, cfg.vision_port, cfg.vision_ctx)
            self.assertIn("--mmproj", cmd)
            self.assertEqual(cmd[cmd.index("-np") + 1], "1")

    def test_projector_hash_rejects_wrong_file(self) -> None:
        with TemporaryDirectory() as raw:
            path = Path(raw) / "mmproj.gguf"
            path.write_bytes(b"not-the-projector")
            error = verify_fast_mmproj(path)
            self.assertIsNotNone(error)
            self.assertIn("Größe", error or "")

    def test_native_admission_keeps_tts_gate(self) -> None:
        self.assertGreaterEqual(vision_admission_free_mib(), 8104)
        needed = native_vision_required_free_mib(1169.0)
        self.assertGreaterEqual(needed, 1024.0)
        self.assertAlmostEqual(needed, (8474.0 - 1169.0) + 1024.0)

    def test_normal_path_refuses_legacy_qwen3_vl(self) -> None:
        with TemporaryDirectory() as raw:
            manager = LlamaServerManager(_cfg(Path(raw)))
            with patch.object(manager, "_spawn_vision") as spawned:
                with self.assertRaisesRegex(RuntimeError, "Qwen3-VL"):
                    manager.run_exclusive_vision(lambda _url: "nope")
            spawned.assert_not_called()

    def test_refuses_native_vision_while_inference_active(self) -> None:
        with TemporaryDirectory() as raw:
            manager = LlamaServerManager(_cfg(Path(raw)))
            flight = reset_inference_flight_for_tests()
            with flight.sync_hold("stream_chat"):
                with self.assertRaisesRegex(RuntimeError, "Inferenz aktiv"):
                    manager.run_native_vision(lambda _url: "nope")

    def test_fast_vision_does_not_unload_or_pause_tts(self) -> None:
        with TemporaryDirectory() as raw:
            manager = LlamaServerManager(_cfg(Path(raw)))
            reset_inference_flight_for_tests()
            process = MagicMock(poll=lambda: None)
            manager._owned = True
            manager._slot = "fast"
            manager._process = process
            manager._native_vision_ready = True
            events: list[str] = []
            manager.bind_vision_hooks(
                pause_gpu=lambda _status=None: events.append("pause") or {},
                resume_gpu=lambda *_args: events.append("resume"),
                wait_idle=lambda: events.append("idle"),
            )
            with patch.object(manager, "_refresh_native_vision"), patch.object(
                manager, "_port_open", return_value=True
            ), patch.object(manager, "_stop_owned") as stopped, patch.object(
                manager, "_spawn_vision"
            ) as spawned:
                result = manager.run_native_vision(lambda url: url)
            self.assertIn("18098", result)
            self.assertNotIn("18099", result)
            stopped.assert_not_called()
            spawned.assert_not_called()
            process.terminate.assert_not_called()
            self.assertEqual(events, [])
            self.assertEqual(manager._slot, "fast")
            self.assertFalse(manager.vision_lease_held)

    def test_unavailable_vision_does_not_load_qwen3_vl(self) -> None:
        with TemporaryDirectory() as raw:
            manager = LlamaServerManager(_cfg(Path(raw)))
            reset_inference_flight_for_tests()
            manager._owned = True
            manager._slot = "fast"
            manager._process = MagicMock(poll=lambda: None)
            manager._native_vision_ready = False
            manager._native_vision_status = "Native Vision ist nicht verfügbar. Fast läuft nur mit Text."
            with patch.object(manager, "_refresh_native_vision"), patch.object(
                manager, "_port_open", return_value=True
            ), patch.object(manager, "_spawn_vision") as spawned, patch.object(
                manager, "_stop_owned"
            ) as stopped:
                with self.assertRaisesRegex(RuntimeError, "nicht verfügbar"):
                    manager.run_native_vision(lambda _url: "nope")
            spawned.assert_not_called()
            stopped.assert_not_called()
            self.assertEqual(manager._slot, "fast")
            self.assertFalse(manager.vision_lease_held)

    def test_chat_vision_uses_fast_then_restores_big(self) -> None:
        with TemporaryDirectory() as raw:
            manager = LlamaServerManager(_cfg(Path(raw)))
            reset_inference_flight_for_tests()
            manager._owned = True
            manager._slot = "big"
            manager._process = MagicMock(poll=lambda: None)
            restored: list[str] = []

            def stop(_status=None) -> None:
                manager._owned = False
                manager._slot = None
                manager._process = None

            def spawn(spec, _status=None) -> None:
                manager._owned = True
                manager._slot = spec.key
                manager._spawn_mmproj = Path(raw) / "mmproj.gguf"
                manager._process = MagicMock(poll=lambda: None)
                manager._native_vision_ready = True

            def wait(_spec, _status=None) -> None:
                manager._native_vision_ready = True

            def restore(slot, _status=None) -> None:
                restored.append(slot)
                manager._owned = True
                manager._slot = slot
                manager._process = MagicMock(poll=lambda: None)

            with patch.object(manager, "_stop_owned", side_effect=stop), patch.object(
                manager, "_spawn", side_effect=spawn
            ), patch.object(manager, "_wait_ready_sync", side_effect=wait), patch.object(
                manager, "_refresh_native_vision"
            ), patch.object(manager, "_restore_slot_sync", side_effect=restore), patch.object(
                manager, "_spawn_vision"
            ) as spawned, patch.object(manager, "_port_open", return_value=True):
                result = manager.run_native_vision(lambda url: url)
            self.assertIn("18098", result)
            spawned.assert_not_called()
            self.assertEqual(restored, ["big"])
            self.assertEqual(manager._slot, "big")
            self.assertFalse(manager.vision_lease_held)

    def test_native_cancel_does_not_stop_fast(self) -> None:
        with TemporaryDirectory() as raw:
            manager = LlamaServerManager(_cfg(Path(raw)))
            reset_inference_flight_for_tests()
            process = MagicMock(poll=lambda: None)
            manager._owned = True
            manager._slot = "fast"
            manager._process = process
            manager._native_vision_ready = True

            def infer(_url: str) -> str:
                manager.request_vision_abort()
                if manager._vision_abort.is_set():
                    raise RuntimeError("Vision-Analyse wurde abgebrochen.")
                return "nope"

            with patch.object(manager, "_refresh_native_vision"), patch.object(
                manager, "_port_open", return_value=True
            ):
                with self.assertRaisesRegex(RuntimeError, "abgebrochen"):
                    manager.run_native_vision(infer)
            process.terminate.assert_not_called()
            self.assertEqual(manager._slot, "fast")
            self.assertFalse(manager.vision_lease_held)

    def test_second_vision_request_is_rejected(self) -> None:
        with TemporaryDirectory() as raw:
            manager = LlamaServerManager(_cfg(Path(raw)))
            reset_inference_flight_for_tests()
            manager._lifecycle.acquire()
            try:
                with self.assertRaisesRegex(RuntimeError, "bereits"):
                    manager.run_native_vision(lambda _url: "nope")
            finally:
                manager._lifecycle.release()

    def test_ensure_slot_blocked_during_vision(self) -> None:
        import asyncio

        with TemporaryDirectory() as raw:
            manager = LlamaServerManager(_cfg(Path(raw)))
            manager._vision_lease = True
            with self.assertRaisesRegex(RuntimeError, "Vision-Analyse"):
                asyncio.run(manager.ensure_slot("fast"))

    def test_low_vram_keeps_text_only_fast(self) -> None:
        with TemporaryDirectory() as raw:
            root = Path(raw)
            cfg = _cfg(root)
            projector = root / "mmproj.gguf"
            projector.write_bytes(b"x")
            cfg = LlamaConfig(
                bin=cfg.bin,
                host=cfg.host,
                port=cfg.port,
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
                ready_timeout=cfg.ready_timeout,
                fast=cfg.fast,
                big=cfg.big,
                vision_model=cfg.vision_model,
                vision_mmproj=cfg.vision_mmproj,
                vision_port=cfg.vision_port,
                vision_ctx=cfg.vision_ctx,
                fast_mmproj=projector,
            )
            manager = LlamaServerManager(cfg)
            with patch("llama_manager.verify_fast_mmproj", return_value=None), patch(
                "llama_manager._nvidia_free_mib", return_value=1500.0
            ), patch("llama_manager._nvidia_used_mib", return_value=1100.0):
                chosen = manager._select_fast_mmproj()
            self.assertIsNone(chosen)
            self.assertFalse(manager.native_vision_ready)
            self.assertIn("nur mit Text", manager.native_vision_status)


class DesktopVisionGuardTests(unittest.TestCase):
    def test_unsafe_vision_click_is_rejected(self) -> None:
        session = DesktopSession()
        session.begin_turn("Klicke auf dem Bildschirm")
        session.last_vision = {
            "screenshot_id": "abc",
            "source_image": {"width": 100, "height": 100},
            "elements": [],
            "coordinate_space": {"reliable": False},
            "click_safe": True,
        }
        result = session.control("click", {"x": 10, "y": 10})
        self.assertFalse(result["ok"])
        self.assertIn("nicht geklickt", result["error"])
        self.assertFalse(session.input_armed)

    def test_emergency_stop_blocks_vision_without_arming(self) -> None:
        from desktop_runtime import latch_path
        from desktop_vision import desktop_vision_handler
        from web_tools import ToolContext

        from desktop_session import get_session

        session_prompt = "Was steht auf dem Screenshot vom Bildschirm?"
        session = get_session()
        session.begin_turn(session_prompt)
        session.bound_turn = "vision-stop"
        latch_path().parent.mkdir(parents=True, exist_ok=True)
        previous = latch_path().read_text(encoding="utf-8") if latch_path().exists() else None
        latch_path().write_text("global_shortcut\n", encoding="utf-8")
        try:
            text = desktop_vision_handler(
                {"question": "Was ist sichtbar?"},
                ToolContext(extra={"user_prompt": session_prompt, "desktop_turn": "vision-stop"}),
            )
        finally:
            if previous is None:
                if latch_path().exists():
                    latch_path().unlink()
            else:
                latch_path().write_text(previous, encoding="utf-8")
        payload = json.loads(text)
        self.assertFalse(payload.get("ok"))
        self.assertIn("Notfall-Stopp", payload.get("error", ""))

    def test_unmatched_vision_query_falls_back_to_active_window(self) -> None:
        session = DesktopSession()
        session.begin_turn("Lies den Screenshot vom Bildschirm")
        calls: list[str] = []

        def resolve(query: str):
            calls.append(query)
            if query == "Jarvis":
                return {"app_instance_id": "app-1", "window_instance_id": "win-1"}
            return None

        session.ensure_mcp = lambda: None  # type: ignore[method-assign]
        session._resolve_target = resolve  # type: ignore[method-assign]
        target = session._resolve_vision_target("Jarvis-Fenster", {"title": "Jarvis", "app": "jarvis"})
        self.assertEqual(target, {"app_instance_id": "app-1", "window_instance_id": "win-1"})
        self.assertEqual(calls[0], "Jarvis-Fenster")
        self.assertIn("Jarvis", calls)

    def test_monitor_crop_uses_active_window_origin(self) -> None:
        from desktop_session import _crop_active_monitor

        desktop = _png(4000, 2560)
        monitors = [
            {"name": "DP-2", "x": 0, "y": 0, "width": 1440, "height": 2560},
            {"name": "DP-3", "x": 1440, "y": 499, "width": 2560, "height": 1440},
        ]
        window = {"x": 0, "y": 806, "width": 1440, "height": 948}
        with patch("desktop_vision.crop_png", side_effect=lambda data, crop: _png(crop["width"], crop["height"])) as cropped:
            result = _crop_active_monitor(desktop, monitors, window)
        self.assertEqual(result["monitor_name"], "DP-2")
        self.assertEqual(result["origin_x"], 0)
        self.assertEqual(result["origin_y"], 0)
        self.assertEqual((result["width"], result["height"]), (1440, 2560))
        cropped.assert_called_once()
        self.assertEqual(cropped.call_args.args[1]["x"], 0)
        self.assertEqual(cropped.call_args.args[1]["width"], 1440)

    def test_named_and_both_monitor_crops(self) -> None:
        from desktop_session import _crop_requested_monitor

        desktop = _png(4000, 2560)
        monitors = [
            {"name": "DP-3", "x": 0, "y": 0, "width": 1440, "height": 2560},
            {"name": "DP-2", "x": 1440, "y": 499, "width": 2560, "height": 1440},
        ]
        with patch("desktop_vision.crop_png", side_effect=lambda data, crop: _png(crop["width"], crop["height"])) as cropped:
            right = _crop_requested_monitor(desktop, monitors, None, "DP-2")
            left = _crop_requested_monitor(desktop, monitors, None, "DP-3")
            both = _crop_requested_monitor(desktop, monitors, None, "both")
        self.assertEqual(right["monitor_name"], "DP-2")
        self.assertEqual((right["origin_x"], right["origin_y"], right["width"], right["height"]), (1440, 499, 2560, 1440))
        self.assertEqual(left["monitor_name"], "DP-3")
        self.assertEqual((left["width"], left["height"]), (1440, 2560))
        self.assertTrue(both["survey"])
        self.assertEqual(both["monitor_name"], "both")
        self.assertEqual((both["width"], both["height"]), (4000, 2560))
        self.assertEqual(cropped.call_count, 2)
        self.assertEqual(cropped.call_args_list[0].args[1], {"x": 1440, "y": 499, "width": 2560, "height": 1440})

    def test_both_monitor_survey_blocks_click(self) -> None:
        session = DesktopSession()
        session.begin_turn("Lies beide Monitore und klicke nichts")
        session.last_vision = {
            "survey": True,
            "click_blocked": True,
            "screenshot_id": "abc",
            "captured_at": time.time(),
            "coordinate_space": {"reliable": False},
            "elements": [],
        }
        blocked = session._vision_click_guard(100, 100, "click")
        self.assertIsNotNone(blocked)
        self.assertIn("beider Monitore", blocked["error"])

    def test_truncated_vision_reply_retries_once_for_closed_json(self) -> None:
        from desktop_vision import VISION_PROMPT, _chat_vision_json

        self.assertIn("höchstens 8", VISION_PROMPT)
        replies = [
            RuntimeError("Vision-Antwort wurde abgeschnitten."),
            '{"description":"Jarvis","answer":"Bereit","visible_text":["Bereit"],"elements":[],"uncertainty":""}',
        ]

        def fake_chat(_url: str, prompt: str, _image: bytes, _mime: str) -> str:
            item = replies.pop(0)
            if isinstance(item, Exception):
                raise item
            self.assertIn("geschlossenen JSON-Objekt", prompt)
            return item

        with patch("desktop_vision._chat_vision", side_effect=fake_chat):
            raw = _chat_vision_json("http://127.0.0.1:9", "prompt", "Status?", b"png", "image/png")
        self.assertEqual(extract_json_object(raw)["answer"], "Bereit")
        self.assertEqual(replies, [])

    def test_registry_exposes_desktop_vision(self) -> None:
        from tool_registry import default_registry

        registry = default_registry()
        self.assertIsNotNone(registry.get("desktop_vision"))
        self.assertGreaterEqual(registry.get("desktop_vision").timeout_s or 0, 300)

    def _vision_target(self, *, grounded: bool, label: str = "VISION TEST BUTTON") -> dict:
        return {
            "screenshot_id": hashlib.sha256(b"png").hexdigest(),
            "captured_at": time.time(),
            "source_image": {"width": 200, "height": 100},
            "coordinate_space": {
                "reliable": True,
                "origin_x": 0,
                "origin_y": 0,
                "image_width": 200,
                "image_height": 100,
                "monitor": {"x": 0, "y": 0, "width": 200, "height": 100},
            },
            "active_window": {"title": "Jarvis Vision Click Test"},
            "click_safe": True,
            "elements": [
                {
                    "label": label,
                    "text_uncertain": False,
                    "grounded": grounded,
                    "needs_confirmation": not grounded,
                    "model_confidence": 0.99,
                    "click_safe": True,
                    "center": {"x": 40, "y": 30},
                    "box": {"desktop": [20, 20, 60, 40], "image": [20, 20, 60, 40]},
                }
            ],
        }

    def test_model_click_safe_does_not_authorize_ungrounded_click(self) -> None:
        session = DesktopSession()
        session.begin_turn("Klicke auf dem Bildschirm den Button VISION TEST BUTTON")
        session.remember_vision(self._vision_target(grounded=False), b"png")
        session._vision_target_stale = lambda _element: None  # type: ignore[method-assign]
        result = session.control("click", {"x": 40, "y": 30})
        self.assertFalse(result["ok"])
        self.assertTrue(result.get("needs_confirmation"))
        self.assertFalse(session.input_armed)

    def test_confirmation_allows_ungrounded_click_gate(self) -> None:
        session = DesktopSession()
        session.begin_turn("Ich bestätige den Klick auf VISION TEST BUTTON am Bildschirm")
        session.remember_vision(self._vision_target(grounded=False), b"png")
        session._vision_target_stale = lambda _element: None  # type: ignore[method-assign]
        blocked = session._vision_click_guard(40, 30, "click")
        self.assertIsNone(blocked)

    def test_grounded_target_passes_click_gate(self) -> None:
        session = DesktopSession()
        session.begin_turn("Klicke auf dem Bildschirm den Button VISION TEST BUTTON")
        session.remember_vision(self._vision_target(grounded=True), b"png")
        session._vision_target_stale = lambda _element: None  # type: ignore[method-assign]
        self.assertIsNone(session._vision_click_guard(40, 30, "click"))

    def test_missing_named_button_is_not_replaced_by_neighbor(self) -> None:
        session = DesktopSession()
        session.begin_turn("Klicke auf dem Bildschirm den Button NONEXISTENT JARVIS BUTTON")
        session.remember_vision(self._vision_target(grounded=True), b"png")
        session._vision_target_stale = lambda _element: None  # type: ignore[method-assign]
        result = session.control("click", {"x": 40, "y": 30})
        self.assertFalse(result["ok"])
        self.assertIn("nicht zuverlässig gefunden", result["error"])
        self.assertFalse(session.input_armed)

    def test_stale_screenshot_blocks_click(self) -> None:
        session = DesktopSession()
        session.begin_turn("Klicke auf dem Bildschirm den Button VISION TEST BUTTON")
        session.remember_vision(self._vision_target(grounded=True), b"png")
        session._vision_target_stale = lambda _element: "Der Bildschirm hat sich seit dem Screenshot geändert. Es wird nicht geklickt."  # type: ignore[method-assign]
        result = session.control("click", {"x": 40, "y": 30})
        self.assertFalse(result["ok"])
        self.assertIn("geändert", result["error"])

    def test_ocr_grounds_visible_button_label(self) -> None:
        from vision_ground import ground_elements, ocr_language, ocr_words

        if ocr_language() is None:
            self.skipTest("tesseract language data missing")
        image = _button_png("VISION TEST BUTTON")
        words = ocr_words(image)
        self.assertTrue(any("VISION" in str(word.get("text") or "") for word in words))
        grounded = ground_elements(
            [
                {
                    "label": "VISION TEST BUTTON",
                    "text_uncertain": False,
                    "center": {"x": 160, "y": 60},
                    "box": {"image": [40, 30, 280, 90], "desktop": [40, 30, 280, 90]},
                }
            ],
            image=image,
            crop=None,
            ocr=words,
            atspi_lookup=lambda _label, **_kwargs: False,
        )
        self.assertEqual(grounded[0]["grounding"], ["ocr"])
        self.assertTrue(grounded[0]["grounded"])
        missing = ground_elements(
            [
                {
                    "label": "NONEXISTENT JARVIS BUTTON",
                    "text_uncertain": False,
                    "center": {"x": 160, "y": 60},
                    "box": {"image": [40, 30, 280, 90], "desktop": [40, 30, 280, 90]},
                }
            ],
            image=image,
            crop=None,
            ocr=words,
            atspi_lookup=lambda _label, **_kwargs: False,
        )
        self.assertFalse(missing[0]["grounded"])
        self.assertTrue(missing[0]["needs_confirmation"])

    def test_ocr_grounds_light_text_on_dark_screen(self) -> None:
        from vision_ground import ground_elements, ocr_language, ocr_words

        if ocr_language() is None:
            self.skipTest("tesseract language data missing")
        image = _button_png("VISION TEST BUTTON", dark=True)
        words = ocr_words(image)
        self.assertTrue(any("VISION" in str(word.get("text") or "").upper() for word in words))
        grounded = ground_elements(
            [
                {
                    "label": "VISION TEST BUTTON",
                    "text_uncertain": False,
                    "center": {"x": 160, "y": 60},
                    "box": {"image": [40, 30, 280, 90], "desktop": [40, 30, 280, 90]},
                }
            ],
            image=image,
            crop=None,
            ocr=words,
            atspi_lookup=lambda _label, **_kwargs: False,
        )
        self.assertIn("ocr", grounded[0]["grounding"])
        self.assertTrue(grounded[0]["grounded"])
        missing = ground_elements(
            [
                {
                    "label": "NONEXISTENT JARVIS BUTTON",
                    "text_uncertain": False,
                    "center": {"x": 160, "y": 60},
                    "box": {"image": [40, 30, 280, 90], "desktop": [40, 30, 280, 90]},
                }
            ],
            image=image,
            crop=None,
            ocr=words,
            atspi_lookup=lambda _label, **_kwargs: False,
        )
        self.assertFalse(missing[0]["grounded"])

    def test_atspi_ignores_chat_text_that_only_mentions_the_label(self) -> None:
        from vision_ground import atspi_has_label

        window = {"title": "Jarvis Vision Click Test", "app": "chromium"}
        box = [20, 20, 80, 50]
        hits = [
            {
                "name": "Klicke auf dem Bildschirm den Button VISION TEST BUTTON.",
                "role": "label",
                "app": "jarvis",
                "window": "Jarvis",
                "bounds": [20, 20, 80, 50],
            },
            {
                "name": "VISION TEST BUTTON",
                "role": "button",
                "app": "jarvis",
                "window": "Jarvis",
                "bounds": [10, 10, 40, 30],
            },
        ]

        def fake_find(name: str, limit: int = 32):
            return hits

        import desktop_a11y

        original = desktop_a11y.find_named_controls
        desktop_a11y.find_named_controls = fake_find
        try:
            self.assertFalse(atspi_has_label("VISION TEST BUTTON", box=box, window=window))
            hits.append(
                {
                    "name": "VISION TEST BUTTON",
                    "role": "button",
                    "app": "chromium",
                    "window": "Jarvis Vision Click Test",
                    "bounds": [22, 22, 78, 48],
                }
            )
            self.assertTrue(atspi_has_label("VISION TEST BUTTON", box=box, window=window))
            hits.append(
                {
                    "name": "VISION TEST BUTTON",
                    "role": "button",
                    "app": "chromium",
                    "window": "Jarvis Vision Click Test",
                    "bounds": [24, 24, 70, 46],
                }
            )
            self.assertFalse(atspi_has_label("VISION TEST BUTTON", box=box, window=window))
        finally:
            desktop_a11y.find_named_controls = original

    def test_crop_ocr_grounds_when_full_image_words_miss_the_button(self) -> None:
        from vision_ground import ground_elements, ocr_language

        if ocr_language() is None:
            self.skipTest("tesseract language data missing")
        image = _button_png("VISION TEST BUTTON", dark=True)
        grounded = ground_elements(
            [
                {
                    "label": "VISION TEST BUTTON",
                    "text_uncertain": False,
                    "center": {"x": 160, "y": 60},
                    "box": {"image": [40, 30, 280, 90], "desktop": [40, 30, 280, 90]},
                }
            ],
            image=image,
            crop=None,
            ocr=[],
            atspi_lookup=lambda _label, **_kwargs: False,
        )
        self.assertEqual(grounded[0]["grounding"], ["ocr"])
        self.assertTrue(grounded[0]["grounded"])
        elsewhere = ground_elements(
            [
                {
                    "label": "VISION TEST BUTTON",
                    "text_uncertain": False,
                    "center": {"x": 20, "y": 10},
                    "box": {"image": [0, 0, 30, 20], "desktop": [0, 0, 30, 20]},
                }
            ],
            image=image,
            crop=None,
            ocr=[],
            atspi_lookup=lambda _label, **_kwargs: False,
        )
        self.assertFalse(elsewhere[0]["grounded"])

    def test_missing_ocr_language_is_a_clear_error(self) -> None:
        from vision_ground import ocr_language, ocr_language_error, ocr_words

        with TemporaryDirectory() as raw:
            with patch.dict("os.environ", {"JARVIS_TESSDATA": raw}):
                error = ocr_language_error()
                self.assertIsNotNone(error)
                self.assertIn("deu", error or "")
                self.assertIn("eng", error or "")
                self.assertIsNone(ocr_language())
                self.assertEqual(ocr_words(b"png"), [])

    def test_ambiguous_glyphs_are_not_grounded(self) -> None:
        from vision_ground import glyph_ambiguous, ground_elements

        self.assertTrue(glyph_ambiguous("Il1"))
        self.assertTrue(glyph_ambiguous("I1l"))
        grounded = ground_elements(
            [
                {
                    "label": "Il1",
                    "text_uncertain": False,
                    "center": {"x": 40, "y": 30},
                    "box": {"image": [20, 20, 60, 40], "desktop": [20, 20, 60, 40]},
                }
            ],
            image=b"png",
            crop=None,
            ocr=[{"text": "Il1", "conf": 90, "box": [20, 20, 60, 40]}],
            atspi_lookup=lambda _label, **_kwargs: True,
        )
        self.assertFalse(grounded[0]["grounded"])
        self.assertTrue(grounded[0]["text_uncertain"])

    def test_mismatched_screenshot_identity_blocks_click(self) -> None:
        session = DesktopSession()
        session.begin_turn("Klicke auf dem Bildschirm den Button VISION TEST BUTTON")
        target = self._vision_target(grounded=True)
        target["screenshot_id"] = "deadbeef"
        session.remember_vision(target, b"png")
        session._vision_target_stale = lambda _element: None  # type: ignore[method-assign]
        blocked = session._vision_click_guard(40, 30, "click")
        self.assertIsNotNone(blocked)
        self.assertIn("Identität", blocked["error"])


def _button_png(label: str, *, dark: bool = False) -> bytes:
    import os
    import sys

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice, Qt
    from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter

    app = QGuiApplication.instance() or QGuiApplication(sys.argv)
    image = QImage(320, 120, QImage.Format.Format_RGB32)
    image.fill(QColor("#101418") if dark else QColor("white"))
    painter = QPainter(image)
    painter.fillRect(40, 30, 240, 60, QColor("#1f6feb"))
    painter.setPen(QColor("white"))
    font = QFont("Sans", 16)
    font.setBold(True)
    painter.setFont(font)
    painter.drawText(40, 30, 240, 60, int(Qt.AlignmentFlag.AlignCenter), label)
    painter.end()
    blob = QByteArray()
    buffer = QBuffer(blob)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return bytes(blob)


class HandoffConversationTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_result_is_available_to_resumed_generation(self) -> None:
        from llm_service import LLMService
        from tool_registry import RegisteredTool, ToolRegistry

        seen: list[str] = []

        def handler(args, ctx=None):
            seen.append("vision")
            return json.dumps({"ok": True, "answer": "Datei öffnen", "grounded": True})

        class Backend:
            model_id = "fast"

            def __init__(self) -> None:
                self.calls = 0

            async def ensure_ready(self, _status=None) -> None:
                return None

            async def stream_chat(self, request, *, state=None):
                self.calls += 1
                if self.calls == 1:
                    if state is not None:
                        from inference_backend import ToolCall

                        state.tool_calls = [
                            ToolCall(id="v1", name="desktop_vision", arguments='{"question":"Was ist sichtbar?"}')
                        ]
                    if False:
                        yield ""
                    return
                tool_messages = [item for item in request.messages if item.get("role") == "tool"]
                self.tool_blob = tool_messages[-1]["content"] if tool_messages else ""
                yield "Der Button heißt Datei öffnen."

            async def aclose(self) -> None:
                return None

        backend = Backend()
        registry = ToolRegistry(
            {
                "desktop_vision": RegisteredTool(
                    name="desktop_vision",
                    description="vision",
                    parameters={"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
                    handler=handler,
                )
            }
        )
        service = LLMService(memory=_Memory(), backend=backend, tools=registry)  # type: ignore[arg-type]
        try:
            chunks = [
                chunk
                async for chunk in service.stream_reply(
                    "Was steht auf dem Bildschirm?",
                    tools=registry.schemas(),
                )
            ]
        finally:
            service.memory.shutdown()
        self.assertEqual(seen, ["vision"])
        self.assertIn("Datei", backend.tool_blob)
        self.assertIn("grounded", backend.tool_blob)
        self.assertIn("Datei öffnen", "".join(chunks))

    async def test_click_request_observes_with_vision_when_model_skips_tools(self) -> None:
        from llm_service import LLMService
        from tool_registry import RegisteredTool, ToolRegistry

        seen: list[str] = []

        def handler(args, ctx=None):
            seen.append(str(args.get("question") or ""))
            return json.dumps({"ok": True, "description": "VISION TEST BUTTON ist nicht sichtbar.", "elements": []})

        class Backend:
            model_id = "fast"

            def __init__(self) -> None:
                self.calls = 0

            async def ensure_ready(self, _status=None) -> None:
                return None

            async def stream_chat(self, request, *, state=None):
                self.calls += 1
                if self.calls == 1:
                    yield "Das Ziel fehlt."
                    return
                tool_messages = [item for item in request.messages if item.get("role") == "tool"]
                self.tool_blob = tool_messages[-1]["content"] if tool_messages else ""
                yield "Nach der Sichtprüfung ist das Ziel nicht vorhanden. Es wurde nicht geklickt."

            async def aclose(self) -> None:
                return None

        backend = Backend()
        registry = ToolRegistry(
            {
                "desktop_vision": RegisteredTool(
                    name="desktop_vision",
                    description="vision",
                    parameters={"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
                    handler=handler,
                )
            }
        )
        service = LLMService(memory=_Memory(), backend=backend, tools=registry)  # type: ignore[arg-type]
        try:
            chunks = [
                chunk
                async for chunk in service.stream_reply(
                    "Klicke auf dem Bildschirm den Button NONEXISTENT JARVIS BUTTON.",
                    tools=registry.schemas(),
                )
            ]
        finally:
            service.memory.shutdown()
        self.assertEqual(len(seen), 1)
        self.assertIn("NONEXISTENT JARVIS BUTTON", seen[0])
        self.assertIn("nicht sichtbar", backend.tool_blob)
        self.assertIn("nicht geklickt", "".join(chunks))


class _Memory:
    vault_available = False
    root = None

    def wait_until_ready(self, _timeout: float) -> None:
        return None

    def context_for(self, _prompt: str, limit: int = 4) -> str:
        return ""

    def shutdown(self) -> None:
        return None

    def remember_turn(self, *_args, **_kwargs) -> None:
        return None


if __name__ == "__main__":
    unittest.main()

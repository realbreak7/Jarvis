"""STT device configuration must keep CUDA optional for Inkling VRAM sharing."""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from stt_service import (
    VoiceActivitySTT,
    resolve_stt_compute_type,
    resolve_stt_cpu_threads,
    resolve_stt_device,
)


class SttDeviceConfigTests(unittest.TestCase):
    def test_default_device_is_cpu(self) -> None:
        with patch.dict(os.environ, {"JARVIS_STT_DEVICE": "cpu"}, clear=False):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            # Explicit default path when env asks for cpu.
            self.assertEqual(resolve_stt_device("cpu"), "cpu")
            self.assertEqual(resolve_stt_compute_type("cpu"), "int8")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("JARVIS_STT_DEVICE", None)
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertEqual(resolve_stt_device(), "cpu")

    def test_explicit_cuda_and_empty_visible_devices(self) -> None:
        with patch.dict(os.environ, {"JARVIS_STT_DEVICE": "cuda"}, clear=False):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertEqual(resolve_stt_device(), "cuda")
            self.assertEqual(resolve_stt_compute_type("cuda"), "float16")
        with patch.dict(os.environ, {"JARVIS_STT_DEVICE": "cuda", "CUDA_VISIBLE_DEVICES": ""}, clear=False):
            self.assertEqual(resolve_stt_device(), "cpu")

    def test_cpu_threads_default_and_env(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("JARVIS_STT_CPU_THREADS", None)
            self.assertEqual(resolve_stt_cpu_threads(), 8)
        self.assertEqual(resolve_stt_cpu_threads("4"), 4)
        self.assertEqual(resolve_stt_cpu_threads("0"), 1)
        self.assertEqual(resolve_stt_cpu_threads("nope"), 8)
        with patch.dict(os.environ, {"JARVIS_STT_CPU_THREADS": "12"}, clear=False):
            self.assertEqual(resolve_stt_cpu_threads(), 12)

    def test_voice_activity_stt_uses_configured_device(self) -> None:
        stt = VoiceActivitySTT(
            on_transcript=lambda _t: None,
            device="cpu",
            compute_type="int8",
            model_name="large-v3-turbo",
        )
        self.assertEqual(stt.device, "cpu")
        self.assertEqual(stt.compute_type, "int8")

    def test_cuda_load_failure_falls_back_to_cpu_without_raising(self) -> None:
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}, clear=False):
            stt = VoiceActivitySTT(on_transcript=lambda _t: None, device="cuda", compute_type="float16")
        statuses: list[str] = []
        stt.on_status = statuses.append
        cpu_model = object()
        seen_threads: list[int] = []

        def factory(name, device, compute_type, cpu_threads=8):
            seen_threads.append(cpu_threads)
            if device == "cuda":
                raise RuntimeError("cuda init failed")
            return cpu_model

        with patch.dict(os.environ, {"JARVIS_STT_CPU_THREADS": "8"}, clear=False):
            with patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=factory)}):
                stt._load_model()
        self.assertIs(stt.model, cpu_model)
        self.assertEqual(stt.device, "cpu")
        self.assertTrue(any("CPU FALLBACK" in item for item in statuses))
        self.assertTrue(seen_threads)
        self.assertEqual(seen_threads[-1], 8)


class StartupCudaVisibleDevicesTests(unittest.TestCase):
    def test_empty_cuda_visible_devices_forces_cpu_stt_and_skips_reexec(self) -> None:
        import main as jarvis_main

        previous_device = os.environ.get("JARVIS_STT_DEVICE")
        previous_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        previous_reexec = os.environ.get("JARVIS_REEXEC")
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            os.environ.pop("JARVIS_STT_DEVICE", None)
            os.environ.pop("JARVIS_REEXEC", None)
            with patch.object(jarvis_main.os, "execv") as execv:
                jarvis_main._ensure_cuda_env()
                execv.assert_not_called()
            self.assertEqual(os.environ.get("JARVIS_STT_DEVICE"), "cpu")
        finally:
            if previous_device is None:
                os.environ.pop("JARVIS_STT_DEVICE", None)
            else:
                os.environ["JARVIS_STT_DEVICE"] = previous_device
            if previous_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = previous_visible
            if previous_reexec is None:
                os.environ.pop("JARVIS_REEXEC", None)
            else:
                os.environ["JARVIS_REEXEC"] = previous_reexec

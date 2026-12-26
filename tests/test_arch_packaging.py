"""Packaging, launcher, and first-user setup regressions."""

from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class ArchPackagingTests(unittest.TestCase):
    def test_license_and_notices_exist(self) -> None:
        license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Apache License", license_text)
        self.assertIn("Version 2.0, January 2004", license_text)
        notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
        self.assertIn("Apache License, Version 2.0", notice)
        third = (ROOT / "THIRD-PARTY-NOTICES.md").read_text(encoding="utf-8")
        self.assertIn("Three.js", third)
        self.assertIn("Copyright 2010-2023 Three.js Authors", third)
        self.assertIn("Shin Megami Boson", third)
        self.assertIn("assets/tts/jarvis_ref.wav", third)

    def test_pkgbuild_excludes_private_runtime(self) -> None:
        text = (ROOT / "packaging" / "PKGBUILD").read_text(encoding="utf-8")
        self.assertIn("--exclude='./.env'", text)
        self.assertIn("*.gguf", text)
        self.assertIn("*.so", text)
        self.assertIn("/usr/lib/jarvis", text)
        self.assertIn("jarvis-setup", text)
        self.assertNotIn("Dokumente/Jarvis", text)
        self.assertNotIn("/home/", text)

    def test_setup_script_is_user_local_and_does_not_start_privileged_functions(self) -> None:
        script = ROOT / "scripts" / "jarvis-setup.sh"
        text = script.read_text(encoding="utf-8")
        self.assertTrue(script.stat().st_mode & stat.S_IXUSR)
        self.assertIn("XDG_CONFIG_HOME", text)
        self.assertIn("requirements.txt", text)
        self.assertIn("not as root", text)
        self.assertNotIn("mic_start", text)
        self.assertNotIn("desktop_control", text)
        self.assertNotIn("sudo", text)

    def test_launcher_loads_user_config_and_keeps_checkout_venv(self) -> None:
        text = (ROOT / "start_jarvis.sh").read_text(encoding="utf-8")
        self.assertIn("$config_dir/.env", text)
        self.assertIn("$project_dir/.env", text)
        self.assertIn("$project_dir/.venv/bin/python", text)
        self.assertIn("jarvis-setup", text)

    def test_cuda_library_dirs_include_interpreter_site_packages(self) -> None:
        import main as jarvis_main

        with tempfile.TemporaryDirectory() as tmp:
            nvidia = Path(tmp) / "nvidia" / "cublas" / "lib"
            nvidia.mkdir(parents=True)
            with patch("sysconfig.get_paths", return_value={"purelib": tmp}):
                found = jarvis_main._cuda_library_dirs()
            self.assertIn(str(nvidia), found)

    def test_webrtc_library_uses_user_cache_when_prefix_is_read_only(self) -> None:
        import voice_aec_webrtc as webrtc

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            with patch.dict(os.environ, {"XDG_CACHE_HOME": str(cache), "JARVIS_WEBRTC_APM_LIB": ""}, clear=False):
                with patch.object(webrtc.os, "access", return_value=False):
                    with patch.object(Path, "is_file", return_value=False):
                        path = webrtc.library_path()
            self.assertEqual(path, cache / "jarvis" / "libjarvis_webrtc_apm.so")


if __name__ == "__main__":
    unittest.main()

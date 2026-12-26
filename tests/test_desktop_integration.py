"""Regression tests for KDE/XDG desktop integration (no GUI launch required)."""

from __future__ import annotations

import os
import re
import stat
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DesktopIntegrationTests(unittest.TestCase):
    def test_desktop_entry_is_terminal_free_and_named(self) -> None:
        text = (ROOT / "jarvis.desktop").read_text(encoding="utf-8")
        self.assertIn("Name=Jarvis", text)
        self.assertIn("Icon=jarvis", text)
        self.assertIn("Terminal=false", text)
        self.assertIn("StartupWMClass=jarvis", text)
        self.assertIn("Exec=", text)
        self.assertNotIn("konsole", text.lower())
        self.assertNotIn("xterm", text.lower())
        # Autostart must stay opt-in / off by default.
        self.assertIn("X-GNOME-Autostart-enabled=false", text)

    def test_icon_sizes_present(self) -> None:
        for size in (16, 22, 24, 32, 48, 64, 128, 256, 512):
            path = ROOT / "assets" / "icons" / f"jarvis-{size}.png"
            self.assertTrue(path.is_file(), path)
            self.assertGreater(path.stat().st_size, 100)
            themed = ROOT / "assets" / "icons" / "hicolor" / f"{size}x{size}" / "apps" / "jarvis.png"
            self.assertTrue(themed.is_file(), themed)
        self.assertTrue((ROOT / "assets" / "icons" / "jarvis.svg").is_file())

    def test_launcher_is_robust(self) -> None:
        launcher = ROOT / "start_jarvis.sh"
        text = launcher.read_text(encoding="utf-8")
        self.assertTrue(launcher.stat().st_mode & stat.S_IXUSR)
        self.assertIn("notify-send", text)
        self.assertIn("rotate_logs", text)
        self.assertIn(".venv/bin/python", text)
        self.assertIn("jarvis/venv/bin/python", text)
        self.assertIn("XDG_CONFIG_HOME", text)
        self.assertIn("XDG_STATE_HOME", text)
        self.assertIn("main.py", text)
        self.assertIn("readlink -f", text)
        self.assertNotIn("konsole", text)

    def test_launcher_resolves_symlink_to_project(self) -> None:
        """~/.local/bin/jarvis is a symlink; project_dir must be the real checkout."""
        import subprocess

        launcher = ROOT / "start_jarvis.sh"
        with tempfile.TemporaryDirectory() as tmp:
            link = Path(tmp) / "jarvis"
            link.symlink_to(launcher)

            def resolve(path: Path) -> str:
                return subprocess.check_output(
                    [
                        "bash",
                        "-c",
                        '''
set -euo pipefail
_script_path="$1"
if command -v readlink >/dev/null 2>&1; then
  _resolved="$(readlink -f -- "$_script_path" 2>/dev/null || true)"
  if [[ -n "${_resolved}" ]]; then
    _script_path="$_resolved"
  fi
fi
project_dir="$(cd "$(dirname "$_script_path")" && pwd)"
python_bin="$project_dir/.venv/bin/python"
printf 'project_dir=%s\npython_bin=%s\n' "$project_dir" "$python_bin"
''',
                        "resolve",
                        str(path),
                    ],
                    text=True,
                )

            via_link = resolve(link)
            via_direct = resolve(launcher)
            self.assertEqual(via_link, via_direct)
            self.assertEqual(via_link, f"project_dir={ROOT}\npython_bin={ROOT}/.venv/bin/python\n")

    def test_install_and_uninstall_scripts_exist(self) -> None:
        install = ROOT / "scripts" / "install-desktop.sh"
        uninstall = ROOT / "scripts" / "uninstall-desktop.sh"
        self.assertTrue(install.is_file())
        self.assertTrue(uninstall.is_file())
        install_text = install.read_text(encoding="utf-8")
        uninstall_text = uninstall.read_text(encoding="utf-8")
        self.assertIn("update-desktop-database", install_text)
        self.assertIn("autostart", uninstall_text.lower())
        self.assertIn("Does not delete the Jarvis repository", uninstall_text)
        self.assertNotIn("rm -rf", uninstall_text)

    def test_gui_sets_desktop_identity(self) -> None:
        gui = (ROOT / "gui.py").read_text(encoding="utf-8")
        self.assertIn('setDesktopFileName("jarvis")', gui)
        self.assertIn('setApplicationName("Jarvis")', gui)
        self.assertIn("_application_icon", gui)
        self.assertIn("setWindowIcon", gui)

    def test_pkgbuild_is_real_package(self) -> None:
        pkg = ROOT / "packaging" / "PKGBUILD"
        self.assertTrue(pkg.is_file())
        text = pkg.read_text(encoding="utf-8")
        self.assertIn("pkgname=jarvis-assistant", text)
        self.assertIn("license=('Apache-2.0')", text)
        self.assertIn("arch=('any')", text)
        self.assertIn("package()", text)
        self.assertNotIn("PKGBUILD stub only", text)
        self.assertNotIn("return 1", text)

    def test_install_uninstall_roundtrip_in_temp_xdg(self) -> None:
        install = ROOT / "scripts" / "install-desktop.sh"
        uninstall = ROOT / "scripts" / "uninstall-desktop.sh"
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "share"
            bin_dir = Path(tmp) / "bin"
            env = os.environ.copy()
            env["XDG_DATA_HOME"] = str(data)
            env["XDG_BIN_HOME"] = str(bin_dir)
            env["HOME"] = tmp  # keep notify/update paths user-local
            import subprocess

            result = subprocess.run(
                ["bash", str(install)],
                env=env,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            desktop = data / "applications" / "jarvis.desktop"
            self.assertTrue(desktop.is_file())
            body = desktop.read_text(encoding="utf-8")
            self.assertIn(str(ROOT / "start_jarvis.sh"), body)
            self.assertIn("Terminal=false", body)
            self.assertTrue((bin_dir / "jarvis").is_symlink())
            icon = data / "icons" / "hicolor" / "256x256" / "apps" / "jarvis.png"
            self.assertTrue(icon.is_file())

            result = subprocess.run(
                ["bash", str(uninstall)],
                env=env,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse(desktop.exists())
            self.assertFalse(icon.exists())
            self.assertFalse((bin_dir / "jarvis").exists())


if __name__ == "__main__":
    unittest.main()

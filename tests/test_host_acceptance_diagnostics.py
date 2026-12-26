"""Contract tests for read-only host acceptance diagnostics (no mic / no notify)."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "host_acceptance_diagnostics.py"


class HostAcceptanceDiagnosticsTests(unittest.TestCase):
    def test_script_exists_and_is_read_only_contract(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertTrue(SCRIPT.is_file())
        self.assertIn("no mic recording", text.lower())
        self.assertIn("notify-send", text)
        # Must not send notifications or open capture streams.
        self.assertNotIn('["notify-send"', text)
        self.assertNotIn("sd.play(", text)
        self.assertNotIn("sd.rec(", text)
        self.assertNotIn("InputStream", text)

    def test_diagnostics_runs_and_writes_json(self) -> None:
        py = ROOT / ".venv" / "bin" / "python"
        if not py.is_file():
            py = Path(sys.executable)
        completed = subprocess.run(
            [str(py), str(SCRIPT)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        out = ROOT / ".cache" / "roadmap_exec" / "HOST_ACCEPTANCE_DIAGNOSTICS.json"
        self.assertTrue(out.is_file(), completed.stderr or completed.stdout)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertIn("checks", report)
        launcher = report["checks"]["launcher"]
        self.assertTrue(launcher["terminal_false"])
        self.assertTrue(launcher["launcher_executable"])
        self.assertTrue(report["checks"]["notify_send"]["ok"])
        self.assertTrue(report["checks"]["webpage_embed"]["ui_fallback_present"])
        venv_python = ROOT / ".venv" / "bin" / "python"
        self.assertEqual(bool(launcher["venv_python_exists"]), venv_python.is_file())
        if venv_python.is_file():
            self.assertEqual(completed.returncode, 0, completed.stderr or completed.stdout)
            self.assertTrue(report.get("automated_hard_ok"))
        else:
            self.assertFalse(launcher["ok"])


if __name__ == "__main__":
    unittest.main()

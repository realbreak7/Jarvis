"""AttachedProcess — manage orphan PIDs without being the parent."""

from __future__ import annotations

import signal
import subprocess
import unittest
from unittest.mock import patch

from process_attach import AttachedProcess


class ProcessAttachTests(unittest.TestCase):
    def test_poll_alive(self) -> None:
        with patch("process_attach.os.kill", return_value=None):
            self.assertIsNone(AttachedProcess(4242).poll())

    def test_poll_dead_on_lookup_error(self) -> None:
        with patch("process_attach.os.kill", side_effect=ProcessLookupError):
            self.assertEqual(AttachedProcess(4242).poll(), 0)

    def test_terminate_sends_sigterm(self) -> None:
        with patch("process_attach.os.kill") as kill:
            AttachedProcess(99).terminate()
            kill.assert_called_once_with(99, signal.SIGTERM)

    def test_kill_sends_sigkill(self) -> None:
        with patch("process_attach.os.kill") as kill:
            AttachedProcess(99).kill()
            kill.assert_called_once_with(99, signal.SIGKILL)

    def test_wait_timeout_while_alive(self) -> None:
        with patch("process_attach.os.kill", return_value=None):
            with self.assertRaises(subprocess.TimeoutExpired):
                AttachedProcess(99).wait(timeout=0.12)

    def test_wait_returns_when_process_exits(self) -> None:
        calls = {"n": 0}

        def fake_kill(pid: int, sig: int) -> None:
            if sig != 0:
                return
            calls["n"] += 1
            if calls["n"] >= 2:
                raise ProcessLookupError

        with patch("process_attach.os.kill", side_effect=fake_kill):
            self.assertEqual(AttachedProcess(99).wait(timeout=2.0), 0)


if __name__ == "__main__":
    unittest.main()

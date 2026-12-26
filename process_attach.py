"""Attach to an already-running process by PID (orphans from prior Jarvis sessions)."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time


class AttachedProcess:
    """Minimal Popen-compatible handle for a non-child process we are allowed to manage."""

    def __init__(self, pid: int) -> None:
        if pid <= 0:
            raise ValueError(f"invalid pid {pid}")
        self.pid = int(pid)
        self.returncode: int | None = None

    def poll(self) -> int | None:
        if self.returncode is not None:
            return self.returncode
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            self.returncode = 0
            return 0
        except PermissionError:
            # Process exists but we cannot signal it — treat as still running.
            return None
        return None

    def terminate(self) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(self.pid, signal.SIGTERM)

    def kill(self) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(self.pid, signal.SIGKILL)

    def wait(self, timeout: float | None = None) -> int:
        deadline = time.monotonic() + (timeout if timeout is not None else 86_400.0)
        while time.monotonic() < deadline:
            code = self.poll()
            if code is not None:
                return code
            time.sleep(0.05)
        raise subprocess.TimeoutExpired(cmd=f"pid={self.pid}", timeout=timeout or 0)

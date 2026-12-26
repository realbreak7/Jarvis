"""Terminal-free desktop entry point for Jarvis.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path


def _cuda_library_dirs() -> list[str]:
    """Find pip CUDA wheel libraries for the current interpreter or a Jarvis venv."""
    candidates: list[Path] = []
    root = Path(__file__).resolve().parent
    candidates.extend((root / ".venv").glob("lib/python*/site-packages/nvidia/*/lib"))
    data_home = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local/share"))
    candidates.extend((data_home / "jarvis" / "venv").glob("lib/python*/site-packages/nvidia/*/lib"))
    try:
        import sysconfig

        purelib = Path(sysconfig.get_paths().get("purelib") or "")
        if purelib:
            candidates.extend(purelib.glob("nvidia/*/lib"))
    except Exception:
        pass
    found: list[str] = []
    for path in candidates:
        if path.is_dir():
            text = str(path)
            if text not in found:
                found.append(text)
    return found


def _ensure_cuda_env() -> None:
    """Re-exec before native imports so ld.so sees venv CUDA libraries when needed.

    Empty CUDA_VISIBLE_DEVICES means no CUDA device is usable for this process.
    In that case we force STT onto CPU and skip the CUDA library re-exec so native
    CUDA initializers cannot abort the process during import/preload.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES", "unset") == "":
        os.environ.setdefault("JARVIS_STT_DEVICE", "cpu")
        print(
            "CUDA_VISIBLE_DEVICES is empty: Jarvis keeps running with CPU STT. "
            "Do not use this to free the GPU for Inkling; set JARVIS_STT_DEVICE=cpu instead.",
            file=sys.stderr,
        )
        return

    libraries = _cuda_library_dirs()
    current = os.environ.get("LD_LIBRARY_PATH", "")
    if libraries and not os.environ.get("JARVIS_REEXEC") and not all(path in current for path in libraries):
        os.environ["LD_LIBRARY_PATH"] = ":".join([*libraries, current]).rstrip(":")
        os.environ["JARVIS_REEXEC"] = "1"
        os.execv(sys.executable, [sys.executable, *sys.argv])


def main() -> int:
    try:
        _ensure_cuda_env()
        # Prefer software-friendly Chromium flags only when explicitly requested.
        # Default path keeps WebGL for the Core orb once VRAM is not exhausted by Whisper.
        os.environ.setdefault("QT_LOGGING_RULES", "qt.webenginecontext=false")
        from gui import launch
        return launch()
    except SystemExit:
        raise
    except BaseException as error:
        message = f"JARVIS STARTUP FAILED: {error}"
        print(message, file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        state = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "jarvis"
        state.mkdir(parents=True, exist_ok=True)
        with (state / "jarvis.log").open("a", encoding="utf-8") as log:
            log.write(message + "\n")
            traceback.print_exc(file=log)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

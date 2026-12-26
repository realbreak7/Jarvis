"""WebRTC voice detection for echo-cancelled microphone frames.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BUILD_SCRIPT = ROOT / "scripts" / "build_webrtc_apm.sh"
SAMPLE_RATE = 16000
FRAME = SAMPLE_RATE // 100


def library_path() -> Path:
    """Return a writable helper path. System installs cannot write under /usr/lib."""
    override = (os.environ.get("JARVIS_WEBRTC_APM_LIB") or "").strip()
    if override:
        return Path(override).expanduser()
    bundled = ROOT / "native" / "libjarvis_webrtc_apm.so"
    native_dir = ROOT / "native"
    if bundled.is_file() or os.access(native_dir, os.W_OK):
        return bundled
    cache = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "jarvis"
    return cache / "libjarvis_webrtc_apm.so"


def ensure_library() -> Path:
    source = ROOT / "native" / "jarvis_webrtc_apm.cpp"
    lib_path = library_path()
    if lib_path.is_file() and lib_path.stat().st_mtime >= source.stat().st_mtime:
        return lib_path
    lib_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["JARVIS_WEBRTC_APM_LIB"] = str(lib_path)
    subprocess.run(["bash", str(BUILD_SCRIPT)], check=True, cwd=str(ROOT), env=env)
    if not lib_path.is_file():
        raise RuntimeError("WebRTC-VAD-Bibliothek konnte nicht gebaut werden.")
    return lib_path


class WebRtcVoice:
    """Run WebRTC VAD. Echo cancellation stays off; Speex already cleaned the frame."""

    def __init__(self) -> None:
        library = ctypes.CDLL(str(ensure_library()))
        library.jarvis_apm_create.restype = ctypes.c_void_p
        library.jarvis_apm_create.argtypes = [ctypes.c_int]
        library.jarvis_apm_destroy.argtypes = [ctypes.c_void_p]
        library.jarvis_apm_capture.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
        ]
        library.jarvis_apm_capture.restype = ctypes.c_int
        handle = library.jarvis_apm_create(SAMPLE_RATE)
        if not handle:
            raise RuntimeError("WebRTC Voice Detection konnte nicht gestartet werden.")
        self._lib = library
        self._handle = ctypes.c_void_p(handle)
        self._hold = np.zeros(0, dtype=np.float32)

    def close(self) -> None:
        if self._handle:
            self._lib.jarvis_apm_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def voiced(self, cleaned: np.ndarray) -> bool:
        samples = np.asarray(cleaned, dtype=np.float32).reshape(-1)
        self._hold = np.concatenate((self._hold, samples))
        heard = False
        while self._hold.size >= FRAME:
            frame = np.ascontiguousarray(self._hold[:FRAME], dtype=np.float32)
            self._hold = self._hold[FRAME:]
            flag = ctypes.c_int(0)
            self._lib.jarvis_apm_capture(
                self._handle,
                frame.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                FRAME,
                0,
                ctypes.byref(flag),
                None,
            )
            heard = heard or bool(flag.value)
        return heard

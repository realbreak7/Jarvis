"""Echo cancellation and double-talk detection for barge-in.

WebRTC AEC3 on this host suppresses near-end speech while Jarvis is talking,
and linear AEC export crashes in the installed library. SpeexDSP cancels the
playback reference and keeps the user's voice. Speech is then judged on that
cleaned signal, not on raw microphone level.
"""

from __future__ import annotations

import ctypes
import os

import numpy as np

SAMPLE_RATE = 16000
FRAME = SAMPLE_RATE // 100
# 400 ms covers speaker-to-mic delay plus the playback buffer.
FILTER_LENGTH = int(SAMPLE_RATE * 0.40)


def _load_speex() -> ctypes.CDLL:
    library = ctypes.CDLL("libspeexdsp.so.1")
    library.speex_echo_state_init.restype = ctypes.c_void_p
    library.speex_echo_state_init.argtypes = [ctypes.c_int, ctypes.c_int]
    library.speex_echo_state_destroy.argtypes = [ctypes.c_void_p]
    library.speex_echo_ctl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    library.speex_echo_ctl.restype = ctypes.c_int
    pointer = ctypes.POINTER(ctypes.c_int16)
    library.speex_echo_cancellation.argtypes = [ctypes.c_void_p, pointer, pointer, pointer]
    library.speex_echo_state_reset.argtypes = [ctypes.c_void_p]
    return library


class EchoCanceller:
    """Cancel Jarvis playback from the microphone."""

    def __init__(self, *, delay_ms: int | None = None) -> None:
        self._lib = _load_speex()
        state = self._lib.speex_echo_state_init(FRAME, FILTER_LENGTH)
        if not state:
            raise RuntimeError("Speex-Echo-Canceller konnte nicht gestartet werden.")
        rate = ctypes.c_int(SAMPLE_RATE)
        self._lib.speex_echo_ctl(state, 24, ctypes.byref(rate))
        self._state = ctypes.c_void_p(state)
        self.delay_ms = int(delay_ms if delay_ms is not None else os.getenv("JARVIS_AEC_DELAY_MS", "60"))
        self._capture_hold = np.zeros(0, dtype=np.float32)
        self._render_hold = np.zeros(0, dtype=np.float32)

    def close(self) -> None:
        if self._state:
            self._lib.speex_echo_state_destroy(self._state)
            self._state = ctypes.c_void_p()

    def process(self, capture: np.ndarray, render: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return echo-cancelled capture. The voice flag is filled by SpeechVad."""
        mic = np.asarray(capture, dtype=np.float32).reshape(-1)
        far = np.asarray(render, dtype=np.float32).reshape(-1)
        if far.size != mic.size:
            far = _fit(far, mic.size)
        self._capture_hold = np.concatenate((self._capture_hold, mic))
        self._render_hold = np.concatenate((self._render_hold, far))
        cleaned: list[np.ndarray] = []
        pointer = ctypes.POINTER(ctypes.c_int16)
        while self._capture_hold.size >= FRAME and self._render_hold.size >= FRAME:
            near = np.clip(self._capture_hold[:FRAME] * 32767.0, -32768, 32767).astype(np.int16)
            ref = np.clip(self._render_hold[:FRAME] * 32767.0, -32768, 32767).astype(np.int16)
            out = np.zeros(FRAME, dtype=np.int16)
            self._capture_hold = self._capture_hold[FRAME:]
            self._render_hold = self._render_hold[FRAME:]
            self._lib.speex_echo_cancellation(
                self._state,
                near.ctypes.data_as(pointer),
                ref.ctypes.data_as(pointer),
                out.ctypes.data_as(pointer),
            )
            cleaned.append(out.astype(np.float32) / 32768.0)
        if not cleaned:
            return np.zeros(0, dtype=np.float32), False
        return np.concatenate(cleaned), False


class SpeechVad:
    """WebRTC voice activity on already echo-cancelled audio."""

    def __init__(self) -> None:
        from voice_aec_webrtc import WebRtcVoice

        self._vad = WebRtcVoice()

    def voiced(self, cleaned: np.ndarray) -> bool:
        return self._vad.voiced(cleaned)

    def close(self) -> None:
        self._vad.close()


def _fit(samples: np.ndarray, count: int) -> np.ndarray:
    if samples.size == count:
        return samples
    if samples.size == 0:
        return np.zeros(count, dtype=np.float32)
    positions = np.linspace(0, samples.size - 1, count, dtype=np.float32)
    left = np.floor(positions).astype(np.int32)
    right = np.minimum(left + 1, samples.size - 1)
    frac = positions - left
    return (samples[left] * (1.0 - frac) + samples[right] * frac).astype(np.float32)


def rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples))))


def looks_like_echo(cleaned: np.ndarray, render: np.ndarray) -> bool:
    """True when the cleaned microphone frame is still explained by playback."""
    if cleaned.size < 16 or render.size < 16:
        return False
    near = cleaned - float(np.mean(cleaned))
    far = _fit(render, cleaned.size)
    far = far - float(np.mean(far))
    denom = float(np.linalg.norm(near) * np.linalg.norm(far))
    if denom <= 1e-8:
        return False
    corr = abs(float(np.dot(near, far)) / denom)
    return corr >= 0.55 and rms(cleaned) <= max(rms(render) * 0.9, 0.01)


def near_end_speech(cleaned: np.ndarray, render: np.ndarray, *, webrtc_voice: bool, floor: float) -> bool:
    """Double-talk decision after echo cancellation. Raw mic level is not enough."""
    if cleaned.size == 0 or not webrtc_voice:
        return False
    if rms(render) >= 0.01 and looks_like_echo(cleaned, render):
        return False
    return rms(cleaned) >= floor

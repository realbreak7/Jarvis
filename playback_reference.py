"""Playback PCM reference for echo cancellation.

The TTS output callback publishes the samples that are actually sent to the
speaker. The barge-in monitor reads that signal as the far-end reference.
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np

_LOCK = threading.Lock()
_RATE = 24000
_CAPACITY = 24000 * 2
_RING = np.zeros(_CAPACITY, dtype=np.float32)
_WRITE = 0
_COUNT = 0
_LAST_PUSH = 0.0


def push_playback(samples: np.ndarray, sample_rate: int = 24000) -> None:
    """Append mono playback samples. Safe to call from the audio callback."""
    global _WRITE, _COUNT, _RATE, _LAST_PUSH
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return
    with _LOCK:
        _LAST_PUSH = time.monotonic()
        _RATE = int(sample_rate) or 24000
        count = int(mono.size)
        if count >= _CAPACITY:
            _RING[:] = mono[-_CAPACITY:]
            _WRITE = 0
            _COUNT = _CAPACITY
            return
        end = _WRITE + count
        if end <= _CAPACITY:
            _RING[_WRITE:end] = mono
        else:
            first = _CAPACITY - _WRITE
            _RING[_WRITE:] = mono[:first]
            _RING[: count - first] = mono[first:]
        _WRITE = end % _CAPACITY
        _COUNT = min(_CAPACITY, _COUNT + count)


def playback_rate() -> int:
    with _LOCK:
        return _RATE


def pull_playback(count: int, sample_rate: int = 16000, delay_ms: int | None = None) -> np.ndarray:
    """Return playback samples resampled to ``sample_rate``, delayed to match the mic."""
    need = max(0, int(count))
    out = np.zeros(need, dtype=np.float32)
    if need == 0:
        return out
    if delay_ms is None:
        try:
            delay_ms = int(os.getenv("JARVIS_AEC_DELAY_MS", "60"))
        except ValueError:
            delay_ms = 60
    with _LOCK:
        rate = _RATE
        available = _COUNT
        # Stale playback must not cancel the user's speech after TTS has stopped.
        if available <= 1 or (time.monotonic() - _LAST_PUSH) > 0.08:
            return out
        delay_src = max(0, int(rate * max(0, delay_ms) / 1000.0))
        source_needed = int(np.ceil(need * rate / float(sample_rate))) + 2
        take = min(max(0, available - delay_src), source_needed)
        if take <= 1:
            return out
        start = (_WRITE - delay_src - take) % _CAPACITY
        if start + take <= _CAPACITY:
            source = _RING[start : start + take].copy()
        else:
            first = _CAPACITY - start
            source = np.concatenate((_RING[start:], _RING[: take - first]))
    if source.size == 1:
        out.fill(float(source[0]))
        return out
    positions = np.linspace(0, source.size - 1, need, dtype=np.float32)
    left = np.floor(positions).astype(np.int32)
    right = np.minimum(left + 1, source.size - 1)
    frac = positions - left
    out[:] = source[left] * (1.0 - frac) + source[right] * frac
    return out


def clear_playback() -> None:
    global _WRITE, _COUNT, _LAST_PUSH
    with _LOCK:
        _RING.fill(0.0)
        _WRITE = 0
        _COUNT = 0
        _LAST_PUSH = 0.0

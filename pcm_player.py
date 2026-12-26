"""Buffered PortAudio callback playback for Jarvis TTS.

Producer (HTTP/TTS) pushes float32 mono PCM into a bounded ring.
A PortAudio OutputStream callback pulls at the device clock and outputs
silence when the ring is empty — so producer gaps never become device
underruns / clicks.

Active-speech underruns re-enter a short jitter prebuffer (do not drip
one silent block at a time, and never treat an empty ring as EOF).

Real-time callback rules: no blocking waits, no allocations, no logging,
no slow locks beyond a brief ring copy.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

PCM_RATE = 24000
PCM_CHANNELS = 1
PCM_DTYPE = "float32"
PCM_BLOCKSIZE = 1024
# Onset + rebuffer jitter gate (~90 ms). Absorbs short HTTP stalls.
PCM_PREBUFFER_MS = 90
# ~3 s of speech — bursty HTTP / multi-fragment responses.
PCM_CAPACITY_MS = 3000
# After ring drain, wait this many device blocks before declaring presented.
# 2 (~85 ms) matched PortAudio latency only; PipeWire/ALSA may still hold speech
# when stop() runs. 8 blocks ≈ 341 ms at 24 kHz / 1024.
PCM_TAIL_BLOCKS = 8
# While Jarvis listens for a stop phrase, playback is quieter so the phrase can be heard.
_STOP_LISTEN_GAIN = 0.22
_stop_listen_duck = False


def set_stop_listen_duck(enabled: bool) -> None:
    global _stop_listen_duck
    _stop_listen_duck = bool(enabled)


@dataclass
class PcmPlayerStats:
    """Snapshot of buffer / underflow counters (safe to log off the audio thread)."""

    samples_pushed: int = 0
    samples_played: int = 0
    samples_silent: int = 0
    app_underruns: int = 0
    active_underrun_frames: int = 0
    rebuffer_count: int = 0
    pa_underflows: int = 0
    pa_status_flags: int = 0
    max_occupancy: int = 0
    capacity: int = 0
    primed: bool = False
    active: bool = False
    ended: bool = False
    presented: bool = False


class PcmRingBuffer:
    """Bounded mono float32 ring with producer backpressure (never drops samples)."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._read = 0
        self._write = 0
        self._size = 0
        self._max_occupancy = 0
        self._lock = threading.Lock()
        self._space = threading.Condition(self._lock)
        self._data = threading.Condition(self._lock)
        self._closed = False

    @property
    def available(self) -> int:
        with self._lock:
            return self._size

    @property
    def free(self) -> int:
        with self._lock:
            return self.capacity - self._size

    @property
    def max_occupancy(self) -> int:
        with self._lock:
            return self._max_occupancy

    def close(self) -> None:
        with self._space:
            self._closed = True
            self._space.notify_all()
            self._data.notify_all()

    def clear(self) -> None:
        with self._space:
            self._read = 0
            self._write = 0
            self._size = 0
            self._space.notify_all()
            self._data.notify_all()

    def push(self, samples: np.ndarray, *, timeout: float | None = None) -> int:
        """Copy samples into the ring. Blocks while full (backpressure). Returns frames written."""
        if samples.size == 0:
            return 0
        if samples.dtype != np.float32:
            samples = samples.astype(np.float32, copy=False)
        if not samples.flags.c_contiguous:
            samples = np.ascontiguousarray(samples)
        remaining = samples
        written = 0
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._space:
            while remaining.size:
                if self._closed:
                    break
                free = self.capacity - self._size
                if free == 0:
                    if timeout is not None:
                        left = deadline - time.monotonic()  # type: ignore[operator]
                        if left <= 0:
                            raise TimeoutError("PCM ring buffer full")
                        self._space.wait(timeout=left)
                    else:
                        self._space.wait(timeout=0.05)
                    continue
                n = min(free, remaining.size)
                end = self._write + n
                if end <= self.capacity:
                    self._buf[self._write : end] = remaining[:n]
                else:
                    first = self.capacity - self._write
                    self._buf[self._write :] = remaining[:first]
                    self._buf[: n - first] = remaining[first:n]
                self._write = (self._write + n) % self.capacity
                self._size += n
                if self._size > self._max_occupancy:
                    self._max_occupancy = self._size
                written += n
                remaining = remaining[n:]
                self._data.notify()
        return written

    def pull_into(self, out: np.ndarray) -> int:
        """Fill `out` from the ring (zeros the shortfall). Returns frames actually read."""
        frames = int(out.shape[0])
        if frames <= 0:
            return 0
        with self._lock:
            got = min(self._size, frames)
            if got:
                end = self._read + got
                if end <= self.capacity:
                    out[:got] = self._buf[self._read : end]
                else:
                    first = self.capacity - self._read
                    out[:first] = self._buf[self._read :]
                    out[first:got] = self._buf[: got - first]
                self._read = (self._read + got) % self.capacity
                self._size -= got
                self._space.notify()
            if got < frames:
                out[got:].fill(0.0)
            return got


class CallbackPcmPlayer:
    """PortAudio OutputStream + ring buffer. Gaps become silence, not device underruns."""

    def __init__(
        self,
        *,
        samplerate: int = PCM_RATE,
        channels: int = PCM_CHANNELS,
        blocksize: int = PCM_BLOCKSIZE,
        prebuffer_ms: float = PCM_PREBUFFER_MS,
        capacity_ms: float = PCM_CAPACITY_MS,
        tail_blocks: int = PCM_TAIL_BLOCKS,
        stream_factory: Callable[..., Any] | None = None,
        capture_max_samples: int = 0,
    ) -> None:
        self.samplerate = int(samplerate)
        self.channels = int(channels)
        self.blocksize = int(blocksize)
        self.prebuffer_samples = max(1, int(self.samplerate * (prebuffer_ms / 1000.0)))
        self.tail_blocks = max(0, int(tail_blocks))
        capacity = max(self.prebuffer_samples * 2, int(self.samplerate * (capacity_ms / 1000.0)))
        self.ring = PcmRingBuffer(capacity)
        self._stream_factory = stream_factory
        self._stream: Any | None = None
        self._lock = threading.Lock()  # lifecycle only — not held across Condition waits in callback
        self._primed = False
        self._active = False
        self._ended = False  # producer finished submitting for this response
        self._ring_drained = False
        self._presented = False  # ring drained + device tail presented
        self._started = False
        self._accepting = True
        self._samples_pushed = 0
        self._samples_played = 0
        self._samples_silent = 0
        self._app_underruns = 0
        self._active_underrun_frames = 0
        self._rebuffer_count = 0
        self._pa_underflows = 0
        self._pa_status_flags = 0
        self._tail_remaining = 0
        self._gen = 0
        self._drain = threading.Event()
        self._drain.set()
        # Optional capture of callback output (preallocated; callback only copies).
        self._capture_max = max(0, int(capture_max_samples))
        self._capture = (
            np.zeros(self._capture_max, dtype=np.float32) if self._capture_max else None
        )
        self._capture_write = 0

    @property
    def generation(self) -> int:
        return self._gen

    def stats(self) -> PcmPlayerStats:
        return PcmPlayerStats(
            samples_pushed=self._samples_pushed,
            samples_played=self._samples_played,
            samples_silent=self._samples_silent,
            app_underruns=self._app_underruns,
            active_underrun_frames=self._active_underrun_frames,
            rebuffer_count=self._rebuffer_count,
            pa_underflows=self._pa_underflows,
            pa_status_flags=self._pa_status_flags,
            max_occupancy=self.ring.max_occupancy,
            capacity=self.ring.capacity,
            primed=self._primed,
            active=self._active,
            ended=self._ended,
            presented=self._presented,
        )

    def is_drained(self) -> bool:
        """True when producer EOF was marked, ring is empty, and device tail has played."""
        return self._drain.is_set() and self._presented

    @property
    def queued_seconds(self) -> float:
        """Seconds of PCM still waiting in the ring (for soft-flush / underrun logic)."""
        return self.ring.available / float(self.samplerate)

    def capture_copy(self) -> np.ndarray:
        """Return a copy of captured callback output (may be empty)."""
        if self._capture is None:
            return np.zeros(0, dtype=np.float32)
        n = min(self._capture_write, self._capture_max)
        return self._capture[:n].copy()

    def start(self) -> None:
        """Open the OutputStream (callback outputs silence until prebuffer is met)."""
        with self._lock:
            if self._stream is not None:
                return
            self._accepting = True
            self._reset_play_state_unlocked()
            factory = self._stream_factory
            if factory is None:
                import sounddevice as sd

                def factory(**kwargs: Any) -> Any:
                    return sd.OutputStream(**kwargs)

            stream = factory(
                samplerate=self.samplerate,
                channels=self.channels,
                dtype=PCM_DTYPE,
                blocksize=self.blocksize,
                callback=self._callback,
            )
            stream.start()
            self._stream = stream
            self._started = True
            self._gen += 1

    def write_float32(self, samples: np.ndarray | bytes, *, timeout: float | None = 5.0) -> int:
        """Push float32 mono PCM. Starts the stream lazily if needed. Never drops samples."""
        if isinstance(samples, (bytes, bytearray, memoryview)):
            arr = np.frombuffer(samples, dtype=np.float32)
        else:
            arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return 0
        if not self._accepting:
            return 0
        if _stop_listen_duck:
            arr = arr * _STOP_LISTEN_GAIN
        with self._lock:
            if not self._accepting:
                return 0
            self._ended = False
            self._ring_drained = False
            self._presented = False
            self._tail_remaining = 0
            self._drain.clear()
        if self._stream is None:
            if not self._accepting:
                return 0
            self.start()
        written = self.ring.push(arr, timeout=timeout)
        self._samples_pushed += written
        return written

    def mark_end(self) -> None:
        """Producer finished enqueueing. Empty ring alone is NOT EOF until this is called."""
        self._ended = True
        if self.ring.available == 0:
            # May already be empty from a prior stall — begin tail countdown / drain.
            if not self._ring_drained:
                self._ring_drained = True
                self._tail_remaining = self.tail_blocks
                if self._tail_remaining <= 0:
                    self._finish_presented()

    def clear(self) -> None:
        """Drop queued audio immediately (cancel / activate)."""
        try:
            from playback_reference import clear_playback

            clear_playback()
        except Exception:
            pass
        self.ring.clear()
        self._primed = False
        self._active = False
        self._ended = True
        self._ring_drained = True
        self._presented = True
        self._tail_remaining = 0
        self._drain.set()

    def wait_drained(self, timeout: float = 30.0) -> bool:
        """Block until queued audio has been presented (or cleared)."""
        return self._drain.wait(timeout=timeout)

    def stop(self, *, timeout: float = 1.5) -> None:
        """Stop and close the PortAudio stream; drop any remaining audio."""
        with self._lock:
            self._accepting = False
            stream, self._stream = self._stream, None
            self._started = False
        self.clear()
        self.ring.close()
        capacity = self.ring.capacity
        self.ring = PcmRingBuffer(capacity)
        if stream is None:
            return
        done = threading.Event()

        def _close() -> None:
            with contextlib.suppress(Exception):
                if getattr(stream, "active", False):
                    stream.stop()
            with contextlib.suppress(Exception):
                stream.close()
            done.set()

        threading.Thread(target=_close, name="jarvis-pcm-stop", daemon=True).start()
        done.wait(timeout=timeout)

    def _finish_presented(self) -> None:
        self._active = False
        self._presented = True
        self._drain.set()

    def _reset_play_state_unlocked(self) -> None:
        self._primed = False
        self._active = False
        self._ended = False
        self._ring_drained = False
        self._presented = False
        self._samples_pushed = 0
        self._samples_played = 0
        self._samples_silent = 0
        self._app_underruns = 0
        self._active_underrun_frames = 0
        self._rebuffer_count = 0
        self._pa_underflows = 0
        self._pa_status_flags = 0
        self._tail_remaining = 0
        self._capture_write = 0
        self.ring.clear()
        self._drain.set()

    def _capture_block(self, mono: np.ndarray) -> None:
        cap = self._capture
        if cap is None:
            return
        n = int(mono.shape[0])
        w = self._capture_write
        if w >= self._capture_max:
            return
        take = min(n, self._capture_max - w)
        cap[w : w + take] = mono[:take]
        self._capture_write = w + take

    def _callback(self, outdata: np.ndarray, frames: int, _time_info: Any, status: Any) -> None:
        # Real-time: no alloc, no log, no Condition.wait.
        if status:
            self._pa_status_flags += 1
            if getattr(status, "output_underflow", False) or "underflow" in str(status).lower():
                self._pa_underflows += 1

        mono = outdata[:, 0] if outdata.ndim == 2 else outdata.reshape(-1)

        # Device tail after ring drained: keep outputting silence for N blocks so
        # PortAudio latency buffers actually present the last speech frames.
        if self._ring_drained and self._ended:
            mono.fill(0.0)
            self._samples_silent += frames
            self._capture_block(mono)
            if self._tail_remaining > 0:
                self._tail_remaining -= 1
            if self._tail_remaining <= 0:
                self._finish_presented()
            return

        if not self._primed:
            if self.ring.available >= self.prebuffer_samples:
                self._primed = True
            else:
                mono.fill(0.0)
                self._samples_silent += frames
                self._capture_block(mono)
                return

        got = self.ring.pull_into(mono)
        self._samples_played += got
        short = frames - got
        if short:
            self._samples_silent += short
            if self._ended:
                # True response EOF only — begin device-tail countdown.
                self._ring_drained = True
                self._tail_remaining = self.tail_blocks
                if self._tail_remaining <= 0:
                    self._finish_presented()
            else:
                # Temporary producer gap (fragment TTFA / HTTP stall). Stay primed so
                # the next fragment resumes immediately without a second onset gate.
                # Do NOT treat this as fragment/session end.
                self._app_underruns += 1
                self._active_underrun_frames += short
        if got:
            self._active = True
        self._capture_block(mono)
        try:
            from playback_reference import push_playback

            push_playback(mono, self.samplerate)
        except Exception:
            return

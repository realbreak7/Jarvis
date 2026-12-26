"""Edge-TTS streaming: ordered synthesis, low-latency playback, barge-in cancel."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import os
import re
import shutil
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@contextlib.contextmanager
def silence_stdio() -> Any:
    """Suppress noisy third-party speech-engine diagnostics."""
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            yield


def instrument_edge_private_stream(
    communicate: Any,
    on_event: Callable[..., None],
) -> dict[str, Any]:
    """Wrap edge_tts Communicate.__stream for timing without changing connect logic.

    Each __stream() entry is one WSS attempt (initial + ConnectionClosedBeforeAudio retries).
    Returns a mutable stats dict updated during streaming.
    """
    stats: dict[str, Any] = {
        "wss_attempts": 0,
        "retry_count": 0,
        "retry_delay_ms_total": 0.0,
    }
    inner = communicate._Communicate__stream
    last_end: list[float | None] = [None]

    async def timed_stream() -> AsyncIterator[Any]:
        stats["wss_attempts"] = int(stats["wss_attempts"]) + 1
        attempt = int(stats["wss_attempts"])
        now = time.perf_counter()
        if attempt > 1 and last_end[0] is not None:
            delay_ms = (now - last_end[0]) * 1000.0
            stats["retry_count"] = attempt - 1
            stats["retry_delay_ms_total"] = float(stats["retry_delay_ms_total"]) + delay_ms
            on_event("edge_retry", attempt=attempt, retry_delay_ms=round(delay_ms, 1))
        on_event("edge_wss_start", attempt=attempt, at=now)
        connected = False
        try:
            async for message in inner():
                if not connected:
                    connected = True
                    on_event("edge_wss_end", attempt=attempt, at=time.perf_counter())
                yield message
        finally:
            last_end[0] = time.perf_counter()

    communicate._Communicate__stream = timed_stream  # type: ignore[method-assign]
    return stats


def _mpv_cmd() -> list[str] | None:
    if shutil.which("mpv"):
        return [
            "mpv",
            "--no-video",
            "--really-quiet",
            "--cache=no",
            "--demuxer-lavf-probesize=2048",
            "--demuxer-lavf-analyzeduration=0",
            "--audio-buffer=0.03",
            "-",
        ]
    if shutil.which("ffplay"):
        return [
            "ffplay",
            "-nodisp",
            "-loglevel",
            "quiet",
            "-fflags",
            "nobuffer",
            "-probesize",
            "2048",
            "-analyzeduration",
            "0",
            "-i",
            "pipe:0",
        ]
    return None


def _ffmpeg_bin() -> str | None:
    return shutil.which("ffmpeg")


@dataclass
class _Slot:
    text: str
    request_id: int | None = None
    queue: asyncio.Queue[bytes | None] = field(default_factory=asyncio.Queue)
    task: asyncio.Task[None] | None = None


class EdgeTTSService:
    """Parallel synthesis, ordered playback (PCM preferred) and request-scoped cancel."""

    PCM_RATE = 24000
    BYTES_PER_SECOND_MP3 = 6000
    # Buffer ~90 ms of PCM before the first PortAudio write to avoid startup underruns.
    PCM_PREBUFFER_MS = 90

    def __init__(
        self,
        *,
        voice: str | None = None,
        on_status: Callable[..., None] | None = None,
        on_level: Callable[[float], None] | None = None,
        on_first_audio: Callable[[int | None], None] | None = None,
        on_timing: Callable[..., None] | None = None,
        workers: int = 3,
    ) -> None:
        self.voice = voice or os.getenv("JARVIS_EDGE_VOICE", "de-DE-KillianNeural")
        self.rate = os.getenv("JARVIS_EDGE_RATE", "+0%")
        self.pitch = os.getenv("JARVIS_EDGE_PITCH", "+0Hz")
        self.volume = os.getenv("JARVIS_EDGE_VOLUME", "+0%")
        self.on_status, self.on_level = on_status, on_level
        self.on_first_audio = on_first_audio
        self.on_timing = on_timing
        self._mpv_command = _mpv_cmd()
        self._ffmpeg = _ffmpeg_bin()
        self._prefer_pcm = bool(self._ffmpeg) and os.getenv("JARVIS_TTS_PCM", "1") != "0"
        self._workers = workers
        self._loop = asyncio.new_event_loop()
        self._ready, self._stopped = threading.Event(), False
        self._pending, self._play_until = 0, 0.0
        self._proc: asyncio.subprocess.Process | None = None
        self._ffmpeg_proc: asyncio.subprocess.Process | None = None
        self._sd_stream: Any | None = None
        self._pcm_lock = threading.Lock()  # serialize RawOutputStream open/write vs kill
        self._pcm_allowed = True
        self._output_gen = 0
        self._current: _Slot | None = None
        self._active_request: int | None = None
        self._request_lock = threading.Lock()
        self._idle_task: asyncio.Task[None] | None = None
        self._player_task: asyncio.Task[None] | None = None
        self._first_audio_emitted = False
        self._first_pcm_emitted = False
        self._warmed = False
        self._kill_lock: asyncio.Lock | None = None
        self._cancel_future: concurrent.futures.Future[Any] | None = None
        self._last_edge_stats: dict[str, Any] = {}
        self._loop_thread = threading.Thread(target=self._run, name="jarvis-tts", daemon=True)
        self._loop_thread.start()
        self._ready.wait(3)

    def activate(self, request_id: int) -> None:
        """Atomically bind output to a request generation and drop older audio work."""
        if self._stopped:
            return
        with self._request_lock:
            self._active_request = request_id
            self._pcm_allowed = True
            self._output_gen = getattr(self, "_output_gen", 0) + 1
            self._first_audio_emitted = False
            self._first_pcm_emitted = False
        # Fire-and-forget: barge-in must not block the UI thread on PortAudio teardown.
        asyncio.run_coroutine_threadsafe(self._cancel_except(request_id), self._loop)
        # Open PCM output early so the first Edge byte is not blocked on device start.
        if self._prefer_pcm:
            asyncio.run_coroutine_threadsafe(self._prime_pcm_output(), self._loop)

    def speak(self, text: str, request_id: int | None = None) -> bool:
        """Queue speech for playback. Returns False when text is empty, stopped, or stale."""
        if not (text := text.strip()) or self._stopped:
            return False
        with self._request_lock:
            if request_id is not None and request_id != self._active_request:
                return False
        asyncio.run_coroutine_threadsafe(self._enqueue(text, request_id), self._loop)
        return True

    def cancel(self, request_id: int | None = None, *, wait: bool = True) -> None:
        """Cancel playback for a request; optionally wait for player teardown."""
        if self._stopped:
            return
        halted = False
        with self._request_lock:
            if request_id is None or request_id == self._active_request:
                self._active_request = None
                self._pcm_allowed = False
                self._output_gen = getattr(self, "_output_gen", 0) + 1
                halted = True
        if halted:
            self._halt_pcm_output()
        future = asyncio.run_coroutine_threadsafe(self._cancel_request(request_id), self._loop)
        self._cancel_future = future
        if wait:
            with contextlib.suppress(Exception):
                future.result(timeout=2.5)
            if self._cancel_future is future:
                self._cancel_future = None

    def stop(self) -> None:
        """Shut down the TTS worker. Awaits any in-flight cancel before closing the loop."""
        if self._stopped:
            return
        self._stopped = True
        with self._request_lock:
            self._active_request = None
        # Drain a racing cancel() before stopping the loop so _kill_player cannot overlap.
        pending = self._cancel_future
        if pending is not None and not pending.done():
            with contextlib.suppress(Exception):
                pending.result(timeout=2.5)
        self._cancel_future = None
        future = asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop)
        with contextlib.suppress(Exception):
            future.result(timeout=3.0)
        # Loop thread is daemon; join briefly so PortAudio teardown can finish cleanly.
        if self._loop_thread.is_alive():
            self._loop_thread.join(timeout=1.5)

    def warm(self) -> None:
        """Prime Edge TLS + synthesis so the first real utterance is not cold."""
        if self._stopped or self._warmed:
            return
        self._await_coro(self._warm(), timeout=12.0)

    def _await_coro(self, coro: Any, *, timeout: float) -> None:
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        with contextlib.suppress(Exception):
            future.result(timeout=timeout)

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._slots: asyncio.Queue[_Slot] = asyncio.Queue()
        self._semaphore = asyncio.Semaphore(self._workers)
        self._kill_lock = asyncio.Lock()
        self._player_task = self._loop.create_task(self._player_loop())
        self._ready.set()
        try:
            self._loop.run_forever()
        finally:
            # Finish/cancel anything still scheduled, then GC subprocess transports WHILE the
            # loop is still open so BaseSubprocessTransport.__del__ can call_soon safely.
            with contextlib.suppress(Exception):
                self._loop.run_until_complete(self._loop.shutdown_asyncgens())
            leftover = [task for task in asyncio.all_tasks(self._loop) if not task.done()]
            for task in leftover:
                task.cancel()
            if leftover:
                with contextlib.suppress(Exception):
                    self._loop.run_until_complete(
                        asyncio.gather(*leftover, return_exceptions=True)
                    )
            import gc

            gc.collect()
            with contextlib.suppress(Exception):
                self._loop.run_until_complete(asyncio.sleep(0.05))
            gc.collect()
            self._loop.close()

    async def _enqueue(self, text: str, request_id: int | None) -> None:
        with self._request_lock:
            if request_id is not None and request_id != self._active_request:
                return
        if self._idle_task:
            self._idle_task.cancel()
        slot = _Slot(text, request_id)
        slot.task = asyncio.create_task(self._synthesize(slot))
        self._pending += 1
        self._slots.put_nowait(slot)
        self._emit("TTS_GENERATING", request_id)

    def _timing(self, event: str, **payload: Any) -> None:
        if not self.on_timing:
            return
        with contextlib.suppress(Exception):
            self.on_timing(event, request_id=self._active_request, **payload)

    async def _synthesize(self, slot: _Slot) -> None:
        stats: dict[str, Any] = {}
        try:
            async with self._semaphore:
                import edge_tts

                preview = " ".join(slot.text.split())[:80]
                print(
                    f"[jarvis-edge-tts] synthesize voice={self.voice} rate={self.rate} "
                    f"pitch={self.pitch} chars={len(slot.text)} "
                    f"request_id={slot.request_id} text={preview!r}",
                    flush=True,
                )
                # Do not hold stdout/stderr redirects across the network stream —
                # that races with sounddevice/ffmpeg and can close console IO.
                with silence_stdio():
                    communicate = edge_tts.Communicate(
                        slot.text,
                        self.voice,
                        rate=self.rate,
                        pitch=self.pitch,
                        volume=self.volume,
                    )
                def emit(event: str, **payload: Any) -> None:
                    self._timing(event, request_id=slot.request_id, **payload)

                stats = instrument_edge_private_stream(communicate, emit)
                first_mp3 = False
                async for part in communicate.stream():
                    with self._request_lock:
                        stale = (
                            slot.request_id is not None
                            and slot.request_id != self._active_request
                        )
                    if stale:
                        break
                    if part["type"] == "audio":
                        if not first_mp3:
                            first_mp3 = True
                            emit("edge_first_mp3", at=time.perf_counter())
                        slot.queue.put_nowait(part["data"])
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._emit(f"TTS ERROR: {error}", slot.request_id)
        finally:
            if stats:
                self._last_edge_stats = {
                    "edge_retry_count": int(stats.get("retry_count") or 0),
                    "edge_wss_attempts": int(stats.get("wss_attempts") or 0),
                    "edge_retry_delay_ms_total": round(float(stats.get("retry_delay_ms_total") or 0.0), 1),
                    "tts_chars": len(slot.text),
                }
                self._timing(
                    "edge_stream_done",
                    request_id=slot.request_id,
                    **self._last_edge_stats,
                )
            slot.queue.put_nowait(None)

    async def _player_loop(self) -> None:
        while True:
            slot = self._current = await self._slots.get()
            try:
                if self._prefer_pcm:
                    await self._play_slot_pcm(slot)
                else:
                    first = True
                    while (data := await slot.queue.get()) is not None:
                        if first:
                            first = False
                            self._emit("SPEAKING", slot.request_id)
                            self._notify_first_audio(slot.request_id)
                        await self._write_mpv(data)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self._emit(f"TTS ERROR: {error}", slot.request_id)
                await self._kill_player()
            finally:
                self._pending = max(0, self._pending - 1)
                self._current = None
            if self._pending == 0:
                self._idle_task = asyncio.create_task(self._idle_when_finished(slot.request_id))

    async def _prime_pcm_output(self) -> None:
        """Open the PortAudio output stream before the first Edge byte arrives."""
        if self._stopped or not self._prefer_pcm or not getattr(self, "_pcm_allowed", True):
            return
        with contextlib.suppress(Exception):
            await self._loop.run_in_executor(None, self._ensure_pcm_output)

    def _halt_pcm_output(self) -> None:
        """Close Edge playback immediately so a late PCM write cannot resume it."""
        with self._pcm_lock:
            self._pcm_allowed = False
            stream, self._sd_stream = self._sd_stream, None
        try:
            from playback_reference import clear_playback

            clear_playback()
        except Exception:
            pass
        if stream is None:
            return

        def _stop() -> None:
            self._close_audio_stream(stream)

        threading.Thread(target=_stop, name="jarvis-edge-halt", daemon=True).start()

    def _ensure_pcm_output(self) -> None:
        """Idempotent RawOutputStream open (safe to call from the TTS executor)."""
        with self._pcm_lock:
            if self._sd_stream is not None or self._stopped or not getattr(self, "_pcm_allowed", True):
                return
            import sounddevice as sd

            stream = sd.RawOutputStream(
                samplerate=self.PCM_RATE,
                channels=1,
                dtype="float32",
                blocksize=1024,
            )
            stream.start()
            self._sd_stream = stream

    def _write_pcm_bytes(self, buf: bytes) -> None:
        """Write PCM only while the output stream is still owned (never after kill)."""
        with self._pcm_lock:
            if self._stopped or self._sd_stream is None:
                return
            self._sd_stream.write(buf)
            try:
                from playback_reference import push_playback

                push_playback(np.frombuffer(buf, dtype=np.float32), self.PCM_RATE)
            except Exception:
                pass
    async def _play_slot_pcm(self, slot: _Slot) -> None:
        """Decode Edge MP3 → PCM via ffmpeg and play with sounddevice (real RMS levels)."""
        ffmpeg = self._ffmpeg
        if not ffmpeg:
            # Fallback path: drain as mpv bytes.
            first = True
            while (data := await slot.queue.get()) is not None:
                if first:
                    first = False
                    self._emit("SPEAKING", slot.request_id)
                    self._notify_first_audio(slot.request_id)
                await self._write_mpv(data)
            return

        # Keep the PCM output device open across consecutive sentences; only reset the decoder.
        # Spawn ffmpeg immediately so decode starts as soon as the first Edge MP3 chunk lands.
        await self._kill_decoder()
        await self._prime_pcm_output()
        self._ffmpeg_proc = await asyncio.create_subprocess_exec(
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(self.PCM_RATE),
            "pipe:1",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        assert self._ffmpeg_proc.stdin and self._ffmpeg_proc.stdout

        speaking_emitted = False
        loop = self._loop

        async def feeder() -> None:
            assert self._ffmpeg_proc and self._ffmpeg_proc.stdin
            try:
                while (data := await slot.queue.get()) is not None:
                    with self._request_lock:
                        stale = (
                            slot.request_id is not None
                            and slot.request_id != self._active_request
                        )
                    if stale:
                        break
                    self._ffmpeg_proc.stdin.write(data)
                    await self._ffmpeg_proc.stdin.drain()
            finally:
                with contextlib.suppress(Exception):
                    self._ffmpeg_proc.stdin.close()

        feed_task = asyncio.create_task(feeder())
        prebuffer = bytearray()
        prebuffer_bytes = int(self.PCM_RATE * (self.PCM_PREBUFFER_MS / 1000.0)) * 4  # float32 mono
        try:
            while True:
                proc = self._ffmpeg_proc
                if proc is None or proc.stdout is None:
                    break
                try:
                    chunk = await proc.stdout.read(4096)
                except (BrokenPipeError, ConnectionResetError, asyncio.IncompleteReadError):
                    break
                if not chunk:
                    break
                with self._request_lock:
                    stale = (
                        slot.request_id is not None and slot.request_id != self._active_request
                    )
                if stale:
                    break
                if not speaking_emitted:
                    with self._request_lock:
                        first_pcm = not self._first_pcm_emitted
                        if first_pcm:
                            self._first_pcm_emitted = True
                    if first_pcm:
                        self._timing("edge_first_pcm", at=time.perf_counter())
                    prebuffer.extend(chunk)
                    if len(prebuffer) < prebuffer_bytes:
                        continue
                    chunk = bytes(prebuffer)
                    prebuffer.clear()
                    speaking_emitted = True
                    self._emit("SPEAKING", slot.request_id)
                    self._notify_first_audio(slot.request_id)
                samples = np.frombuffer(chunk, dtype=np.float32)
                if samples.size:
                    rms = float(np.sqrt(np.mean(np.square(samples))))
                    self._level(min(1.0, rms * 4.5))
                    duration = samples.size / float(self.PCM_RATE)
                    self._play_until = max(self._play_until, loop.time()) + duration

                    output_gen = getattr(self, "_output_gen", 0)

                    def write_pcm(buf: bytes = chunk, gen: int = output_gen) -> None:
                        if gen != getattr(self, "_output_gen", 0) or not getattr(self, "_pcm_allowed", True):
                            return
                        self._ensure_pcm_output()
                        self._write_pcm_bytes(buf)

                    await loop.run_in_executor(None, write_pcm)
            # Short utterances: flush a partial prebuffer so EOS audio is not dropped.
            if not speaking_emitted and prebuffer:
                with self._request_lock:
                    first_pcm = not self._first_pcm_emitted
                    if first_pcm:
                        self._first_pcm_emitted = True
                if first_pcm:
                    self._timing("edge_first_pcm", at=time.perf_counter())
                chunk = bytes(prebuffer)
                speaking_emitted = True
                self._emit("SPEAKING", slot.request_id)
                self._notify_first_audio(slot.request_id)
                samples = np.frombuffer(chunk, dtype=np.float32)
                if samples.size:
                    rms = float(np.sqrt(np.mean(np.square(samples))))
                    self._level(min(1.0, rms * 4.5))
                    duration = samples.size / float(self.PCM_RATE)
                    self._play_until = max(self._play_until, loop.time()) + duration

                    output_gen = getattr(self, "_output_gen", 0)

                    def write_tail(buf: bytes = chunk, gen: int = output_gen) -> None:
                        if gen != getattr(self, "_output_gen", 0) or not getattr(self, "_pcm_allowed", True):
                            return
                        self._ensure_pcm_output()
                        self._write_pcm_bytes(buf)

                    await loop.run_in_executor(None, write_tail)
        finally:
            feed_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await feed_task
            proc, self._ffmpeg_proc = self._ffmpeg_proc, None
            await self._close_subprocess(proc)

    async def _write_mpv(self, data: bytes) -> None:
        if self._proc is None or self._proc.returncode is not None:
            if not self._mpv_command:
                raise RuntimeError("Kein Audio-Player gefunden. Installiere mpv oder ffplay.")
            self._proc = await asyncio.create_subprocess_exec(
                *self._mpv_command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
        assert self._proc.stdin is not None
        self._proc.stdin.write(data)
        await self._proc.stdin.drain()
        self._play_until = max(self._play_until, self._loop.time()) + len(data) / self.BYTES_PER_SECOND_MP3
        # MP3 bytes have no readable PCM envelope — levels stay at 0 on this fallback path.

    def _notify_first_audio(self, request_id: int | None) -> None:
        with self._request_lock:
            if self._first_audio_emitted:
                return
            self._first_audio_emitted = True
        if self.on_first_audio:
            self.on_first_audio(request_id)

    async def _idle_when_finished(self, request_id: int | None) -> None:
        while (remaining := self._play_until - self._loop.time()) > 0:
            await asyncio.sleep(min(0.05, remaining))
        await asyncio.sleep(0.05)
        if self._pending == 0:
            self._level(0.0)
            self._emit("TTS_IDLE", request_id)

    async def _cancel_except(self, keep_request: int) -> None:
        await self._drop_slots(lambda slot: slot.request_id != keep_request)

    async def _cancel_request(self, request_id: int | None) -> None:
        if request_id is None:
            await self._drop_slots(lambda _slot: True)
        else:
            await self._drop_slots(lambda slot: slot.request_id == request_id)

    async def _drop_slots(self, should_cancel: Callable[[_Slot], bool]) -> None:
        if self._idle_task:
            self._idle_task.cancel()
        retained: list[_Slot] = []
        while not self._slots.empty():
            slot = self._slots.get_nowait()
            if should_cancel(slot):
                self._pending = max(0, self._pending - 1)
                if slot.task:
                    slot.task.cancel()
            else:
                retained.append(slot)
        for slot in retained:
            self._slots.put_nowait(slot)
        current = self._current
        if current and should_cancel(current):
            if current.task:
                current.task.cancel()
            await self._kill_player()
            # Unblock player loop if it is waiting on the slot queue.
            with contextlib.suppress(Exception):
                current.queue.put_nowait(None)
        self._level(0.0)
        self._emit("TTS_IDLE", current.request_id if current and should_cancel(current) else None)

    async def _warm(self) -> None:
        """Discard one short synthesis to warm the Edge session (no playback)."""
        try:
            import edge_tts

            with silence_stdio():
                communicate = edge_tts.Communicate(
                    "Bereit.",
                    self.voice,
                    rate=self.rate,
                    pitch=self.pitch,
                    volume=self.volume,
                )
            async for part in communicate.stream():
                if part.get("type") == "audio":
                    continue
            self._warmed = True
            self._emit("TTS_WARM", None)
        except Exception as error:
            self._emit(f"TTS WARM SKIP: {error}", None)

    async def _close_subprocess(self, proc: asyncio.subprocess.Process | None) -> None:
        """Kill/await a child process and close its pipes before the loop stops."""
        if proc is None:
            return
        # Close all pipes so BaseSubprocessTransport can finish before loop.close().
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is None:
                continue
            with contextlib.suppress(Exception):
                pipe.close()
            wait_closed = getattr(pipe, "wait_closed", None)
            if wait_closed is not None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(wait_closed(), 0.5)
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.kill()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(proc.wait(), 1.5)

    async def _kill_decoder(self) -> None:
        """Stop ffmpeg decode only — leave the PCM OutputStream warm for the next sentence."""
        ff, self._ffmpeg_proc = self._ffmpeg_proc, None
        await self._close_subprocess(ff)

    @staticmethod
    def _close_audio_stream(stream: Any) -> None:
        """Idempotent PortAudio stream teardown (may block briefly on the device)."""
        with contextlib.suppress(Exception):
            if getattr(stream, "active", False):
                stream.stop()
        with contextlib.suppress(Exception):
            stream.close()

    async def _kill_player(self) -> None:
        """Tear down mpv/ffmpeg/PortAudio once. Concurrent callers serialize on `_kill_lock`."""
        lock = self._kill_lock
        if lock is None:
            # Unit tests construct a bare service without `_run()`.
            await self._kill_player_unlocked()
            return
        async with lock:
            await self._kill_player_unlocked()

    async def _kill_player_unlocked(self) -> None:
        self._play_until = 0.0
        process, self._proc = self._proc, None
        await self._close_subprocess(process)
        await self._kill_decoder()
        with self._pcm_lock:
            stream, self._sd_stream = self._sd_stream, None
        if stream is None:
            return
        # Never block the TTS loop indefinitely on PortAudio stop/close.
        try:
            await asyncio.wait_for(
                self._loop.run_in_executor(None, self._close_audio_stream, stream),
                timeout=1.5,
            )
        except (asyncio.TimeoutError, Exception):
            with contextlib.suppress(Exception):
                self._close_audio_stream(stream)
    async def _shutdown(self) -> None:
        # Drop queued work, then stop playback, then stop the loop.
        await self._drop_slots(lambda _slot: True)
        player = self._player_task
        if player is not None and not player.done():
            player.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(player, timeout=1.0)
        await self._kill_player()
        # Cancel leftover tasks (synthesis workers, idle timers) before closing the loop.
        current = asyncio.current_task(self._loop)
        pending = [
            task
            for task in asyncio.all_tasks(self._loop)
            if task is not current and not task.done()
        ]
        for task in pending:
            task.cancel()
        if pending:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    asyncio.gather(*pending, return_exceptions=True),
                    timeout=1.0,
                )
        # Let subprocess transports flush connection_lost callbacks before loop.close().
        await asyncio.sleep(0.05)
        self._loop.call_soon(self._loop.stop)

    def _emit(self, status: str, request_id: int | None = None) -> None:
        if self.on_status:
            try:
                self.on_status(status, request_id)
            except TypeError:
                self.on_status(status)

    def _level(self, level: float) -> None:
        if self.on_level:
            self.on_level(level)


class SpeechChunkGrouper:
    """Group SentenceStreamer fragments into larger Qwen synthesis units.

    Measured (Base Clone Q4, seed=42, German default passage):
      sentence-by-sentence → ~15 mid-speech Δ≥0.25 jumps
      first sentence + remaining paragraph → 0 jumps (same model/voice)
      first + pairs can *worsen* the pathological second sentence (~21 jumps)

    Modes:
      off         — pass every fragment through immediately (legacy)
      hybrid_rest — speak the first fragment immediately (TTFA); buffer the rest
                    until ``flush()`` / soft deadline / max-chars and synthesize
                    them as one request

    Idle/EOF: while ``holding`` is true, the player must not treat an empty queue
    as response end. Production should release the hold only after the remainder
    has been enqueued (``release_hold`` after pending++), not at take time.
    """

    MODES = frozenset({"off", "hybrid_rest"})

    def __init__(
        self,
        speak: Callable[[str, int | None], bool],
        *,
        mode: str | None = None,
        max_hold_ms: float | None = None,
        max_chars: int | None = None,
    ) -> None:
        raw = (mode if mode is not None else os.getenv("JARVIS_TTS_CHUNK_MODE", "hybrid_rest")).strip().lower()
        self.mode = raw if raw in self.MODES else "hybrid_rest"
        self._speak = speak
        self._buf: list[str] = []
        self._first_done = False
        self._holding = False
        self._request_id: int | None = None
        self._buf_since: float | None = None
        if max_hold_ms is None:
            max_hold_ms = float(os.getenv("JARVIS_TTS_CHUNK_HOLD_MS", "800"))
        if max_chars is None:
            max_chars = int(os.getenv("JARVIS_TTS_CHUNK_MAX_CHARS", "480"))
        self.max_hold_ms = max(0.0, float(max_hold_ms))
        self.max_chars = max(0, int(max_chars))

    @property
    def holding(self) -> bool:
        """True after first fragment until hold released — gates TTS idle/mark_end."""
        return self._holding

    @property
    def buffered(self) -> int:
        return len(self._buf)

    @property
    def buffered_chars(self) -> int:
        return sum(len(p) for p in self._buf)

    @property
    def soft_deadline_due(self) -> bool:
        """True when buffered text has waited longer than max_hold_ms (starvation guard)."""
        if self.mode == "off" or not self._buf or self._buf_since is None:
            return False
        if self.max_hold_ms <= 0:
            return False
        return (time.perf_counter() - self._buf_since) * 1000.0 >= self.max_hold_ms

    def reset(self) -> None:
        self._buf.clear()
        self._first_done = False
        self._holding = False
        self._request_id = None
        self._buf_since = None

    def arm_hold(self) -> None:
        """Keep / re-open the idle gate (soft mid-response flush still expects more text)."""
        self._holding = True

    def release_hold(self) -> None:
        """Clear the idle gate after remainder enqueue (or empty EOS)."""
        self._holding = False
        self._buf_since = None

    def take_buffered(self) -> tuple[str | None, int | None]:
        """Pop buffered remainder without clearing ``holding`` (avoids flush/enqueue race)."""
        parts = [p for p in self._buf if p.strip()]
        self._buf.clear()
        self._buf_since = None
        if not parts:
            return None, self._request_id
        return " ".join(parts), self._request_id

    def rebuffer(self, text: str, request_id: int | None = None) -> None:
        """Restore text after a failed speak following ``take_buffered`` (no duplicate emit)."""
        text = (text or "").strip()
        if not text:
            return
        self._buf.insert(0, text)
        self._holding = True
        if request_id is not None:
            self._request_id = request_id
        if self._buf_since is None:
            self._buf_since = time.perf_counter()

    def feed(self, text: str, request_id: int | None = None) -> bool:
        """Accept one SentenceStreamer fragment. Returns False if speak rejected it."""
        text = (text or "").strip()
        if not text:
            return False
        if self.mode == "off":
            return self._speak(text, request_id)

        if not self._first_done:
            self._first_done = True
            self._holding = True
            self._request_id = request_id
            return self._speak(text, request_id)

        # Subsequent fragments: buffer until flush (hybrid_rest).
        if request_id is not None and self._request_id is not None and request_id != self._request_id:
            return False
        self._buf.append(text)
        # Re-arm hold after a partial soft-flush / timeout so later text is not lost.
        self._holding = True
        if self._buf_since is None:
            self._buf_since = time.perf_counter()
        if self.max_chars > 0 and self.buffered_chars >= self.max_chars:
            # Mid-response overflow: emit now but keep holding for later clauses.
            joined, request_id = self.take_buffered()
            if joined is None:
                return True
            self._holding = True
            ok = self._speak(joined, request_id)
            if not ok:
                self.rebuffer(joined, request_id)
            return ok
        return True

    def flush(self) -> bool:
        """EOS helper: emit buffer and release hold (fine for synchronous test speakers).

        Production Qwen uses ``take_buffered`` + enqueue + ``release_hold`` so the
        idle gate stays closed across the async enqueue gap.
        """
        joined, request_id = self.take_buffered()
        if joined is None:
            self.release_hold()
            return False
        ok = self._speak(joined, request_id)
        self.release_hold()
        return ok


class SentenceStreamer:
    """Early first chunk, protected abbreviations and Markdown-safe speech text."""

    _SENTENCE = re.compile(r"[.!?…]+[\"'»)]*\s+|\n+")
    _CLAUSE = re.compile(r"[,;:–]\s")
    _ABBREVIATIONS = {
        "z.b",
        "d.h",
        "u.a",
        "o.ä",
        "bzw",
        "ca",
        "dr",
        "nr",
        "vgl",
        "usw",
        "etc",
        "evtl",
        "inkl",
        "ggf",
        "prof",
        "str",
        "min",
        "max",
    }
    # First Edge utterance: sentence/clause only (no arbitrary word cuts). Short EOS still flush().
    FIRST_MIN, NEXT_MIN, CLAUSE_AT, FIRST_MAX = 20, 22, 10, 40

    def __init__(self, dispatch: Callable[[str], None]) -> None:
        self.dispatch, self.buffer, self._first, self._code = dispatch, "", True, False
        self._dispatched = 0

    def feed(self, chunk: str) -> None:
        for index, part in enumerate(chunk.split("```")):
            if index:
                self._code = not self._code
            if not self._code:
                self.buffer += part
        while (item := self._next()) is not None:
            if item:
                self.dispatch(item)
                self._dispatched += 1
                self._first = False

    def flush(self) -> None:
        tail, self.buffer = self._clean(self.buffer), ""
        if tail:
            self.dispatch(tail)
            self._dispatched += 1

    def _next(self) -> str | None:
        required = self.FIRST_MIN if self._first else self.NEXT_MIN
        for match in self._SENTENCE.finditer(self.buffer):
            head = self.buffer[: match.end()]
            if self._abbreviation(head) or len(self._clean(head)) < required:
                continue
            return self._cut(match.end())
        if self._first:
            # Prefer a real clause boundary — never cut the first fragment on a bare space.
            for match in self._CLAUSE.finditer(self.buffer):
                if match.start() < self.CLAUSE_AT:
                    continue
                head = self._clean(self.buffer[: match.end()])
                if len(head) >= self.FIRST_MIN:
                    return self._cut(match.end())
        return None

    def _cut(self, end: int) -> str:
        text, self.buffer = self.buffer[:end], self.buffer[end:].lstrip()
        return self._clean(text)

    def _abbreviation(self, head: str) -> bool:
        tail = head.rstrip()
        if not tail.endswith("."):
            return False
        word = tail.split()[-1].lower().rstrip(".")
        return len(word) <= 1 or word.isdigit() or word in self._ABBREVIATIONS

    @staticmethod
    def _clean(text: str) -> str:
        text = re.sub(r"https?://\S+", "", text)
        text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
        text = re.sub(r"(?m)^\s*(?:[-*•]|\d+\.)\s+", "", text)
        text = re.sub(r"[*_`#>~|]+", "", text)
        return " ".join(text.split())

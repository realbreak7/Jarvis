"""Qwen3-TTS via owned qwentts.cpp HTTP PCM streaming.

Default product path: Base model + registered clone voice (persistent speaker).
Legacy VoiceDesign instruct-only mode remains available via JARVIS_QWEN_TTS_MODE.

Public surface mirrors EdgeTTSService for drop-in use behind JarvisTTS.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np

from pcm_player import (
    CallbackPcmPlayer,
    PCM_BLOCKSIZE,
    PCM_CAPACITY_MS,
    PCM_PREBUFFER_MS,
    PCM_TAIL_BLOCKS,
)
from qwen_tts_manager import QwenTTSConfig, QwenTTSServerManager
from tts_service import SpeechChunkGrouper

# Reuse Edge PCM onset constants (HTTP collect + player jitter gate share this value).
PCM_RATE = 24000
PCM_PREBUFFER_MS = PCM_PREBUFFER_MS

# After the ring + device tail drain, wait before TTS_IDLE so a late SentenceStreamer
# fragment of the same response can enqueue without stopping the device / resuming the mic.
_IDLE_HOLD_MS = float(os.getenv("JARVIS_TTS_IDLE_HOLD_MS", "400"))

# Qwen Base often emits 0.5–1.3 s of near-silence at fragment edges. Cap that when
# joining SentenceStreamer fragments so response-level playback does not stall.
_FRAGMENT_EDGE_KEEP_MS = float(os.getenv("JARVIS_TTS_FRAGMENT_EDGE_KEEP_MS", "80"))
_FRAGMENT_EDGE_THRESH = float(os.getenv("JARVIS_TTS_FRAGMENT_EDGE_THRESH", "0.001"))
# Min fade always applied on the *speech* edge (not the keep pad). Abrupt Qwen
# codas (high last-20 ms peak / <15 ms decay) stretch up to FADE_MAX_MS.
_FRAGMENT_EDGE_FADE_MS = float(os.getenv("JARVIS_TTS_FRAGMENT_EDGE_FADE_MS", "8"))
_FRAGMENT_EDGE_FADE_MAX_MS = float(os.getenv("JARVIS_TTS_FRAGMENT_EDGE_FADE_MAX_MS", "48"))

# Playback diagnostics (buffer / underrun counters). JARVIS_TTS_PCM_DIAG=0 silences.
_PCM_DIAG = os.getenv("JARVIS_TTS_PCM_DIAG", "1").strip().lower() not in {"0", "false", "no"}
_PCM_CAPTURE_S = float(os.getenv("JARVIS_TTS_PCM_CAPTURE_S", "0"))


@dataclass
class _Slot:
    text: str
    request_id: int | None = None
    language: str = "German"
    task: asyncio.Task[None] | None = None
    cancel: asyncio.Event = field(default_factory=asyncio.Event)


_DE_HINT = re.compile(
    r"[äöüÄÖÜß]|\b(ich|und|nicht|der|die|das|ist|ein|eine|für|mit|auf|den|dem|"
    r"sie|wir|ihr|haben|werden|auch|oder|aber|wenn|dass|schon|noch|nur|wie|"
    r"was|wo|wer|mein|dein|kein|bitte|danke|guten|tag|morgen|abend|"
    r"alles|klar|fertig|verstanden|genau|gut|ja|nein|bereit|moment|sofort|"
    r"ordnung|natürlich|selbstverständlich|kein|problem|augenblick|hier|"
    r"zusammenfassung|prüfe|schaue|warte|ok|okay)\b",
    re.IGNORECASE,
)

# Strong EN-only cues — never used alone for short / ambiguous text.
_EN_HINT = re.compile(
    r"\b(the|and|is|are|you|your|have|will|with|this|that|from|what|when|how|"
    r"can|would|should|please|thanks|thank|hello|ready|of course|i'm|i am|"
    r"we'll|we've|don't|doesn't|isn't|aren't|wasn't|weren't|can't|couldn't|"
    r"here's|that's|there's|they're|we're|you're|looking|checking|system|"
    r"because|which|about|before|after|again|really|actually|probably)\b",
    re.IGNORECASE,
)

# Minimum length before a no-DE sample may be labeled English.
_EN_MIN_CHARS = 24


def detect_tts_language(text: str) -> str:
    """VoiceDesign language label. German is the default for Jarvis.

    English only when the sample is clearly English (strong EN cues, no DE cues,
    and long enough). Short or ambiguous German must never become English.
    """
    sample = " ".join((text or "").split())
    if not sample:
        return "German"
    if _DE_HINT.search(sample):
        return "German"
    if len(sample) < _EN_MIN_CHARS:
        return "German"
    if _EN_HINT.search(sample):
        return "English"
    return "German"


class QwenTTSService:
    """Ordered sentence playback from qwentts.cpp `response_format=pcm` streams."""

    PCM_RATE = PCM_RATE
    PCM_PREBUFFER_MS = PCM_PREBUFFER_MS

    def __init__(
        self,
        manager: QwenTTSServerManager,
        *,
        on_status: Callable[..., None] | None = None,
        on_level: Callable[[float], None] | None = None,
        on_first_audio: Callable[[int | None], None] | None = None,
        on_timing: Callable[..., None] | None = None,
    ) -> None:
        self.manager = manager
        self.config: QwenTTSConfig = manager.config
        self.on_status, self.on_level = on_status, on_level
        self.on_first_audio = on_first_audio
        self.on_timing = on_timing
        # Called when synthesis fails after audio has already started for a request.
        self.on_response_failed: Callable[[int | None, BaseException], None] | None = None
        self._loop = asyncio.new_event_loop()
        self._ready, self._stopped = threading.Event(), False
        self._pending, self._play_until = 0, 0.0
        self._pcm_player: CallbackPcmPlayer | None = None
        self._pcm_lock = threading.Lock()
        self._pcm_allowed = True
        self._output_gen = 0
        self._current: _Slot | None = None
        self._active_request: int | None = None
        self._request_lock = threading.Lock()
        self._idle_task: asyncio.Task[None] | None = None
        self._player_task: asyncio.Task[None] | None = None
        self._first_audio_emitted = False
        self._first_pcm_emitted = False
        self._pinned_language: str | None = None
        self._warmed = False
        self._kill_lock: asyncio.Lock | None = None
        self._cancel_future: concurrent.futures.Future[Any] | None = None
        self._slots: asyncio.Queue[_Slot] = asyncio.Queue()
        self._client: httpx.AsyncClient | None = None
        self._enabled = False
        # Buffer post-first SentenceStreamer fragments into larger synth units
        # (hybrid_rest): first fragment streams for TTFA; remainder synthesizes as one.
        self._chunk_grouper = SpeechChunkGrouper(self._speak_direct)
        # Release grouper.holding only after _enqueue bumps _pending (flush race guard).
        self._release_chunk_hold_after_enqueue = False
        self._loop_thread = threading.Thread(target=self._run, name="jarvis-qwen-tts", daemon=True)
        self._loop_thread.start()
        self._ready.wait(3)

    @property
    def enabled(self) -> bool:
        return self._enabled and not self._stopped and self.manager.ready

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)

    def activate(self, request_id: int) -> None:
        if self._stopped or not self._enabled:
            return
        with self._request_lock:
            self._active_request = request_id
            self._pcm_allowed = True
            self._output_gen = getattr(self, "_output_gen", 0) + 1
            self._first_audio_emitted = False
            self._first_pcm_emitted = False
            self._pinned_language = None
            self._chunk_grouper.reset()
            self._release_chunk_hold_after_enqueue = False
        asyncio.run_coroutine_threadsafe(self._cancel_except(request_id), self._loop)
        asyncio.run_coroutine_threadsafe(self._prime_pcm_output(), self._loop)

    def speak(self, text: str, request_id: int | None = None) -> bool:
        """Accept a SentenceStreamer fragment (may be buffered by SpeechChunkGrouper)."""
        if not self._enabled or not (text := text.strip()) or self._stopped:
            return False
        with self._request_lock:
            if request_id is not None and request_id != self._active_request:
                return False
        return self._chunk_grouper.feed(text, request_id)

    def flush_speech_chunks(self) -> bool:
        """EOS: emit buffered remainder after SentenceStreamer.flush()."""
        return self._emit_chunk_buffer(eos=True)

    def _emit_chunk_buffer(self, *, eos: bool) -> bool:
        """Emit buffered hybrid_rest text.

        ``eos=True``: release hold after enqueue (response end).
        ``eos=False``: soft/overflow flush — keep holding so later clauses are not lost.
        """
        if self._stopped or not self._enabled:
            self._chunk_grouper.reset()
            self._release_chunk_hold_after_enqueue = False
            return False
        joined, request_id = self._chunk_grouper.take_buffered()
        if joined is None:
            if eos:
                self._chunk_grouper.release_hold()
            return False
        if eos:
            self._release_chunk_hold_after_enqueue = True
        else:
            # Soft flush mid-response: expect more text; keep idle gated.
            self._chunk_grouper.arm_hold()
        ok = self._speak_direct(joined, request_id)
        if not ok:
            # take_buffered already cleared the grouper — restore only when this
            # request is still active. After cancel/activate, rebuffer would
            # resurrect cancelled text onto a reset grouper (audit SF-REBUFFER).
            self._release_chunk_hold_after_enqueue = False
            with self._request_lock:
                stale = request_id is not None and request_id != self._active_request
            if not stale and not self._stopped:
                self._chunk_grouper.rebuffer(joined, request_id)
            return False
        return ok

    def _speak_direct(self, text: str, request_id: int | None = None) -> bool:
        """Enqueue one synthesis unit (bypasses the chunk grouper)."""
        if not self._enabled or not (text := text.strip()) or self._stopped:
            return False
        with self._request_lock:
            if request_id is not None and request_id != self._active_request:
                return False
            language = self._pin_language_locked(text)
        asyncio.run_coroutine_threadsafe(self._enqueue(text, request_id, language), self._loop)
        return True

    def _pin_language_locked(self, text: str) -> str:
        """Pin VoiceDesign language once per activate()/request. Caller holds `_request_lock`."""
        if self._pinned_language is None:
            self._pinned_language = detect_tts_language(text)
            print(
                f"[jarvis-qwen-tts] language pinned={self._pinned_language} "
                f"request_id={self._active_request}",
                flush=True,
            )
        return self._pinned_language

    @property
    def pinned_language(self) -> str | None:
        return self._pinned_language

    def cancel(self, request_id: int | None = None, *, wait: bool = True) -> None:
        if self._stopped:
            return
        halted = False
        with self._request_lock:
            if request_id is None or request_id == self._active_request:
                self._active_request = None
                self._pcm_allowed = False
                self._output_gen = getattr(self, "_output_gen", 0) + 1
                self._chunk_grouper.reset()
                self._release_chunk_hold_after_enqueue = False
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
        if self._stopped:
            return
        self._stopped = True
        self._enabled = False
        with self._request_lock:
            self._active_request = None
        pending = self._cancel_future
        if pending is not None and not pending.done():
            with contextlib.suppress(Exception):
                pending.result(timeout=2.5)
        with contextlib.suppress(Exception):
            future = asyncio.run_coroutine_threadsafe(self._shutdown_async(), self._loop)
            future.result(timeout=3.0)
        self._loop.call_soon_threadsafe(self._loop.stop)
        if self._loop_thread.is_alive():
            self._loop_thread.join(timeout=1.5)

    def warm(self) -> None:
        if self._stopped or self._warmed or not self._enabled:
            return
        self._await_coro(self._warm(), timeout=20.0)

    def _await_coro(self, coro: Any, *, timeout: float) -> None:
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        with contextlib.suppress(Exception):
            future.result(timeout=timeout)

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._kill_lock = asyncio.Lock()
        self._player_task = self._loop.create_task(self._player_loop())
        self._ready.set()
        try:
            self._loop.run_forever()
        finally:
            with contextlib.suppress(Exception):
                self._loop.run_until_complete(self._loop.shutdown_asyncgens())
            leftover = [t for t in asyncio.all_tasks(self._loop) if not t.done()]
            for t in leftover:
                t.cancel()
            if leftover:
                with contextlib.suppress(Exception):
                    self._loop.run_until_complete(
                        asyncio.gather(*leftover, return_exceptions=True)
                    )
            with contextlib.suppress(Exception):
                if self._client is not None:
                    self._loop.run_until_complete(self._client.aclose())
                    self._client = None
            with contextlib.suppress(Exception):
                self._loop.close()

    async def _client_get(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.config.base_url,
                timeout=httpx.Timeout(connect=5.0, read=300.0, write=30.0, pool=5.0),
            )
        return self._client

    async def _enqueue(self, text: str, request_id: int | None, language: str) -> None:
        with self._request_lock:
            if request_id is not None and request_id != self._active_request:
                if self._release_chunk_hold_after_enqueue:
                    self._release_chunk_hold_after_enqueue = False
                    self._chunk_grouper.release_hold()
                return
        if self._idle_task:
            self._idle_task.cancel()
        slot = _Slot(text, request_id, language=language)
        self._pending += 1
        if self._release_chunk_hold_after_enqueue:
            self._release_chunk_hold_after_enqueue = False
            self._chunk_grouper.release_hold()
        self._slots.put_nowait(slot)
        self._emit("TTS_GENERATING", request_id)

    async def _player_loop(self) -> None:
        """Play SentenceStreamer fragments into one continuous ring for the response.

        While fragment N streams into the ring, fragment N+1 is prefetched (full PCM)
        so its TTFA overlaps remaining playback of N — no per-fragment stop/reprime.
        """
        prefetched: tuple[_Slot, bytes] | None = None
        while not self._stopped:
            if prefetched is not None:
                slot, pcm = prefetched
                prefetched = None
            else:
                slot = await self._slots.get()
                pcm = None
            self._current = slot
            prefetch_task: asyncio.Task[bytes] | None = None
            prefetch_slot: _Slot | None = None
            try:
                with self._request_lock:
                    stale = (
                        slot.request_id is not None and slot.request_id != self._active_request
                    )
                if stale or slot.cancel.is_set():
                    continue

                async def _kick_prefetch() -> None:
                    nonlocal prefetch_task, prefetch_slot
                    if prefetch_task is not None:
                        return
                    try:
                        nxt = self._slots.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    with self._request_lock:
                        nxt_stale = (
                            nxt.request_id is not None
                            and nxt.request_id != self._active_request
                        )
                    if nxt_stale or nxt.cancel.is_set():
                        self._pending = max(0, self._pending - 1)
                        return
                    prefetch_slot = nxt
                    prefetch_task = asyncio.create_task(self._download_slot_pcm(nxt))

                # First fragment (no prefetched PCM): live-stream for low TTFA.
                # Mid-speech Δ≥0.25 harshness is already in raw Qwen PCM — waiting for
                # a full download does not remove it (~195 ms TTFA regression measured).
                # Fragments 2+ use download+_trim_fragment_pcm (edge silence + speech fades).
                if pcm is None:
                    stream_task = asyncio.create_task(self._stream_play(slot))
                    while not stream_task.done():
                        await _kick_prefetch()
                        await asyncio.wait({stream_task}, timeout=0.05)
                    await stream_task
                else:
                    await self._prime_pcm_output()
                    await self._push_aligned_s16(pcm, slot)
                    await _kick_prefetch()

                if prefetch_task is not None and prefetch_slot is not None:
                    try:
                        prefetched = (prefetch_slot, await prefetch_task)
                    except Exception as pref_exc:  # noqa: BLE001
                        # Keep the slot queued; play it normally on the next loop.
                        print(
                            f"[jarvis-qwen-tts] prefetch failed: {pref_exc}; "
                            "re-queue fragment",
                            flush=True,
                        )
                        self._slots.put_nowait(prefetch_slot)
                        prefetched = None
            except asyncio.CancelledError:
                if prefetch_task is not None and prefetch_slot is not None:
                    prefetch_task.cancel()
                    self._slots.put_nowait(prefetch_slot)
                raise
            except Exception as exc:  # noqa: BLE001
                print(f"[jarvis-qwen-tts] play error: {exc}", flush=True)
                if prefetch_task is not None and prefetch_slot is not None:
                    prefetch_task.cancel()
                    self._slots.put_nowait(prefetch_slot)
                await self._cancel_request(slot.request_id)
                self._notify_response_failed(slot.request_id, exc)
            finally:
                self._current = None
                self._pending = max(0, self._pending - 1)
                # Never schedule idle after stop/cancel — that task outlives shutdown.
                if (
                    not self._stopped
                    and self._pending == 0
                    and prefetched is None
                ):
                    task = asyncio.current_task()
                    cancelling = bool(task and getattr(task, "cancelling", lambda: 0)())
                    if not cancelling:
                        self._idle_task = asyncio.create_task(
                            self._idle_when_finished(slot.request_id)
                        )

    def _notify_response_failed(self, request_id: int | None, exc: BaseException) -> None:
        if self.on_response_failed is None:
            return
        with contextlib.suppress(Exception):
            self.on_response_failed(request_id, exc)

    def _speech_body(self, text: str, language: str) -> dict[str, Any]:
        """Build /v1/audio/speech JSON. Base-clone omits instruct (rejected by Base).

        Do not send temperature=0: Base+ICL greedy decoding runs to the frame
        ceiling and emits near-silent PCM. Leave temps unset so qwentts uses
        QT_DEFAULT_TEMPERATURE / QT_DEFAULT_SUBTALKER_TEMPERATURE (0.9). seed=42
        still makes identical text bit-stable under those defaults.
        """
        body: dict[str, Any] = {
            "input": text,
            "language": language,
            "response_format": "pcm",
            "seed": 42,
        }
        if self.config.uses_clone_voice:
            body["voice"] = self.config.voice_name
        else:
            body["instructions"] = self.config.instruct
        return body

    async def _download_slot_pcm(self, slot: _Slot) -> bytes:
        """Download one fragment's aligned s16le PCM (used to overlap TTFA with playback)."""
        client = await self._client_get()
        language = slot.language or "German"
        body = self._speech_body(slot.text, language)
        pending = bytearray()
        out = bytearray()
        print(
            f"[jarvis-qwen-tts] prefetch mode={self.config.mode} "
            f"chars={len(slot.text)} request_id={slot.request_id}",
            flush=True,
        )
        try:
            async with client.stream(
                "POST",
                "/v1/audio/speech",
                json=body,
                headers={"Content-Type": "application/json"},
            ) as resp:
                resp.raise_for_status()
                async for raw in resp.aiter_bytes(chunk_size=3840):
                    if slot.cancel.is_set():
                        break
                    with self._request_lock:
                        stale = (
                            slot.request_id is not None
                            and slot.request_id != self._active_request
                        )
                    if stale:
                        break
                    if not raw:
                        continue
                    aligned = self._take_aligned_s16(pending, raw)
                    if aligned:
                        out.extend(aligned)
        except httpx.HTTPError as exc:
            if not slot.cancel.is_set():
                raise RuntimeError(f"Qwen TTS HTTP error: {exc}") from exc
        return bytes(out)

    @staticmethod
    def _adaptive_edge_fade_ms(
        speech: np.ndarray,
        *,
        rate: int = PCM_RATE,
        fade_ms: float = _FRAGMENT_EDGE_FADE_MS,
        fade_max_ms: float = _FRAGMENT_EDGE_FADE_MAX_MS,
        thresh: float = _FRAGMENT_EDGE_THRESH,
    ) -> tuple[float, float]:
        """Return (fade_in_ms, fade_out_ms). Lengthen out-fade on abrupt codas."""
        base = max(0.0, float(fade_ms))
        # Explicit fade_ms=0 disables fades (tests / emergency). Adaptive only
        # stretches above a positive base up to fade_max_ms.
        if base <= 0.0:
            return 0.0, 0.0
        fade_max = max(base, float(fade_max_ms))
        if speech.size == 0:
            return base, base
        # Fade-in: keep the short micro-fade (onset is usually soft after keep pad).
        fade_in = base
        win = max(1, int(rate * 0.02))
        last = speech[-win:] if speech.size >= win else speech
        last_peak = float(np.max(np.abs(last)))
        # Decay from peak in last 100 ms down to near-silence.
        tail = speech[-max(1, int(rate * 0.1)) :]
        peak_i = int(np.argmax(np.abs(tail)))
        after = np.abs(tail[peak_i:])
        below = np.flatnonzero(after < max(thresh, 1e-4))
        decay_ms = float(below[0]) * 1000.0 / rate if below.size else float(after.size) * 1000.0 / rate
        # Key off ending amplitude. Fast natural decay alone is common and must
        # not stretch every coda to fade_max (that dulls soft German endings).
        fade_out = base
        if last_peak >= 0.04:
            # peak 0.04→base, 0.12→fade_max
            t = min(1.0, (last_peak - 0.04) / 0.08)
            if decay_ms < 10.0:
                t = min(1.0, t + 0.25)
            fade_out = base + t * (fade_max - base)
        elif last_peak >= 0.025 and decay_ms < 6.0:
            fade_out = base + 0.45 * (fade_max - base)
        return fade_in, fade_out

    @staticmethod
    def _apply_speech_edge_fades(
        speech: np.ndarray,
        *,
        rate: int,
        fade_in_ms: float,
        fade_out_ms: float,
    ) -> np.ndarray:
        """Fade the speech core itself — never the keep silence pads."""
        out = np.asarray(speech, dtype=np.float32).reshape(-1).copy()
        if out.size == 0:
            return out
        fade_in = max(0, int(rate * max(0.0, fade_in_ms) / 1000.0))
        fade_out = max(0, int(rate * max(0.0, fade_out_ms) / 1000.0))
        # Avoid overlapping ramps on very short cores.
        if fade_in + fade_out >= out.size:
            budget = max(0, out.size - 2)
            fade_in = min(fade_in, budget // 2)
            fade_out = min(fade_out, budget - fade_in)
        if fade_in > 0:
            out[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        if fade_out > 0:
            out[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
        return out

    @staticmethod
    def _trim_fragment_pcm(
        samples: np.ndarray,
        *,
        rate: int = PCM_RATE,
        keep_ms: float = _FRAGMENT_EDGE_KEEP_MS,
        thresh: float = _FRAGMENT_EDGE_THRESH,
        fade_ms: float = _FRAGMENT_EDGE_FADE_MS,
        fade_max_ms: float = _FRAGMENT_EDGE_FADE_MAX_MS,
    ) -> tuple[np.ndarray, dict[str, int]]:
        """Trim leading/trailing near-silence; keep a short pad; fade speech edges.

        Fades are applied to the loud speech core, then `keep_ms` of silence is
        padded. Fading the padded array edges was a no-op (silence×ramp) and left
        abrupt Qwen codas audible after edge-silence trim.

        Returns (trimmed_samples, stats) where stats counts removed samples.
        Does not invent phonemes — only removes near-zero edge pads from Qwen EOS.
        """
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return arr, {"leading_removed": 0, "trailing_removed": 0, "fade_out_ms": 0}
        keep = max(0, int(rate * max(0.0, keep_ms) / 1000.0))
        loud = np.flatnonzero(np.abs(arr) >= thresh)
        if loud.size == 0:
            # All quiet — keep at most `keep` samples so we do not enqueue 1s+ of zeros.
            trimmed = arr[: min(arr.size, keep)].copy()
            return trimmed, {
                "leading_removed": 0,
                "trailing_removed": int(arr.size - trimmed.size),
                "fade_out_ms": 0,
            }
        core_start = int(loud[0])
        core_end = int(loud[-1]) + 1
        # Keep the decaying coda below the hard threshold. Cutting at the last
        # sample >= thresh removes the quiet end of a syllable.
        core_end = QwenTTSService._extend_speech_tail(
            arr, core_end, rate=rate, tail_thresh=max(thresh * 0.35, 0.00035)
        )
        speech = arr[core_start:core_end]
        fade_in_ms, fade_out_ms = QwenTTSService._adaptive_edge_fade_ms(
            speech,
            rate=rate,
            fade_ms=fade_ms,
            fade_max_ms=fade_max_ms,
            thresh=thresh,
        )
        faded = QwenTTSService._apply_speech_edge_fades(
            speech, rate=rate, fade_in_ms=fade_in_ms, fade_out_ms=fade_out_ms
        )
        if keep > 0:
            trimmed = np.concatenate(
                [
                    np.zeros(keep, dtype=np.float32),
                    faded,
                    np.zeros(keep, dtype=np.float32),
                ]
            )
        else:
            trimmed = faded
        return trimmed, {
            "leading_removed": int(core_start),
            "trailing_removed": int(arr.size - core_end),
            "fade_out_ms": int(round(fade_out_ms)),
        }

    @staticmethod
    def _extend_speech_tail(
        samples: np.ndarray,
        core_end: int,
        *,
        rate: int,
        tail_thresh: float,
        hangover_ms: float = 25.0,
    ) -> int:
        """Extend a speech end through a decaying coda, then stop after hangover silence."""
        del hangover_ms  # tail threshold, not a zero pad, decides the coda end
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        end = max(0, min(int(core_end), int(arr.size)))
        index = end
        while index < arr.size and abs(float(arr[index])) >= tail_thresh:
            end = index + 1
            index += 1
        return end

    async def _push_aligned_s16(self, raw: bytes, slot: _Slot) -> None:
        """Push a complete aligned s16le buffer in chunks (keeps ring fed, preserves order)."""
        if not raw:
            return
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) * (1.0 / 32768.0)
        trimmed, trim_stats = self._trim_fragment_pcm(samples)
        if _PCM_DIAG and (
            trim_stats["leading_removed"]
            or trim_stats["trailing_removed"]
            or trim_stats.get("fade_out_ms", 0)
        ):
            print(
                f"[jarvis-pcm-diag] fragment_edge_trim "
                f"lead={trim_stats['leading_removed']} trail={trim_stats['trailing_removed']} "
                f"fade_out_ms={trim_stats.get('fade_out_ms', 0)} "
                f"kept={trimmed.size} request_id={slot.request_id}",
                flush=True,
            )
        if trimmed.size == 0:
            return
        with self._request_lock:
            first_pcm = not self._first_pcm_emitted
            if first_pcm:
                self._first_pcm_emitted = True
        if first_pcm:
            self._timing("qwen_first_pcm", at=time.perf_counter())
        self._emit("SPEAKING", slot.request_id)
        self._notify_first_audio(slot.request_id)
        loop = self._loop
        # Chunk to allow PortAudio callbacks to drain while we push.
        step = 1920  # float32 samples (~80 ms)
        for offset in range(0, trimmed.size, step):
            if slot.cancel.is_set():
                return
            chunk = trimmed[offset : offset + step]
            await self._write_float32_samples(chunk, loop)

    async def _stream_play(self, slot: _Slot) -> None:
        """Live-stream first fragment for TTFA; cap edge silence only (no mid-speech edits).

        Abrupt first-fragment codas are softened by silence-cap keep_ms only. Later
        fragments use download+_trim_fragment_pcm for adaptive speech-edge fades.
        Do not apply sample-level speech-tail fades here — sub-ms zero-runs falsely
        look like EOS and would dump unfaded speech mid-utterance.
        """
        await self._prime_pcm_output()
        client = await self._client_get()
        language = slot.language or "German"
        body = self._speech_body(slot.text, language)
        preview = " ".join(slot.text.split())[:80]
        voice = body.get("voice", "-")
        instruct_len = len(body["instructions"]) if "instructions" in body else 0
        print(
            f"[jarvis-qwen-tts] synthesize mode={self.config.mode} voice={voice} "
            f"lang={language} seed=42 temp=default instruct_len={instruct_len} "
            f"chars={len(slot.text)} request_id={slot.request_id} text={preview!r}",
            flush=True,
        )
        self._timing(
            "qwen_request_start",
            at=time.perf_counter(),
            tts_chars=len(slot.text),
            language=language,
            seed=42,
            instruct_len=instruct_len,
            voice=voice,
            mode=self.config.mode,
        )
        speaking_emitted = False
        pending = bytearray()
        prebuffer = bytearray()
        with self._request_lock:
            apply_onset_hold = not self._first_pcm_emitted
        prebuffer_f32_bytes = int(self.PCM_RATE * (self.PCM_PREBUFFER_MS / 1000.0)) * 4
        s16_needed = prebuffer_f32_bytes // 2 if apply_onset_hold else 0
        loop = self._loop
        keep = max(0, int(self.PCM_RATE * max(0.0, _FRAGMENT_EDGE_KEEP_MS) / 1000.0))
        # Ignore sub-5 ms quiet runs so stop consonants are not treated as silence.
        min_silence = max(1, int(self.PCM_RATE * 0.005))
        # Quiet coda samples stay on the speech path until this hangover expires.
        hangover = max(min_silence, int(self.PCM_RATE * 0.040))
        hangover_left = 0
        silence_hold = np.zeros(0, dtype=np.float32)
        silence_dropped = 0
        speech_tail = np.zeros(0, dtype=np.float32)
        fade_n = max(0, int(self.PCM_RATE * max(0.0, _FRAGMENT_EDGE_FADE_MS) / 1000.0))
        tail_thresh = max(_FRAGMENT_EDGE_THRESH * 0.35, 0.00035)

        async def _flush_held_speech_tail() -> None:
            """Write a held coda before any following silence. Fade only at HTTP EOF."""
            nonlocal speech_tail
            if speech_tail.size == 0:
                return
            held = speech_tail
            speech_tail = np.zeros(0, dtype=np.float32)
            await _write_speech(held)

        async def _flush_speech(chunk: np.ndarray) -> None:
            nonlocal speaking_emitted, silence_hold, silence_dropped, speech_tail
            if chunk.size == 0:
                return
            if silence_hold.size:
                # The held tail belongs to the syllable before this pause.
                await _flush_held_speech_tail()
                release = silence_hold[-keep:] if keep else silence_hold[:0]
                dropped = int(silence_hold.size - release.size)
                if dropped:
                    silence_dropped += dropped
                silence_hold = np.zeros(0, dtype=np.float32)
                if release.size:
                    await self._write_float32_samples(release, loop)
            # Hold a short tail so the fragment can fade out at HTTP EOF
            # instead of cutting the last syllable on a hard sample edge.
            if fade_n > 0:
                joined = np.concatenate([speech_tail, chunk]) if speech_tail.size else chunk
                if joined.size > fade_n:
                    await _write_speech(joined[:-fade_n])
                    speech_tail = joined[-fade_n:].copy()
                else:
                    speech_tail = joined.copy()
                return
            await _write_speech(chunk)

        async def _write_speech(chunk: np.ndarray) -> None:
            nonlocal speaking_emitted
            if chunk.size == 0:
                return
            if not speaking_emitted:
                with self._request_lock:
                    first_pcm = not self._first_pcm_emitted
                    if first_pcm:
                        self._first_pcm_emitted = True
                if first_pcm:
                    self._timing("qwen_first_pcm", at=time.perf_counter())
                speaking_emitted = True
                self._emit("SPEAKING", slot.request_id)
                self._notify_first_audio(slot.request_id)
            await self._write_float32_samples(chunk, loop)

        async def _hold_silence(chunk: np.ndarray) -> None:
            nonlocal silence_hold, silence_dropped
            if chunk.size == 0:
                return
            # Silence starts after the current syllable. Do not leave that coda
            # buffered until the next speech chunk, or it plays after the pause.
            await _flush_held_speech_tail()
            silence_hold = (
                np.concatenate([silence_hold, chunk]) if silence_hold.size else chunk.copy()
            )
            if keep and silence_hold.size > keep:
                dropped = int(silence_hold.size - keep)
                silence_dropped += dropped
                silence_hold = silence_hold[-keep:].copy()

        try:
            async with client.stream(
                "POST",
                "/v1/audio/speech",
                json=body,
                headers={"Content-Type": "application/json"},
            ) as resp:
                resp.raise_for_status()
                async for raw in resp.aiter_bytes(chunk_size=3840):
                    if slot.cancel.is_set():
                        break
                    with self._request_lock:
                        stale = (
                            slot.request_id is not None
                            and slot.request_id != self._active_request
                        )
                    if stale:
                        break
                    if not raw:
                        continue
                    aligned = self._take_aligned_s16(pending, raw)
                    if not aligned:
                        continue
                    if apply_onset_hold and not speaking_emitted:
                        prebuffer.extend(aligned)
                        if len(prebuffer) < s16_needed:
                            continue
                        aligned = bytes(prebuffer)
                        prebuffer.clear()
                        apply_onset_hold = False
                    samples = np.frombuffer(aligned, dtype=np.int16).astype(np.float32) * (
                        1.0 / 32768.0
                    )
                    thresh = _FRAGMENT_EDGE_THRESH
                    idx = 0
                    while idx < samples.size:
                        sample = abs(float(samples[idx]))
                        # A decaying coda sits below the hard silence threshold.
                        # Keep it with the syllable until it falls under the tail floor.
                        loud = sample >= tail_thresh
                        if sample >= thresh:
                            hangover_left = hangover
                        elif loud:
                            pass
                        elif hangover_left > 0:
                            loud = True
                            hangover_left -= 1
                        j = idx + 1
                        if loud:
                            while j < samples.size:
                                nxt = abs(float(samples[j]))
                                if nxt >= thresh:
                                    hangover_left = hangover
                                elif nxt >= tail_thresh:
                                    pass
                                elif hangover_left > 0:
                                    hangover_left -= 1
                                else:
                                    break
                                j += 1
                            await _flush_speech(samples[idx:j])
                        else:
                            while (
                                j < samples.size
                                and abs(float(samples[j])) < tail_thresh
                                and hangover_left <= 0
                            ):
                                j += 1
                            part = samples[idx:j]
                            if part.size < min_silence:
                                await _flush_speech(part)
                            else:
                                await _hold_silence(part)
                        idx = j
                if not speaking_emitted and prebuffer and not slot.cancel.is_set():
                    samples = np.frombuffer(bytes(prebuffer), dtype=np.int16).astype(
                        np.float32
                    ) * (1.0 / 32768.0)
                    await _flush_speech(samples)
                if speech_tail.size and not slot.cancel.is_set():
                    faded = speech_tail.copy()
                    if fade_n > 0 and faded.size > 1:
                        n = min(fade_n, faded.size)
                        faded[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
                    await _write_speech(faded)
                    speech_tail = np.zeros(0, dtype=np.float32)
                if silence_hold.size and not slot.cancel.is_set():
                    release = silence_hold[-keep:] if keep else silence_hold[:0]
                    dropped = int(silence_hold.size - release.size)
                    if dropped:
                        silence_dropped += dropped
                    if release.size:
                        if not speaking_emitted:
                            with self._request_lock:
                                first_pcm = not self._first_pcm_emitted
                                if first_pcm:
                                    self._first_pcm_emitted = True
                            if first_pcm:
                                self._timing("qwen_first_pcm", at=time.perf_counter())
                            speaking_emitted = True
                            self._emit("SPEAKING", slot.request_id)
                            self._notify_first_audio(slot.request_id)
                        await self._write_float32_samples(release, loop)
                if silence_dropped and _PCM_DIAG:
                    print(
                        f"[jarvis-pcm-diag] stream_silence_cap dropped={silence_dropped} "
                        f"keep={keep} request_id={slot.request_id}",
                        flush=True,
                    )
                if pending and _PCM_DIAG:
                    print(
                        f"[jarvis-pcm-diag] http_eof odd_pending_bytes={len(pending)} "
                        f"request_id={slot.request_id}",
                        flush=True,
                    )
        except httpx.HTTPError as exc:
            if not slot.cancel.is_set():
                raise RuntimeError(f"Qwen TTS HTTP error: {exc}") from exc

    @staticmethod
    def _take_aligned_s16(pending: bytearray, raw: bytes) -> bytes:
        """Append raw HTTP bytes and return only even-length s16le frames (carry remainder)."""
        if not raw and not pending:
            return b""
        pending.extend(raw)
        usable = len(pending) - (len(pending) % 2)
        if usable <= 0:
            return b""
        aligned = bytes(pending[:usable])
        del pending[:usable]
        return aligned

    async def _write_s16le(self, raw: bytes, loop: asyncio.AbstractEventLoop) -> None:
        if len(raw) < 2:
            return
        # Defense in depth: never reinterpret a split int16 sample as audio.
        if len(raw) % 2:
            raw = raw[:-1]
        samples_i16 = np.frombuffer(raw, dtype=np.int16)
        if samples_i16.size == 0:
            return
        samples = samples_i16.astype(np.float32) * (1.0 / 32768.0)
        await self._write_float32_samples(samples, loop)

    async def _write_float32_samples(
        self, samples: np.ndarray, loop: asyncio.AbstractEventLoop
    ) -> None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0 or not getattr(self, "_pcm_allowed", True):
            return
        output_gen = getattr(self, "_output_gen", 0)
        rms = float(np.sqrt(np.mean(np.square(arr))))
        self._level(min(1.0, rms * 4.5))
        duration = arr.size / float(self.PCM_RATE)
        self._play_until = max(self._play_until, loop.time()) + duration

        def write_pcm(payload: np.ndarray = arr, gen: int = output_gen) -> None:
            if gen != getattr(self, "_output_gen", 0) or not getattr(self, "_pcm_allowed", True):
                return
            self._ensure_pcm_output()
            self._write_pcm_samples(payload, gen=gen)

        await loop.run_in_executor(None, write_pcm)

    async def _prime_pcm_output(self) -> None:
        if self._stopped or not getattr(self, "_pcm_allowed", True):
            return
        with contextlib.suppress(Exception):
            await self._loop.run_in_executor(None, self._ensure_pcm_output)

    def _halt_pcm_output(self) -> None:
        """Drop the output device immediately so a late write cannot resume speech."""
        with self._pcm_lock:
            self._pcm_allowed = False
            player, self._pcm_player = self._pcm_player, None
        try:
            from playback_reference import clear_playback

            clear_playback()
        except Exception:
            pass
        if player is None:
            return

        def _stop() -> None:
            with contextlib.suppress(Exception):
                player.stop(timeout=0.8)

        threading.Thread(target=_stop, name="jarvis-tts-halt", daemon=True).start()

    def _ensure_pcm_output(self) -> None:
        """Idempotent callback player open (silence until jitter prebuffer lands)."""
        with self._pcm_lock:
            if self._stopped or not getattr(self, "_pcm_allowed", True):
                return
            if self._pcm_player is not None:
                return
            # Player jitter gate matches HTTP onset hold (~90 ms). The first HTTP push
            # is already ≥ that size, so onset does not double-wait; mid-utterance stalls
            # re-enter the same gate instead of dripping silence every callback.
            capture = int(self.PCM_RATE * max(0.0, _PCM_CAPTURE_S))
            player = CallbackPcmPlayer(
                samplerate=self.PCM_RATE,
                channels=1,
                blocksize=PCM_BLOCKSIZE,
                prebuffer_ms=self.PCM_PREBUFFER_MS,
                capacity_ms=PCM_CAPACITY_MS,
                tail_blocks=PCM_TAIL_BLOCKS,
                capture_max_samples=capture,
            )
            player.start()
            self._pcm_player = player
            if _PCM_DIAG:
                self._log_pcm_player_open(player)

    def _log_pcm_player_open(self, player: CallbackPcmPlayer) -> None:
        stats = player.stats()
        device = None
        device_name = "?"
        device_default_sr = None
        latency = None
        with contextlib.suppress(Exception):
            import sounddevice as sd

            stream = getattr(player, "_stream", None)
            device = getattr(stream, "device", None)
            latency = getattr(stream, "latency", None)
            info = sd.query_devices(device)
            device_name = str(info.get("name", "?"))
            device_default_sr = info.get("default_samplerate")
        print(
            f"[jarvis-pcm-diag] stream_open gen={player.generation} "
            f"mode=callback_ring device={device!r} name={device_name!r} "
            f"device_default_sr={device_default_sr} stream_sr={player.samplerate} "
            f"channels={player.channels} dtype=float32 blocksize={player.blocksize} "
            f"latency_s={latency} capacity={stats.capacity} "
            f"prebuffer_samples={player.prebuffer_samples}",
            flush=True,
        )

    def _write_pcm_samples(self, samples: np.ndarray, *, gen: int | None = None) -> None:
        with self._pcm_lock:
            if self._stopped or self._pcm_player is None:
                return
            if gen is not None and gen != getattr(self, "_output_gen", 0):
                return
            if not getattr(self, "_pcm_allowed", True):
                return
            player = self._pcm_player
        # Push outside the lifecycle lock so the callback never waits on it.
        # Ring backpressure may block the TTS executor thread — never the Qt UI thread.
        # A cancel that lands after this check still clears the player; the generation
        # guard above drops writes that lost the race before the push.
        if gen is not None and (
            gen != getattr(self, "_output_gen", 0) or not getattr(self, "_pcm_allowed", True)
        ):
            return
        player.write_float32(samples, timeout=5.0)

    async def _warm(self) -> None:
        if not self.manager.ready:
            return
        # Tiny synthesis discarded — primes CUDA graphs / HTTP path.
        client = await self._client_get()
        body = self._speech_body("Bereit.", "German")
        body["seed"] = 1
        with contextlib.suppress(Exception):
            async with client.stream(
                "POST", "/v1/audio/speech", json=body, headers={"Content-Type": "application/json"}
            ) as resp:
                async for _ in resp.aiter_bytes(chunk_size=3840):
                    break
        self._warmed = True

    def _notify_first_audio(self, request_id: int | None) -> None:
        with self._request_lock:
            if self._first_audio_emitted:
                return
            self._first_audio_emitted = True
        if self.on_first_audio:
            self.on_first_audio(request_id)

    async def _idle_when_finished(self, request_id: int | None) -> None:
        """Debounce late fragments, then mark_end once for the whole response and drain.

        Fragment completion must NOT call mark_end. Only after the idle hold confirms
        no further SentenceStreamer clauses are coming do we signal response EOF.

        While SpeechChunkGrouper.holding (first fragment spoken, flush not yet called),
        do not mark_end — buffered remainder has not been enqueued yet.
        """
        # Wait out hybrid_rest buffering. Soft-flush when the ring is nearly empty
        # or the soft deadline fires so a slow LLM cannot leave audible silence /
        # stuck SPEAKING for up to the 120 s safety cap.
        ring_flush_s = float(os.getenv("JARVIS_TTS_CHUNK_RING_FLUSH_S", "0.35"))
        hold_open_deadline = time.perf_counter() + 120.0
        while self._chunk_grouper.holding and time.perf_counter() < hold_open_deadline:
            if self._pending != 0:
                return
            soft = False
            if self._chunk_grouper.buffered > 0:
                if self._chunk_grouper.soft_deadline_due:
                    soft = True
                elif ring_flush_s > 0:
                    with self._pcm_lock:
                        player = self._pcm_player
                    if player is not None and player.queued_seconds <= ring_flush_s:
                        soft = True
            if soft:
                if _PCM_DIAG:
                    print(
                        f"[jarvis-pcm-diag] chunk_soft_flush buffered={self._chunk_grouper.buffered} "
                        f"chars={self._chunk_grouper.buffered_chars} "
                        f"deadline={self._chunk_grouper.soft_deadline_due} "
                        f"request_id={request_id}",
                        flush=True,
                    )
                self._emit_chunk_buffer(eos=False)
                if self._pending != 0:
                    return
            await asyncio.sleep(0.02)
        if self._chunk_grouper.holding:
            # Safety: force emit whatever is buffered, then end the hold.
            if _PCM_DIAG:
                print(
                    f"[jarvis-pcm-diag] chunk_hold_timeout buffered={self._chunk_grouper.buffered} "
                    f"request_id={request_id}",
                    flush=True,
                )
            self._emit_chunk_buffer(eos=True)
            if self._pending != 0:
                return

        # Hold first — keep the ring/session open so a late fragment can enqueue
        # without crossing an EOF/reprime boundary.
        hold_s = max(0.0, _IDLE_HOLD_MS / 1000.0)
        hold_deadline = time.perf_counter() + hold_s
        while self._pending == 0 and time.perf_counter() < hold_deadline:
            if self._chunk_grouper.holding:
                # Soft flush / more text re-armed hold; restart idle wait
                # (returning alone would leave no waiter while pending==0).
                self._idle_task = asyncio.create_task(
                    self._idle_when_finished(request_id)
                )
                return
            await asyncio.sleep(0.02)
        if self._pending != 0:
            if _PCM_DIAG:
                print(
                    f"[jarvis-pcm-diag] idle_hold_aborted pending={self._pending} "
                    f"request_id={request_id}",
                    flush=True,
                )
            return

        player: CallbackPcmPlayer | None
        with self._pcm_lock:
            player = self._pcm_player
        if player is not None:
            player.mark_end()
            deadline = time.perf_counter() + 60.0
            while self._pending == 0 and not player.is_drained():
                if time.perf_counter() >= deadline:
                    break
                await asyncio.sleep(0.02)
        else:
            while (remaining := self._play_until - self._loop.time()) > 0:
                await asyncio.sleep(min(0.05, remaining))
            await asyncio.sleep(0.05)
        if self._pending != 0:
            return
        # Close the output stream so continuous Core can reopen the mic cleanly.
        await self._stop_pcm_player()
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
            self._idle_task = None
        kept: list[_Slot] = []
        while not self._slots.empty():
            slot = self._slots.get_nowait()
            if should_cancel(slot):
                slot.cancel.set()
                if slot.task:
                    slot.task.cancel()
                self._pending = max(0, self._pending - 1)
            else:
                kept.append(slot)
        for slot in kept:
            self._slots.put_nowait(slot)
        # Match Edge: only tear down PCM when cancelling the playing slot.
        # Unconditional kill let late cancel(old) / cancel_except(keep) null a newer
        # response's player (silent write no-ops) — MF1 from concurrency audit.
        current = self._current
        if current is not None:
            if should_cancel(current):
                current.cancel.set()
                await self._kill_player()
        else:
            # Idle/drain gap: no current slot, but ring may still hold prior audio.
            await self._kill_player()
        if self._pending == 0:
            self._emit("TTS_IDLE", None)

    async def _kill_player(self) -> None:
        lock = self._kill_lock
        if lock is None:
            await self._kill_player_unlocked()
            return
        async with lock:
            await self._kill_player_unlocked()

    async def _kill_player_unlocked(self) -> None:
        self._play_until = 0.0
        await self._stop_pcm_player()

    async def _stop_pcm_player(self) -> None:
        """Detach, clear queued PCM, and stop PortAudio off the event-loop thread."""
        with self._pcm_lock:
            player, self._pcm_player = self._pcm_player, None
        if player is None:
            self._level(0.0)
            return
        stats = player.stats()
        if _PCM_DIAG:
            print(
                f"[jarvis-pcm-diag] stream_close gen={player.generation} "
                f"pushed={stats.samples_pushed} played={stats.samples_played} "
                f"silent={stats.samples_silent} app_underruns={stats.app_underruns} "
                f"active_underrun_frames={stats.active_underrun_frames} "
                f"rebuffers={stats.rebuffer_count} "
                f"pa_underflows={stats.pa_underflows} pa_status={stats.pa_status_flags} "
                f"max_occupancy={stats.max_occupancy} presented={int(stats.presented)}",
                flush=True,
            )
            if _PCM_CAPTURE_S > 0:
                self._persist_pcm_capture(player)

        def _stop() -> None:
            player.stop(timeout=1.5)

        await self._loop.run_in_executor(None, _stop)
        self._level(0.0)

    def _persist_pcm_capture(self, player: CallbackPcmPlayer) -> None:
        """Write callback-output capture off the audio thread (diag only)."""
        with contextlib.suppress(Exception):
            import wave
            from pathlib import Path

            audio = player.capture_copy()
            if audio.size == 0:
                return
            out_dir = Path(
                os.getenv("XDG_STATE_HOME", str(Path.home() / ".local" / "state"))
            ) / "jarvis"
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"pcm_capture_gen{player.generation}.wav"
            pcm = np.clip(audio, -1.0, 1.0)
            i16 = (pcm * 32767.0).astype(np.int16)
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(self.PCM_RATE)
                w.writeframes(i16.tobytes())
            print(f"[jarvis-pcm-diag] capture_wav={path} samples={audio.size}", flush=True)

    async def _shutdown_async(self) -> None:
        await self._drop_slots(lambda _slot: True)
        idle = self._idle_task
        if idle is not None and not idle.done():
            idle.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await idle
        self._idle_task = None
        task = self._player_task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._player_task = None
        if self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.aclose()
            self._client = None

    def _emit(self, status: str, request_id: int | None = None) -> None:
        if self.on_status:
            try:
                self.on_status(status, request_id)
            except TypeError:
                self.on_status(status)

    def _level(self, level: float) -> None:
        if self.on_level:
            self.on_level(level)

    def _timing(self, event: str, **payload: Any) -> None:
        if not self.on_timing:
            return
        with contextlib.suppress(Exception):
            self.on_timing(event, request_id=self._active_request, **payload)


class JarvisTTS:
    """Primary Qwen TTS with Edge fallback. Same activate/speak/cancel/stop/warm API.

    Backend is pinned once per `activate(request_id)` for the whole response.
    Mid-response Qwen failures abort that response; the next activate may fall back.
    """

    def __init__(
        self,
        *,
        manager: QwenTTSServerManager,
        on_status: Callable[..., None] | None = None,
        on_level: Callable[[float], None] | None = None,
        on_first_audio: Callable[[int | None], None] | None = None,
        on_timing: Callable[..., None] | None = None,
        prefer_qwen: bool | None = None,
    ) -> None:
        from tts_service import EdgeTTSService

        if prefer_qwen is None:
            backend = os_getenv_backend()
            prefer_qwen = backend in ("qwen", "auto")
        self.manager = manager
        self.prefer_qwen = prefer_qwen
        self._on_first_audio = on_first_audio
        self.edge = EdgeTTSService(
            on_status=on_status,
            on_level=on_level,
            on_first_audio=self._forward_first_audio,
            on_timing=on_timing,
        )
        self.qwen = QwenTTSService(
            manager,
            on_status=on_status,
            on_level=on_level,
            on_first_audio=self._forward_first_audio,
            on_timing=on_timing,
        )
        self.qwen.on_response_failed = self._on_qwen_response_failed
        self._backend: str = "edge"  # preferred between responses (use_qwen/use_edge)
        self._pinned_request_id: int | None = None
        self._pinned_backend: str | None = None
        self._pinned_reason: str = ""
        self._response_audio_started = False
        self._response_aborted = False
        self.qwen.set_enabled(False)

    @property
    def backend(self) -> str:
        """Preferred backend between responses (`use_qwen` / `use_edge`)."""
        return self._backend

    @property
    def pinned_backend(self) -> str | None:
        return self._pinned_backend

    def use_qwen(self) -> None:
        if not self.prefer_qwen:
            return
        self.qwen.set_enabled(True)
        self._backend = "qwen"

    def use_edge(self) -> None:
        self.qwen.set_enabled(False)
        self._backend = "edge"

    def _active(self) -> Any:
        """Service for warm()/idle paths — respects preference, not a mid-response pin."""
        if self._backend == "qwen" and self.qwen.enabled:
            return self.qwen
        return self.edge

    def _select_backend(self) -> tuple[Any, str, str]:
        """Choose backend once at activate. Explicit Edge fallback when Qwen unavailable."""
        if self._backend != "qwen":
            return self.edge, "edge", "backend=edge"
        if not self.prefer_qwen:
            return self.edge, "edge", "prefer_qwen=false"
        if self.qwen.enabled:
            return self.qwen, "qwen", "qwen_ready"
        if not bool(getattr(self.qwen, "_enabled", False)):
            return self.edge, "edge", "activate_fallback qwen_disabled"
        if bool(getattr(self.qwen, "_stopped", False)):
            return self.edge, "edge", "activate_fallback qwen_stopped"
        if not self.manager.ready:
            process = getattr(self.manager, "_process", None)
            alive = process is not None and process.poll() is None
            return (
                self.edge,
                "edge",
                f"activate_fallback manager.ready=false owned={self.manager.owned} alive={alive}",
            )
        return self.edge, "edge", "activate_fallback qwen_not_enabled"

    def _forward_first_audio(self, request_id: int | None) -> None:
        if request_id is None or request_id == self._pinned_request_id:
            self._response_audio_started = True
        if self._on_first_audio:
            self._on_first_audio(request_id)

    def _on_qwen_response_failed(self, request_id: int | None, exc: BaseException) -> None:
        if self._pinned_backend != "qwen":
            return
        if request_id is not None and request_id != self._pinned_request_id:
            return
        self._response_aborted = True
        stage = "after_audio" if self._response_audio_started else "before_audio"
        print(
            f"[jarvis-tts] response aborted backend=qwen stage={stage} "
            f"request_id={request_id} error={exc}; "
            "no mid-response Edge fallback — next activate may select Edge",
            flush=True,
        )

    def activate(self, request_id: int) -> None:
        service, backend, reason = self._select_backend()
        self._pinned_request_id = request_id
        self._pinned_backend = backend
        self._pinned_reason = reason
        self._response_audio_started = False
        self._response_aborted = False
        # Drop any leftover audio on the unused backend so a prior pin cannot bleed.
        other = self.edge if backend == "qwen" else self.qwen
        with contextlib.suppress(Exception):
            other.cancel()
        print(
            f"[jarvis-tts] activate pin backend={backend} reason={reason} request_id={request_id}",
            flush=True,
        )
        service.activate(request_id)

    def speak(self, text: str, request_id: int | None = None) -> bool:
        if self._response_aborted:
            if request_id is None or request_id == self._pinned_request_id:
                print(
                    f"[jarvis-tts] utter skipped aborted request_id={request_id}",
                    flush=True,
                )
                return False
        if (
            request_id is not None
            and self._pinned_request_id is not None
            and request_id != self._pinned_request_id
        ):
            return False
        backend = self._pinned_backend
        reason = self._pinned_reason or "unpinned"
        if backend is None:
            # activate() was skipped — pin now so the whole response stays consistent.
            service, backend, reason = self._select_backend()
            rid = request_id if request_id is not None else 0
            self._pinned_request_id = rid
            self._pinned_backend = backend
            self._pinned_reason = reason
            self._response_audio_started = False
            self._response_aborted = False
            print(
                f"[jarvis-tts] speak-time pin backend={backend} reason={reason} "
                f"request_id={rid}",
                flush=True,
            )
            service.activate(rid)
            if request_id is None:
                request_id = rid
        service = self.qwen if backend == "qwen" else self.edge
        preview = " ".join((text or "").strip().split())[:80]
        ok = service.speak(text, request_id)
        if backend == "qwen":
            lang = self.qwen.pinned_language or "German"
            cfg = self.qwen.config
            mode = getattr(cfg, "mode", "voice_design")
            voice = getattr(cfg, "voice_name", "-") if getattr(cfg, "uses_clone_voice", False) else "-"
            instruct_len = 0 if getattr(cfg, "uses_clone_voice", False) else len(getattr(cfg, "instruct", "") or "")
            print(
                f"[jarvis-tts] utter backend=qwen pinned reason={reason} "
                f"request_id={request_id} mode={mode} voice={voice} lang={lang} "
                f"seed=42 instruct_len={instruct_len} chars={len((text or '').strip())} "
                f"ok={ok} text={preview!r}",
                flush=True,
            )
        else:
            voice = getattr(service, "voice", "?")
            print(
                f"[jarvis-tts] utter backend=edge pinned reason={reason} "
                f"request_id={request_id} voice={voice} "
                f"chars={len((text or '').strip())} ok={ok} text={preview!r}",
                flush=True,
            )
        return ok

    def flush_speech_chunks(self) -> bool:
        """Flush Qwen hybrid_rest buffer after SentenceStreamer.flush(). Edge: no-op."""
        if self._pinned_backend == "qwen" or (
            self._pinned_backend is None and self._backend == "qwen"
        ):
            return self.qwen.flush_speech_chunks()
        return False

    def cancel(self, request_id: int | None = None, *, wait: bool = True) -> None:
        # Cancel both so a mid-fallback race cannot leave audio playing.
        if request_id is None or request_id == self._pinned_request_id:
            self._response_aborted = True
        self.qwen.cancel(request_id, wait=wait)
        self.edge.cancel(request_id, wait=wait)

    def stop(self) -> None:
        self.qwen.stop()
        self.edge.stop()

    def warm(self) -> None:
        self._active().warm()


def os_getenv_backend() -> str:
    import os

    value = (os.getenv("JARVIS_TTS_BACKEND", "qwen") or "qwen").strip().lower()
    if value in ("qwen", "edge", "auto"):
        return value
    return "qwen"

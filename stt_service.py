"""Voice activity detection and faster-whisper transcription for Jarvis."""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from tts_service import silence_stdio

DEFAULT_STT_MODEL = "large-v3-turbo"
DEFAULT_STT_DEVICE = "cpu"  # Keep the GPU free for Fast/Big GGUF; override with JARVIS_STT_DEVICE=cuda.
# Trailing silence before end-of-utterance. 0.48 was too aggressive for German mid-sentence
# pauses (logs: speech_detect_to_eos ≈ 490–790 ms with truncated transcripts).
DEFAULT_STT_SILENCE = 0.90
# Start speculative Whisper this many seconds into trailing silence (must stay < silence).
DEFAULT_STT_SPECULATIVE = 0.35


def resolve_stt_device(value: str | None = None) -> str:
    """Return 'cpu' or 'cuda'. Empty CUDA_VISIBLE_DEVICES forces CPU."""
    raw = (value if value is not None else os.getenv("JARVIS_STT_DEVICE", DEFAULT_STT_DEVICE)).strip().lower()
    if os.environ.get("CUDA_VISIBLE_DEVICES", "0") == "":
        return "cpu"
    if raw in {"cuda", "gpu"}:
        return "cuda"
    return "cpu"


def resolve_stt_compute_type(device: str, value: str | None = None) -> str:
    raw = (value if value is not None else os.getenv("JARVIS_STT_COMPUTE_TYPE", "")).strip().lower()
    if raw:
        return raw
    return "float16" if device == "cuda" else "int8"


def resolve_stt_cpu_threads(value: str | None = None) -> int:
    """faster-whisper CPU thread count. Default 8; override with JARVIS_STT_CPU_THREADS."""
    raw = (value if value is not None else os.getenv("JARVIS_STT_CPU_THREADS", "8")).strip()
    try:
        threads = int(raw)
    except ValueError:
        threads = 8
    return max(1, threads)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


class VoiceActivitySTT:
    """Push-to-talk recorder with RMS end-of-speech detection + optional barge-in monitor.

    Critical: PortAudio callbacks must never contend with stream.stop()/close().
    Stopping the InputStream while holding the same lock the callback takes deadlocks
    the audio thread and freezes the Qt UI when stop() is called from a Core click.
    """

    def __init__(
        self,
        *,
        on_transcript: Callable[[str], None],
        on_status: Callable[[str], None] | None = None,
        on_level: Callable[[float], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        on_done: Callable[[], None] | None = None,
        on_speech_start: Callable[[], None] | None = None,
        on_speech_end: Callable[[], None] | None = None,
        on_barge_in: Callable[[], None] | None = None,
        on_partial: Callable[[str], None] | None = None,
        sample_rate: int = 16000,
        silence_seconds: float | None = None,
        energy_threshold: float | None = None,
        min_voice_seconds: float | None = None,
        max_record_seconds: float = 20.0,
        device: str | None = None,
        compute_type: str | None = None,
        model_name: str | None = None,
    ) -> None:
        self.on_transcript = on_transcript
        self.on_status = on_status
        self.on_level = on_level
        self.on_error = on_error
        self.on_done = on_done
        self.on_speech_start = on_speech_start
        self.on_speech_end = on_speech_end
        self.on_barge_in = on_barge_in
        # UI / latency only — never starts the LLM.
        self.on_partial = on_partial
        self.sample_rate = sample_rate
        self.silence_seconds = (
            silence_seconds
            if silence_seconds is not None
            else _env_float("JARVIS_STT_SILENCE", DEFAULT_STT_SILENCE)
        )
        self.energy_threshold = (
            energy_threshold if energy_threshold is not None else _env_float("JARVIS_STT_ENERGY", 0.011)
        )
        self.min_voice_seconds = (
            min_voice_seconds if min_voice_seconds is not None else _env_float("JARVIS_STT_MIN_VOICE", 0.22)
        )
        self.max_record_seconds = max_record_seconds
        self.no_speech_timeout = _env_float("JARVIS_STT_NO_SPEECH_TIMEOUT", 8.0)
        # Start a final-candidate Whisper job once silence begins, before full EOS.
        # Must stay strictly below silence_seconds so speculative never ends the turn.
        self.speculative_silence = _env_float("JARVIS_STT_SPECULATIVE", DEFAULT_STT_SPECULATIVE)
        self.speculative_silence = min(
            self.speculative_silence,
            max(0.05, self.silence_seconds * 0.55),
        )
        # Rolling partials: off by default — they starve speculative/final on the single Whisper slot.
        self.partial_interval = _env_float("JARVIS_STT_PARTIAL_INTERVAL", 1.15)
        self.partials_enabled = os.getenv("JARVIS_STT_PARTIALS", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.device = resolve_stt_device(device)
        self.compute_type = resolve_stt_compute_type(self.device, compute_type)
        self.cpu_threads = resolve_stt_cpu_threads()
        self.model_name = (model_name or os.getenv("JARVIS_STT_MODEL", DEFAULT_STT_MODEL)).strip() or DEFAULT_STT_MODEL
        self.model: Any | None = None
        self.stream: Any | None = None
        self.frames: list[np.ndarray] = []
        self.started_at = 0.0
        self.last_voice_at = 0.0
        self.voice_started = False
        self.running = False
        self.mode = "idle"  # idle | listen | barge | duplex
        self._duplex_barge = False
        self.stop_listen = False
        self._record_limit = self.max_record_seconds
        self.lock = threading.RLock()
        self._model_lock = threading.Lock()
        self._speech_notified = False
        self._worker: threading.Thread | None = None
        self._session = 0  # bumped on start/stop to drop cancelled transcriptions
        self.barge_energy_scale = _env_float("JARVIS_STT_BARGE_ENERGY_SCALE", 3.2)
        self.barge_min_voice = _env_float("JARVIS_STT_BARGE_MIN_VOICE", 0.28)
        self.barge_arm_delay = _env_float("JARVIS_STT_BARGE_ARM_DELAY", 0.22)
        self._whisper_lock = threading.Lock()
        self._whisper_busy = False
        self._spec_text: str | None = None
        self._spec_session = -1
        self._spec_started = False
        self._partial_due_at = 0.0
        self._last_finalize_source: str | None = None
        self._last_finalize_meta: dict[str, Any] = {}
        self._last_busy_wait_ms = 0.0
        self._last_whisper_job_ms = 0.0
        self._vad_peak_rms = 0.0
        self._vad_voiced_blocks = 0
        # Speculative Whisper snapshots the buffer at silence onset. Later quiet
        # speech must not reuse that shorter transcript.
        self._spec_sample_count = -1
        self._spec_last_voice_at = 0.0
        # After speech starts, keep the turn open for quieter syllables that sit
        # below the onset threshold but above the measured room floor.
        self.continuation_threshold = max(0.0035, float(self.energy_threshold) * 0.55)

    def preload(self) -> None:
        threading.Thread(target=self._load_model, name="jarvis-stt-preload", daemon=True).start()

    def start(self, *, stop_listen: bool = False) -> None:
        """Start a full listen → end-of-speech → transcribe cycle."""
        # Bound the join so a stuck prior Whisper job cannot freeze Core forever.
        self.stop(join=True, join_timeout=1.5)
        with self.lock:
            self._session += 1
            session = self._session
            self.mode = "listen"
            self.stop_listen = bool(stop_listen)
            self._record_limit = 3.5 if self.stop_listen else self.max_record_seconds
            self.frames = []
            self.started_at = time.monotonic()
            self.last_voice_at = self.started_at
            self.voice_started = False
            self._speech_notified = False
            self._spec_text = None
            self._spec_session = -1
            self._spec_started = False
            self._partial_due_at = 0.0
            self._last_finalize_source = None
            self._last_finalize_meta = {}
            self._last_busy_wait_ms = 0.0
            self._last_whisper_job_ms = 0.0
            self._vad_peak_rms = 0.0
            self._vad_voiced_blocks = 0
            self._spec_sample_count = -1
            self._spec_last_voice_at = 0.0
            self.running = True
        worker = threading.Thread(
            target=self._record, name="jarvis-vad-stt", args=(session,), daemon=True
        )
        self._worker = worker
        worker.start()

    def start_barge_in(self) -> None:
        """Monitor mic during playback; fire on_barge_in on sustained user speech (echo-gated)."""
        if not self.on_barge_in:
            return
        with self.lock:
            if self.running and self.mode == "barge":
                return
        self.stop()
        with self.lock:
            self._session += 1
            session = self._session
            self.mode = "barge"
            self.frames = []
            self.started_at = time.monotonic()
            self.last_voice_at = self.started_at
            self.voice_started = False
            self._speech_notified = False
            self.running = True
        worker = threading.Thread(
            target=self._barge_monitor, name="jarvis-vad-barge", args=(session,), daemon=True
        )
        self._worker = worker
        worker.start()

    def start_duplex(self) -> None:
        """Keep the mic open during thinking and speech, cancel on near-end talk, then transcribe."""
        with self.lock:
            if self.running and self.mode == "duplex":
                return
        self.stop(join=True, join_timeout=1.5)
        with self.lock:
            self._session += 1
            session = self._session
            self.mode = "duplex"
            self.stop_listen = False
            self._duplex_barge = False
            self._record_limit = self.max_record_seconds
            self.frames = []
            self.started_at = time.monotonic()
            self.last_voice_at = self.started_at
            self.voice_started = False
            self._speech_notified = False
            self._spec_text = None
            self._spec_session = -1
            self._spec_started = False
            self.running = True
        worker = threading.Thread(
            target=self._duplex, name="jarvis-vad-duplex", args=(session,), daemon=True
        )
        self._worker = worker
        worker.start()

    def stop(self, *, join: bool = True, join_timeout: float = 8.0) -> None:
        """Request stop, close the PortAudio stream, then optionally join the worker.

        Order matters: invalidate session → detach/stop/close stream (PortAudio waits for
        the current callback) → join the record/barge thread so the next start() cannot
        open a second InputStream while the previous worker still touches audio/native state.

        Use join=False from the Qt UI thread — Whisper finalize can take seconds and would
        freeze the Core click handler. A background join still reaps the worker.
        """
        worker: threading.Thread | None
        with self.lock:
            self.running = False
            self._session += 1  # invalidate in-flight record/transcribe/barge work
            if self.mode != "idle":
                self.mode = "idle"
            worker = self._worker
            self._worker = None
        # IMPORTANT: never call stream.stop()/close() while holding self.lock —
        # the PortAudio callback also takes self.lock.
        self._close_stream()
        if (
            worker is not None
            and worker is not threading.current_thread()
            and worker.is_alive()
        ):
            timeout = max(0.05, float(join_timeout))
            if join:
                worker.join(timeout=timeout)
            else:
                threading.Thread(
                    target=worker.join,
                    kwargs={"timeout": max(timeout, 8.0)},
                    name="jarvis-stt-join",
                    daemon=True,
                ).start()

    def _session_live(self, session: int) -> bool:
        with self.lock:
            return self._session == session

    def _listen_should_stop(self, *, now: float) -> str | None:
        """Decide whether the listen loop should finalize. Pure timing — no Whisper side effects.

        Returns a reason string, or None to keep recording. Trailing silence is measured from
        ``last_voice_at``, which the audio callback resets on every voiced RMS block.
        """
        with self.lock:
            started = self.started_at
            last_voice = self.last_voice_at
            voiced = self.voice_started
        elapsed = now - started
        silent_for = now - last_voice
        if voiced and silent_for >= self.silence_seconds:
            return "trailing_silence"
        if not voiced and elapsed >= self.no_speech_timeout:
            return "no_speech_timeout"
        limit = getattr(self, "_record_limit", self.max_record_seconds)
        if elapsed >= limit:
            return "max_record"
        return None

    def _record(self, session: int) -> None:
        try:
            import sounddevice as sd

            if not self._session_live(session):
                return
            self._status("VOICE PIPELINE // LISTENING")
            stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=512,
                callback=self._audio_callback,
            )
            with self.lock:
                if self._session != session:
                    stream.close()
                    return
                self.stream = stream
            stream.start()
            stop_reason: str | None = None
            while self._is_running() and self._session_live(session):
                now = time.monotonic()
                with self.lock:
                    last_voice = self.last_voice_at
                    voiced = self.voice_started
                silent_for = now - last_voice
                stop_reason = self._listen_should_stop(now=now)
                if stop_reason:
                    break
                if voiced:
                    # Speculative owns the Whisper slot near EOS. Partials are opt-in only
                    # (JARVIS_STT_PARTIALS=1) — default off so they cannot starve finalize.
                    # Neither speculative nor partial may call on_transcript / start an LLM turn.
                    if silent_for < self.speculative_silence:
                        self._invalidate_speculative()
                        if (
                            self.partials_enabled
                            and self.on_partial
                            and silent_for < self.speculative_silence * 0.5
                            and now >= self._partial_due_at
                        ):
                            if self._start_partial(session):
                                self._partial_due_at = now + self.partial_interval
                    elif silent_for >= self.speculative_silence:
                        self._ensure_speculative(session)
                time.sleep(0.012)
            if not self._session_live(session):
                return
            voiced_end = False
            with self.lock:
                voiced_end = self.voice_started
                silent_ms = max(0.0, (time.monotonic() - self.last_voice_at) * 1000.0)
            if stop_reason:
                print(
                    f"[jarvis-stt] eos reason={stop_reason} "
                    f"silence_s={self.silence_seconds:.2f} silent_for_ms={silent_ms:.0f} "
                    f"speculative_s={self.speculative_silence:.2f} voiced={voiced_end}",
                    flush=True,
                )
            if voiced_end and self.on_speech_end:
                with contextlib.suppress(Exception):
                    self.on_speech_end()
            self._close_stream()
            if not self._session_live(session):
                return
            transcript = self._finalize_transcript(session)
            if not self._session_live(session):
                return
            if transcript:
                self.on_transcript(transcript)
            elif voiced_end:
                # User spoke, but Whisper returned nothing usable — not ordinary silence.
                self._status("VOICE PIPELINE // UNCLEAR SPEECH")
            else:
                self._status("VOICE PIPELINE // NO SPEECH")
        except Exception as error:
            if self.on_error and self._session_live(session):
                with contextlib.suppress(Exception):
                    self.on_error(str(error))
        finally:
            with self.lock:
                if self._session == session:
                    self.running = False
                    if self.mode in {"listen", "duplex"}:
                        self.mode = "idle"
            self._close_stream()
            if self.on_done and self._session_live(session):
                with contextlib.suppress(Exception):
                    self.on_done()

    def _duplex(self, session: int) -> None:
        """Monitor the mic with echo cancellation until the user finishes an utterance."""
        canceller = None
        vad = None
        try:
            import sounddevice as sd

            from playback_reference import pull_playback
            from voice_aec import EchoCanceller, SpeechVad, looks_like_echo, near_end_speech, rms

            if not self._session_live(session):
                return
            canceller = EchoCanceller()
            vad = SpeechVad()
            self._status("VOICE PIPELINE // DUPLEX")
            pending: list[np.ndarray] = []
            pending_lock = threading.Lock()

            def _callback(data: np.ndarray, *_args: Any) -> None:
                try:
                    frame = np.array(data, dtype=np.float32, copy=True).reshape(-1)
                    with pending_lock:
                        pending.append(frame)
                except Exception:
                    return

            stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=320,
                callback=_callback,
            )
            with self.lock:
                if self._session != session:
                    stream.close()
                    return
                self.stream = stream
            stream.start()
            preroll: list[np.ndarray] = []
            cleaned_preroll: list[np.ndarray] = []
            cleaned_frames: list[np.ndarray] = []
            voiced_samples = 0
            hold = np.zeros(0, dtype=np.float32)
            floor = max(0.006, self.energy_threshold * 0.55)
            need = max(1, int(self.sample_rate * 0.16))
            playback_started = 0.0
            while self._is_running() and self._session_live(session):
                with pending_lock:
                    chunk = pending
                    pending = []
                if chunk:
                    hold = np.concatenate((hold, *chunk))
                progressed = False
                while hold.size >= 320:
                    mic = hold[:320]
                    hold = hold[320:]
                    progressed = True
                    far = pull_playback(mic.size, self.sample_rate, delay_ms=canceller.delay_ms)
                    cleaned, _flag = canceller.process(mic, far)
                    if cleaned.size == 0:
                        continue
                    heard = vad.voiced(cleaned)
                    far_level = rms(far)
                    now_gate = time.monotonic()
                    if far_level >= 0.01:
                        if playback_started <= 0.0:
                            playback_started = now_gate
                    elif playback_started and now_gate - playback_started > 0.2 and far_level < 0.004:
                        playback_started = 0.0
                    # Speex needs a short adaptation window. Early residual echo is louder
                    # than the cancelled residue, but still quieter than the user's voice.
                    decision_floor = floor
                    if far_level >= 0.01:
                        decision_floor = 0.040 if (now_gate - playback_started) < 0.70 else 0.020
                    speech = near_end_speech(cleaned, far, webrtc_voice=heard, floor=decision_floor)
                    now = time.monotonic()
                    if self.on_level:
                        level = min(1.0, rms(cleaned) / max(floor * 6.0, 0.0001))
                        with contextlib.suppress(Exception):
                            self.on_level(level)
                    with self.lock:
                        if self._session != session or not self.running:
                            break
                        barged = self._duplex_barge
                    if not barged:
                        preroll.append(mic.copy())
                        preroll = preroll[-18:]
                        cleaned_preroll.append(cleaned.copy())
                        cleaned_preroll = cleaned_preroll[-18:]
                        if speech:
                            voiced_samples += cleaned.size
                        else:
                            voiced_samples = max(0, voiced_samples - cleaned.size)
                        if voiced_samples >= need:
                            with self.lock:
                                self._duplex_barge = True
                                self.voice_started = True
                                self.last_voice_at = now
                                self.started_at = now
                                self.frames = list(preroll)
                            cleaned_frames = [frame.copy() for frame in cleaned_preroll] or [cleaned.copy()]
                            print("[jarvis-stt] barge near-end speech", flush=True)
                            if self.on_barge_in:
                                with contextlib.suppress(Exception):
                                    self.on_barge_in()
                            if self.on_speech_start:
                                with contextlib.suppress(Exception):
                                    self.on_speech_start()
                        continue
                    cleaned_frames.append(cleaned.copy())
                    with self.lock:
                        self.frames.append(mic.copy())
                        # Near-end speech, or a quieter continuation that is not playback echo.
                        continued = (
                            self.voice_started
                            and rms(cleaned) >= self.continuation_threshold
                            and not (far_level >= 0.01 and looks_like_echo(cleaned, far))
                        )
                        if speech or continued:
                            self.last_voice_at = now
                    if now - self.last_voice_at >= self.silence_seconds:
                        break
                    if now - self.started_at >= self.max_record_seconds:
                        break
                with self.lock:
                    barged = self._duplex_barge
                    last_voice = self.last_voice_at
                    started = self.started_at
                if barged and (
                    time.monotonic() - last_voice >= self.silence_seconds
                    or time.monotonic() - started >= self.max_record_seconds
                ):
                    break
                if not progressed:
                    time.sleep(0.01)
            if not self._session_live(session):
                return
            with self.lock:
                barged = self._duplex_barge
                voiced_end = self.voice_started
            self._close_stream()
            if not self.duplex_should_publish(barged=barged, voiced=voiced_end):
                return
            if self.on_speech_end:
                with contextlib.suppress(Exception):
                    self.on_speech_end()
            transcript = self._transcribe_frames(cleaned_frames or list(self.frames), status=True)
            if not transcript:
                transcript = self._transcribe_frames(list(self.frames), status=False)
            if not self._session_live(session):
                return
            if transcript:
                self.on_transcript(transcript)
            else:
                self._status("VOICE PIPELINE // UNCLEAR SPEECH")
        except Exception as error:
            if self.on_error and self._session_live(session):
                with contextlib.suppress(Exception):
                    self.on_error(str(error))
        finally:
            if canceller is not None:
                with contextlib.suppress(Exception):
                    canceller.close()
            if vad is not None:
                with contextlib.suppress(Exception):
                    vad.close()
            with self.lock:
                if self._session == session:
                    self.running = False
                    if self.mode == "duplex":
                        self.mode = "idle"
            self._close_stream()
            if self.on_done and self._session_live(session):
                with contextlib.suppress(Exception):
                    self.on_done()

    def _barge_monitor(self, session: int) -> None:
        triggered = False
        try:
            import sounddevice as sd

            if not self._session_live(session):
                return
            threshold = self.energy_threshold * self.barge_energy_scale
            stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=512,
                callback=lambda data, *_: self._barge_callback(data, threshold),
            )
            with self.lock:
                if self._session != session:
                    stream.close()
                    return
                self.stream = stream
            stream.start()
            while self._is_running() and self._session_live(session):
                with self.lock:
                    triggered = self.voice_started
                if triggered:
                    break
                time.sleep(0.012)
            if triggered and self._session_live(session) and self.on_barge_in:
                with contextlib.suppress(Exception):
                    self.on_barge_in()
        except Exception as error:
            if self.on_error and self._session_live(session):
                with contextlib.suppress(Exception):
                    self.on_error(str(error))
        finally:
            with self.lock:
                if self._session == session:
                    self.running = False
                    if self.mode == "barge":
                        self.mode = "idle"
            self._close_stream()

    def _barge_callback(self, data: np.ndarray, threshold: float) -> None:
        try:
            frame = np.array(data, dtype=np.float32, copy=True)
            rms = float(np.sqrt(np.mean(np.square(frame)))) if frame.size else 0.0
            level = min(1.0, rms / max(threshold * 2.0, 0.0001))
            if self.on_level:
                with contextlib.suppress(Exception):
                    self.on_level(level)
            with self.lock:
                if not self.running or self.mode != "barge":
                    return
                now = time.monotonic()
                if now - self.started_at < self.barge_arm_delay:
                    return
                if rms >= threshold:
                    self.frames.append(frame)
                    voiced = sum(block.shape[0] for block in self.frames) / float(self.sample_rate)
                    if voiced >= self.barge_min_voice:
                        self.voice_started = True
                        self.running = False
                else:
                    self.frames = []
        except Exception:
            # Never raise out of a PortAudio callback.
            return

    def _audio_callback(self, data: np.ndarray, *_: Any) -> None:
        try:
            frame = np.array(data, dtype=np.float32, copy=True)
            rms = float(np.sqrt(np.mean(np.square(frame)))) if frame.size else 0.0
            level = min(1.0, rms / max(self.energy_threshold * 4.0, 0.0001))
            if self.on_level:
                with contextlib.suppress(Exception):
                    self.on_level(level)
            callback = None
            with self.lock:
                if not self.running or self.mode != "listen":
                    return
                self.frames.append(frame)
                if rms > self._vad_peak_rms:
                    self._vad_peak_rms = rms
                now = time.monotonic()
                onset = self.energy_threshold * (1.6 if self.stop_listen else 1.0)
                # Onset stays at the measured threshold. After speech has started,
                # quieter syllables still refresh the silence clock.
                threshold = onset
                if self.voice_started and not self.stop_listen:
                    threshold = min(onset, self.continuation_threshold)
                if rms >= threshold:
                    self._vad_voiced_blocks += 1
                    self.last_voice_at = now
                    if now - self.started_at >= self.min_voice_seconds:
                        self.voice_started = True
                        if not self._speech_notified:
                            self._speech_notified = True
                            callback = self.on_speech_start
            if callback:
                with contextlib.suppress(Exception):
                    callback()
        except Exception:
            return

    @staticmethod
    def duplex_should_publish(*, barged: bool, voiced: bool) -> bool:
        """Duplex playback must not publish a transcript unless the user barged in."""
        return bool(barged and voiced)

    def _frame_sample_count(self) -> int:
        return int(sum(int(frame.size) for frame in self.frames))

    def _speculative_still_current(self) -> bool:
        """False when audio after the speculative snapshot still contains speech."""
        if self._spec_sample_count < 0:
            return True
        if self.last_voice_at > self._spec_last_voice_at + 1e-4:
            return False
        seen = 0
        threshold = self.continuation_threshold
        for frame in self.frames:
            flat = np.asarray(frame, dtype=np.float32).reshape(-1)
            start = 0
            if seen + flat.size <= self._spec_sample_count:
                seen += flat.size
                continue
            if seen < self._spec_sample_count:
                start = self._spec_sample_count - seen
            tail = flat[start:]
            if tail.size and float(np.sqrt(np.mean(np.square(tail)))) >= threshold:
                return False
            seen += flat.size
        return True

    def _finalize_transcript(self, session: int) -> str:
        """Reuse in-flight speculative Whisper when possible; otherwise one exclusive final pass."""
        speculative = self._take_speculative(session, wait_s=3.0)
        if speculative and self._speculative_still_current():
            self._last_finalize_source = "speculative"
            self._publish_finalize_meta(source="speculative", job_ms=self._last_whisper_job_ms)
            return speculative
        if speculative:
            # Snapshot missed later speech. Drop it and transcribe the full buffer.
            self._invalidate_speculative()
        # Clear sticky source from a prior turn so a real final pass cannot report "speculative".
        self._last_finalize_source = None
        text = self._transcribe()
        source = self._last_finalize_source if self._last_finalize_source == "speculative" else "final"
        self._last_finalize_source = source
        self._publish_finalize_meta(source=source, job_ms=self._last_whisper_job_ms)
        return text

    def _publish_finalize_meta(self, *, source: str, job_ms: float) -> None:
        self._last_finalize_meta = {
            "finalize_source": source,
            "cpu_threads": self.cpu_threads,
            "whisper_busy_wait_ms": round(self._last_busy_wait_ms, 1),
            "whisper_job_ms": round(job_ms, 1),
        }
        self._status(
            "VOICE PIPELINE // FINALIZE "
            f"source={source} busy_wait_ms={self._last_finalize_meta['whisper_busy_wait_ms']} "
            f"job_ms={self._last_finalize_meta['whisper_job_ms']} threads={self.cpu_threads}"
        )

    def _invalidate_speculative(self) -> None:
        with self.lock:
            self._spec_text = None
            self._spec_started = False
            self._spec_session = -1
            self._spec_sample_count = -1
            self._spec_last_voice_at = 0.0

    def _ensure_speculative(self, session: int) -> None:
        """Kick off one Whisper job on the current buffer once silence begins (before full EOS)."""
        with self.lock:
            if self._spec_started or self._session != session:
                return
            frames = list(self.frames)
            sample_count = int(sum(int(frame.size) for frame in frames))
            last_voice = self.last_voice_at
        if not frames:
            return
        if not self._start_whisper_job(session, frames, kind="speculative"):
            return
        with self.lock:
            self._spec_started = True
            self._spec_session = session
            self._spec_sample_count = sample_count
            self._spec_last_voice_at = last_voice

    def _take_speculative(self, session: int, *, wait_s: float) -> str | None:
        """Wait for an in-flight speculative job; return non-empty text or None."""
        with self.lock:
            started = self._spec_started and self._spec_session == session
        if not started:
            self._last_busy_wait_ms = 0.0
            return None
        deadline = time.monotonic() + max(0.0, wait_s)
        busy_wait_ms = 0.0
        while time.monotonic() < deadline:
            with self.lock:
                if self._session != session:
                    self._last_busy_wait_ms = busy_wait_ms
                    return None
                if self._spec_session == session and self._spec_text is not None:
                    self._last_busy_wait_ms = busy_wait_ms
                    text = self._spec_text.strip()
                    self._spec_text = None
                    self._spec_started = False
                    self._spec_session = -1
                    return text or None
            tick = time.monotonic()
            time.sleep(0.02)
            with self._whisper_lock:
                if self._whisper_busy:
                    busy_wait_ms += (time.monotonic() - tick) * 1000.0
        with self.lock:
            self._last_busy_wait_ms = busy_wait_ms
            if self._spec_session == session and self._spec_text is not None:
                text = self._spec_text.strip()
                self._spec_text = None
                self._spec_started = False
                self._spec_session = -1
                return text or None
        return None

    def _start_partial(self, session: int) -> bool:
        """Rolling UI partial during speech. Never feeds the LLM. Opt-in only."""
        if not self.partials_enabled or not self.on_partial:
            return False
        with self.lock:
            if self._session != session or not self.voice_started:
                return False
            frames = list(self.frames)
        if not frames:
            return False
        # Keep partial windows short to limit CPU: last ~4s of audio.
        max_samples = int(self.sample_rate * 4.0)
        audio = np.concatenate(frames).reshape(-1).astype(np.float32)
        if audio.size > max_samples:
            audio = audio[-max_samples:]
        return self._start_whisper_job(session, [audio], kind="partial")

    def _acquire_whisper_slot(self) -> float:
        """Block until this thread owns the single Whisper slot. Returns busy-wait ms."""
        wait_t0 = time.monotonic()
        while True:
            with self._whisper_lock:
                if not self._whisper_busy:
                    self._whisper_busy = True
                    return (time.monotonic() - wait_t0) * 1000.0
            time.sleep(0.02)

    def _release_whisper_slot(self) -> None:
        with self._whisper_lock:
            self._whisper_busy = False

    def _start_whisper_job(self, session: int, frames: list[np.ndarray], *, kind: str) -> bool:
        with self._whisper_lock:
            if self._whisper_busy:
                return False
            self._whisper_busy = True

        def run() -> None:
            try:
                job_t0 = time.monotonic()
                text = self._transcribe_frames(frames, status=(kind == "speculative"))
                self._last_whisper_job_ms = (time.monotonic() - job_t0) * 1000.0
                if not self._session_live(session):
                    return
                if kind == "speculative":
                    with self.lock:
                        if self._session == session and self._spec_session == session:
                            self._spec_text = text
                elif kind == "partial" and text and self.on_partial:
                    with contextlib.suppress(Exception):
                        self.on_partial(text)
            finally:
                self._release_whisper_slot()

        threading.Thread(target=run, name=f"jarvis-whisper-{kind}", daemon=True).start()
        return True

    def _transcribe(self) -> str:
        """Exclusive final Whisper pass — never overlaps speculative/partial jobs."""
        with self.lock:
            frames = list(self.frames)
            # Speculative may have finished while we decided to run final — reuse it.
            if (
                self._spec_session == self._session
                and self._spec_text
                and self._speculative_still_current()
            ):
                text = self._spec_text.strip()
                if text:
                    self._last_finalize_source = "speculative"
                    return text
        busy_wait = self._acquire_whisper_slot()
        self._last_busy_wait_ms = max(self._last_busy_wait_ms, busy_wait)
        try:
            # Re-check after acquiring: speculative may have completed during the wait.
            with self.lock:
                if (
                    self._spec_session == self._session
                    and self._spec_text
                    and self._speculative_still_current()
                ):
                    text = self._spec_text.strip()
                    if text:
                        self._last_finalize_source = "speculative"
                        return text
                frames = list(self.frames)
            job_t0 = time.monotonic()
            text = self._transcribe_frames(frames, status=True)
            self._last_whisper_job_ms = (time.monotonic() - job_t0) * 1000.0
            return text
        finally:
            self._release_whisper_slot()

    def _transcribe_frames(self, frames: list[np.ndarray], *, status: bool) -> str:
        if not frames:
            return ""
        if status:
            self._status("VOICE PIPELINE // TRANSCRIBING")
        audio = np.concatenate(frames).reshape(-1).astype(np.float32)
        audio = self._trim_silence(audio)
        if audio.size < int(self.sample_rate * 0.12):
            return ""
        self._load_model()
        assert self.model is not None
        # RMS end-of-speech + _trim_silence already gate speech. Silero vad_filter=True
        # on top often drops real short/quiet German utterances → empty "NO SPEECH"
        # after the app VAD already detected voice (measured: live clip empty with
        # vad_filter=True, transcribed with False).
        with silence_stdio():
            segments, _ = self.model.transcribe(
                audio,
                language="de",
                vad_filter=False,
                beam_size=1,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                without_timestamps=True,
            )
        return " ".join(segment.text.strip() for segment in segments).strip()

    def _trim_silence(self, audio: np.ndarray) -> np.ndarray:
        """Drop long leading/trailing quiet so whisper sees speech sooner."""
        if audio.size == 0:
            return audio
        frame = max(1, int(self.sample_rate * 0.02))
        # Continuation keeps quiet endings in the utterance. Trim must not drop them.
        threshold = min(self.energy_threshold * 0.65, self.continuation_threshold)
        energies = []
        for index in range(0, audio.size, frame):
            block = audio[index : index + frame]
            energies.append(float(np.sqrt(np.mean(np.square(block)))) if block.size else 0.0)
        if not energies:
            return audio
        start = 0
        while start < len(energies) and energies[start] < threshold:
            start += 1
        end = len(energies) - 1
        while end > start and energies[end] < threshold:
            end -= 1
        start = max(0, start - 2)
        end = min(len(energies) - 1, end + 2)
        return audio[start * frame : (end + 1) * frame]

    def _load_model(self) -> None:
        with self._model_lock:
            if self.model is not None:
                return
            from faster_whisper import WhisperModel

            device = self.device
            compute_type = self.compute_type
            self.cpu_threads = resolve_stt_cpu_threads()
            cpu_threads = self.cpu_threads
            self._status(
                f"VOICE PIPELINE // LOADING STT ({device}/{compute_type}, threads={cpu_threads})"
            )
            with silence_stdio():
                if device == "cuda":
                    try:
                        self.model = WhisperModel(
                            self.model_name,
                            device="cuda",
                            compute_type=compute_type,
                            cpu_threads=cpu_threads,
                        )
                        return
                    except Exception as error:
                        self._status(f"VOICE PIPELINE // CUDA STT FAILED, CPU FALLBACK: {error}")
                        device = "cpu"
                        compute_type = resolve_stt_compute_type("cpu")
                        self.device = device
                        self.compute_type = compute_type
                self.model = WhisperModel(
                    self.model_name,
                    device="cpu",
                    compute_type=compute_type,
                    cpu_threads=cpu_threads,
                )

    def _close_stream(self) -> None:
        """Detach and stop the InputStream without holding the callback lock."""
        with self.lock:
            stream, self.stream = self.stream, None
        if stream is None:
            return
        with contextlib.suppress(Exception):
            stream.stop()
        with contextlib.suppress(Exception):
            stream.close()

    def _is_running(self) -> bool:
        with self.lock:
            return self.running

    def _status(self, status: str) -> None:
        if self.on_status:
            with contextlib.suppress(Exception):
                self.on_status(status)

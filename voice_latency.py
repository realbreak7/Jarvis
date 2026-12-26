"""Structured monotonic latency tracing for the voice pipeline.

Logs JSON lines to stdout (and optional file) — never invents timings.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _now() -> float:
    return time.perf_counter()


@dataclass
class VoiceTurnTrace:
    """One push-to-talk / barge-in utterance through audible response."""

    turn_id: int
    cold: bool = False
    marks: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def mark(self, name: str, *, at: float | None = None, replace: bool = False) -> None:
        if replace or name not in self.marks:
            self.marks[name] = at if at is not None else _now()

    def delta_ms(self, start: str, end: str) -> float | None:
        if start not in self.marks or end not in self.marks:
            return None
        return round((self.marks[end] - self.marks[start]) * 1000.0, 1)

    def summary(self) -> dict[str, Any]:
        stages = {
            "mic_to_speech_detect_ms": self.delta_ms("mic_open", "speech_detect"),
            "speech_detect_to_eos_ms": self.delta_ms("speech_detect", "end_of_speech"),
            "speech_to_first_partial_ms": self.delta_ms("speech_detect", "first_partial_transcript"),
            "eos_to_transcript_ms": self.delta_ms("end_of_speech", "transcript_final"),
            "transcript_to_first_llm_ms": self.delta_ms("transcript_final", "first_llm_token"),
            "client_to_first_reasoning_ms": self.delta_ms("client_request_start", "first_reasoning_token"),
            "first_reasoning_to_last_reasoning_ms": self.delta_ms(
                "first_reasoning_token", "last_reasoning_token"
            ),
            "first_reasoning_to_first_content_ms": self.delta_ms(
                "first_reasoning_token", "first_content_token"
            ),
            "client_to_first_content_ms": self.delta_ms("client_request_start", "first_content_token"),
            "first_llm_to_first_tts_chunk_ms": self.delta_ms("first_llm_token", "first_tts_enqueue"),
            "first_content_to_first_tts_ms": self.delta_ms("first_content_token", "first_tts_enqueue"),
            "first_tts_to_first_audio_ms": self.delta_ms("first_tts_enqueue", "first_audio_write"),
            "first_audio_to_playback_ms": self.delta_ms("first_audio_write", "playback_start"),
            "eos_to_audible_ms": self.delta_ms("end_of_speech", "playback_start"),
            # Edge TTS sub-stages (first utterance of the turn).
            "edge_wss_connect_ms": self.delta_ms("edge_wss_start", "edge_wss_end"),
            "edge_wss_to_first_mp3_ms": self.delta_ms("edge_wss_end", "edge_first_mp3"),
            "first_tts_to_edge_wss_ms": self.delta_ms("first_tts_enqueue", "edge_wss_start"),
            "first_tts_to_first_mp3_ms": self.delta_ms("first_tts_enqueue", "edge_first_mp3"),
            "first_mp3_to_first_pcm_ms": self.delta_ms("edge_first_mp3", "edge_first_pcm"),
            "first_pcm_to_audible_ms": self.delta_ms("edge_first_pcm", "first_audio_write"),
            "interrupt_ms": self.delta_ms("interrupt_request", "interrupt_done"),
        }
        return {
            "turn_id": self.turn_id,
            "cold": self.cold,
            "stages_ms": {k: v for k, v in stages.items() if v is not None},
            "meta": self.meta,
        }


class VoiceLatencyLog:
    """Thread-safe turn tracer with structured stdout + optional JSONL file."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._current: VoiceTurnTrace | None = None
        self._history: list[dict[str, Any]] = []
        path = os.getenv("JARVIS_VOICE_LATENCY_LOG", "").strip()
        self._path = Path(path).expanduser() if path else Path.home() / ".local" / "state" / "jarvis" / "voice_latency.jsonl"

    def begin_turn(self, *, cold: bool = False, **meta: Any) -> VoiceTurnTrace:
        with self._lock:
            self._seq += 1
            trace = VoiceTurnTrace(turn_id=self._seq, cold=cold, meta=dict(meta))
            self._current = trace
            return trace

    def current(self) -> VoiceTurnTrace | None:
        with self._lock:
            return self._current

    def mark(self, name: str, **meta: Any) -> None:
        with self._lock:
            if not self._current:
                return
            replace = bool(meta.pop("replace", False))
            at = meta.pop("at", None)
            self._current.mark(name, at=at if isinstance(at, (int, float)) else None, replace=replace)
            if meta:
                self._current.meta.update(meta)

    def update_meta(self, **meta: Any) -> None:
        """Attach metadata without creating a new stage mark."""
        with self._lock:
            if not self._current or not meta:
                return
            self._current.meta.update(meta)

    def finish(self, **meta: Any) -> dict[str, Any] | None:
        with self._lock:
            if not self._current:
                return None
            if meta:
                self._current.meta.update(meta)
            summary = self._current.summary()
            self._history.append(summary)
            self._current = None
        self._write(summary)
        print(f"[jarvis-voice-latency] {json.dumps(summary, ensure_ascii=False)}", flush=True)
        return summary

    def interrupt(self) -> None:
        self.mark("interrupt_request")

    def interrupt_done(self) -> None:
        self.mark("interrupt_done")

    def percentiles(self, stage: str) -> dict[str, float] | None:
        with self._lock:
            values = [
                row["stages_ms"][stage]
                for row in self._history
                if stage in row.get("stages_ms", {})
            ]
        if not values:
            return None
        values.sort()
        def pct(p: float) -> float:
            if len(values) == 1:
                return values[0]
            idx = min(len(values) - 1, max(0, int(round((p / 100.0) * (len(values) - 1)))))
            return values[idx]
        return {"n": float(len(values)), "p50": pct(50), "p95": pct(95), "min": values[0], "max": values[-1]}

    def _write(self, summary: dict[str, Any]) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(summary, ensure_ascii=False) + "\n")
        except OSError:
            pass

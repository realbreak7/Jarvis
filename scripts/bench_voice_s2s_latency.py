#!/usr/bin/env python3
"""Full speech-to-speech latency: mic → VAD → Whisper → LLM (voice budget) → Killian.

Uses one shared monotonic clock per turn. Missing marks stay null — never substituted
with zeros or estimates.

Modes:
  --live        Capture from the default mic (speak a short German phrase).
  --synthetic   Whisper on a WAV from a virtual EOS (not full S2S).
  --play        Play Killian through the local device.

Writes /tmp/jarvis-ttft-profile/voice_s2s_latency.json
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
import threading
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stt_service import VoiceActivitySTT  # noqa: E402
from tts_service import EdgeTTSService, SentenceStreamer  # noqa: E402

SYSTEM = (
    "Du bist JARVIS. Antworte ausschließlich auf Deutsch, präzise und direkt. "
    "Antworte gesprochen und sofort: höchstens zwei kurze Sätze, "
    "kein Markdown, keine Listen, keine Emojis, keine Vorreden. "
    "Schreibe Zahlen und Abkürzungen aus. "
    "Interne Überlegungen auf das Nötigste begrenzen; schnell zur Antwort kommen."
)


def _pct(vals: list[float | None], p: float) -> float | None:
    s = sorted(v for v in vals if v is not None)
    if not s:
        return None
    return s[int(round((p / 100) * (len(s) - 1)))]


def _delta_ms(marks: dict[str, float], start: str, end: str) -> float | None:
    if start not in marks or end not in marks:
        return None
    return round((marks[end] - marks[start]) * 1000.0, 1)


def _stages_from_marks(marks: dict[str, float]) -> dict[str, float | None]:
    return {
        "mic_to_speech_detect_ms": _delta_ms(marks, "mic_open", "speech_detect"),
        "speech_detect_to_eos_ms": _delta_ms(marks, "speech_detect", "end_of_speech"),
        "mic_capture_ms": _delta_ms(marks, "mic_open", "mic_capture_end"),
        "eos_to_whisper_done_ms": _delta_ms(marks, "end_of_speech", "whisper_done"),
        "eos_to_transcript_ms": _delta_ms(marks, "end_of_speech", "transcript_final"),
        "speech_to_first_partial_ms": _delta_ms(marks, "speech_detect", "first_partial_transcript"),
        "transcript_to_first_llm_ms": _delta_ms(marks, "transcript_final", "first_llm_token"),
        "first_llm_to_first_tts_ms": _delta_ms(marks, "first_llm_token", "first_tts_enqueue"),
        "first_tts_to_first_audio_ms": _delta_ms(marks, "first_tts_enqueue", "first_audio_write"),
        "first_audio_to_playback_ms": _delta_ms(marks, "first_audio_write", "playback_start"),
        "eos_to_audible_ms": _delta_ms(marks, "end_of_speech", "playback_start"),
        "speech_to_speech_ms": _delta_ms(marks, "mic_open", "playback_start"),
        # partial_post_eos = EOS → audible (same as eos_to_audible when all marks present)
        "partial_post_eos_ms": _delta_ms(marks, "end_of_speech", "playback_start"),
    }


def _write_tone_wav(path: Path, *, seconds: float = 1.2) -> Path:
    rate = 16000
    t = np.linspace(0, seconds, int(rate * seconds), endpoint=False)
    audio = (0.08 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return path


def _load_wav_mono16(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
        width = wf.getsampwidth()
        channels = wf.getnchannels()
    if width == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        data = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        data = (data - 128.0) / 128.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, rate


def _preload_stt() -> VoiceActivitySTT:
    stt = VoiceActivitySTT(on_transcript=lambda _t: None, on_status=lambda _s: None)
    stt._load_model()
    return stt


def _live_mic_turn(
    *,
    max_seconds: float = 8.0,
    silence_seconds: float = 0.65,
    preloaded: VoiceActivitySTT | None = None,
    stt: VoiceActivitySTT | None = None,
) -> tuple[dict[str, float], dict[str, Any], VoiceActivitySTT]:
    """Capture one live utterance. Returns (marks, meta, stt). Never invents marks.

    Reuses a persistent VoiceActivitySTT when provided (production-like; avoids per-trial
    PortAudio host churn). Marks stay local to this call.
    """
    marks: dict[str, float] = {}
    meta: dict[str, Any] = {"ok": False, "transcript": "", "status": []}
    done = threading.Event()

    def on_transcript(text: str) -> None:
        marks.setdefault("whisper_done", time.perf_counter())
        marks.setdefault("transcript_final", time.perf_counter())
        meta["transcript"] = text
        meta["ok"] = bool(text.strip())
        done.set()

    def on_status(status: str) -> None:
        meta["status"].append(status)
        # Whisper work begins when TRANSCRIBING is emitted (after mic close).
        if "TRANSCRIBING" in status:
            marks.setdefault("whisper_start", time.perf_counter())
            marks.setdefault("mic_capture_end", marks.get("end_of_speech", time.perf_counter()))

    def on_speech_start() -> None:
        marks.setdefault("speech_detect", time.perf_counter())

    def on_speech_end() -> None:
        marks.setdefault("end_of_speech", time.perf_counter())
        marks.setdefault("mic_capture_end", time.perf_counter())

    def on_partial(text: str) -> None:
        if text.strip():
            marks.setdefault("first_partial_transcript", time.perf_counter())
            meta["partial"] = text

    def on_done() -> None:
        # Fires after transcribe even when Whisper returns empty (NO SPEECH).
        marks.setdefault("whisper_done", time.perf_counter())
        # Only promote whisper_done → transcript_final when we actually have text.
        if meta.get("transcript"):
            marks.setdefault("transcript_final", marks["whisper_done"])
        done.set()

    def on_error(message: str) -> None:
        meta["error"] = message
        marks.setdefault("whisper_done", time.perf_counter())
        done.set()

    if stt is None:
        stt = VoiceActivitySTT(
            on_transcript=on_transcript,
            on_status=on_status,
            on_speech_start=on_speech_start,
            on_speech_end=on_speech_end,
            on_partial=on_partial,
            on_done=on_done,
            on_error=on_error,
            max_record_seconds=max_seconds,
            silence_seconds=silence_seconds,
        )
        if preloaded is not None and preloaded.model is not None:
            stt.model = preloaded.model
        else:
            stt._load_model()
    else:
        stt.on_transcript = on_transcript
        stt.on_status = on_status
        stt.on_speech_start = on_speech_start
        stt.on_speech_end = on_speech_end
        stt.on_partial = on_partial
        stt.on_done = on_done
        stt.on_error = on_error
        stt.max_record_seconds = max_seconds
        stt.silence_seconds = silence_seconds
    stt.no_speech_timeout = max_seconds

    marks["mic_open"] = time.perf_counter()
    stt.start()
    finished = done.wait(timeout=max_seconds + 45)
    stt.stop()  # closes InputStream then joins worker before the next trial
    if not finished:
        meta.setdefault("error", "timeout_waiting_for_stt_done")
    if "end_of_speech" in marks and "mic_capture_end" not in marks:
        marks["mic_capture_end"] = marks["end_of_speech"]
    # Diagnostics only — no raw audio; does not affect transcription.
    partial = (meta.get("partial") or "").strip()
    final = (meta.get("transcript") or "").strip()
    buffer_samples = 0
    with contextlib.suppress(Exception):
        buffer_samples = int(sum(int(getattr(frame, "size", 0) or 0) for frame in (stt.frames or [])))
    capture_ms = None
    if "mic_open" in marks and "mic_capture_end" in marks:
        capture_ms = round((marks["mic_capture_end"] - marks["mic_open"]) * 1000.0, 1)
    meta["stt_diag"] = {
        "finalize_source": getattr(stt, "_last_finalize_source", None),
        "partial": partial or None,
        "final": final or None,
        "partial_final_differ": bool(partial and final and partial != final),
        "capture_ms": capture_ms,
        "vad_peak_rms": round(float(getattr(stt, "_vad_peak_rms", 0.0) or 0.0), 5),
        "vad_voiced_blocks": int(getattr(stt, "_vad_voiced_blocks", 0) or 0),
        "buffer_samples": buffer_samples,
        "buffer_s": round(buffer_samples / float(stt.sample_rate), 3) if stt.sample_rate else None,
        "voice_started": bool(getattr(stt, "voice_started", False)),
    }
    return marks, meta, stt


def _trial_incomplete(
    marks: dict[str, float],
    transcript: str,
    *,
    play: bool,
    tts_meta: dict[str, Any],
) -> bool:
    """Mandatory marks for a valid S2S row. Missing marks ⇒ incomplete (no percentiles)."""
    if not (transcript or "").strip():
        return True
    required = ("speech_detect", "end_of_speech", "transcript_final")
    if any(key not in marks for key in required):
        return True
    if play:
        if "playback_start" not in marks or "playback_idle" not in marks or "playback_complete" not in marks:
            return True
        if tts_meta.get("playback_complete") is not True:
            return True
    return False


def _synthetic_turn(wav: Path) -> tuple[dict[str, float], dict[str, Any]]:
    """Replay a spoken WAV with mic/EOS marks spanning the audio duration, then Whisper.

    This is not a live microphone capture. It still measures Whisper→LLM→TTS on real
    speech audio with the same mark names as --live.
    """
    marks: dict[str, float] = {}
    audio, rate = _load_wav_mono16(wav)
    duration_s = float(audio.shape[0]) / float(rate) if audio.size else 0.0
    marks["mic_open"] = time.perf_counter()
    # Treat onset as speech_detect shortly after mic open (WAV already trimmed speech).
    marks["speech_detect"] = marks["mic_open"] + min(0.05, duration_s * 0.05)
    # Advance wall clock across the utterance so mic_capture_end - mic_open ≈ duration.
    if duration_s > 0:
        time.sleep(duration_s)
    marks["end_of_speech"] = time.perf_counter()
    marks["mic_capture_end"] = marks["end_of_speech"]
    stt = VoiceActivitySTT(on_transcript=lambda _t: None, on_status=lambda _s: None)
    stt._load_model()
    stt.frames = [audio.astype(np.float32)]
    stt.sample_rate = rate
    marks["whisper_start"] = time.perf_counter()
    text = stt._transcribe()
    marks["whisper_done"] = time.perf_counter()
    meta: dict[str, Any] = {
        "ok": bool(text.strip()),
        "transcript": text,
        "mode": "replay_wav",
        "wav": str(wav),
        "audio_duration_s": round(duration_s, 3),
        "note": "Replay WAV: mic/EOS marks span audio duration; not a live mic/VAD capture.",
    }
    if text.strip():
        marks["transcript_final"] = marks["whisper_done"]
    return marks, meta


def _llm_into_marks(prompt: str, marks: dict[str, float], *, budget: int) -> tuple[str, dict[str, Any]]:
    body = {
        "model": "8.9GB",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "stream": True,
        "temperature": 0.35,
        "max_tokens": 384,
        "reasoning_effort": "low",
        "max_thinking_tokens": budget,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8098/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    parts: list[str] = []
    reason = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
        buf = b""
        done = False
        while not done:
            chunk = resp.read(256)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    done = True
                    break
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                delta = (event.get("choices") or [{}])[0].get("delta") or {}
                for key in ("reasoning_content", "reasoning", "thinking", "reasoning_text"):
                    val = delta.get(key) or ""
                    if val:
                        reason += len(val)
                text = delta.get("content") or ""
                if text:
                    if "first_llm_token" not in marks:
                        marks["first_llm_token"] = time.perf_counter()
                    parts.append(text)
    return "".join(parts).strip(), {
        "reasoning_chars": reason,
        "sent_budget": budget,
        "body_has_budget": True,
    }


def _tts_playback_budget_s(text: str) -> float:
    """Upper bound for waiting on full Killian playback (bench only; not a latency mark)."""
    # ~14 German chars/s spoken + Edge/network slack; clamp for short/long replies.
    return max(3.0, min(90.0, (len(text.strip()) / 14.0) + 2.0))


def _tts_into_marks(
    text: str,
    marks: dict[str, float],
    *,
    play: bool,
    tts: EdgeTTSService | None = None,
    shutdown: bool = True,
) -> tuple[dict[str, Any], EdgeTTSService]:
    """Play answer through Killian. Prefer a persistent EdgeTTSService across trials.

    When shutdown=False (multi-trial), wait for natural queue drain (request-scoped
    TTS_IDLE from _idle_when_finished) and leave PCM open. cancel()/stop() must not
    retroactively create playback_idle / playback_complete marks.
    """
    if not play:
        os.environ["JARVIS_TTS_PCM"] = "0"
    started = threading.Event()
    finished = threading.Event()
    rid = int(time.time() * 1000) % 1_000_000
    err: dict[str, str | None] = {"err": None}
    # Once True, ignore further TTS_IDLE (cancel/stop/_drop_slots noise).
    closing = {"v": False}
    end_reason: str | None = None

    def on_status(status: str, request_id=None) -> None:  # noqa: ANN001
        nonlocal end_reason
        if status == "SPEAKING" and (request_id is None or request_id == rid):
            marks.setdefault("playback_start", time.perf_counter())
            started.set()
        elif status == "TTS_IDLE":
            # Natural drain: _idle_when_finished emits TTS_IDLE(rid).
            # activate/_drop_slots emit TTS_IDLE(None); cancel may emit TTS_IDLE(rid) —
            # ignore those once closing or when request_id does not match.
            if closing["v"] or request_id != rid:
                return
            now = time.perf_counter()
            marks.setdefault("playback_idle", now)
            marks.setdefault("playback_complete", now)
            end_reason = "drained"
            finished.set()
        if str(status).startswith("TTS ERROR"):
            err["err"] = status
            end_reason = "error"
            started.set()
            finished.set()

    def on_first_audio(request_id) -> None:  # noqa: ANN001
        marks.setdefault("first_audio_write", time.perf_counter())
        # Actual device playback may follow first write; SPEAKING marks playback_start.
        started.set()

    if tts is None:
        tts = EdgeTTSService(
            on_status=on_status,
            on_level=lambda _level: None,
            on_first_audio=on_first_audio,
        )
        if not play:
            tts._prefer_pcm = False
    else:
        tts.on_status = on_status
        tts.on_level = lambda _level: None
        tts.on_first_audio = on_first_audio
    tts.activate(rid)

    def dispatch(sentence: str) -> None:
        marks.setdefault("first_tts_enqueue", time.perf_counter())
        tts.speak(sentence, rid)

    streamer = SentenceStreamer(dispatch)
    streamer.feed(text)
    streamer.flush()
    ok = started.wait(timeout=45)
    idle_ok = False
    if play and ok:
        idle_ok = finished.wait(timeout=_tts_playback_budget_s(text))
        if not idle_ok and end_reason is None:
            end_reason = "timeout"
    elif play and not ok and end_reason is None:
        end_reason = "timeout"
    # Block cancel/stop from forging playback_idle / playback_complete marks.
    closing["v"] = True
    if shutdown:
        if play and not idle_ok and end_reason is None:
            end_reason = "shutdown"
        elif play and not idle_ok and end_reason == "timeout":
            end_reason = "timeout_then_shutdown"
        tts.cancel(rid)
        tts.stop()
    return (
        {
            "voice": tts.voice,
            "tts_error": err["err"],
            "playback_ok": bool(ok and "playback_start" in marks),
            "playback_complete": bool(idle_ok and "playback_complete" in marks) if play else None,
            "playback_end_reason": end_reason if play else None,
        },
        tts,
    )

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--phrase-wav", type=Path)
    parser.add_argument("--prompt", default="", help="Only used if STT returns empty (trial marked incomplete)")
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--budget", type=int, default=64)
    parser.add_argument("--max-seconds", type=float, default=8.0)
    args = parser.parse_args()
    if not args.live and not args.synthetic:
        args.synthetic = True

    rows: list[dict] = []
    print("preload stt + warmup llm", flush=True)
    preloaded = _preload_stt() if args.live else None
    live_stt: VoiceActivitySTT | None = None
    shared_tts: EdgeTTSService | None = None
    _llm_into_marks("Sag kurz hallo.", {}, budget=args.budget)
    n_trials = max(1, args.repeats)

    try:
        for i in range(n_trials):
            print(f"trial {i} — speak now…" if args.live else f"trial {i} synthetic", flush=True)
            if args.live:
                marks, stt_meta, live_stt = _live_mic_turn(
                    max_seconds=args.max_seconds,
                    preloaded=preloaded,
                    stt=live_stt,
                )
                scope = "full_s2s_live"
            else:
                wav = args.phrase_wav
                if wav is None:
                    wav = Path(tempfile.gettempdir()) / "jarvis-s2s-tone.wav"
                    _write_tone_wav(wav)
                marks, stt_meta = _synthetic_turn(wav)
                scope = "synthetic_whisper_llm_tts"

            transcript = (stt_meta.get("transcript") or "").strip()
            prompt = transcript if transcript else (args.prompt or "")
            answer = ""
            meta: dict[str, Any] = {"sent_budget": args.budget, "body_has_budget": True}
            tts_meta: dict[str, Any] = {"voice": "de-DE-KillianNeural", "playback_complete": None}
            last_trial = i + 1 >= n_trials

            if prompt:
                if "transcript_final" in marks:
                    answer, meta = _llm_into_marks(prompt, marks, budget=args.budget)
                    if answer and "first_llm_token" in marks:
                        tts_meta, shared_tts = _tts_into_marks(
                            answer,
                            marks,
                            play=args.play,
                            tts=shared_tts,
                            shutdown=last_trial,
                        )
                elif args.prompt and not transcript:
                    diag_marks: dict[str, float] = {}
                    answer, meta = _llm_into_marks(args.prompt, diag_marks, budget=args.budget)
                    if answer:
                        tts_meta, shared_tts = _tts_into_marks(
                            answer,
                            diag_marks,
                            play=args.play,
                            tts=shared_tts,
                            shutdown=last_trial,
                        )

            incomplete = _trial_incomplete(marks, transcript, play=args.play, tts_meta=tts_meta)
            stages = _stages_from_marks(marks)
            row = {
                "i": i,
                "cold": i == 0,
                "budget": args.budget,
                "scope": scope,
                "incomplete": incomplete,
                "prompt": prompt or None,
                "answer_preview": (answer or "")[:140] or None,
                "stt": stt_meta,
                "marks_present": sorted(marks.keys()),
                "stages_ms": stages,
                "speech_to_speech_ms": stages["speech_to_speech_ms"],
                "eos_to_audible_ms": stages["eos_to_audible_ms"],
                "partial_post_eos_ms": stages["partial_post_eos_ms"],
                "meta": meta,
                "tts": tts_meta,
            }
            rows.append(row)
            print(
                "trial",
                i,
                "incomplete",
                incomplete,
                "s2s",
                row["speech_to_speech_ms"],
                "eos_audible",
                row["eos_to_audible_ms"],
                "marks",
                ",".join(row["marks_present"]),
                "prompt",
                (prompt or "")[:40],
                "answer",
                (answer or "")[:50],
                flush=True,
            )
    finally:
        if shared_tts is not None and not getattr(shared_tts, "_stopped", True):
            shared_tts.stop()
        if live_stt is not None:
            live_stt.stop()

    complete = [
        r
        for r in rows
        if not r.get("incomplete")
        and r.get("speech_to_speech_ms") is not None
        and (not args.play or r.get("eos_to_audible_ms") is not None)
    ]
    warm_complete = [r for r in complete if not r.get("cold")]
    sample = warm_complete if len(warm_complete) >= 3 else complete
    summary = {
        "n": len(rows),
        "n_complete": len(complete),
        "n_warm_complete": len(warm_complete),
        "percentile_sample": "warm_complete" if sample is warm_complete else "all_complete",
        "voice": (rows[0].get("tts") or {}).get("voice") if rows else None,
        "budget": args.budget,
        "all_sent_budget": all((r.get("meta") or {}).get("sent_budget") == args.budget for r in rows),
        "speech_to_speech_p50_ms": _pct([r.get("speech_to_speech_ms") for r in sample], 50),
        "speech_to_speech_p95_ms": _pct([r.get("speech_to_speech_ms") for r in sample], 95),
        "eos_to_audible_p50_ms": _pct([r.get("eos_to_audible_ms") for r in sample], 50),
        "eos_to_audible_p95_ms": _pct([r.get("eos_to_audible_ms") for r in sample], 95),
        "partial_post_eos_p50_ms": _pct([r.get("partial_post_eos_ms") for r in sample], 50),
        "partial_post_eos_p95_ms": _pct([r.get("partial_post_eos_ms") for r in sample], 95),
        "all_complete_speech_to_speech_p50_ms": _pct([r.get("speech_to_speech_ms") for r in complete], 50),
        "all_complete_eos_to_audible_p50_ms": _pct([r.get("eos_to_audible_ms") for r in complete], 50),
        "note": (
            "speech_to_speech_ms = mic_open→playback_start; "
            "eos_to_audible_ms/partial_post_eos_ms = end_of_speech→playback_start. "
            "Null means a required mark was missing (never zero-filled)."
        ),
    }
    out = {"summary": summary, "rows": rows}
    path = Path("/tmp/jarvis-ttft-profile/voice_s2s_latency.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print("wrote", path, flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())

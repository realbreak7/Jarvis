#!/usr/bin/env python3
"""Controlled A/B: trailing silence 0.90s vs 0.75s — premature EOS + latency impact.

Does not change the production default (still 0.90 in stt_service).
Uses ≥10 German utterance timelines with 300–800 ms mid-sentence pauses.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stt_service import VoiceActivitySTT  # noqa: E402


@dataclass
class UtterancePlan:
    name: str
    # Sequence of (voiced_ms, pause_ms) segments; final pause is trailing silence after speech.
    segments: list[tuple[int, int]]
    # True if the utterance is one continuous turn (should NOT EOS on mid pauses).
    single_turn: bool = True


# Natural German patterns with mid-sentence / thinking pauses (ms).
PLANS: list[UtterancePlan] = [
    UtterancePlan("short_300", [(800, 300), (700, 1200)]),
    UtterancePlan("clause_400", [(900, 400), (1100, 1200)]),
    UtterancePlan("subord_500", [(700, 500), (1400, 1200)]),
    UtterancePlan("think_600", [(1000, 600), (900, 1200)]),
    UtterancePlan("think_700", [(850, 700), (1000, 1200)]),
    UtterancePlan("think_800", [(950, 800), (1100, 1200)]),
    UtterancePlan("double_350_550", [(600, 350), (500, 550), (800, 1200)]),
    UtterancePlan("triple_300_500_700", [(500, 300), (400, 500), (600, 700), (700, 1200)]),
    UtterancePlan("long_clause_450", [(1500, 450), (1600, 1200)]),
    UtterancePlan("list_320_480_640", [(400, 320), (350, 480), (400, 640), (500, 1200)]),
    UtterancePlan("question_550", [(1100, 550), (900, 1200)]),
    UtterancePlan("ok_reicht_short", [(450, 1200)]),  # stop-phrase-like short
]


def _simulate(silence_s: float, plan: UtterancePlan) -> dict:
    """Drive _listen_should_stop with a synthetic voice/silence timeline (no mic)."""
    stt = VoiceActivitySTT(
        on_transcript=lambda _t: None,
        silence_seconds=silence_s,
    )
    stt.voice_started = False
    t = 0.0
    stt.started_at = 0.0
    stt.last_voice_at = 0.0
    eos_events: list[dict] = []
    finalized = False
    trailing_eos_at: float | None = None

    for seg_i, (voiced_ms, pause_ms) in enumerate(plan.segments):
        # Voiced region: keep resetting last_voice_at.
        voiced_end = t + voiced_ms / 1000.0
        stt.voice_started = True
        # Sample every 20 ms during voice.
        while t < voiced_end:
            stt.last_voice_at = t
            reason = stt._listen_should_stop(now=t)
            if reason:
                eos_events.append(
                    {
                        "t_ms": round(t * 1000),
                        "reason": reason,
                        "segment": seg_i,
                        "phase": "voiced",
                        "premature": plan.single_turn and seg_i < len(plan.segments) - 1,
                    }
                )
                finalized = True
                break
            t += 0.02
        if finalized:
            break
        stt.last_voice_at = voiced_end
        t = voiced_end
        # Pause region.
        pause_end = t + pause_ms / 1000.0
        while t < pause_end:
            reason = stt._listen_should_stop(now=t)
            if reason:
                mid = seg_i < len(plan.segments) - 1
                eos_events.append(
                    {
                        "t_ms": round(t * 1000),
                        "reason": reason,
                        "segment": seg_i,
                        "phase": "pause",
                        "pause_ms": pause_ms,
                        "silent_for_ms": round((t - stt.last_voice_at) * 1000),
                        "premature": plan.single_turn and mid,
                    }
                )
                if not mid:
                    trailing_eos_at = t
                finalized = True
                break
            t += 0.01
        if finalized:
            break
        t = pause_end

    premature = [e for e in eos_events if e.get("premature")]
    # Time from last voice activity of a completed turn to EOS.
    if trailing_eos_at is not None:
        wait_ms = (trailing_eos_at - stt.last_voice_at) * 1000.0
    elif eos_events and not premature:
        wait_ms = float(eos_events[-1].get("silent_for_ms") or silence_s * 1000)
    else:
        wait_ms = None

    return {
        "name": plan.name,
        "silence_s": silence_s,
        "eos_count": len(eos_events),
        "premature": len(premature) > 0,
        "premature_events": premature,
        "trailing_silence_wait_ms": None if wait_ms is None else round(wait_ms, 1),
        "eos_events": eos_events,
    }


def _pipeline_eos_to_audible_baseline() -> float | None:
    """Median eos_to_audible from recent jarvis.log (independent of silence threshold)."""
    log = Path.home() / ".local/state/jarvis/jarvis.log"
    if not log.is_file():
        return None
    import re

    vals: list[float] = []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if "eos_to_audible_ms" not in line or "jarvis-voice-latency" not in line:
            continue
        m = re.search(r'"eos_to_audible_ms":\s*([0-9.]+)', line)
        if m:
            vals.append(float(m.group(1)))
    if not vals:
        return None
    # Use last 20 samples as current pipeline baseline.
    return float(median(vals[-20:]))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=str(ROOT / ".cache" / "diag_silence_ab" / "report.json"),
    )
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    thresholds = (0.90, 0.75)
    assert len(PLANS) >= 10

    pipeline_ms = _pipeline_eos_to_audible_baseline()
    by_thr: dict[str, list[dict]] = {}
    for thr in thresholds:
        rows = [_simulate(thr, plan) for plan in PLANS]
        by_thr[f"{thr:.2f}"] = rows

    summary = {}
    for thr, rows in by_thr.items():
        premature_n = sum(1 for r in rows if r["premature"])
        waits = [r["trailing_silence_wait_ms"] for r in rows if r["trailing_silence_wait_ms"] is not None]
        # Perceived: silence wait + pipeline after EOS.
        perceived = None
        if pipeline_ms is not None and waits:
            perceived = {
                "median_last_voice_to_audible_ms": round(median(waits) + pipeline_ms, 1),
                "pipeline_eos_to_audible_median_ms": round(pipeline_ms, 1),
                "median_trailing_wait_ms": round(median(waits), 1),
            }
        summary[thr] = {
            "utterances": len(rows),
            "premature_eos_utterances": premature_n,
            "premature_rate": round(premature_n / len(rows), 3),
            "median_trailing_wait_ms": None if not waits else round(median(waits), 1),
            "mean_trailing_wait_ms": None if not waits else round(mean(waits), 1),
            "perceived_latency": perceived,
            "premature_names": [r["name"] for r in rows if r["premature"]],
        }

    report = {
        "production_default_unchanged": 0.90,
        "compared": list(thresholds),
        "plans": [p.name for p in PLANS],
        "summary": summary,
        "detail": by_thr,
        "notes": [
            "Premature EOS = finalize during a mid-utterance pause (not the final trailing silence).",
            "eos_to_audible pipeline is independent of silence threshold; perceived lag adds trailing wait.",
            "0.75 vs 0.90 delta in trailing wait ≈ 150 ms when both complete cleanly.",
        ],
    }
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "out": str(out)}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

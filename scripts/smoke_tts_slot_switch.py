#!/usr/bin/env python3
"""Host smoke: Fast+Qwen → Big (Qwen stopped / Edge path) → Fast+Qwen.

Never kills foreign processes. Owned Fast llama + Qwen TTS only.
Does not exercise Edge audio playback — verifies arbitration + cleanup.
"""

from __future__ import annotations

import atexit
import asyncio
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llama_manager import LlamaServerManager  # noqa: E402
from qwen_tts_manager import QwenTTSServerManager, nvidia_free_mib  # noqa: E402

llama: LlamaServerManager | None = None
qwen: QwenTTSServerManager | None = None
tts_backend = "edge"


def cleanup() -> None:
    if qwen is not None:
        qwen.shutdown()
    if llama is not None:
        llama.shutdown()


atexit.register(cleanup)


def pcm_ttfa(qwen: QwenTTSServerManager) -> dict:
    """Synthesize a short clip using the active Qwen mode (base_clone or voice_design)."""
    if qwen.config.uses_clone_voice:
        speech = {
            "input": "Guten Abend.",
            "voice": qwen.config.voice_name,
            "language": "German",
            "response_format": "pcm",
            "seed": 42,
        }
    else:
        speech = {
            "input": "Good evening.",
            "instructions": qwen.config.instruct,
            "language": "English",
            "response_format": "pcm",
            "seed": 42,
        }
    body = json.dumps(speech).encode()
    req = urllib.request.Request(
        f"{qwen.config.base_url}/v1/audio/speech",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttfa = None
    total = 0
    with urllib.request.urlopen(req, timeout=120) as resp:
        while True:
            chunk = resp.read(3840)
            if not chunk:
                break
            if ttfa is None:
                ttfa = time.perf_counter() - t0
            total += len(chunk)
    wall = time.perf_counter() - t0
    audio_s = total / (24000 * 2)
    return {
        "ttfa_ms": None if ttfa is None else round(ttfa * 1000, 1),
        "wall_s": round(wall, 3),
        "audio_s": round(audio_s, 3),
        "rtf": round(wall / max(audio_s, 1e-9), 3),
        "pcm_bytes": total,
    }


async def run() -> dict:
    global llama, qwen, tts_backend
    report: dict = {"steps": []}

    def step(name: str, **payload: object) -> None:
        entry = {"step": name, **payload}
        report["steps"].append(entry)
        print(json.dumps(entry), flush=True)

    free0 = nvidia_free_mib()
    step("idle", free_mib=free0)
    if free0 is not None and free0 < 1024:
        raise RuntimeError(f"abort: free VRAM {free0} < 1024")

    llama = LlamaServerManager()
    qwen = QwenTTSServerManager()

    # --- F2 / Fast + Qwen ---
    fast = await llama.ensure_slot("fast")
    step("fast_loaded", slot=fast.get("slot"), owned=fast.get("owned"), model_id=fast.get("model_id"))
    qwen.ensure_running()
    tts_backend = "qwen"
    step("qwen_started", ready=qwen.ready, free_mib=nvidia_free_mib())
    if not qwen.ready:
        raise RuntimeError("Qwen TTS not ready after Fast")
    synth1 = pcm_ttfa(qwen)
    step("qwen_synth_on_fast", **synth1, free_mib=nvidia_free_mib())

    # --- F3 / Big: stop Qwen first (Edge fallback path) ---
    qwen.stop_owned()
    tts_backend = "edge"
    step(
        "qwen_stopped_for_big",
        owned=qwen.owned,
        ready=qwen.ready,
        tts_backend=tts_backend,
        free_mib=nvidia_free_mib(),
    )
    if qwen.owned or qwen.ready:
        raise RuntimeError("Qwen still owned/ready after stop_owned before Big")
    # Edge path: no local server; mark fallback selected.
    step("edge_fallback_selected", tts_backend=tts_backend)

    big = await llama.ensure_slot("big")
    step(
        "big_loaded",
        slot=big.get("slot"),
        owned=big.get("owned"),
        model_id=big.get("model_id"),
        qwen_ready=qwen.ready,
        free_mib=nvidia_free_mib(),
    )
    if qwen.ready:
        raise RuntimeError("Qwen TTS must not run alongside Big")
    if llama.active_slot != "big":
        raise RuntimeError(f"expected big slot, got {llama.active_slot}")

    # --- F2 again: Fast first, then Qwen ---
    fast2 = await llama.ensure_slot("fast")
    step("fast_reloaded", slot=fast2.get("slot"), owned=fast2.get("owned"))
    if llama.active_slot != "fast":
        raise RuntimeError(f"expected fast after switch, got {llama.active_slot}")
    qwen.ensure_running()
    tts_backend = "qwen"
    step("qwen_restarted", ready=qwen.ready, free_mib=nvidia_free_mib())
    if not qwen.ready:
        raise RuntimeError("Qwen TTS not ready after return to Fast")
    synth2 = pcm_ttfa(qwen)
    step("qwen_synth_after_f2", **synth2, free_mib=nvidia_free_mib())

    # --- Cleanup ---
    qwen.shutdown()
    llama.shutdown()
    qwen = None
    llama = None
    time.sleep(1.0)
    step("shutdown", free_mib=nvidia_free_mib(), tts_backend=tts_backend)
    report["ok"] = True
    return report


def main() -> int:
    try:
        report = asyncio.run(run())
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
        cleanup()
        return 1
    print(json.dumps({"ok": True, "steps": len(report["steps"])}), flush=True)
    print("SMOKE_SWITCH_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

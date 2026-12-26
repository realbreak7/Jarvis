#!/usr/bin/env python3
"""Host smoke: Fast + owned Qwen TTS (no Big). Owned-process cleanup only."""

from __future__ import annotations

import atexit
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


def cleanup() -> None:
    if qwen is not None:
        qwen.shutdown()
    if llama is not None:
        llama.shutdown()


atexit.register(cleanup)


def main() -> int:
    global llama, qwen
    free = nvidia_free_mib()
    print(f"free_vram_mib={free}")
    if free is not None and free < 1024:
        print("ABORT: free VRAM < 1 GiB")
        return 2

    llama = LlamaServerManager()
    import asyncio

    async def run() -> dict:
        global qwen
        assert llama is not None
        result = await llama.ensure_slot("fast")
        print("fast", json.dumps({k: result.get(k) for k in ("slot", "model_id", "owned", "verified")}))
        qwen = QwenTTSServerManager()
        qwen_result = await asyncio.to_thread(qwen.ensure_running)
        print("qwen", json.dumps(qwen_result))
        free_after = nvidia_free_mib()
        print(f"free_after_mib={free_after}")
        if free_after is not None and free_after < 1024:
            raise RuntimeError(f"free VRAM {free_after} < 1024 after Fast+TTS")

        if qwen.config.uses_clone_voice:
            speech = {
                "input": "Guten Abend. Ich bin bereit.",
                "voice": qwen.config.voice_name,
                "language": "German",
                "response_format": "pcm",
                "seed": 42,
            }
        else:
            speech = {
                "input": "Good evening. I am ready.",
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
        print(
            json.dumps(
                {
                    "ttfa_ms": None if ttfa is None else round(ttfa * 1000, 1),
                    "wall_s": round(wall, 3),
                    "audio_s": round(audio_s, 3),
                    "rtf": round(wall / max(audio_s, 1e-9), 3),
                    "pcm_bytes": total,
                    "free_final_mib": nvidia_free_mib(),
                }
            )
        )
        return {"ok": True}

    asyncio.run(run())
    cleanup()
    print("SMOKE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

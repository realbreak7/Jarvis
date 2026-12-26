#!/usr/bin/env python3
"""Host check: Fast → Big → Fast via LlamaServerManager; print VRAM. No Jarvis UI."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llama_manager import LlamaServerManager  # noqa: E402


def vram() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        name, total, used, free = [p.strip() for p in out.strip().splitlines()[0].split(",")]
        return {
            "ok": True,
            "name": name,
            "total_mib": float(total),
            "used_mib": float(used),
            "free_mib": float(free),
        }
    except (FileNotFoundError, subprocess.SubprocessError, ValueError, IndexError) as error:
        return {"ok": False, "error": str(error)}


async def main() -> int:
    mgr = LlamaServerManager()
    report: dict = {"steps": [], "vram": {}}
    try:
        report["vram"]["baseline"] = vram()
        print("ensure fast…", flush=True)
        fast = await mgr.ensure_slot("fast")
        report["steps"].append({"slot": "fast", "result": {k: fast.get(k) for k in ("started", "switched", "model_id", "context", "verified")}})
        report["vram"]["after_fast"] = vram()
        print(json.dumps(report["steps"][-1], ensure_ascii=False), flush=True)
        print("vram", report["vram"]["after_fast"], flush=True)

        print("ensure big…", flush=True)
        big = await mgr.ensure_slot("big")
        report["steps"].append({"slot": "big", "result": {k: big.get(k) for k in ("started", "switched", "model_id", "context", "verified")}})
        report["vram"]["after_big"] = vram()
        print(json.dumps(report["steps"][-1], ensure_ascii=False), flush=True)
        print("vram", report["vram"]["after_big"], flush=True)

        print("ensure fast again…", flush=True)
        fast2 = await mgr.ensure_slot("fast")
        report["steps"].append({"slot": "fast", "result": {k: fast2.get(k) for k in ("started", "switched", "model_id", "context", "verified")}})
        report["vram"]["after_fast_again"] = vram()
        print(json.dumps(report["steps"][-1], ensure_ascii=False), flush=True)
        print("vram", report["vram"]["after_fast_again"], flush=True)
        report["ok"] = all(s["result"].get("verified") for s in report["steps"])
    except Exception as error:
        report["ok"] = False
        report["error"] = str(error)
        print(f"FAIL: {error}", flush=True)
        return 1
    finally:
        mgr.shutdown()
        report["vram"]["after_shutdown"] = vram()

    # Workspace path: outer bwrap makes $HOME read-only except project binds.
    out = ROOT / ".cache" / "roadmap_exec" / "audits" / "05_fast_big_switch_verify.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}", flush=True)
    print("SWITCH_OK" if report.get("ok") else "SWITCH_FAIL", flush=True)
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

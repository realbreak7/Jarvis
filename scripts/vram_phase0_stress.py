#!/usr/bin/env python3
"""Phase 0 host stress: 30 consecutive reasoning-on requests with growing history.

Uses the proven baseline (SHARED_LOOP=1, no GLOBAL_KV override) via LamqConfig /
LamqServerManager. Samples nvidia-smi ~every 200 ms. Does not edit .env.

Safety:
- Aborts if port is already occupied (does not kill unrelated processes).
- Starts and stops only a server owned by this script.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import replace as dc_replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lamq_manager import LamqConfig, LamqServerManager

import importlib.util

_helper_path = Path(__file__).with_name("vram_ab_host_runner.py")
_spec = importlib.util.spec_from_file_location("vram_ab_host_runner", _helper_path)
assert _spec and _spec.loader
_helpers = importlib.util.module_from_spec(_spec)
sys.modules["vram_ab_host_runner"] = _helpers
_spec.loader.exec_module(_helpers)
BenchmarkError = _helpers.BenchmarkError
nvidia_query = _helpers.nvidia_query
port_open = _helpers.port_open
require_port_free = _helpers.require_port_free
run_request_with_telemetry = _helpers.run_request_with_telemetry


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--sample-ms", type=int, default=200)
    parser.add_argument("--out-dir", default="docs/benchmarks")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    count = max(30, args.count)
    sample_s = max(0.2, args.sample_ms / 1000.0)

    base = LamqConfig.from_env()
    # Proven baseline from A/B: shared loop on, no global KV quant override.
    cfg = dc_replace(base, cuda_shared_loop_kv=True, cuda_global_kv="")
    require_port_free(cfg)
    _ = nvidia_query()  # fail fast if host telemetry unavailable

    out_dir = Path(args.out_dir) / f"phase0_stress_{now_stamp()}"
    out_dir.mkdir(parents=True, exist_ok=True)

    manager = LamqServerManager(cfg)
    requests: list[dict] = []
    history: list[dict[str, str]] = []
    try:
        ready = asyncio.run(manager.ensure_ready())
        if not ready.get("started") or not ready.get("owned"):
            raise BenchmarkError("Stress runner requires a newly owned server.")

        for i in range(1, count + 1):
            prompt = (
                f"Phase-0 Stress Nr. {i}: Antworte in 2–4 Sätzen auf Deutsch. "
                f"Wiederhole kurz, wie viele vorherige Nutzerfragen du im Kontext siehst "
                f"(geschätzt), und nenne eine stabile Schlussfolgerung."
            )
            messages = [*history, {"role": "user", "content": prompt}]
            req = run_request_with_telemetry(
                base_url=cfg.openai_base,
                model=cfg.model_id,
                messages=messages,
                reasoning_effort=cfg.reasoning_effort,
                max_tokens=cfg.max_tokens,
                temperature=cfg.temperature,
                sample_interval_s=sample_s,
            )
            req["index"] = i
            req["prompt"] = prompt
            requests.append(req)
            content = (req.get("content") or "").strip()
            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": content or "(empty)"})
            print(
                f"req={i}/{count} fail={bool(req.get('error'))} empty={not content} "
                f"ttft={req.get('ttft_s')} wall={req.get('wall_s')} "
                f"peak={req.get('gpu', {}).get('peak_used_mib')} "
                f"min_free={req.get('gpu', {}).get('min_free_mib')}"
            )
            if req.get("error"):
                raise BenchmarkError(f"Request {i} failed: {req['error']}")
    finally:
        manager.shutdown()
        time.sleep(1.2)

    if port_open(cfg.host, cfg.port):
        raise BenchmarkError(f"Server still listening on {cfg.host}:{cfg.port} after shutdown.")

    failures = sum(1 for r in requests if r.get("error"))
    empties = sum(1 for r in requests if not (r.get("content") or "").strip())
    peaks = [r["gpu"]["peak_used_mib"] for r in requests if r.get("gpu")]
    frees = [r["gpu"]["min_free_mib"] for r in requests if r.get("gpu")]
    summary = {
        "config": {
            "model": cfg.model,
            "context": cfg.context,
            "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
            "reasoning_effort": cfg.reasoning_effort,
            "cuda_shared_loop_kv": cfg.cuda_shared_loop_kv,
            "cuda_global_kv": cfg.cuda_global_kv,
        },
        "count": len(requests),
        "failures": failures,
        "empty_completions": empties,
        "peak_used_mib": max(peaks) if peaks else None,
        "min_free_mib": min(frees) if frees else None,
        "pass": failures == 0 and empties == 0 and len(requests) >= 30,
    }
    raw = {"summary": summary, "requests": requests}
    raw_path = out_dir / "raw_results.json"
    summary_path = out_dir / "summary.md"
    raw_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary_path.write_text(
        "\n".join(
            [
                "# Phase 0 stress (reasoning + growing history)",
                "",
                f"Generated: `{datetime.now().isoformat(timespec='seconds')}`",
                "",
                f"- requests: {summary['count']}",
                f"- failures: {summary['failures']}",
                f"- empty completions: {summary['empty_completions']}",
                f"- peak used MiB: {summary['peak_used_mib']}",
                f"- min free MiB: {summary['min_free_mib']}",
                f"- pass: {summary['pass']}",
                "",
                "Baseline locked: SHARED_LOOP=1, GLOBAL_KV unset, context 8192, max_tokens 1024, temp 0.35.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"OK: wrote {raw_path}")
    print(f"OK: wrote {summary_path}")
    print("PASS" if summary["pass"] else "FAIL")
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BenchmarkError as exc:
        print(f"ABORT: {exc}")
        raise SystemExit(2)

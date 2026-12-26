#!/usr/bin/env python3
"""Host-local VRAM A/B benchmark for LookAtMyQuant via Jarvis config.

Runs two variants with identical settings except global KV mode:
  A baseline: no LAMQ_CUDA_GLOBAL_KV override
  B q4_0:     LAMQ_CUDA_GLOBAL_KV=q4_0

Safety:
- Never edits .env.
- Never stops unrelated servers.
- Aborts if target port is already occupied before start.
- Manages only lamq processes spawned and owned by this script.

Outputs:
- Raw JSON with per-request telemetry and content
- CSV rows for easy spreadsheet comparison
- Markdown report with A/B table
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from dataclasses import replace as dc_replace
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lamq_manager import LamqConfig, LamqServerManager


REPEATED_PROMPT = (
    "Erkläre in genau drei knappen Sätzen, warum der Himmel tagsüber blau ist, "
    "ohne Formeln."
)
HISTORY_PROMPTS = [
    "Definiere TTFT in einem Satz.",
    "Nenne zwei Faktoren, die TTFT erhöhen können.",
    "Warum hilft Streaming bei wahrgenommener Geschwindigkeit?",
    "Nenne eine Gefahr bei zu niedrigem max_tokens.",
    "Fasse die vier vorherigen Antworten in zwei Sätzen zusammen.",
]


@dataclass
class VariantSpec:
    name: str
    label: str
    cuda_global_kv: str


class BenchmarkError(RuntimeError):
    pass


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def port_open(host: str, port: int, timeout: float = 0.8) -> bool:
    with socket.socket() as sock:
        sock.settimeout(timeout)
        try:
            sock.connect((host, port))
            return True
        except OSError:
            return False


def nvidia_query() -> dict[str, float]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    ).strip()
    line = out.splitlines()[0].strip()
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 4:
        raise BenchmarkError(f"unexpected nvidia-smi output: {line!r}")
    total, used, free, util = map(float, parts[:4])
    return {
        "ts": time.time(),
        "total_mib": total,
        "used_mib": used,
        "free_mib": free,
        "util_pct": util,
        "accounting_gap_mib": total - used - free,
    }


class GpuSampler:
    def __init__(self, interval_s: float) -> None:
        self.interval_s = interval_s
        self.samples: list[dict[str, float]] = []
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.append(nvidia_query())
            except Exception as exc:  # noqa: BLE001
                self.errors.append(str(exc))
            time.sleep(self.interval_s)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)


def stream_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    reasoning_effort: str,
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "stream": True,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    req = Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer not-needed"},
        method="POST",
    )

    started = time.perf_counter()
    first_token = None
    status = None
    finish = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage = None
    error = None
    try:
        with urlopen(req, timeout=600) as response:
            status = getattr(response, "status", 200)
            buffer = ""
            while True:
                chunk = response.read(512)
                if not chunk:
                    break
                buffer += chunk.decode("utf-8", "replace")
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        ended = time.perf_counter()
                        return _request_result(
                            started,
                            first_token,
                            ended,
                            status,
                            finish,
                            content_parts,
                            reasoning_parts,
                            usage,
                            error,
                        )
                    try:
                        event = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if event.get("usage"):
                        usage = event["usage"]
                    if event.get("error"):
                        raise BenchmarkError(str(event["error"]))
                    for choice in event.get("choices") or []:
                        finish = (choice or {}).get("finish_reason") or finish
                        delta = (choice or {}).get("delta") or {}
                        content = delta.get("content") or ""
                        reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        if content and first_token is None:
                            first_token = time.perf_counter()
                        if content:
                            content_parts.append(content)
                        if reasoning:
                            reasoning_parts.append(reasoning)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        error = f"HTTP {exc.code}: {detail}"
    except Exception as exc:  # noqa: BLE001
        error = str(exc)

    ended = time.perf_counter()
    return _request_result(
        started,
        first_token,
        ended,
        status,
        finish,
        content_parts,
        reasoning_parts,
        usage,
        error,
    )


def _request_result(
    started: float,
    first_token: float | None,
    ended: float,
    status: int | None,
    finish: str | None,
    content_parts: list[str],
    reasoning_parts: list[str],
    usage: dict[str, Any] | None,
    error: str | None,
) -> dict[str, Any]:
    ttft = (first_token or ended) - started
    wall = ended - started
    gen = max(0.0, wall - ttft)
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    completion_tokens = None
    if isinstance(usage, dict):
        completion_tokens = usage.get("completion_tokens")
    if completion_tokens is None:
        completion_tokens = round(len(content) / 4.0, 2)
    tps = (float(completion_tokens) / gen) if gen > 0 else 0.0
    return {
        "http_status": status,
        "ttft_s": round(ttft, 3),
        "wall_s": round(wall, 3),
        "gen_s": round(gen, 3),
        "gen_toks_per_s": round(tps, 3),
        "finish_reason": finish,
        "content_chars": len(content),
        "reasoning_chars": len(reasoning),
        "content": content,
        "reasoning_preview": reasoning[:400],
        "usage": usage,
        "error": error,
    }


def summarize_vram(samples: list[dict[str, float]], fallback: dict[str, float] | None = None) -> dict[str, float | None]:
    if not samples:
        return {
            "idle_used_mib": fallback["used_mib"] if fallback else None,
            "idle_free_mib": fallback["free_mib"] if fallback else None,
            "peak_used_mib": fallback["used_mib"] if fallback else None,
            "min_free_mib": fallback["free_mib"] if fallback else None,
            "after_used_mib": fallback["used_mib"] if fallback else None,
            "after_free_mib": fallback["free_mib"] if fallback else None,
            "peak_util_pct": fallback["util_pct"] if fallback else None,
        }
    return {
        "idle_used_mib": samples[0]["used_mib"],
        "idle_free_mib": samples[0]["free_mib"],
        "peak_used_mib": max(s["used_mib"] for s in samples),
        "min_free_mib": min(s["free_mib"] for s in samples),
        "after_used_mib": samples[-1]["used_mib"],
        "after_free_mib": samples[-1]["free_mib"],
        "peak_util_pct": max(s["util_pct"] for s in samples),
    }


def run_request_with_telemetry(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    reasoning_effort: str,
    max_tokens: int,
    temperature: float,
    sample_interval_s: float,
) -> dict[str, Any]:
    sampler = GpuSampler(sample_interval_s)
    idle = nvidia_query()
    sampler.start()
    result = stream_completion(
        base_url,
        model,
        messages,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    sampler.stop()
    if sampler.errors:
        result["sampler_errors"] = sampler.errors
    result["gpu_samples"] = sampler.samples
    result["gpu"] = summarize_vram(sampler.samples, idle)
    result["gpu_idle"] = idle
    return result


def variant_config(base: LamqConfig, global_kv: str) -> LamqConfig:
    return dc_replace(
        base,
        cuda_shared_loop_kv=True,
        cuda_global_kv=global_kv,
    )


def require_port_free(cfg: LamqConfig) -> None:
    if port_open(cfg.host, cfg.port):
        raise BenchmarkError(
            "Port is already occupied. For safety this benchmark only manages servers it starts itself.\n"
            f"Please close the existing service on {cfg.host}:{cfg.port} (Jarvis/LAMQ) and run again."
        )


def ensure_models_endpoint(base_url: str) -> None:
    with urlopen(f"{base_url.rstrip('/')}/models", timeout=10) as response:
        if getattr(response, "status", 200) != 200:
            raise BenchmarkError("models endpoint did not return HTTP 200")


def run_variant(
    spec: VariantSpec,
    cfg: LamqConfig,
    out_dir: Path,
    *,
    repeated_count: int,
    long_count: int,
    sample_interval_s: float,
) -> dict[str, Any]:
    manager = LamqServerManager(cfg)
    record: dict[str, Any] = {
        "variant": asdict(spec),
        "config": {
            "model": cfg.model,
            "model_id": cfg.model_id,
            "host": cfg.host,
            "port": cfg.port,
            "context": cfg.context,
            "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
            "reasoning_effort": cfg.reasoning_effort,
            "cuda_shared_loop_kv": cfg.cuda_shared_loop_kv,
            "cuda_global_kv": cfg.cuda_global_kv,
            "prefill_chunk": cfg.prefill_chunk,
            "cuda_kv_vram_cells": cfg.cuda_kv_vram_cells,
        },
        "requests": [],
    }

    start_ts = time.time()
    try:
        # If ensure_ready reuses an existing process, this run is unsafe by requirement.
        ready = asyncio.run(manager.ensure_ready())
        if not ready.get("started") or not ready.get("owned"):
            raise BenchmarkError(
                "Server was not newly started and owned by benchmark script. "
                "Aborting to avoid touching unrelated processes."
            )
        ensure_models_endpoint(cfg.openai_base)

        # Repeated independent requests (identical prompt)
        for i in range(1, repeated_count + 1):
            messages = [{"role": "user", "content": REPEATED_PROMPT}]
            req = run_request_with_telemetry(
                base_url=cfg.openai_base,
                model=cfg.model_id,
                messages=messages,
                reasoning_effort=cfg.reasoning_effort,
                max_tokens=cfg.max_tokens,
                temperature=cfg.temperature,
                sample_interval_s=sample_interval_s,
            )
            req["kind"] = "repeated"
            req["index"] = i
            req["prompt"] = REPEATED_PROMPT
            record["requests"].append(req)

        # Growing history requests
        history: list[dict[str, str]] = []
        for i, prompt in enumerate(HISTORY_PROMPTS, start=1):
            messages = [*history, {"role": "user", "content": prompt}]
            req = run_request_with_telemetry(
                base_url=cfg.openai_base,
                model=cfg.model_id,
                messages=messages,
                reasoning_effort=cfg.reasoning_effort,
                max_tokens=cfg.max_tokens,
                temperature=cfg.temperature,
                sample_interval_s=sample_interval_s,
            )
            req["kind"] = "history"
            req["index"] = i
            req["prompt"] = prompt
            record["requests"].append(req)
            # Keep exact assistant content for identical history evolution between variants.
            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": req.get("content", "")})

        # Consecutive normal requests
        for i in range(1, long_count + 1):
            messages = [{"role": "user", "content": f"Antworte in zwei Sätzen: Stabilitätsprobe Nummer {i}."}]
            req = run_request_with_telemetry(
                base_url=cfg.openai_base,
                model=cfg.model_id,
                messages=messages,
                reasoning_effort=cfg.reasoning_effort,
                max_tokens=cfg.max_tokens,
                temperature=cfg.temperature,
                sample_interval_s=sample_interval_s,
            )
            req["kind"] = "consecutive"
            req["index"] = i
            req["prompt"] = messages[0]["content"]
            record["requests"].append(req)

    finally:
        manager.shutdown()
        # Give process a moment to release the socket.
        time.sleep(1.2)

    record["elapsed_s"] = round(time.time() - start_ts, 3)
    record["failures"] = sum(1 for r in record["requests"] if r.get("error"))
    record["empty_completions"] = sum(1 for r in record["requests"] if not (r.get("content") or "").strip())
    return record


def variant_metrics(record: dict[str, Any]) -> dict[str, float | int | None]:
    reqs = record["requests"]
    if not reqs:
        return {}
    ttft = [r["ttft_s"] for r in reqs if r.get("ttft_s") is not None]
    wall = [r["wall_s"] for r in reqs if r.get("wall_s") is not None]
    tps = [r["gen_toks_per_s"] for r in reqs if r.get("gen_toks_per_s") is not None]
    peaks = [r.get("gpu", {}).get("peak_used_mib") for r in reqs if r.get("gpu")]
    mins = [r.get("gpu", {}).get("min_free_mib") for r in reqs if r.get("gpu")]
    idle = reqs[0].get("gpu", {}).get("idle_used_mib")
    return {
        "idle_vram_mib": idle,
        "peak_vram_mib": max(peaks) if peaks else None,
        "min_free_vram_mib": min(mins) if mins else None,
        "avg_ttft_s": round(mean(ttft), 3) if ttft else None,
        "avg_gen_toks_s": round(mean(tps), 3) if tps else None,
        "avg_wall_s": round(mean(wall), 3) if wall else None,
        "failed_requests": int(record.get("failures", 0)),
        "empty_completions": int(record.get("empty_completions", 0)),
    }


def write_csv(records: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "variant",
        "kind",
        "index",
        "http_status",
        "ttft_s",
        "wall_s",
        "gen_s",
        "gen_toks_per_s",
        "peak_used_mib",
        "min_free_mib",
        "after_used_mib",
        "after_free_mib",
        "peak_util_pct",
        "finish_reason",
        "content_chars",
        "reasoning_chars",
        "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            variant = record["variant"]["label"]
            for req in record["requests"]:
                gpu = req.get("gpu") or {}
                writer.writerow(
                    {
                        "variant": variant,
                        "kind": req.get("kind"),
                        "index": req.get("index"),
                        "http_status": req.get("http_status"),
                        "ttft_s": req.get("ttft_s"),
                        "wall_s": req.get("wall_s"),
                        "gen_s": req.get("gen_s"),
                        "gen_toks_per_s": req.get("gen_toks_per_s"),
                        "peak_used_mib": gpu.get("peak_used_mib"),
                        "min_free_mib": gpu.get("min_free_mib"),
                        "after_used_mib": gpu.get("after_used_mib"),
                        "after_free_mib": gpu.get("after_free_mib"),
                        "peak_util_pct": gpu.get("peak_util_pct"),
                        "finish_reason": req.get("finish_reason"),
                        "content_chars": req.get("content_chars"),
                        "reasoning_chars": req.get("reasoning_chars"),
                        "error": req.get("error"),
                    }
                )


def write_report(
    out_path: Path,
    base: dict[str, Any],
    q4: dict[str, Any],
    run_dir: Path,
) -> None:
    a = variant_metrics(base)
    b = variant_metrics(q4)
    lines = [
        "# Host VRAM A/B Benchmark",
        "",
        f"Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        "",
        f"Artifacts: `{run_dir}`",
        "",
        "| Metric | Baseline A | q4_0 B |",
        "|---|---:|---:|",
        f"| Idle VRAM (MiB) | {a.get('idle_vram_mib')} | {b.get('idle_vram_mib')} |",
        f"| Peak VRAM (MiB) | {a.get('peak_vram_mib')} | {b.get('peak_vram_mib')} |",
        f"| Minimum free VRAM (MiB) | {a.get('min_free_vram_mib')} | {b.get('min_free_vram_mib')} |",
        f"| Avg TTFT (s) | {a.get('avg_ttft_s')} | {b.get('avg_ttft_s')} |",
        f"| Avg generation speed (tok/s) | {a.get('avg_gen_toks_s')} | {b.get('avg_gen_toks_s')} |",
        f"| Avg response time (s) | {a.get('avg_wall_s')} | {b.get('avg_wall_s')} |",
        f"| Failed requests | {a.get('failed_requests')} | {b.get('failed_requests')} |",
        f"| Empty completions | {a.get('empty_completions')} | {b.get('empty_completions')} |",
        "",
        "## Decision guide",
        "",
        "- Prefer `q4_0` only if free VRAM headroom improves meaningfully and there is no unacceptable quality/latency regression.",
        "- Inspect per-request content in raw JSON for correctness, completeness, repetition, and incoherence.",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeated-count", type=int, default=5)
    parser.add_argument("--consecutive-count", type=int, default=10)
    parser.add_argument("--sample-ms", type=int, default=200)
    parser.add_argument(
        "--out-dir",
        default="docs/benchmarks",
        help="Base output directory. A timestamped subdir is created inside it.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sample_interval_s = max(0.2, args.sample_ms / 1000.0)

    base_cfg = LamqConfig.from_env()
    require_port_free(base_cfg)

    run_dir = Path(args.out_dir) / f"vram_ab_{now_stamp()}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Ensure telemetry is available before any long run.
    _ = nvidia_query()

    variants = [
        VariantSpec(name="baseline", label="A_baseline", cuda_global_kv=""),
        VariantSpec(name="q4_0", label="B_q4_0", cuda_global_kv="q4_0"),
    ]
    records: list[dict[str, Any]] = []

    for spec in variants:
        cfg = variant_config(base_cfg, spec.cuda_global_kv)
        if port_open(cfg.host, cfg.port):
            raise BenchmarkError(
                f"Port {cfg.host}:{cfg.port} is occupied before variant {spec.label}. "
                "Please close the process and rerun."
            )
        record = run_variant(
            spec,
            cfg,
            run_dir,
            repeated_count=max(5, args.repeated_count),
            long_count=max(10, args.consecutive_count),
            sample_interval_s=sample_interval_s,
        )
        records.append(record)
        # Verify benchmark-owned process is gone before next variant.
        if port_open(cfg.host, cfg.port):
            raise BenchmarkError(
                f"Benchmark process still listening on {cfg.host}:{cfg.port} after {spec.label}. "
                "Aborting to avoid process leaks."
            )

    raw_path = run_dir / "raw_results.json"
    csv_path = run_dir / "requests.csv"
    report_path = run_dir / "comparison.md"
    raw_path.write_text(json.dumps({"variants": records}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv(records, csv_path)
    write_report(report_path, records[0], records[1], run_dir)

    print(f"OK: benchmark completed. Results in {run_dir}")
    print(f"- {raw_path}")
    print(f"- {csv_path}")
    print(f"- {report_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BenchmarkError as exc:
        print(f"ABORT: {exc}")
        raise SystemExit(2)

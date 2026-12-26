#!/usr/bin/env python3
"""Reproducible Jarvis performance audit against a live LookAtMyQuant server.

Levels of evidence (printed in the report):
  - api: HTTP streaming against :8098 (this script)
  - app: in-process ContextBuilder / MemoryService timings (no GPU)
  - host-gpu: nvidia-smi VRAM samples (skipped if NVML unavailable)

Usage (on the GPU host with lamq already serving 8.9GB):

  .venv/bin/python scripts/perf_audit.py
  .venv/bin/python scripts/perf_audit.py --stress 30 --out docs/perf_audit_latest.json

Does not invent metrics. Writes JSON + a short Markdown summary.
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def nvidia_query() -> dict[str, float] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
    except (FileNotFoundError, subprocess.SubprocessError, OSError) as error:
        return {"error": str(error)}  # type: ignore[return-value]
    parts = [p.strip() for p in out.split(",")]
    if len(parts) < 4:
        return None
    return {
        "total_mib": float(parts[0]),
        "used_mib": float(parts[1]),
        "free_mib": float(parts[2]),
        "util_pct": float(parts[3]),
    }


def stream_chat(
    base: str,
    *,
    model: str,
    prompt: str,
    effort: str,
    max_tokens: int,
    temperature: float = 0.35,
    enable_thinking: bool | None = None,
    history: list[dict[str, str]] | None = None,
) -> dict[str, object]:
    messages = list(history or [])
    messages.append({"role": "user", "content": prompt})
    body: dict[str, object] = {
        "model": model,
        "stream": True,
        "temperature": temperature,
        "reasoning_effort": effort,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if enable_thinking is False:
        body["chat_template_kwargs"] = {"enable_thinking": False}
        body["reasoning_effort"] = "none"
    request = urllib.request.Request(
        f"{base.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer not-needed"},
        method="POST",
    )
    started = time.perf_counter()
    first = None
    content_chars = 0
    reasoning_chars = 0
    finish = None
    usage = None
    text: list[str] = []
    with urllib.request.urlopen(request, timeout=600) as response:
        buffer = ""
        while True:
            chunk = response.read(4096)
            if not chunk:
                break
            buffer += chunk.decode("utf-8", "replace")
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    ended = time.perf_counter()
                    return _result(started, ended, first, content_chars, reasoning_chars, finish, usage, text)
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices") or []:
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    reasoning = (
                        delta.get("reasoning_content")
                        or delta.get("reasoning")
                        or ""
                    )
                    if reasoning:
                        reasoning_chars += len(str(reasoning))
                    content = delta.get("content") or ""
                    if content:
                        if first is None:
                            first = time.perf_counter()
                        content_chars += len(content)
                        text.append(str(content))
    ended = time.perf_counter()
    return _result(started, ended, first, content_chars, reasoning_chars, finish, usage, text)


def _result(started, ended, first, content_chars, reasoning_chars, finish, usage, text):
    ttft = (first or ended) - started
    wall = ended - started
    gen = max(wall - ttft, 1e-6)
    est_tokens = content_chars / 4.0
    return {
        "ttft_s": round(ttft, 3),
        "wall_s": round(wall, 3),
        "content_chars": content_chars,
        "reasoning_chars": reasoning_chars,
        "est_gen_tps": round(est_tokens / gen, 2) if content_chars else 0.0,
        "finish": finish,
        "usage": usage or {},
        "preview": "".join(text)[:160],
        "level": "api",
    }


def measure_app_overhead() -> dict[str, object]:
    from context_builder import ContextBuilder, ContextBudget, estimate_messages_tokens
    from memory_service import MemoryService
    from tool_registry import default_registry

    tmp = Path(tempfile.mkdtemp(prefix="jarvis-perf-app-"))
    memory = MemoryService(root=tmp / "vault", data_dir=tmp / "data")
    memory.wait_until_ready(5)
    builder = ContextBuilder(
        memory, ContextBudget(context_limit=8192, reserved_output=1024, safety_margin=256)
    )
    schemas = default_registry(memory).schemas()
    history: list[dict[str, str]] = []
    builds = []
    for n in (0, 50, 100, 200):
        while len(history) < n:
            i = len(history)
            history.append(
                {
                    "role": "user" if i % 2 == 0 else "assistant",
                    "content": f"Nachricht {i}: " + ("lorem " * 40),
                }
            )
        started = time.perf_counter()
        for _ in range(40):
            built = builder.build(
                system="Du bist Jarvis.",
                user_prompt="Status?",
                history=history,
                tools_reserve_tokens=estimate_messages_tokens(
                    [{"role": "system", "content": json.dumps(schemas)}]
                )
                + 64,
            )
        builds.append(
            {
                "history_msgs": n,
                "build_ms_avg": round((time.perf_counter() - started) / 40 * 1000, 3),
                "est_prompt_tokens": built.estimated_tokens,
                "truncated": built.truncated,
            }
        )
    started = time.perf_counter()
    for _ in range(200):
        memory.context_for("Jarvis Inkling", limit=4)
    context_ms = (time.perf_counter() - started) / 200 * 1000
    memory.shutdown()
    return {
        "level": "app",
        "tool_schema_est_tokens": estimate_messages_tokens(
            [{"role": "system", "content": json.dumps(schemas)}]
        ),
        "context_builds": builds,
        "context_for_ms_avg": round(context_ms, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8098/v1")
    parser.add_argument("--model", default="8.9GB")
    parser.add_argument("--stress", type=int, default=10, help="consecutive short chats")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "perf_audit_latest.json")
    parser.add_argument("--skip-api", action="store_true")
    args = parser.parse_args()

    report: dict[str, object] = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base": args.base,
        "model": args.model,
        "nvidia": nvidia_query(),
        "client_rss_mb_start": round(rss_mb(), 2),
        "cases": [],
        "stress": [],
        "app": None,
        "notes": [],
    }

    nvidia = report["nvidia"]
    if isinstance(nvidia, dict) and "error" in nvidia:
        report["notes"].append(  # type: ignore[index]
            f"host-gpu unavailable via nvidia-smi: {nvidia['error']}"
        )

    report["app"] = measure_app_overhead()

    if args.skip_api:
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"wrote": str(args.out), "skip_api": True}, ensure_ascii=False))
        return 0

    try:
        with urllib.request.urlopen(f"{args.base}/models", timeout=5) as response:
            models = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        print(f"API unavailable at {args.base}: {error}", file=sys.stderr)
        report["notes"].append(f"api unavailable: {error}")  # type: ignore[index]
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 2

    report["models"] = [item.get("id") for item in models.get("data", []) if isinstance(item, dict)]
    print("warmup...")
    stream_chat(
        args.base,
        model=args.model,
        prompt="Sag nur OK.",
        effort="low",
        max_tokens=32,
        enable_thinking=False,
    )

    matrix = [
        ("low", "short", "Was ist 2+2? Ein Satz.", 1024),
        ("low", "complex", "Nenne 5 kurze Punkte zu Transformer-Attention.", 1024),
        ("medium", "short", "Was ist 2+2? Ein Satz.", 1536),
        ("medium", "complex", "Nenne 5 kurze Punkte zu Transformer-Attention.", 1536),
        ("high", "short", "Was ist 2+2? Ein Satz.", 2048),
    ]
    for effort, kind, prompt, max_tokens in matrix:
        label = f"{effort}_{kind}"
        print("case", label)
        row = stream_chat(
            args.base,
            model=args.model,
            prompt=prompt,
            effort=effort,
            max_tokens=max_tokens,
        )
        row["case"] = label
        if isinstance(nvidia, dict) and "used_mib" in nvidia:
            row["vram_after"] = nvidia_query()
        report["cases"].append(row)  # type: ignore[index]
        print(json.dumps(row, ensure_ascii=False))

    history: list[dict[str, str]] = []
    print(f"stress n={args.stress}")
    empty_content = 0
    for index in range(args.stress):
        prompt = f"Antworte mit genau einem Wort: Ping{index}"
        # Thinking disabled: isolate consecutive-request stability / TTFT without the
        # known "reasoning fills max_tokens" empty-content mode (product path retries).
        row = stream_chat(
            args.base,
            model=args.model,
            prompt=prompt,
            effort="low",
            max_tokens=64,
            enable_thinking=False,
            history=history[-12:],
        )
        row["case"] = f"stress_{index}"
        if int(row.get("content_chars") or 0) == 0:
            empty_content += 1
        report["stress"].append(row)  # type: ignore[index]
        history.append({"role": "user", "content": prompt})
        history.append({"role": "assistant", "content": str(row.get("preview") or "")})
        if index % 5 == 0:
            print(
                json.dumps(
                    {
                        "i": index,
                        "ttft_s": row["ttft_s"],
                        "wall_s": row["wall_s"],
                        "content_chars": row["content_chars"],
                        "finish": row["finish"],
                    },
                    ensure_ascii=False,
                )
            )
    report["stress_empty_content"] = empty_content

    report["client_rss_mb_end"] = round(rss_mb(), 2)
    report["nvidia_end"] = nvidia_query()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = ROOT / "docs" / "PERFORMANCE_REPORT.md"
    _write_markdown(md, report)
    print(json.dumps({"wrote_json": str(args.out), "wrote_md": str(md)}, ensure_ascii=False))
    return 0


def _write_markdown(path: Path, report: dict[str, object]) -> None:
    cases = report.get("cases") or []
    stress = report.get("stress") or []
    app = report.get("app") or {}
    lines = [
        "# Jarvis Performance Report",
        "",
        f"Generated: `{report.get('created')}`",
        "",
        "## Verification levels",
        "",
        "- **api**: live LookAtMyQuant HTTP streaming (measured).",
        "- **app**: ContextBuilder / MemoryService microbenchmarks (measured, no GPU).",
        f"- **host-gpu**: `{json.dumps(report.get('nvidia'), ensure_ascii=False)}`",
        "",
        "## App-side overhead",
        "",
        "```json",
        json.dumps(app, indent=2, ensure_ascii=False),
        "```",
        "",
        "## API baseline cases",
        "",
        "| Case | TTFT s | Wall s | Reasoning chars | Content chars | Est gen tok/s | Finish |",
        "|------|-------:|-------:|----------------:|--------------:|--------------:|--------|",
    ]
    for row in cases:  # type: ignore[assignment]
        lines.append(
            f"| {row.get('case')} | {row.get('ttft_s')} | {row.get('wall_s')} | "
            f"{row.get('reasoning_chars')} | {row.get('content_chars')} | "
            f"{row.get('est_gen_tps')} | {row.get('finish')} |"
        )
    if stress:
        ttfts = [float(item.get("ttft_s") or 0) for item in stress]  # type: ignore[union-attr]
        walls = [float(item.get("wall_s") or 0) for item in stress]  # type: ignore[union-attr]
        lines.extend(
            [
                "",
                "## Stress (consecutive short chats)",
                "",
                f"- n={len(stress)}",
                f"- ttft_s min/avg/max = {min(ttfts):.3f} / {sum(ttfts)/len(ttfts):.3f} / {max(ttfts):.3f}",
                f"- wall_s min/avg/max = {min(walls):.3f} / {sum(walls)/len(walls):.3f} / {max(walls):.3f}",
            ]
        )
    notes = report.get("notes") or []
    if notes:
        lines.extend(["", "## Notes", ""])
        lines.extend(f"- {note}" for note in notes)  # type: ignore[arg-type]
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

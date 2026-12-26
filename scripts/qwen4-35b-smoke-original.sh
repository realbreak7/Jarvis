#!/usr/bin/env bash
# Controlled smoke: ORIGINAL Qwen4-35B only — load, one German reply, metrics, clean stop.
# No A/B. No downloads. No Jarvis config changes.
set -euo pipefail
export PATH="/opt/cuda/bin:${PATH:-}"

LLAMA="${HOME}/Models/llama.cpp-jarvis-cuda/build/bin/llama-server"
MODEL="${HOME}/Models/JarvisModels/Qwen4-35B-AB/models/original/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
OUT="${JARVIS_BENCH_OUT:-${PWD}/docs/benchmarks/qwen4-35b-ab}"
LOG="${OUT}/smoke-original.log"
JSON="${OUT}/smoke-original.json"
PORT=18991
CTX=8192

mkdir -p "${OUT}"

echo "=== prerequisites ==="
test -x "${LLAMA}"
test -f "${MODEL}"
test -f "${HOME}/Models/JarvisModels/Qwen4-35B-AB/models/original/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf"
test -f "${HOME}/Models/JarvisModels/Qwen4-35B-AB/models/original/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf"
nvidia-smi -L
"${LLAMA}" --list-devices
free -h
echo

CMD=(
  "${LLAMA}"
  -m "${MODEL}"
  -ngl auto
  --fit on
  --fit-target 1024
  -c "${CTX}"
  --lazy-mode auto
  --jinja
  --reasoning off
  --host 127.0.0.1
  --port "${PORT}"
  -np 1
  -lv 2
)

echo "=== launch (no -ot; fit + lazy-mode auto) ==="
printf '%q ' "${CMD[@]}"
echo
echo "Logging to ${LOG}"

# Force C locale: German "Speicher:" (often glued as Speicher:<total>) breaks awk '/Mem:/'.
MEM_BEFORE="$(LANG=C free -b | awk '/^Mem:/{print $3; exit}')"
SWAP_BEFORE="$(LANG=C free -b | awk '/^Swap:/{print $3; exit}')"
VRAM_BEFORE="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d '[:space:]')"
if [[ -z "${MEM_BEFORE}" || -z "${SWAP_BEFORE}" || -z "${VRAM_BEFORE}" ]]; then
  echo "ERROR: empty memory baseline (MEM_BEFORE='${MEM_BEFORE}' SWAP_BEFORE='${SWAP_BEFORE}' VRAM_BEFORE='${VRAM_BEFORE}')" >&2
  exit 1
fi

: > "${LOG}"
"${CMD[@]}" >>"${LOG}" 2>&1 &
PID=$!
echo "pid=${PID}"

cleanup() {
  if kill -0 "${PID}" 2>/dev/null; then
    kill -TERM "${PID}" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "${PID}" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "${PID}" 2>/dev/null; then
      kill -KILL "${PID}" 2>/dev/null || true
      wait "${PID}" 2>/dev/null || true
    fi
  fi
}
trap cleanup EXIT

READY=0
for _ in $(seq 1 600); do
  if ! kill -0 "${PID}" 2>/dev/null; then
    echo "SERVER DIED during load. Tail of log:"
    tail -100 "${LOG}"
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  # Surface OOM early if present in log
  if rg -q "out of memory|failed to load model|cudaMalloc failed" "${LOG}"; then
    echo "OOM / load failure detected in log:"
    rg -n "out of memory|failed to load model|cudaMalloc failed|fit params|lazy read" "${LOG}" || true
    tail -40 "${LOG}"
    exit 1
  fi
  sleep 1
done
if [[ "${READY}" -ne 1 ]]; then
  echo "TIMEOUT waiting for health. Tail of log:"
  tail -100 "${LOG}"
  exit 1
fi

echo "=== loaded ==="
nvidia-smi --query-gpu=memory.total,memory.used,memory.free,utilization.gpu --format=csv
free -h
rg -n "lazy read|common_fit|offloaded|CUDA0|per_layer|PLE|fit " "${LOG}" | head -80 || true

MEM_LOADED="$(LANG=C free -b | awk '/^Mem:/{print $3; exit}')"
SWAP_LOADED="$(LANG=C free -b | awk '/^Swap:/{print $3; exit}')"
VRAM_LOADED="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d '[:space:]')"
if [[ -z "${MEM_LOADED}" || -z "${SWAP_LOADED}" || -z "${VRAM_LOADED}" ]]; then
  echo "ERROR: empty memory loaded snapshot (MEM_LOADED='${MEM_LOADED}' SWAP_LOADED='${SWAP_LOADED}' VRAM_LOADED='${VRAM_LOADED}')" >&2
  exit 1
fi

echo "=== completion ==="
export SMOKE_PORT="${PORT}" SMOKE_CTX="${CTX}" SMOKE_JSON="${JSON}" SMOKE_LOG="${LOG}"
export SMOKE_VRAM_BEFORE="${VRAM_BEFORE}" SMOKE_VRAM_LOADED="${VRAM_LOADED}"
export SMOKE_MEM_BEFORE="${MEM_BEFORE}" SMOKE_MEM_LOADED="${MEM_LOADED}"
export SMOKE_SWAP_BEFORE="${SWAP_BEFORE}" SMOKE_SWAP_LOADED="${SWAP_LOADED}"
printf '%s\0' "${CMD[@]}" > "${OUT}/smoke-original.cmd.bin"

python3 - <<'PY'
import json, os, time, traceback, urllib.error, urllib.request
from pathlib import Path

def require_int(name: str) -> int:
    raw = os.environ.get(name, "")
    if raw is None or str(raw).strip() == "":
        raise SystemExit(f"missing/empty env {name!r} (got {raw!r})")
    try:
        return int(str(raw).strip())
    except ValueError as exc:
        raise SystemExit(f"invalid int env {name}={raw!r}: {exc}") from exc


def require_float(name: str) -> float:
    raw = os.environ.get(name, "")
    if raw is None or str(raw).strip() == "":
        raise SystemExit(f"missing/empty env {name!r} (got {raw!r})")
    try:
        return float(str(raw).strip())
    except ValueError as exc:
        raise SystemExit(f"invalid float env {name}={raw!r}: {exc}") from exc


port = os.environ["SMOKE_PORT"]
url = f"http://127.0.0.1:{port}/v1/chat/completions"
payload = {
    "messages": [
        {"role": "system", "content": "Du bist JARVIS. Antworte kurz auf Deutsch."},
        {"role": "user", "content": "Sag in einem Satz, was VRAM ist."},
    ],
    "temperature": 0.35,
    "top_p": 0.95,
    "max_tokens": 64,
    "stream": True,
    "stream_options": {"include_usage": True},
    "timings_per_token": True,
    "chat_template_kwargs": {"enable_thinking": False},
}
req = urllib.request.Request(
    url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
)
t0 = time.perf_counter()
ttft = None
parts: list[str] = []
usage: dict = {}
timings: dict | None = None
finish = None
http_status = None
raw_events = 0
parse_errors: list[str] = []
try:
    with urllib.request.urlopen(req, timeout=300) as resp:
        http_status = getattr(resp, "status", None) or resp.getcode()
        while True:
            line = resp.readline()
            if not line:
                break
            text = line.decode("utf-8", "replace").strip()
            if not text.startswith("data:"):
                continue
            data = text[5:].strip()
            if data == "[DONE]":
                break
            if not data:
                continue
            try:
                ev = json.loads(data)
            except json.JSONDecodeError as exc:
                parse_errors.append(f"malformed SSE JSON: {exc}: {data[:200]!r}")
                continue
            raw_events += 1
            # Final usage chunk often has choices=[] — still capture usage/timings.
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            if isinstance(ev.get("timings"), dict):
                timings = ev["timings"]
            choices = ev.get("choices")
            if not choices:
                continue
            ch = choices[0] or {}
            finish = ch.get("finish_reason") or finish
            piece = (ch.get("delta") or {}).get("content")
            if isinstance(piece, str) and piece:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                parts.append(piece)
except urllib.error.HTTPError as exc:
    body = exc.read().decode("utf-8", "replace")
    raise SystemExit(f"HTTP {exc.code} from {url}: {body[:2000]}") from exc
except urllib.error.URLError as exc:
    raise SystemExit(f"URL error contacting {url}: {exc}") from exc
except Exception as exc:
    raise SystemExit(f"completion request failed: {type(exc).__name__}: {exc}\n{traceback.format_exc()}") from exc

total = time.perf_counter() - t0
answer = "".join(parts)
comp = usage.get("completion_tokens") if isinstance(usage.get("completion_tokens"), int) else None
prompt_toks = usage.get("prompt_tokens") if isinstance(usage.get("prompt_tokens"), int) else None
# Prefer server timings; never invent token counts.
tps = None
tps_source = None
if timings and isinstance(timings.get("predicted_per_second"), (int, float)):
    tps = float(timings["predicted_per_second"])
    tps_source = "timings.predicted_per_second"
elif isinstance(comp, int) and comp > 0 and ttft is not None and total > ttft:
    tps = comp / (total - ttft)
    tps_source = "completion_tokens/(total-ttft)"
elif isinstance(comp, int) and comp > 0 and total > 0:
    tps = comp / total
    tps_source = "completion_tokens/total"

cmd_path = Path(os.environ["SMOKE_JSON"]).with_name("smoke-original.cmd.bin")
cmd = cmd_path.read_bytes().split(b"\0")
cmd = [c.decode() for c in cmd if c]

result = {
    "ok": bool(answer) and not parse_errors and comp is not None and prompt_toks is not None,
    "answer": answer,
    "http_status": http_status,
    "sse_events": raw_events,
    "parse_errors": parse_errors,
    "ttft_ms": None if ttft is None else round(ttft * 1000, 2),
    "total_ms": round(total * 1000, 2),
    "completion_tokens": comp,
    "prompt_tokens": prompt_toks,
    "timings": timings,
    "tokens_per_second": None if tps is None else round(tps, 2),
    "tokens_per_second_source": tps_source,
    "finish_reason": finish,
    "ctx": require_int("SMOKE_CTX"),
    "launch_argv": cmd,
    "log": os.environ["SMOKE_LOG"],
    "memory": {
        "vram_before_mib": require_float("SMOKE_VRAM_BEFORE"),
        "vram_loaded_mib": require_float("SMOKE_VRAM_LOADED"),
        "mem_used_before_bytes": require_int("SMOKE_MEM_BEFORE"),
        "mem_used_loaded_bytes": require_int("SMOKE_MEM_LOADED"),
        "swap_used_before_bytes": require_int("SMOKE_SWAP_BEFORE"),
        "swap_used_loaded_bytes": require_int("SMOKE_SWAP_LOADED"),
    },
    "strategy": {
        "lazy_mode": "auto",
        "fit": "on",
        "fit_target_mib": 1024,
        "n_gpu_layers": "auto",
        "override_tensor": None,
        "note": "Removed -ot so --fit can place layers; PLE via lazy-mode auto (>4 GiB)",
    },
}
Path(os.environ["SMOKE_JSON"]).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
if parse_errors:
    raise SystemExit("SSE parse errors — smoke failed")
if not answer:
    raise SystemExit("empty completion — smoke failed (HTTP may have succeeded without content)")
if comp is None or prompt_toks is None:
    raise SystemExit(
        f"missing usage tokens after stream (completion_tokens={comp!r}, prompt_tokens={prompt_toks!r}); "
        "stream_options.include_usage required"
    )
if tps is None:
    raise SystemExit("tokens_per_second unavailable (no timings.predicted_per_second and no completion_tokens)")
PY

echo "=== shutdown ==="
cleanup
trap - EXIT
sleep 2
echo -n "vram_after_stop_mib="
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1
echo "SMOKE_OK"

#!/usr/bin/env bash
# Restart LookAtMyQuant CUDA serve with the Jarvis ThinkCap overlay on PYTHONPATH.
# Run from a normal user session (the agent sandbox cannot signal the live GPU process).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OVERLAY="$ROOT/lamq_overlay"
LAMQ="${JARVIS_LAMQ_CWD:-$HOME/Models/LookAtMyQuant}"
BIN="${JARVIS_LAMQ_BIN:-$LAMQ/.venv/bin/lamq}"
LOG="${XDG_STATE_HOME:-$HOME/.local/state}/jarvis/lamq-thinkcap.log"
PORT="${JARVIS_LAMQ_PORT:-8098}"

if [[ ! -d "$OVERLAY/runtime_cuda" ]]; then
  echo "missing overlay: $OVERLAY/runtime_cuda" >&2
  exit 1
fi
if [[ ! -x "$BIN" ]]; then
  echo "lamq not found: $BIN" >&2
  exit 1
fi

mkdir -p "$(dirname "$LOG")"
pids=$(pgrep -f "lamq serve .*--port ${PORT}" || true)
if [[ -n "$pids" ]]; then
  echo "stopping: $pids"
  kill -TERM $pids || true
  for _ in $(seq 1 90); do
    if ! pgrep -f "lamq serve .*--port ${PORT}" >/dev/null; then
      break
    fi
    sleep 1
  done
fi

export PYTHONPATH="$OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
export LAMQ_CUDA_SHARED_LOOP_KV="${LAMQ_CUDA_SHARED_LOOP_KV:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "starting lamq with PYTHONPATH=$OVERLAY"
nohup "$BIN" serve 8.9GB \
  --device "${JARVIS_LAMQ_DEVICE:-cuda:0}" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --context "${JARVIS_LAMQ_CONTEXT:-8192}" \
  --max-tokens "${JARVIS_LAMQ_MAX_TOKENS:-1024}" \
  --temp "${JARVIS_LAMQ_TEMP:-0.35}" \
  --reasoning-effort medium \
  --model-id 8.9GB \
  >"$LOG" 2>&1 &
echo "pid=$! log=$LOG"
echo "Then: .venv/bin/python scripts/bench_think_cap_voice.py"

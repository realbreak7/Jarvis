#!/usr/bin/env bash
# Host-side Big-model A/B: Qwen4-35B Original vs Abliterated.
# Does NOT download. Does NOT change Jarvis config. Does NOT start a follow-up bench.
set -euo pipefail
# Do not source /etc/profile: with set -u it aborts on unset PS1 (line ~42).
export PATH="/opt/cuda/bin:${PATH:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH="${SCRIPT_DIR}/qwen4-35b-voice-ab-benchmark.py"
OUT="${HOME}/Models/JarvisModels/Qwen4-35B-AB"
MIRROR="${JARVIS_BENCH_OUT:-${PWD}/docs/benchmarks/qwen4-35b-ab}"
mkdir -p "${OUT}" "${MIRROR}"

# Sanity: local GGUFs must already exist
test -f "${OUT}/models/original/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
test -f "${OUT}/models/original/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf"
test -f "${OUT}/models/original/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf"
test -f "${OUT}/models/abliterated/Qwen4-35B-A3B-Abliterated-Q4_K_M.gguf"
test -x "${HOME}/Models/llama.cpp-jarvis-cuda/build/bin/llama-server"
nvidia-smi -L
"${HOME}/Models/llama.cpp-jarvis-cuda/build/bin/llama-server" --list-devices

echo "Logging to ${OUT}/qwen4-35b-voice-ab-console.log"
python3 "${BENCH}" \
  --skip-download \
  --out-dir "${OUT}" \
  --mirror-dir "${MIRROR}" \
  2>&1 | tee "${OUT}/qwen4-35b-voice-ab-console.log"

echo
echo "Results:"
echo "  ${OUT}/qwen4-35b-voice-ab-results.json"
echo "  ${OUT}/qwen4-35b-voice-ab-report.md"
echo "  ${OUT}/qwen4-35b-voice-ab-raw.md"
echo "  ${MIRROR}/ (mirror)"

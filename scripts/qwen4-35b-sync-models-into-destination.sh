#!/usr/bin/env bash
# Move/copy staged Qwen4 packs into ~/Models/.../models/{original,abliterated}/
# Safe to re-run. Does not start the benchmark. Preserves existing complete files.
set -euo pipefail
DEST="${HOME}/Models/JarvisModels/Qwen4-35B-AB/models"
STAGE="${JARVIS_QWEN4_STAGE:-${PWD}/.cache/qwen4-35b-ab/models}"
mkdir -p "${DEST}/original" "${DEST}/abliterated"

sync_file() {
  local src="$1" dst="$2"
  if [[ -f "$dst" ]]; then
    local ss ds
    ss=$(stat -c%s "$src" 2>/dev/null || echo 0)
    ds=$(stat -c%s "$dst" 2>/dev/null || echo 0)
    if [[ "$ss" == "$ds" && "$ds" -gt 0 ]]; then
      echo "keep $dst ($ds bytes)"
      return 0
    fi
  fi
  echo "install $src -> $dst"
  # Prefer hardlink/reflink when same filesystem; fall back to copy.
  cp -f --reflink=auto --remove-destination "$src" "$dst.tmp"
  mv -f "$dst.tmp" "$dst"
}

# Original shards: prefer DEST (resume target), else STAGE
for f in \
  Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf \
  Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf
do
  if [[ -f "${DEST}/original/${f}" ]]; then
    echo "present ${DEST}/original/${f}"
  elif [[ -f "${STAGE}/original/${f}" ]]; then
    sync_file "${STAGE}/original/${f}" "${DEST}/original/${f}"
  else
    echo "MISSING original/${f}" >&2
  fi
done

f=Qwen4-35B-A3B-Abliterated-Q4_K_M.gguf
if [[ -f "${DEST}/abliterated/${f}" ]]; then
  echo "present ${DEST}/abliterated/${f}"
elif [[ -f "${STAGE}/abliterated/${f}" ]]; then
  sync_file "${STAGE}/abliterated/${f}" "${DEST}/abliterated/${f}"
else
  echo "MISSING abliterated/${f}" >&2
fi

echo "Done. Verify with:"
echo "  .venv/bin/python scripts/qwen4-35b-download-models.py --root ${DEST} --skip-download"

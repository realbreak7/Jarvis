#!/usr/bin/env bash
# Regenerate PNG icons from assets/icons/jarvis.svg (requires rsvg-convert).
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
svg="$project_dir/assets/icons/jarvis.svg"

if [[ ! -f "$svg" ]]; then
  echo "Missing $svg" >&2
  exit 1
fi
if ! command -v rsvg-convert >/dev/null 2>&1; then
  echo "rsvg-convert required (Arch: pacman -S librsvg)" >&2
  exit 1
fi

for size in 16 22 24 32 48 64 128 256 512; do
  mkdir -p "$project_dir/assets/icons/hicolor/${size}x${size}/apps"
  out="$project_dir/assets/icons/hicolor/${size}x${size}/apps/jarvis.png"
  rsvg-convert -w "$size" -h "$size" "$svg" -o "$out"
  cp "$out" "$project_dir/assets/icons/jarvis-${size}.png"
done

mkdir -p "$project_dir/assets/icons/hicolor/scalable/apps"
cp "$svg" "$project_dir/assets/icons/hicolor/scalable/apps/jarvis.svg"
echo "Icons regenerated under assets/icons/"

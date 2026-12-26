#!/usr/bin/env bash
# Remove only Jarvis desktop-integration files (not the app, venv, logs, or vault).
set -euo pipefail

apps_dir="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
icons_root="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor"
bin_dir="${XDG_BIN_HOME:-$HOME/.local/bin}"
autostart_dir="${XDG_CONFIG_HOME:-$HOME/.config}/autostart"

usage() {
  cat <<EOF
Usage: $(basename "$0") [--help]

Removes Jarvis menu/icon/symlink integration for the current user only:
  - $apps_dir/jarvis.desktop
  - $icons_root/*/apps/jarvis.{png,svg}
  - $bin_dir/jarvis (symlink to this project's start_jarvis.sh only)
  - $autostart_dir/jarvis.desktop (if present)

Does not delete the Jarvis repository, .venv, .env, or XDG state logs.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

removed=0

if [[ -f "$apps_dir/jarvis.desktop" ]]; then
  rm -f "$apps_dir/jarvis.desktop"
  removed=$((removed + 1))
  echo "Removed $apps_dir/jarvis.desktop"
fi

if [[ -f "$autostart_dir/jarvis.desktop" ]]; then
  rm -f "$autostart_dir/jarvis.desktop"
  removed=$((removed + 1))
  echo "Removed $autostart_dir/jarvis.desktop"
fi

if [[ -L "$bin_dir/jarvis" ]]; then
  target="$(readlink -f "$bin_dir/jarvis" || true)"
  if [[ "$target" == *"/start_jarvis.sh" ]]; then
    rm -f "$bin_dir/jarvis"
    removed=$((removed + 1))
    echo "Removed symlink $bin_dir/jarvis"
  else
    echo "Skipped $bin_dir/jarvis (not a Jarvis start_jarvis.sh symlink)."
  fi
elif [[ -e "$bin_dir/jarvis" ]]; then
  echo "Skipped $bin_dir/jarvis (not a symlink)."
fi

if [[ -d "$icons_root" ]]; then
  while IFS= read -r -d '' icon; do
    rm -f "$icon"
    removed=$((removed + 1))
    echo "Removed $icon"
  done < <(find "$icons_root" -type f \( -path '*/apps/jarvis.png' -o -path '*/apps/jarvis.svg' \) -print0 2>/dev/null)
fi

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$apps_dir" >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1 && [[ -d "$icons_root" ]]; then
  gtk-update-icon-cache -f -t "$icons_root" >/dev/null 2>&1 || true
fi

shortcut_config="${XDG_CONFIG_HOME:-$HOME/.config}/kglobalshortcutsrc"
if [[ -f "$shortcut_config" ]] && grep -q '^\[services\]\[jarvis.desktop\]' "$shortcut_config"; then
  /usr/bin/python3 - "$shortcut_config" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
lines = path.read_text(encoding="utf-8").splitlines()
out = []
skip = False
for line in lines:
    if line == "[services][jarvis.desktop]":
        skip = True
        continue
    if skip and line.startswith("["):
        skip = False
    if skip and line.startswith("_launch=F4"):
        continue
    if skip and not line.strip():
        continue
    if not skip:
        out.append(line)
path.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
PY
  echo "Removed Jarvis F4 launch shortcut"
fi

echo "Uninstall complete ($removed file(s) removed). Application tree untouched."

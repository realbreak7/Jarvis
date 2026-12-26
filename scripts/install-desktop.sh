#!/usr/bin/env bash
# Install Jarvis into the user XDG application menu (no copy of the app tree).
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
apps_dir="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
icons_root="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor"
bin_dir="${XDG_BIN_HOME:-$HOME/.local/bin}"
desktop_src="$project_dir/jarvis.desktop"
desktop_dst="$apps_dir/jarvis.desktop"
launcher="$project_dir/start_jarvis.sh"

usage() {
  cat <<EOF
Usage: $(basename "$0") [--help]

Installs (or updates) Jarvis desktop integration for the current user:
  - $desktop_dst
  - icons under $icons_root/*/apps/jarvis.*
  - symlink $bin_dir/jarvis -> start_jarvis.sh

Does not copy the application tree, secrets, or enable login autostart.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ ! -f "$desktop_src" ]]; then
  echo "Missing desktop entry: $desktop_src" >&2
  exit 1
fi
if [[ ! -x "$launcher" ]]; then
  chmod +x "$launcher" || true
fi
if [[ ! -x "$launcher" ]]; then
  echo "Launcher is not executable: $launcher" >&2
  exit 1
fi

mkdir -p "$apps_dir" "$bin_dir"

if [[ ! -w "$apps_dir" ]]; then
  echo "Cannot write to $apps_dir (permission denied)." >&2
  echo "Run this script as your desktop user from a normal terminal." >&2
  exit 1
fi

# Rewrite Exec/Path to this checkout; keep Icon=jarvis for theme lookup.
tmp_desktop="$(mktemp)"
{
  echo "[Desktop Entry]"
  echo "Version=1.0"
  echo "Type=Application"
  echo "Name=Jarvis"
  echo "GenericName=Personal AI Assistant"
  echo "Comment=Local-first personal AI assistant"
  echo "Exec=$launcher"
  echo "Path=$project_dir"
  echo "Icon=jarvis"
  echo "Terminal=false"
  echo "StartupNotify=true"
  echo "StartupWMClass=jarvis"
  echo "Categories=Utility;"
  echo "Keywords=AI;assistant;chat;voice;local;"
  echo "X-GNOME-Autostart-enabled=false"
} >"$tmp_desktop"
if ! mv -f "$tmp_desktop" "$desktop_dst"; then
  rm -f "$tmp_desktop"
  echo "Failed to install $desktop_dst" >&2
  exit 1
fi
chmod 644 "$desktop_dst"

# Icons (hicolor theme) — update in place so menu/search refresh.
if [[ -d "$project_dir/assets/icons/hicolor" ]]; then
  while IFS= read -r -d '' src; do
    rel="${src#"$project_dir/assets/icons/hicolor/"}"
    dst="$icons_root/$rel"
    mkdir -p "$(dirname "$dst")"
    install -m 644 "$src" "$dst"
  done < <(find "$project_dir/assets/icons/hicolor" -type f \( -name 'jarvis.png' -o -name 'jarvis.svg' \) -print0)
fi

ln -sfn "$launcher" "$bin_dir/jarvis"

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$apps_dir" >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -f -t "$icons_root" >/dev/null 2>&1 || true
fi
if command -v desktop-file-validate >/dev/null 2>&1; then
  desktop-file-validate "$desktop_dst"
fi

if [[ -x /usr/bin/python3 ]]; then
  /usr/bin/python3 "$project_dir/interrupt_shortcut.py" --register-open || true
fi

echo "Installed Jarvis desktop entry: $desktop_dst"
echo "Icon theme name: jarvis"
echo "CLI symlink: $bin_dir/jarvis"
echo "Autostart: not enabled (optional; leave disabled by default)."
echo "Open via KDE Application Launcher / search for “Jarvis”, or: gtk-launch jarvis"

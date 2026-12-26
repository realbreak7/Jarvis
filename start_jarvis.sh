#!/usr/bin/env bash
# Terminal-free Jarvis launcher for KDE / XDG desktop integration.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

# Follow symlinks (e.g. ~/.local/bin/jarvis or /usr/bin/jarvis).
# dirname "${BASH_SOURCE[0]}" alone resolves to the symlink's directory.
_script_path="${BASH_SOURCE[0]}"
if command -v readlink >/dev/null 2>&1; then
  _resolved="$(readlink -f -- "$_script_path" 2>/dev/null || true)"
  if [[ -n "${_resolved}" ]]; then
    _script_path="$_resolved"
  fi
fi
project_dir="$(cd "$(dirname "$_script_path")" && pwd)"
unset _script_path _resolved
state_dir="${XDG_STATE_HOME:-$HOME/.local/state}/jarvis"
config_dir="${XDG_CONFIG_HOME:-$HOME/.config}/jarvis"
user_venv_python="${XDG_DATA_HOME:-$HOME/.local/share}/jarvis/venv/bin/python"
log_file="$state_dir/jarvis.log"
python_bin="$project_dir/.venv/bin/python"
max_log_bytes=$((10 * 1024 * 1024))
keep_rotated=2

notify_failure() {
  local summary="$1"
  local body="$2"
  if command -v notify-send >/dev/null 2>&1; then
    notify-send --app-name="Jarvis" --urgency=critical --icon=jarvis \
      "$summary" "$body" || true
  elif command -v kdialog >/dev/null 2>&1; then
    kdialog --sorry "$summary\n\n$body" --title "Jarvis" || true
  fi
}

rotate_logs() {
  mkdir -p "$state_dir"
  if [[ -f "$log_file" ]]; then
    local size
    size="$(wc -c <"$log_file" | tr -d ' ')"
    if [[ "$size" -gt "$max_log_bytes" ]]; then
      local idx
      for ((idx = keep_rotated; idx >= 1; idx--)); do
        if [[ -f "$log_file.$idx" ]]; then
          if [[ "$idx" -eq "$keep_rotated" ]]; then
            rm -f "$log_file.$idx"
          else
            mv -f "$log_file.$idx" "$log_file.$((idx + 1))"
          fi
        fi
      done
      mv -f "$log_file" "$log_file.1"
    fi
  fi
}

load_env_file() {
  local env_file="$1"
  if [[ -f "$env_file" ]]; then
    set -o allexport
    # shellcheck disable=SC1090
    . "$env_file"
    set +o allexport
  fi
}

cd "$project_dir"

# User config first, then a checkout .env so a development tree keeps its local file.
# The system package never installs a populated .env.
load_env_file "$config_dir/.env"
load_env_file "$project_dir/.env"

if [[ -x "$project_dir/.venv/bin/python" ]]; then
  python_bin="$project_dir/.venv/bin/python"
elif [[ -x "$user_venv_python" ]]; then
  python_bin="$user_venv_python"
fi

if [[ ! -w "$project_dir" ]]; then
  export PYTHONDONTWRITEBYTECODE="${PYTHONDONTWRITEBYTECODE:-1}"
fi

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
# Help Qt match jarvis.desktop for Wayland/X11 taskbar icon + pinning.
export QT_QPA_PLATFORMTHEME="${QT_QPA_PLATFORMTHEME:-kde}"

rotate_logs
mkdir -p "$state_dir"
# F4 stays registered with KDE so it can open Jarvis after the window is closed.
if [[ -x /usr/bin/python3 ]]; then
  /usr/bin/python3 "$project_dir/interrupt_shortcut.py" --register-open >>"$log_file" 2>&1 || true
fi

{
  echo "==== $(date --iso-8601=seconds 2>/dev/null || date -Iseconds) Jarvis launch pid=$$ ===="
  echo "project_dir=$project_dir"
  echo "python=$python_bin"
  echo "cwd=$(pwd)"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>}"
  echo "JARVIS_STT_DEVICE=${JARVIS_STT_DEVICE-<unset>}"
  echo "DISPLAY=${DISPLAY-<unset>} WAYLAND_DISPLAY=${WAYLAND_DISPLAY-<unset>}"
  echo "XDG_CURRENT_DESKTOP=${XDG_CURRENT_DESKTOP-<unset>}"
} >>"$log_file"

if [[ ! -x "$python_bin" ]]; then
  message="Python environment missing. Checkout: $project_dir/.venv/bin/python. Package: $user_venv_python. Run jarvis-setup."
  echo "$message" >>"$log_file"
  notify_failure "Jarvis start failed" "$message"
  exit 1
fi

if [[ ! -f "$project_dir/main.py" ]]; then
  message="main.py nicht gefunden in $project_dir"
  echo "$message" >>"$log_file"
  notify_failure "Jarvis start failed" "$message"
  exit 1
fi

set +e
"$python_bin" "$project_dir/main.py" >>"$log_file" 2>&1
status=$?
set -e

if [[ "$status" -ne 0 ]]; then
  {
    echo "Jarvis exited with status $status"
    echo "---- last 40 log lines ----"
    tail -n 40 "$log_file" || true
  } >>"$log_file"
  notify_failure "Jarvis start failed" \
    "Exit code $status. Details: $log_file"
  exit "$status"
fi
exit 0

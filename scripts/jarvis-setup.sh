#!/usr/bin/env bash
# Create the current user's Jarvis config and Python environment.
# Does not start Jarvis, the microphone, audio playback, or desktop control.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ "${EUID}" -eq 0 ]]; then
  echo "Run jarvis-setup as your desktop user, not as root." >&2
  exit 1
fi

script_path="${BASH_SOURCE[0]}"
if command -v readlink >/dev/null 2>&1; then
  resolved="$(readlink -f -- "$script_path" 2>/dev/null || true)"
  if [[ -n "${resolved}" ]]; then
    script_path="$resolved"
  fi
fi

# Installed helper lives in /usr/bin; application files live in /usr/lib/jarvis.
# A checkout helper lives in scripts/.
candidate_roots=()
if [[ -n "${JARVIS_ROOT:-}" ]]; then
  candidate_roots+=("$JARVIS_ROOT")
fi
candidate_roots+=(
  "/usr/lib/jarvis"
  "$(cd "$(dirname "$script_path")/.." && pwd)"
)

project_dir=""
for root in "${candidate_roots[@]}"; do
  if [[ -f "$root/main.py" && -f "$root/requirements.txt" && -f "$root/.env.example" ]]; then
    project_dir="$root"
    break
  fi
done
if [[ -z "$project_dir" ]]; then
  echo "Jarvis application files were not found." >&2
  exit 1
fi

config_dir="${XDG_CONFIG_HOME:-$HOME/.config}/jarvis"
data_dir="${XDG_DATA_HOME:-$HOME/.local/share}/jarvis"
state_dir="${XDG_STATE_HOME:-$HOME/.local/state}/jarvis"
venv_dir="$data_dir/venv"
env_file="$config_dir/.env"

mkdir -p "$config_dir" "$data_dir" "$state_dir"
chmod 700 "$config_dir" "$data_dir" "$state_dir" || true

if [[ ! -f "$env_file" ]]; then
  cp "$project_dir/.env.example" "$env_file"
  chmod 600 "$env_file"
  echo "Created $env_file from the template. Edit model and runtime paths before launch."
else
  echo "Keeping existing $env_file"
fi

if [[ ! -x "$venv_dir/bin/python" ]]; then
  python3 -m venv "$venv_dir"
  echo "Created $venv_dir"
fi

"$venv_dir/bin/python" -m pip install --upgrade pip
"$venv_dir/bin/python" -m pip install -r "$project_dir/requirements.txt"

echo
echo "Setup finished. Jarvis was not started."
echo "Next:"
echo "  1. Edit $env_file and set JARVIS_LLAMA_BIN, JARVIS_FAST_MODEL, and JARVIS_BIG_MODEL."
echo "  2. Launch with: jarvis"
echo "Logs: $state_dir/jarvis.log"

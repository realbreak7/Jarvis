#!/usr/bin/env bash
# Build the local WebRTC echo-cancellation helper used for barge-in.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${JARVIS_WEBRTC_APM_LIB:-$root/native/libjarvis_webrtc_apm.so}"
src="$root/native/jarvis_webrtc_apm.cpp"
mkdir -p "$(dirname "$out")"
if [[ -f "$out" && "$out" -nt "$src" ]]; then
  exit 0
fi
g++ -shared -fPIC -O2 -std=c++17 "$src" -o "$out" $(pkg-config --cflags --libs webrtc-audio-processing-1)

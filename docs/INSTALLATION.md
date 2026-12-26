# Installation

Jarvis is a Linux desktop application. Desktop-menu integration and desktop control target KDE Plasma. The unit suite in this audit was run with CPython 3.12.14. A checkout launcher prefers `.venv/bin/python`. The Arch package uses `jarvis-setup` and `~/.local/share/jarvis/venv`. See [INSTALL_ARCH.md](INSTALL_ARCH.md).

Models, `llama-server`, the Qwen TTS server, and the desktop-control helper binary are not included.

## Checkout setup

From the repository root:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set local paths for:

- `JARVIS_LLAMA_BIN`
- `JARVIS_FAST_MODEL`
- `JARVIS_BIG_MODEL`
- `JARVIS_FAST_MMPROJ`, unless the default projector path is already correct
- Qwen TTS binary, model, and codec paths when those files are not at the code defaults

Keep model servers on loopback. Do not commit `.env`.

`requirements.txt` installs the Python packages used by the application, including PySide6, httpx, ddgs, faster-whisper, edge-tts, sounddevice, pynput, numpy, and CUDA runtime wheels.

## Local services the code expects

- A CUDA `llama-server` binary. The default path is `~/Models/llama.cpp-jarvis-cuda/build/bin/llama-server`.
- Fast and Big GGUF files at the paths in `.env.example`, or overrides in `.env`.
- Optional Fast projector. Disable it with `JARVIS_FAST_MMPROJ=0`.
- Optional Qwen TTS. Code defaults look under `eval_qwentts_cpp/`. That evaluation tree is not part of this repository, so set `JARVIS_QWEN_TTS_BIN`, `JARVIS_QWEN_TTS_MODEL`, and `JARVIS_QWEN_TTS_CODEC` when using Qwen TTS. Edge TTS remains the fallback voice path.
- Optional local Ollama for chat image attachments. The attachment Vision path uses `http://127.0.0.1:11434` and requires Ollama 0.12.7 or newer. The primary attachment model name in code is `qwen2.5vl:3b`.
- Optional WebRTC echo-cancellation helper:

```bash
./scripts/build_webrtc_apm.sh
```

That script compiles `native/jarvis_webrtc_apm.cpp` with `g++` and `pkg-config` module `webrtc-audio-processing-1`. The compiled `.so` is not shipped.

- Optional desktop control helper. Place the expected `computer-use-mcp` binary at `vendor/computer-use-mcp/computer-use-mcp`, or set `JARVIS_COMPUTER_USE_MCP`. The required SHA-256 is recorded in `desktop_mcp.py`. Desktop tools fail closed when the binary is missing or the checksum does not match.

## Start

```bash
./start_jarvis.sh
```

KDE launcher:

```bash
./scripts/install-desktop.sh
```

Remove only the user-local desktop files with `./scripts/uninstall-desktop.sh`.

Logs: `${XDG_STATE_HOME:-$HOME/.local/state}/jarvis/jarvis.log`

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Some tests need optional desktop, audio, or local helper tooling. They must not download models.

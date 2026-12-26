# Install Jarvis on Arch Linux or EndeavourOS

This guide is for the experimental `v0.1.0-alpha1` package.

Jarvis is a local-first personal AI desktop assistant. This alpha can open a Qt
WebEngine chat and Core UI, talk to a separately configured local llama.cpp
server, keep a local chat archive, and use optional memory, vision, voice, and
policy-gated desktop tools when those extras are configured.

The package does **not** include model weights, `llama-server`, Qwen TTS, Ollama
models, API keys, or a Python virtual environment.

## Supported systems

Intended targets:

- EndeavourOS
- Arch Linux
- Other Arch-based x86_64 desktops, only when the documented dependencies are available

This alpha is marked experimental. A successful package build on one machine is
not proof that every Arch-based distribution or every clean install works.

Desktop-menu integration and desktop control target KDE Plasma. Other desktops
may launch the app, but that path is not the validated desktop-control target.

## Hardware expectations

The product text path uses local GGUF models through `llama-server`. Plan for:

- a 64-bit x86_64 machine
- enough RAM and disk for the models you choose
- a GPU and driver stack that your own `llama-server` build can use

Do not assume an RTX 5070 or any other specific GPU. CPU-only inference is not
the validated product path for this alpha. Measure your own machine; this
release does not publish new GPU numbers.

## What this alpha can do

Validated in the public source tree by unit tests and static checks:

- Chat and Core turns through one tool loop
- Fast and Big local routing when the user provides models and `llama-server`
- Local archive and optional Obsidian vault notes and facts
- Read-only file tools, web search, and public URL presentation
- Desktop-control policy checks that fail closed when the helper binary is missing

Not claimed for this release:

- Full acoustic voice validation. Spoken turns, barge-in, and listening checks remain outstanding.
- Bundled models or a one-click GPU runtime
- Support for every Arch-based distribution
- Automatic microphone, audio, or desktop-control activation at install time

## Required dependencies

The Arch package depends on:

- `python`
- `python-pip`
- `qt6-webengine`
- `portaudio`
- `ffmpeg`
- `libnotify`

`jarvis-setup` then creates a user virtual environment and installs
`requirements.txt`. That file includes packages that are not all available from
the official Arch repositories, including `faster-whisper`, `edge-tts`,
`sounddevice`, `pynput`, and `ddgs`. Those packages are installed with pip into
the user environment. Setup needs network access.

Optional extras:

- Ollama, for chat image attachments
- Tesseract plus German and English language data, for OCR
- `webrtc-audio-processing-1` and `g++`, for the optional WebRTC helper
- A separately installed `computer-use-mcp` helper, for desktop control

## Models and runtime

Obtain models yourself. The code defaults look for:

| Role | Default path |
|------|----------------|
| `llama-server` | `~/Models/llama.cpp-jarvis-cuda/build/bin/llama-server` |
| Fast | `~/Models/JarvisModels/Base/Qwen3.5-9B.i1-Q5_K_M.gguf` |
| Big | `~/Models/JarvisModels/Qwen4-35B-AB/models/original/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` |
| Fast projector | `~/Models/JarvisModels/Vision/mmproj-Qwen3.5-9B-F16.gguf` |

You may put the files elsewhere and set the matching variables in
`~/.config/jarvis/.env`. Load Big from shard 1 only.

Keep model servers on loopback. Do not publish ports `8098` or `8095` on a LAN
interface.

Qwen TTS is optional. If you use it, set `JARVIS_QWEN_TTS_BIN`,
`JARVIS_QWEN_TTS_MODEL`, and `JARVIS_QWEN_TTS_CODEC`. Edge TTS remains the
fallback voice path when the local Qwen server is not configured.

## Download and install

Download the release assets:

- `jarvis-assistant-0.1.0.alpha1-1-any.pkg.tar.zst`
- `SHA256SUMS`

Verify the checksum:

```bash
sha256sum -c SHA256SUMS
```

Install the package:

```bash
sudo pacman -U ./jarvis-assistant-0.1.0.alpha1-1-any.pkg.tar.zst
```

The package installs:

- application files under `/usr/lib/jarvis`
- `/usr/bin/jarvis` and `/usr/bin/jarvis-setup`
- the menu entry `/usr/share/applications/jarvis.desktop`
- icons under `/usr/share/icons/hicolor`

Installation does not start Jarvis, the microphone, audio playback, or desktop
control. It does not write your `.env`.

## First-user setup

As your desktop user, not as root:

```bash
jarvis-setup
```

That command:

- creates `~/.config/jarvis/`
- copies `.env.example` to `~/.config/jarvis/.env` if the file is missing
- creates `~/.local/share/jarvis/venv`
- installs Python requirements into that environment
- creates `~/.local/state/jarvis/` for logs

Edit `~/.config/jarvis/.env` and set at least:

- `JARVIS_LLAMA_BIN`
- `JARVIS_FAST_MODEL`
- `JARVIS_BIG_MODEL`

Then launch:

```bash
jarvis
```

Or open **Jarvis** from the KDE application menu.

A source checkout can still use `./start_jarvis.sh` with a local `.venv` and
`.env`. See [INSTALLATION.md](INSTALLATION.md).

## Configuration

See [CONFIGURATION.md](CONFIGURATION.md). Package installs read
`~/.config/jarvis/.env`. A checkout `.env` still overrides that file when both
exist.

Useful switches:

- `JARVIS_DESKTOP_CONTROL=0` hides desktop tools
- `JARVIS_STT_DEVICE=cpu` keeps Whisper off the GPU
- `JARVIS_FAST_MMPROJ=0` disables the Fast projector

## Known limitations

- Experimental alpha. Expect incomplete edges and breaking changes.
- Full acoustic voice validation remains outstanding.
- Models and `llama-server` are separate user-managed installs.
- Desktop control needs a separately provided helper binary and a KDE portal grant.
- The public unit suite for the source tree was run with CPython 3.12.14.
- Clean-install compatibility on a fresh Arch system was not validated for this release.
- Attachment Vision and OCR stay optional and local.

## Report problems

Open a repository issue without secrets, private URLs, vault content, or
screenshots. Follow [SECURITY.md](SECURITY.md) for vulnerability reports.

## Uninstall

Remove the package:

```bash
sudo pacman -R jarvis-assistant
```

Package removal deletes installed application files, the menu entry, and system
icons. It does **not** delete:

- `~/.config/jarvis/`
- `~/.local/share/jarvis/`
- `~/.local/state/jarvis/`
- your models
- your Obsidian vault or chat archive

Remove those user files yourself only if you want them gone.

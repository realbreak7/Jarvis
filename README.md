# Jarvis

Local-first personal AI desktop assistant. The UI is Qt WebEngine with a QWebChannel bridge. Text inference uses an owned llama.cpp server. Voice, memory, and policy-gated desktop tools stay on the local machine.

This repository contains source, tests, scripts, and configuration templates. It does not contain model weights, credentials, conversation databases, logs, or recordings.

**License:** Apache License 2.0 for original Jarvis source. See [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

**Status:** experimental alpha `v0.1.0-alpha1`. Full acoustic voice validation remains outstanding.

## What it does

- Chat and Core turns through one tool loop.
- Fast and Big local GGUF models, one GPU model at a time, when you provide the models and `llama-server`.
- Desktop screenshots interpreted by the Fast model and its matching projector.
- Chat image attachments through local Ollama on the CPU path.
- SQLite chat archive and optional Obsidian vault notes and facts.
- Read-only file tools, web search, and public URL presentation.
- Optional KDE Plasma desktop control with an independent emergency stop.

Production text models in the current code defaults:

| Role | Default file |
|------|----------------|
| Fast | `~/Models/JarvisModels/Base/Qwen3.5-9B.i1-Q5_K_M.gguf` |
| Big | `~/Models/JarvisModels/Qwen4-35B-AB/models/original/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` |
| Fast projector | `~/Models/JarvisModels/Vision/mmproj-Qwen3.5-9B-F16.gguf` |

Load Big from shard 1 only. llama.cpp resolves the remaining shards beside it.

These defaults are path conventions, not bundled files. You must obtain compatible models and a llama.cpp runtime yourself.

## Documentation

- [Arch / EndeavourOS install](docs/INSTALL_ARCH.md)
- [Checkout installation](docs/INSTALLATION.md)
- [Configuration](docs/CONFIGURATION.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Desktop control](docs/DESKTOP_CONTROL.md)
- [Development and tests](docs/DEVELOPMENT.md)
- [Security](docs/SECURITY.md)
- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)

## Arch package

Intended for EndeavourOS and Arch Linux, and for other Arch-based x86_64 desktops only when the documented dependencies are available.

```bash
sha256sum -c SHA256SUMS
sudo pacman -U ./jarvis-assistant-0.1.0.alpha1-1-any.pkg.tar.zst
jarvis-setup
```

Then edit `~/.config/jarvis/.env` and launch `jarvis`. Details: [docs/INSTALL_ARCH.md](docs/INSTALL_ARCH.md).

The package is architecture-independent source. The validated product path still expects a compatible x86_64 desktop, GPU inference runtime, and user-supplied models.

## Start from a checkout

```bash
./start_jarvis.sh
```

The launcher prefers `./.venv/bin/python`, then a user package environment at `~/.local/share/jarvis/venv`. It loads `~/.config/jarvis/.env` and a checkout `.env` when those files exist. Logs go under `${XDG_STATE_HOME:-$HOME/.local/state}/jarvis/`.

KDE menu entry for a checkout:

```bash
./scripts/install-desktop.sh
./scripts/uninstall-desktop.sh
```

The install script rewrites the desktop entry for the current checkout. Autostart stays off.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md). Unit tests must not download models or call cloud APIs.

## Open source process

The public repository is open to genuine external contributions under Apache-2.0. Apache-2.0 is the project license. It does not by itself establish eligibility for any third-party open-source program. Future qualification work should be based on real usage, public development, and documented maintenance, not invented adoption numbers.

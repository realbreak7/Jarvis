# Development and tests

Create the virtual environment as described in [INSTALLATION.md](INSTALLATION.md).

## Unit tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Syntax checks used by the project:

```bash
.venv/bin/python -m py_compile gui.py llm_service.py jarvis_core.py memory_service.py stt_service.py tts_service.py main.py inference_backend.py openai_compat_backend.py tool_registry.py
for f in assets/js/*.js; do node --check "$f"; done
```

The unit suite is written to run without downloading models and without calling cloud APIs. Some tests cover desktop-control policy with fakes. A missing optional helper should not be replaced by a weaker check.

## What not to run as a unit test

- Live microphone capture
- Spoken conversations
- TTS playback checks
- GPU model benchmarks, unless you are explicitly measuring a local install

`scripts/perf_audit.py` talks to a running local llama-server and a GPU. It is a host probe, not part of the offline unit suite.

## Layout notes

- Application secrets belong in `.env`.
- Runtime logs and state belong under the user XDG state directory, not in the repository.
- `packaging/PKGBUILD` builds the experimental Arch package from this checkout. Users install the release `.pkg.tar.zst` with `pacman -U`.

Optional legacy ThinkCap server tests run only when a local LookAtMyQuant checkout provides `runtime_cuda.server` and `runtime_mlx.server`. The overlay ThinkCap unit tests load `lamq_overlay/runtime_cuda/inkling/think_cap.py` directly and do not need that checkout.

The public tree does not include the local Bubblewrap helper tests, compiled desktop-control binary, or the WebRTC `.so`. Policy tests construct a desktop session without the helper; starting the helper still fails closed when the binary is missing.

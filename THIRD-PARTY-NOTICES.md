# Third-party notices

Original Jarvis source in this repository is licensed under the Apache License,
Version 2.0. See `LICENSE` and `NOTICE`.

The components below are bundled or derived from other work. They keep their
upstream licenses. Apache-2.0 does not relicense them.

## Three.js

- File: `assets/three.min.js`
- License: MIT
- Copyright: Copyright 2010-2023 Three.js Authors
- SPDX: MIT
- The bundled file already contains the upstream `@license` header.

```
MIT License

Copyright (c) 2010-2023 Three.js Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## LookAtMyQuant overlay patches

- Files:
  - `lamq_overlay/runtime_cuda/__init__.py`
  - `lamq_overlay/runtime_cuda/server.py`
  - `lamq_overlay/runtime_cuda/inkling/generate.py`
  - `lamq_overlay/runtime_cuda/inkling/think_cap.py`
- Status: Jarvis-maintained patches for a legacy LookAtMyQuant CUDA path.
  Upstream LookAtMyQuant sources are not bundled. These overlay files are
  derived from or written against that upstream tree.
- Upstream license: MIT
- Upstream copyright: Copyright (c) 2026 Shin Megami Boson
- Product Fast/Big text inference does not use this overlay.

```
MIT License

Copyright (c) 2026 Shin Megami Boson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Voice reference clip

- Files: `assets/tts/jarvis_ref.wav`, `assets/tts/jarvis_ref.txt`
- Role: local Qwen TTS speaker reference for the `jarvis` voice.
- Provenance recorded by the project: the WAV is a VoiceDesign-generated
  identity clip. Project notes state that no real person's recording was used.
- The Qwen3-TTS runtime that generated such clips is Apache-2.0 upstream and is
  **not** bundled here.
- This notice records provenance. It is not a warranty of exclusive ownership
  beyond the project's own generation of the clip.

## Project icons and UI assets

- Files: `assets/icons/`, `assets/app.html`, `assets/app.css`, `assets/js/`
- Status: shipped as Jarvis project assets. No separate third-party icon or
  stylesheet license was recorded in the source tree.

## Not bundled

The following are required or optional at runtime and are **not** included in
this repository or the Arch package:

| Component | Why it is external |
|-----------|--------------------|
| Qwen / other GGUF model weights | Large model files; users obtain them separately |
| `llama-server` / llama.cpp | Inference runtime built or installed by the user |
| Qwen TTS binary, talker, and codec | Optional local TTS runtime |
| Ollama and attachment Vision models | Optional chat-image path |
| `computer-use-mcp` helper binary | Desktop control fails closed when it is absent |
| WebRTC helper `.so` | Built locally when the optional library is present |
| Python packages from `requirements.txt` | Installed into a user virtual environment |

Python packages installed later by the user remain under their own licenses.
This file does not relicense those packages.

## Compatibility

No bundled component in this tree was found to require a license incompatible
with distributing the original Jarvis source under Apache-2.0. Third-party
files listed above remain under MIT or their recorded provenance. External
runtimes and model weights are outside this distribution.

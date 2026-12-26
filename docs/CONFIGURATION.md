# Configuration

Copy `.env.example` to `.env` and keep `.env` local. Empty keys in the template are placeholders.

A source checkout loads `./.env`. A package install loads `~/.config/jarvis/.env`. `jarvis-setup` creates that user file from the template when it is missing.

Important settings:

- `JARVIS_LLAMA_BIN`, `JARVIS_FAST_MODEL`, `JARVIS_BIG_MODEL`, `JARVIS_FAST_MMPROJ`: local inference files.
- `JARVIS_LLAMA_HOST` and `JARVIS_QWEN_TTS_HOST`: loopback only. The code rejects any other bind address.
- `JARVIS_LLAMA_PORT` default `8098`. `JARVIS_QWEN_TTS_PORT` default `8095`.
- `JARVIS_STT_DEVICE=cpu` keeps Whisper off the GPU used by Fast or Big.
- `JARVIS_TTS_BACKEND=qwen` uses the local Qwen TTS server when it is available, otherwise Edge TTS.
- `JARVIS_MEMORY_ROOT`: optional Obsidian vault. Tools may write only `Notes/` and `Facts/`.
- `JARVIS_FILE_ROOTS`: colon-separated roots for read-only file tools. The filesystem root is refused.
- `JARVIS_DESKTOP_CONTROL=0`: hides desktop tools.
- `JARVIS_SEARCH_PROVIDER=brave` requires `BRAVE_SEARCH_API_KEY` or `JARVIS_BRAVE_API_KEY`. The default search provider is `ddgs` and needs no key.
- `JARVIS_COMPUTER_USE_MCP`: optional path to the desktop-control helper binary.

Do not point writable memory or file roots at broad system directories. Do not store API keys in source files.

# Architecture

Jarvis is local-first. The Qt WebEngine UI talks to Python through a QWebChannel bridge.

```text
assets/js + assets/app.html
  -> Bridge in gui.py
  -> JarvisCore / LLMService
  -> ContextBuilder + ToolRegistry + InferenceFlight
  -> owned llama.cpp server on loopback

MemoryService -> SQLite archive and FTS, optional Obsidian vault
Voice -> STT -> Core -> TTS
Desktop tools -> DesktopSession, watchdog, portal, actor
```

## Main modules

- `main.py`: process start and single-instance behavior.
- `gui.py`: window, bridge slots, presentation, voice session wiring.
- `llm_service.py`: routing, streaming, and the tool loop.
- `llama_manager.py`: owns Fast or Big. Only one of those GPU models runs at a time.
- `qwen_tts_manager.py`: owns the local Qwen TTS server and starts it with Fast, not with Big.
- `stt_service.py`, `qwen_tts_service.py`, `tts_service.py`, `pcm_player.py`: speech input and playback.
- `memory_service.py`: chat archive, FTS, vault reads and writes.
- `context_builder.py`: token-budgeted prompt assembly.
- `tool_registry.py`: allowlisted tools only.
- `desktop_session.py`, `desktop_watchdog.py`, `desktop_actor.py`: desktop observation and gated input.
- `island_overlay.py`: F5 status island. It displays bridge state and does not start capture.

## Model routing

- Boot, Core, voice, and F2 use Fast.
- Chat and F3 use Big.
- A switch stops only a server Jarvis started, waits for the port and VRAM, then starts the target.
- Completions go through `InferenceFlight`. The server is not given extra concurrency to absorb overlapping requests.
- Fast and Big both start with `--jinja` so native OpenAI `tool_calls` work.
- Readiness requires non-empty assistant content with thinking disabled.

## Frontend

Scripts live under `assets/js/` and are concatenated by `gui._frontend_script()`. There is no bundler. Navigation is Core, Chat, and Gedächtnis.

## Legacy code

`lamq_manager.py`, `lamq_overlay/`, and `cua_agent.py` are not the product text path. The overlay in this repository contains only the Jarvis-maintained files. Upstream LookAtMyQuant sources are not bundled.

# Jarvis — Agent Instructions

Jarvis is a **local-first personal AI assistant**, not merely a chatbot.

## Permanent rules

- **Primary text models:** llama.cpp Fast/Big via owned `LlamaServerManager` (OpenAI-compatible). Fast = Qwen3.5-9B Q5_K_M; Big = Qwen4-35B-A3B Original Q4_K_M (shard 1). Do not reintroduce Ollama/`gpt-oss` or Inkling as the product text path unless explicitly requested.
- **Priorities:** stability, reliability, and correctness over new features.
- Keep implementations modular, focused, and maintainable.
- Avoid unnecessary dependencies, abstractions, and duplicated functionality.
- Preserve existing interfaces unless changing them is clearly justified.
- Add meaningful tests for changed behavior.
- Never claim untested behavior works.
- Before substantial work, read [`docs/PROJECT_STATE.md`](docs/PROJECT_STATE.md).
- Keep implementation reports concise and code-focused.
- After every substantial task, update [`docs/PROJECT_STATE.md`](docs/PROJECT_STATE.md) (replace obsolete status; do not append history dumps).

## Scope discipline

- Prefer the smallest change that fully solves the request.
- Do not invent an Agent Manager. Fast/Big dual GGUF is the approved text stack; do not add further primary models unless asked.
- Execute only tools registered in `tool_registry.py`; never `eval()` or arbitrary model-generated code.
- Archive transcripts: Bridge `append_chat_message` only. Long-term diary/facts: `remember_turn` only on finished turns. Never create empty archive chats on “Neuer Chat”.
- Manual chat titles (`title_state=manual`) must never be overwritten by auto-title paths.
- Application secrets stay in local `.env` (never commit).

## Desktop integration (KDE / XDG)

- Install via `scripts/install-desktop.sh` (user-local `.desktop` + hicolor icons + `~/.local/bin/jarvis`). Uninstall only those files with `scripts/uninstall-desktop.sh`.
- Launch with `start_jarvis.sh` or the menu entry — `Terminal=false`, no konsole/xterm wrapper.
- Keep `QApplication` identity as `Jarvis` / desktop file name `jarvis` so Wayland/X11 taskbar icons and pinning work.
- Autostart at login stays optional and **off by default**.
- Logs live under `${XDG_STATE_HOME:-~/.local/state}/jarvis/`; launcher rotates oversized `jarvis.log`. Startup failures use `notify-send` when available.
- `packaging/PKGBUILD` builds the experimental Arch package. Keep user config, models, and state outside the install prefix. Do not autostart privileged functions.

## Frontend

- UI is Qt WebEngine + QWebChannel. Keep the Bridge contract stable.
- Ship modular scripts under `assets/js/`; `gui._frontend_script()` concatenates them (no bundler).
- Do not revive the obsolete monolith `assets/app.js`.
- Core visual states must follow real Bridge `state` / `audio` events — no fake activity meters.
- Navigation is Core / Chat / Gedächtnis only. Archive + vault live under Gedächtnis tabs (Gespräche / Notizen / Fakten).
- Text inference is started via `llama_manager.LlamaServerManager` when missing (one GPU model at a time). Never terminate a server Jarvis did not own.
- Left-edge nav (`#menuZone` / `#sideMenu`) must stay pointer-interactive; never gate it behind boot `pointer-events: none`.
- Core is a faceted cyan lattice mind (`assets/js/core3d.js`). JARVIS wordmark sits in `.core-identity` below the stage — never covered by bloom/geometry. No clock/dial ticks, no white nucleus.
- Boot overlay is Core-view-scoped; finish only on `boot.ready`. Queue Bridge events until the page defines `jarvisEvent`.
- Fast boot default: `-ngl 99 -c 4096 --jinja --reasoning off`, plus `--mmproj` for `~/Models/JarvisModels/Vision/mmproj-Qwen3.5-9B-F16.gguf` when hash and VRAM admission succeed. Big: `-ngl auto --fit on --fit-target 1024 --lazy-mode auto --jinja --reasoning off -c 8192`. Never pass `-ot` with `--fit on`. Load Big via shard 1 only. Fast and Big both use `--jinja` so native OpenAI `tool_calls` work.
- Core/voice/F2 → Fast; Chat/F3 → Big. No automatic voice escalation to Big. Exclusive switch: stop owned server, wait for VRAM, then start target.
- Default `JARVIS_LAMQ_MAX_TOKENS=1024` on client completions (chat/tools/title/smoke). Chat may scale medium/high effort up to 1536/2048 via `max_tokens_for_effort`.
- Default `JARVIS_LAMQ_TEMP=0.35`. Readiness smoke must require non-empty `message.content` and `enable_thinking: false`.
- Empty chat completions with reasoning-only + `finish_reason=length` must raise a precise error and retry once with `enable_thinking: false` — never treat empty content as success.
- Prompt assembly goes through `context_builder.ContextBuilder` (token budget + rolling `chat_summaries` + FTS retrieval). Do not inject the whole archive into every request.
- Tool-schema token reserve must be derived from the actual schemas (`_tools_reserve_tokens`); never under-reserve with a fixed 384 when memory_* tools are enabled (~800+ tokens measured).
- Stream content tokens to the UI immediately inside `_tool_loop` — never buffer the full completion when tools are enabled. Bridge may coalesce post-TTFT chunks; the **first** visible token must still emit immediately. Frontend markdown may be rAF-throttled while streaming; final render on `assistantDone`.
- Performance evidence lives in `docs/PERFORMANCE_REPORT.md` / `scripts/perf_audit.py`. Do not invent GPU/VRAM numbers; if `nvidia-smi` fails, say so.
- Obsidian vault CRUD lives on `MemoryService` (`Notes/` / `Facts/` only) with backups + audit; expose via allowlisted `memory_*` tools only.
- All `/chat/completions` traffic goes through `inference_flight.InferenceFlight` (single-flight). Never raise server concurrency to “fix” 503s.
- Desktop Vision uses the Fast GGUF and its matching projector on the same llama.cpp server. Do not load Qwen3-VL-8B for ordinary Vision requests. Attachment Vision stays local Ollama (`VisionService`) with CPU offload (`num_gpu=0`) while Fast/Big holds the GPU. Do not load a second GPU model concurrently on 12 GB without measured free VRAM. Keep the 1024 MiB TTS admission gate.
- Vision prompts must prioritize visual accuracy and uncertainty labels; never encourage invented objects or duplicate tables.
- Chat drag-and-drop goes through Bridge `fetchDropImages` + `drop_ingest` (validated bytes). Never trust remote Content-Type or arbitrary filesystem paths.
- Vault `write_vault_note` must index FTS immediately so a new chat can retrieve Facts without waiting for background sync.
- Chat UI: no model name/ID chrome; keep composer minimal (attach, search, mic, compact reasoning, send).

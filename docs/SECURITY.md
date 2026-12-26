# Security

## Trust boundaries

Model output is untrusted. It can call only tools registered in `tool_registry.py`.

- File tools stay inside `JARVIS_FILE_ROOTS`, refuse traversal and outbound symlinks, and deny secret basenames and hard-link aliases of those names.
- Vault tools write only `Notes/` and `Facts/`. Markdown symlinks that resolve outside the vault are skipped.
- `open_url`, presentation, and external browser opens accept only public `http(s)` URLs after `url_safety.validate_public_http_url`.
- Local presentation refuses secret and system paths.
- The main WebEngine frame stays on the local shell. Embedded pages may navigate only to public `http(s)` URLs.
- Dropped remote images are validated by `drop_ingest.py` before use.

## Local model servers

Fast, Big, and Qwen TTS have no request authentication. The code accepts only loopback bind addresses: `127.0.0.1`, `localhost`, and `::1`. A same-user process can still call those local ports. Do not publish them on a LAN interface.

## Desktop control

Desktop observation does not arm keyboard or pointer input. Input starts only after an explicit desktop request and a current portal grant for app id `jarvis`.

- `Meta+Shift+F12` is the independent emergency stop.
- A stop latch blocks further input until a later explicit activation.
- A missing or unreadable grant stops input.
- Named clicks and coordinate clicks have separate confirmation and vision gates.
- Restore tokens stay in Secret Service and are not written to desktop-control logs.

Set `JARVIS_DESKTOP_CONTROL=0` on a shared or untrusted session.

## Secrets and local data

Keep `.env`, credentials, models, caches, logs, recordings, SQLite databases, vault data, and screenshots out of version control. `.env.example` contains placeholders only.

Local sockets used for interrupt and desktop control are created with owner-only permissions. Desktop-control state directories are owner-only.

## Reporting

Do not include credentials, private URLs, memory content, or screenshots in a report. Report vulnerabilities privately to the project maintainer. This repository does not publish a security contact address.

## License

Original Jarvis source is licensed under the Apache License, Version 2.0. See `LICENSE` and `THIRD-PARTY-NOTICES.md`.

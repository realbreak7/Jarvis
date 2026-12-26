# Public source audit notes

This tree is a source copy. It excludes local models, runtime state, logs, recordings, screenshots, caches, private vault and archive databases, credentials, host research reports, and compiled helper binaries.

Confirmed hardening carried in this copy includes loopback-only model binds, public-URL checks on presentation and search hits, secret-path refusal for local presentation and file tools, vault symlink refusal, owner-only desktop and interrupt sockets, desktop-control grant and stop-latch checks, fail-closed desktop actions when the helper binary is missing, and vault indexing that keeps a note written during an in-flight scan.

The public unit suite result for this copy was 715 tests, OK, with 2 optional LookAtMyQuant server tests skipped because that local checkout is not bundled.

Semgrep `p/default` on this copy: 52 findings, 0 errors. The remaining findings are local urllib calls, benchmark HTTP clients, owner-only permission tightening, SQL built only from bound placeholders, and the local Qt `qrc` WebChannel script without Subresource Integrity.

Gitleaks on this copy: 0 findings.

Accepted residuals:

- Local model HTTP APIs trust the loopback user and have no API key.
- Restart may adopt an orphan llama.cpp or TTS process that matches the expected model file.
- `cua_agent.py` is an unused OpenRouter path and is not the product desktop-control route.
- The `computer-use-mcp` binary and the WebRTC helper `.so` are not redistributed here.
- Original Jarvis source is licensed under Apache-2.0. Bundled third-party files keep their own licenses.

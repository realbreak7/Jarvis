# Project state

This public source tree is a local-first Qt WebEngine assistant with Fast/Big llama.cpp routing, optional local vision, voice, memory, and policy-gated desktop tools.

It contains no model artifacts, personal runtime state, host acceptance records, or performance captures. See [ARCHITECTURE.md](ARCHITECTURE.md), [INSTALLATION.md](INSTALLATION.md), [INSTALL_ARCH.md](INSTALL_ARCH.md), and [AUDIT.md](AUDIT.md).

The public unit suite for this copy completed with 721 tests, OK, and 2 skipped optional legacy ThinkCap server tests. An earlier full run failed one vault delete/move assertion; the same test then passed in isolation and the full suite passed on rerun.

Original Jarvis source is licensed under the Apache License, Version 2.0. Bundled third-party files keep their own licenses.

`v0.1.0-alpha1` is an experimental public preview. Full acoustic voice validation remains outstanding. Model weights and inference runtimes are not included.

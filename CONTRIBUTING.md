# Contributing

Original Jarvis source is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).

By submitting a contribution for inclusion in this repository, you agree that the contribution is licensed under Apache-2.0, unless you explicitly state otherwise.

Third-party files listed in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) keep their own licenses.

## Before you change code

1. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/SECURITY.md](docs/SECURITY.md).
2. Keep the existing module boundaries. Do not add a second primary text-model stack.
3. Execute only tools registered in `tool_registry.py`.
4. Do not commit `.env`, credentials, models, logs, recordings, databases, or screenshots.

## Tests

Run the offline unit suite from [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md). Add a regression test for every behavior change. Do not weaken desktop-control checks to make a test pass.

## Security reports

Follow [docs/SECURITY.md](docs/SECURITY.md). Do not open a public issue that contains secrets, private URLs, vault content, or screenshots.

# Desktop control

Jarvis can observe and operate a local KDE Plasma desktop through the chat and voice tool loop. Screenshot interpretation uses the resident Fast server and its Qwen3.5 projector. KWin and AT-SPI are the preferred observation path.

## Architecture

```text
Chat / Voice
  -> desktop_inspect / desktop_control / desktop_vision
    -> DesktopSession
      -> XDG desktop entries
      -> xdg-open
      -> KWin DBus
      -> computer-use-mcp
      -> local screenshot capture
      -> Fast llama-server with the Qwen3.5 projector
      -> AT-SPI named actions
      -> watchdog + EIS actor
```

Observation does not arm input. Pointer and keyboard input start only after an explicit desktop request. Silent restore of a stored portal session also requires the current PermissionStore grant for app id `jarvis`. Status reports that grant as `yes`, `no`, `missing`, or `unknown`, without resource IDs or token data. If the grant is missing, Jarvis does not reuse the restore token. A live revoke stops typing, releases held keys and buttons, and latches the watchdog.

Launch resolves an installed `.desktop` entry. `open` accepts a validated public `http(s)` URL or a path under the home directory, then calls `xdg-open`. Paths outside home and under `.ssh` or `.gnupg` are refused.

A launch or open result is successful only after a matching window or an active-window change is observed.

## Interrupt and emergency stop

Stop, voice stop, and `PgUp` share the bridge cancel path. That path stops TTS, cancels generation and tools, and interrupts desktop control.

`Meta+Shift+F12` is owned by the independent watchdog. It releases held input, closes the actor and MCP processes, and writes a stop latch. Restart, timeout, or reconnect does not clear that latch. A later user turn must activate desktop control again.

## Dependencies

- Helper binary expected at `vendor/computer-use-mcp/computer-use-mcp`
- Required SHA-256: `5440bf6784d4dc3cc69feb9afaaa05f5838fd5bfb34d7b35bdfa614245a8aedd`
- Optional override: `JARVIS_COMPUTER_USE_MCP`
- Disable tools: `JARVIS_DESKTOP_CONTROL=0`
- Host facilities used by the code: KDE Plasma, KWin DBus, `xdg-desktop-portal`, PipeWire, AT-SPI, `libei`, Secret Service / `secret-tool`
- Watchdog and actor start with `/usr/bin/python3`, because the Jarvis virtual environment is not assumed to provide PyGObject

The helper binary is not included in this repository. Desktop tools fail closed when it is missing or the checksum does not match.

## Vision

Desktop Vision uses the Fast server on loopback port 8098. Default model and projector paths are the `~/Models/...` values in `.env.example`. Disable the projector with `JARVIS_FAST_MMPROJ=0`.

`desktop_vision` can capture one monitor or `both`. Monitor names come from `desktop_inspect` mode `monitors`. A combined survey does not authorize a click.

Vision may propose a target. It cannot authorize a click. A click needs a stored vision result, a matching label, and a fresh recapture. An ungrounded target needs explicit confirmation in the user message.

Screenshots are not kept unless `JARVIS_DESKTOP_KEEP_SCREENSHOTS=1`. When they are kept, they are written under the user state directory with owner-only permissions.

## Use

Start Jarvis, then ask in chat or voice, for example:

- `Was ist gerade auf meinem Bildschirm geöffnet?`
- `Öffne KWrite.`
- `Öffne die Systemeinstellungen.`

Dangerous actions such as delete, send, purchase, password, or publish require an explicit confirmation in the user message.

## Troubleshooting

- Missing helper binary: install the expected file or set `JARVIS_COMPUTER_USE_MCP`.
- Input rejected after stop: send a new explicit desktop request.
- Logs: `${XDG_STATE_HOME:-~/.local/state}/jarvis/desktop-control/logs/`. Tokens are not written there.

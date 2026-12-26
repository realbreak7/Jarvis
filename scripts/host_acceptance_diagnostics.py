#!/usr/bin/env python3
"""Read-only host acceptance diagnostics for Jarvis (no mic recording, no notify-send).

Reports launcher/desktop wiring, PipeWire/audio device visibility, vault path,
LibreOffice presentation support, and log locations. Writes JSON under .cache.

Does NOT claim hardware acceptance (mic / Dolphin DnD). Does not send desktop
notifications or change system settings.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".cache" / "roadmap_exec" / "HOST_ACCEPTANCE_DIAGNOSTICS.json"
XDG_STATE = Path(os.environ.get("XDG_STATE_HOME") or (Path.home() / ".local" / "state"))
XDG_DATA = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
XDG_BIN = Path.home() / ".local" / "bin"


def _ok(value: bool, **extra: object) -> dict[str, object]:
    return {"ok": value, **extra}


def _which(name: str) -> str | None:
    return shutil.which(name)


def check_launcher() -> dict[str, object]:
    desktop_src = ROOT / "jarvis.desktop"
    launcher = ROOT / "start_jarvis.sh"
    installed_desktop = XDG_DATA / "applications" / "jarvis.desktop"
    link = XDG_BIN / "jarvis"
    text = desktop_src.read_text(encoding="utf-8") if desktop_src.is_file() else ""
    launcher_text = launcher.read_text(encoding="utf-8") if launcher.is_file() else ""
    link_target: str | None = None
    if link.exists() or link.is_symlink():
        try:
            link_target = str(link.resolve())
        except OSError:
            link_target = None
    venv_python = ROOT / ".venv" / "bin" / "python"
    launcher_exec = bool(launcher.stat().st_mode & stat.S_IXUSR) if launcher.is_file() else False
    return _ok(
        desktop_src.is_file()
        and launcher.is_file()
        and "Terminal=false" in text
        and venv_python.is_file()
        and launcher_exec,
        desktop_entry=str(desktop_src),
        terminal_false="Terminal=false" in text,
        startup_wmclass="StartupWMClass=jarvis" in text,
        exec_line=next((ln for ln in text.splitlines() if ln.startswith("Exec=")), None),
        launcher=str(launcher),
        launcher_executable=launcher_exec,
        launcher_uses_notify="notify-send" in launcher_text,
        launcher_rotates_logs="rotate_logs" in launcher_text,
        venv_python=str(venv_python),
        venv_python_exists=venv_python.is_file(),
        installed_desktop=str(installed_desktop),
        installed_desktop_exists=installed_desktop.is_file(),
        local_bin_jarvis=str(link),
        local_bin_exists=link.exists(),
        local_bin_resolves_to=link_target,
        local_bin_points_at_repo=bool(
            link_target and Path(link_target).resolve() == launcher.resolve()
        )
        if link_target
        else False,
    )


def check_notify() -> dict[str, object]:
    path = _which("notify-send")
    # Presence only — do not send a notification.
    return _ok(bool(path), notify_send=path, note="availability only; no notification sent")


def check_pipewire_and_audio() -> dict[str, object]:
    uid = os.getuid()
    sockets = {
        f"/run/user/{uid}/pipewire-0": False,
        f"/run/user/{uid}/pipewire-0-manager": False,
        f"/run/user/{uid}/pulse/native": False,
    }
    for path in list(sockets):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(0.5)
            s.connect(path)
            sockets[path] = True
        except OSError as exc:
            sockets[path] = {"ok": False, "error": str(exc)}
        else:
            sockets[path] = {"ok": True}
        finally:
            s.close()

    devices: dict[str, object] = {"ok": False}
    try:
        import sounddevice as sd

        hostapis = [{"index": i, "name": h.get("name")} for i, h in enumerate(sd.query_hostapis())]
        inputs = []
        outputs = []
        for i, dev in enumerate(sd.query_devices()):
            entry = {
                "index": i,
                "name": dev.get("name"),
                "max_input_channels": int(dev.get("max_input_channels") or 0),
                "max_output_channels": int(dev.get("max_output_channels") or 0),
                "default_samplerate": dev.get("default_samplerate"),
            }
            if entry["max_input_channels"] > 0:
                inputs.append(entry)
            if entry["max_output_channels"] > 0:
                outputs.append(entry)
        raw_default = sd.default.device
        try:
            default_device: object = [int(raw_default[0]), int(raw_default[1])]  # type: ignore[index]
        except Exception:  # noqa: BLE001
            default_device = str(raw_default)
        devices = {
            "ok": len(inputs) > 0,
            "hostapis": hostapis,
            "default_device": default_device,
            "input_device_count": len(inputs),
            "output_device_count": len(outputs),
            "inputs_sample": inputs[:8],
            "outputs_sample": outputs[:8],
            "note": "device visibility only; no stream opened / no recording",
        }
    except Exception as exc:  # noqa: BLE001
        devices = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    pw_ok = isinstance(sockets.get(f"/run/user/{uid}/pipewire-0"), dict) and sockets[
        f"/run/user/{uid}/pipewire-0"
    ].get("ok")
    return _ok(
        bool(pw_ok and devices.get("ok")),
        sockets=sockets,
        devices=devices,
        pactl=_which("pactl"),
        pw_cli=_which("pw-cli"),
    )


def check_vault() -> dict[str, object]:
    env_root = (os.environ.get("JARVIS_MEMORY_ROOT") or "").strip()
    default = Path.home() / "Obsidian" / "JarvisMemory"
    root = Path(env_root).expanduser() if env_root else default
    notes = root / "Notes"
    facts = root / "Facts"
    return _ok(
        root.is_dir(),
        configured_via="JARVIS_MEMORY_ROOT" if env_root else "default",
        root=str(root),
        exists=root.is_dir(),
        notes_dir=notes.is_dir(),
        facts_dir=facts.is_dir(),
        note="missing vault is soft-fail at runtime (vault_available=False); not hardware acceptance",
    )


def check_presentation_handlers() -> dict[str, object]:
    sys.path.insert(0, str(ROOT))
    from presentation_ingest import (  # noqa: WPS433
        _AUDIO_EXT,
        _IMAGE_EXT,
        _MARKDOWN_EXT,
        _OFFICE_EXT,
        _PDF_EXT,
        _TEXT_EXT,
        _VIDEO_EXT,
        libreoffice_bin,
    )

    lo = libreoffice_bin()
    return _ok(
        True,
        libreoffice=lo,
        libreoffice_available=bool(lo),
        supported_ext={
            "image": sorted(_IMAGE_EXT),
            "pdf": sorted(_PDF_EXT),
            "markdown": sorted(_MARKDOWN_EXT),
            "text": sorted(_TEXT_EXT),
            "office": sorted(_OFFICE_EXT),
            "video": sorted(_VIDEO_EXT),
            "audio": sorted(_AUDIO_EXT),
        },
        note="handler inventory only; Dolphin DnD remains physical",
    )


def check_logs_and_state() -> dict[str, object]:
    state = XDG_STATE / "jarvis"
    log = state / "jarvis.log"
    return _ok(
        True,
        state_dir=str(state),
        state_dir_exists=state.is_dir(),
        log_path=str(log),
        log_exists=log.is_file(),
        log_size_bytes=log.stat().st_size if log.is_file() else 0,
    )


def check_webpage_embed_limitation() -> dict[str, object]:
    """Document known XFO limitation from frontend contract (no live fetch)."""
    css_js = [
        ROOT / "assets" / "js" / "presentation.js",
        ROOT / "assets" / "app.css",
    ]
    fallback_copy = False
    for path in css_js:
        if path.is_file() and "einbetten" in path.read_text(encoding="utf-8", errors="replace"):
            fallback_copy = True
            break
    # Also scan concatenated frontend sources used by gui.
    assets_js = ROOT / "assets" / "js"
    if assets_js.is_dir() and not fallback_copy:
        for path in assets_js.glob("*.js"):
            text = path.read_text(encoding="utf-8", errors="replace")
            if "einbetten" in text or "X-Frame" in text or "presentationFallback" in text:
                fallback_copy = True
                break
    return _ok(
        fallback_copy,
        limitation="Sites sending X-Frame-Options / CSP frame-ancestors deny cannot embed in iframe",
        ui_fallback_present=fallback_copy,
        physical_check="HOST_ACCEPTANCE_CHECKLIST.md B7",
    )


def main() -> int:
    report: dict[str, object] = {
        "repo": str(ROOT),
        "cwd": os.getcwd(),
        "checks": {
            "launcher": check_launcher(),
            "notify_send": check_notify(),
            "pipewire_audio": check_pipewire_and_audio(),
            "memory_vault": check_vault(),
            "presentation_handlers": check_presentation_handlers(),
            "logs_state": check_logs_and_state(),
            "webpage_embed": check_webpage_embed_limitation(),
        },
        "classification": {
            "automated_safe": [
                "launcher Terminal=false + paths",
                "notify-send presence",
                "PipeWire socket + input device visibility (no record)",
                "vault path existence",
                "LibreOffice / MIME handler inventory",
                "log dir presence",
                "webpage embed fallback copy present in UI",
            ],
            "physical_required": [
                "Core mic 3-turn continuous (A1–A6)",
                "Dolphin→Chat DnD (B3–B6)",
                "Live boot notify on real failure (B2)",
                "Live XFO site open_url (B7)",
            ],
            "user_authorization": [
                "Notion Gesamtplan paste (D1–D2)",
                "Optional JARVIS_MEMORY_ROOT if vault not at default",
            ],
        },
    }
    checks = report["checks"]
    assert isinstance(checks, dict)
    report["automated_ok"] = all(
        bool(v.get("ok")) for v in checks.values() if isinstance(v, dict)
    )
    # Soft: vault missing should not fail the whole automated pack — recompute.
    hard = []
    for key, value in checks.items():
        if not isinstance(value, dict):
            continue
        if key == "memory_vault":
            continue  # soft
        hard.append(bool(value.get("ok")))
    report["automated_hard_ok"] = all(hard)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"\n[host-diag] wrote {OUT}", flush=True)
    print(
        "[host-diag] HARD_OK" if report["automated_hard_ok"] else "[host-diag] HARD_FAIL",
        flush=True,
    )
    return 0 if report["automated_hard_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

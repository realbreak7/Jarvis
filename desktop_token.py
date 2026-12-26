#!/usr/bin/env python3
"""Private one-shot RemoteDesktop restore-token store.

The token is kept in the user Secret Service. This module never prints it.
Production Jarvis uses this store for persistent portal restore.
"""
from __future__ import annotations

import json
import os
import stat
import subprocess
import time
from pathlib import Path

APP_ID = "jarvis"
PURPOSE = "xdg-remotedesktop-restore"
LABEL = "Jarvis RemoteDesktop restore token"
TOKEN_MAX_BYTES = 16 * 1024
STATE_DIR = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "jarvis" / "desktop-auth"
META_PATH = STATE_DIR / "restore-meta.json"


class TokenStoreError(RuntimeError):
    pass


def _ensure_private_dir() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(STATE_DIR, 0o700)
    mode = STATE_DIR.stat().st_mode
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise TokenStoreError("restore-token directory is not private")


def _valid(token: str) -> bool:
    raw = token.encode("utf-8")
    return bool(token) and len(raw) <= TOKEN_MAX_BYTES and "\0" not in token and "\n" not in token


def _secret_tool(args: list[str], stdin: bytes | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["secret-tool", *args],
        input=stdin,
        capture_output=True,
        check=False,
        timeout=20,
    )


def _write_meta(present: bool) -> None:
    _ensure_private_dir()
    payload = {
        "app_id": APP_ID,
        "store": "secret-service",
        "token_present": bool(present),
        "updated_at": time.time(),
    }
    tmp = META_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(META_PATH)
    os.chmod(META_PATH, 0o600)


def present() -> bool:
    result = _secret_tool(["lookup", "application", APP_ID, "purpose", PURPOSE])
    return result.returncode == 0 and bool(result.stdout)


def lookup() -> str | None:
    result = _secret_tool(["lookup", "application", APP_ID, "purpose", PURPOSE])
    if result.returncode != 0 or not result.stdout:
        return None
    try:
        token = result.stdout.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TokenStoreError("stored restore token is not valid UTF-8") from exc
    if not _valid(token):
        raise TokenStoreError("stored restore token has invalid content")
    return token


def clear() -> None:
    result = _secret_tool(["clear", "application", APP_ID, "purpose", PURPOSE])
    if result.returncode not in (0, 1):
        raise TokenStoreError("could not clear stored restore token")
    _write_meta(False)


def save(token: str) -> None:
    if not _valid(token):
        raise TokenStoreError("portal returned an invalid restore token")
    _ensure_private_dir()
    result = _secret_tool(
        ["store", "--label", LABEL, "application", APP_ID, "purpose", PURPOSE],
        stdin=token.encode("utf-8"),
    )
    if result.returncode != 0:
        raise TokenStoreError("could not store restore token in Secret Service")
    if not present():
        raise TokenStoreError("restore token was not retained by Secret Service")
    _write_meta(True)


def claim() -> str | None:
    token = lookup()
    if token is None:
        _write_meta(False)
        return None
    clear()
    return token


def public_status() -> dict:
    meta = {}
    if META_PATH.exists():
        try:
            meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
    grant = portal_grant_status()
    return {
        "app_id": APP_ID,
        "store": "secret-service",
        "directory": str(STATE_DIR),
        "directory_mode": oct(STATE_DIR.stat().st_mode & 0o777) if STATE_DIR.exists() else None,
        "token_present": present(),
        "meta_token_present": bool(meta.get("token_present")),
        "portal_grant": grant.get("permission"),
        "portal_granted": bool(grant.get("granted")),
        "portal_grant_readable": bool(grant.get("readable")),
    }


def summarize_remote_desktop_grants(permission_maps: list[dict]) -> dict:
    """Reduce PermissionStore maps to a public grant status. Resource IDs stay out."""
    found = False
    granted = False
    for apps in permission_maps:
        if not isinstance(apps, dict) or APP_ID not in apps:
            continue
        found = True
        values = apps.get(APP_ID) or []
        if isinstance(values, str):
            values = [values]
        if any(str(item) == "yes" for item in values):
            granted = True
    if granted:
        permission = "yes"
    elif found:
        permission = "no"
    else:
        permission = "missing"
    return {
        "readable": True,
        "granted": granted,
        "permission": permission,
        "app_id": APP_ID,
    }


def _portal_grant_status_dbus() -> dict:
    import dbus
    import dbus.mainloop.glib

    # The actor publishes status before the portal loop exists. A SessionBus
    # created without a main loop later breaks RemoteDesktop restore.
    dbus.mainloop.glib.DBusGMainLoop(set_as_default=True)
    bus = dbus.SessionBus()
    iface = dbus.Interface(
        bus.get_object("org.freedesktop.impl.portal.PermissionStore", "/org/freedesktop/impl/portal/PermissionStore"),
        "org.freedesktop.impl.portal.PermissionStore",
    )
    maps: list[dict] = []
    for resource_id in iface.List("remote-desktop"):
        permissions, _data = iface.Lookup("remote-desktop", str(resource_id))
        maps.append({str(app): [str(item) for item in values] for app, values in dict(permissions).items()})
    return summarize_remote_desktop_grants(maps)


def silent_restore_allowed(token_claimed: bool, grant: dict | None = None) -> bool:
    """Silent restore needs both a claimed token and a current portal grant."""
    status = grant if isinstance(grant, dict) else portal_grant_status()
    return bool(token_claimed) and bool(status.get("granted"))


def portal_grant_status() -> dict:
    """Read the portal RemoteDesktop grant for app id jarvis. Never returns resource IDs or tokens."""
    try:
        return _portal_grant_status_dbus()
    except Exception:
        pass
    try:
        from desktop_runtime import desktop_python

        helper = (
            "import json, desktop_token as token; "
            "print(json.dumps(token._portal_grant_status_dbus()))"
        )
        proc = subprocess.run(
            [desktop_python(), "-c", helper],
            cwd=str(Path(__file__).resolve().parent),
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
            if isinstance(payload, dict) and "granted" in payload:
                return {
                    "readable": bool(payload.get("readable")),
                    "granted": bool(payload.get("granted")),
                    "permission": str(payload.get("permission") or "unknown"),
                    "app_id": APP_ID,
                }
    except Exception:
        pass
    return {"readable": False, "granted": False, "permission": "unknown", "app_id": APP_ID}

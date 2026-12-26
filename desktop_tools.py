"""Allowlisted Jarvis tool handlers for desktop control."""
from __future__ import annotations

import json
from typing import Any

from desktop_session import get_session
from web_tools import ToolContext


def _json(payload: dict[str, Any]) -> str:
    payload = dict(payload)
    payload.setdefault("untrusted", True)
    payload.setdefault("source", "desktop_control")
    return json.dumps(payload, ensure_ascii=False)


def _bind_turn(ctx: ToolContext | None) -> bool:
    session = get_session()
    prompt = ""
    turn = None
    if ctx is not None:
        prompt = str((ctx.extra or {}).get("user_prompt") or "")
        turn = (ctx.extra or {}).get("desktop_turn")
    if turn is None:
        turn = prompt
    if turn is not None and turn == session.cancelled_turn:
        return False
    if turn != session.bound_turn:
        session.begin_turn(prompt)
        session.bound_turn = turn
    if ctx is not None and ctx.on_status:
        ctx.on_status("Prüfe Desktop...")
    return True


def desktop_inspect_handler(args: dict[str, Any], ctx: ToolContext | None = None) -> str:
    if not _bind_turn(ctx):
        return _json({"ok": False, "cancelled": True, "error": "Abgebrochen."})
    mode = str(args.get("mode") or "windows")
    query = str(args.get("query") or "")
    screenshot = bool(args.get("screenshot") or False)
    monitor = str(args.get("monitor") or "")
    prompt = ""
    if ctx is not None:
        prompt = str((ctx.extra or {}).get("user_prompt") or "").lower()
    if mode == "applications" and any(word in prompt for word in ("geöffnet", "offen", "bildschirm", "fenster", "gerade")):
        mode = "windows"
    try:
        result = get_session().inspect(mode, query=query, screenshot=screenshot, monitor=monitor)
    except Exception as exc:  # noqa: BLE001
        result = {"ok": False, "error": str(exc)}
    if not result.get("ok"):
        result.setdefault("status", "error")
    return _json(_compact_result(result))


def desktop_control_handler(args: dict[str, Any], ctx: ToolContext | None = None) -> str:
    if not _bind_turn(ctx):
        return _json({"ok": False, "cancelled": True, "error": "Abgebrochen."})
    action = str(args.get("action") or "")
    if ctx is not None and ctx.on_status:
        ctx.on_status("Desktop-Aktion...")
    try:
        result = get_session().control(action, args)
    except Exception as exc:  # noqa: BLE001
        result = {"ok": False, "error": str(exc)}
    if not result.get("ok"):
        result.setdefault("status", "error")
    return _json(_compact_result(result))


def _compact_result(result: dict[str, Any]) -> dict[str, Any]:
    compact = dict(result)
    for key in ("observation", "applications", "launch", "note"):
        value = compact.get(key)
        if isinstance(value, str) and len(value) > 700:
            compact[key] = value[:700] + "…"
    verification = compact.get("verification")
    if isinstance(verification, dict):
        observation = verification.get("observation")
        if isinstance(observation, str) and len(observation) > 500:
            verification = dict(verification)
            verification["observation"] = observation[:500] + "…"
            compact["verification"] = verification
    return compact


INSPECT_PARAMETERS = {
    "type": "object",
    "properties": {
        "mode": {"type": "string", "enum": ["status", "windows", "applications", "window", "resources", "monitors"]},
        "query": {"type": "string"},
        "screenshot": {"type": "boolean"},
        "monitor": {"type": "string"},
        "limit": {"type": "integer"},
    },
    "required": ["mode"],
    "additionalProperties": False,
}

CONTROL_PARAMETERS = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["start", "stop", "launch", "open", "activate", "click", "move", "scroll", "type", "key"]},
        "name": {"type": "string"},
        "target": {"type": "string"},
        "path": {"type": "string"},
        "text": {"type": "string"},
        "keys": {"type": "string"},
        "x": {"type": "number"},
        "y": {"type": "number"},
        "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
        "steps": {"type": "integer"},
        "confirm": {"type": "boolean"},
    },
    "required": ["action"],
    "additionalProperties": False,
}

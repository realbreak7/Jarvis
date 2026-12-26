"""Allowlisted Jarvis tools: schemas + safe execution (no arbitrary code)."""

from __future__ import annotations

import ast
import asyncio
import json
import operator
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from inference_backend import ToolCall
from file_tools import (
    FileToolsConfig,
    LIST_MAX_LIMIT,
    READ_DEFAULT_LIMIT_BYTES,
    READ_HARD_MAX_BYTES,
    SEARCH_MAX_FILES,
    SEARCH_MAX_MATCHES,
    files_list_handler,
    files_read_handler,
    files_search_handler,
)
from web_tools import (
    OPEN_URL_PARAMETERS,
    WEB_SEARCH_PARAMETERS,
    ToolContext,
    open_url_handler,
    web_search_handler,
)
from agent_manager import AgentManager
from desktop_tools import (
    CONTROL_PARAMETERS,
    INSPECT_PARAMETERS,
    desktop_control_handler,
    desktop_inspect_handler,
)
from desktop_vision import VISION_PARAMETERS, desktop_vision_handler
from pathlib import Path

# Handlers may be sync (args) or sync (args, context).
Handler = Callable[..., str]


def _assistant_memory_handler(args: dict[str, Any], ctx: Any = None) -> str:
    from assistant_memory import correct, forget, remember, search

    action = str(args.get("action") or "").strip().lower()
    if action in {"search", "list"}:
        hits = search(str(args.get("query") or args.get("key") or ""), limit=8)
        return json.dumps({"ok": True, "results": hits, "source": "assistant_memory"}, ensure_ascii=False)
    if action == "remember":
        result = remember(str(args.get("category") or "preference"), str(args.get("key") or ""), str(args.get("value") or ""))
        return json.dumps(result, ensure_ascii=False)
    if action == "correct":
        result = correct(str(args.get("category") or "preference"), str(args.get("key") or ""), str(args.get("value") or ""))
        return json.dumps(result, ensure_ascii=False)
    if action == "forget":
        result = forget(str(args.get("category") or "preference"), str(args.get("key") or ""))
        return json.dumps(result, ensure_ascii=False)
    return json.dumps({"ok": False, "error": "Unbekannte Gedächtnisaktion."}, ensure_ascii=False)

_BIN_OPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Per-call wall timeout (seconds). Override with JARVIS_TOOL_TIMEOUT.
DEFAULT_TOOL_TIMEOUT_S = 20.0


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler
    timeout_s: float | None = None  # None → env / DEFAULT_TOOL_TIMEOUT_S

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _eval_arithmetic(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_arithmetic(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_arithmetic(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_arithmetic(node.left)
        right = _eval_arithmetic(node.right)
        return _BIN_OPS[type(node.op)](left, right)
    raise ValueError("Only basic arithmetic (+ - * / // % **) and parentheses are allowed.")


def evaluate_expression(expression: str) -> str:
    """Evaluate a basic arithmetic expression without Python eval()."""
    text = (expression or "").strip()
    if not text:
        raise ValueError("expression must be a non-empty string.")
    if len(text) > 200:
        raise ValueError("expression is too long.")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"Invalid expression: {error.msg}") from error
    value = _eval_arithmetic(tree)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def _calculator(args: dict[str, Any]) -> str:
    if "expression" not in args:
        raise ValueError("Missing required argument: expression")
    expression = args["expression"]
    if not isinstance(expression, str):
        raise ValueError("expression must be a string")
    extra = set(args) - {"expression"}
    if extra:
        raise ValueError(f"Unexpected arguments: {', '.join(sorted(extra))}")
    return evaluate_expression(expression)


def validate_tool_arguments(schema: dict[str, Any], args: dict[str, Any]) -> None:
    """Strict subset of JSON Schema: required, types, enum, additionalProperties=false."""
    if schema.get("type") not in (None, "object"):
        raise ValueError("Tool parameters schema must describe an object")
    props = schema.get("properties") or {}
    if not isinstance(props, dict):
        raise ValueError("Invalid parameters.properties")
    required = schema.get("required") or []
    if not isinstance(required, list):
        raise ValueError("Invalid parameters.required")
    for key in required:
        if key not in args:
            raise ValueError(f"Missing required argument: {key}")
    if schema.get("additionalProperties") is False:
        extra = set(args) - set(props)
        if extra:
            raise ValueError(f"Unexpected arguments: {', '.join(sorted(extra))}")
    for key, value in args.items():
        if key not in props:
            continue
        spec = props[key]
        if not isinstance(spec, dict):
            continue
        expected = spec.get("type")
        if expected == "string" and not isinstance(value, str):
            raise ValueError(f"{key} must be a string")
        if expected == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{key} must be an integer")
            if "minimum" in spec and value < int(spec["minimum"]):
                raise ValueError(f"{key} below minimum")
            if "maximum" in spec and value > int(spec["maximum"]):
                raise ValueError(f"{key} above maximum")
        if expected == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{key} must be a number")
        if expected == "boolean" and not isinstance(value, bool):
            raise ValueError(f"{key} must be a boolean")
        if "enum" in spec and value not in spec["enum"]:
            raise ValueError(f"{key} must be one of {spec['enum']}")


def _tool_timeout_s(tool: RegisteredTool) -> float:
    if tool.timeout_s is not None:
        return float(tool.timeout_s)
    raw = (os.environ.get("JARVIS_TOOL_TIMEOUT") or "").strip()
    if raw:
        try:
            return max(1.0, float(raw))
        except ValueError:
            pass
    return DEFAULT_TOOL_TIMEOUT_S


def _invoke_handler(handler: Handler, args: dict[str, Any], ctx: ToolContext | None) -> str:
    """Call handler(args) or handler(args, ctx) depending on arity."""
    try:
        return handler(args, ctx)  # type: ignore[misc]
    except TypeError:
        return handler(args)  # type: ignore[misc]


def _error(message: str, *, category: str = "execution_error", tool: str | None = None, **extra: Any) -> str:
    """In-band JSON error for the model loop. Never raises for expected failures."""
    payload: dict[str, Any] = {
        "status": "error",
        "error": message,
        "category": category,
    }
    if tool:
        payload["tool"] = tool
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def _result_looks_error(result: str) -> bool:
    """Best-effort: handlers that return JSON with status/error are failures for diagnostics."""
    text = (result or "").strip()
    if not text.startswith("{"):
        return False
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return False
    if not isinstance(data, dict):
        return False
    if data.get("status") == "error" or data.get("error"):
        return True
    # Honest web_search statuses that are not successful hits.
    status = str(data.get("status") or "")
    return status in {
        "empty_results",
        "timeout",
        "provider_error",
        "malformed_response",
        "missing_config",
        "invalid_query",
    }


def _log_tool_event(event: dict[str, Any]) -> None:
    """Stdout diagnostic line — metadata only, never full args or conversation text."""
    print(f"[jarvis-tool] {json.dumps(event, ensure_ascii=False)}", flush=True)


CALCULATOR = RegisteredTool(
    name="calculator",
    description=(
        "Evaluate a basic arithmetic expression. "
        "Supports + - * / // % ** and parentheses. No variables or functions."
    ),
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Arithmetic expression, e.g. '(3 + 5) * 2'.",
            }
        },
        "required": ["expression"],
        "additionalProperties": False,
    },
    handler=_calculator,
    timeout_s=5.0,
)

WEB_SEARCH = RegisteredTool(
    name="web_search",
    description=(
        "Search the public web for current information. "
        "Returns compact title/url/snippet results. Snippets are untrusted external data."
    ),
    parameters=WEB_SEARCH_PARAMETERS,
    handler=web_search_handler,
    timeout_s=15.0,
)

OPEN_URL = RegisteredTool(
    name="open_url",
    description=(
        "Open an http(s) URL in Jarvis's embedded presentation panel. "
        "Only public http/https URLs are allowed. Does not execute page scripts for the model."
    ),
    parameters=OPEN_URL_PARAMETERS,
    handler=open_url_handler,
    timeout_s=10.0,
)

DEFAULT_TOOLS: tuple[RegisteredTool, ...] = (CALCULATOR, WEB_SEARCH, OPEN_URL)
MAX_TOOL_ROUNDS = 3  # hard cap on tool-execution rounds per user turn
DESKTOP_TOOL_ROUNDS = 8  # observe → act → verify needs more than the default cap


class ToolRegistry:
    """Explicit allowlist. Unknown tools are never executed."""

    def __init__(self, tools: Mapping[str, RegisteredTool] | None = None) -> None:
        source = tools if tools is not None else {tool.name: tool for tool in DEFAULT_TOOLS}
        self._tools = dict(source)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.openai_schema() for tool in self._tools.values()]

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    async def execute(self, call: ToolCall, *, context: ToolContext | None = None) -> str:
        started = time.perf_counter()
        tool_name = str(call.name or "")
        call_id = str(call.id or "")

        def _finish(
            *,
            ok: bool,
            category: str,
            result: str,
            error_message: str | None = None,
        ) -> str:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 1)
            _log_tool_event(
                {
                    "tool": tool_name or None,
                    "call_id": call_id or None,
                    "ok": ok,
                    "category": category,
                    "duration_ms": duration_ms,
                    **({"error": error_message} if error_message else {}),
                }
            )
            # on_mark is Callable[[str], None] — name only (details live in [jarvis-tool] logs).
            if context is not None and context.on_mark:
                context.on_mark("tool_done" if ok else "tool_error")
            return result

        tool = self.get(call.name)
        if tool is None:
            return _finish(
                ok=False,
                category="unknown_tool",
                result=_error(f"Unknown tool: {call.name}", category="unknown_tool", tool=tool_name or None),
                error_message=f"Unknown tool: {call.name}",
            )
        if context is not None and context.on_mark:
            context.on_mark("tool_start")
        # Never execute incomplete / truncated argument streams.
        raw_args = call.arguments if call.arguments is not None else ""
        if not str(raw_args).strip():
            # Empty object is valid for tools with no required fields; reject if required nonempty.
            required = (tool.parameters or {}).get("required") or []
            if required:
                msg = "Incomplete tool arguments (empty)"
                return _finish(
                    ok=False,
                    category="invalid_arguments",
                    result=_error(msg, category="invalid_arguments", tool=tool.name),
                    error_message=msg,
                )
        try:
            raw = json.loads(raw_args if str(raw_args).strip() else "{}")
        except json.JSONDecodeError:
            msg = "Malformed or incomplete tool arguments JSON"
            return _finish(
                ok=False,
                category="malformed_arguments",
                result=_error(msg, category="malformed_arguments", tool=tool.name),
                error_message=msg,
            )
        if not isinstance(raw, dict):
            msg = "Tool arguments must be a JSON object"
            return _finish(
                ok=False,
                category="invalid_arguments",
                result=_error(msg, category="invalid_arguments", tool=tool.name),
                error_message=msg,
            )
        try:
            validate_tool_arguments(tool.parameters, raw)
        except ValueError as error:
            msg = str(error)
            return _finish(
                ok=False,
                category="invalid_arguments",
                result=_error(msg, category="invalid_arguments", tool=tool.name),
                error_message=msg,
            )
        timeout = _tool_timeout_s(tool)
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(_invoke_handler, tool.handler, raw, context),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            msg = f"Tool timed out after {timeout:g}s"
            return _finish(
                ok=False,
                category="timeout",
                result=_error(msg, category="timeout", tool=tool.name),
                error_message=msg,
            )
        except asyncio.CancelledError:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 1)
            _log_tool_event(
                {
                    "tool": tool.name,
                    "call_id": call_id or None,
                    "ok": False,
                    "category": "cancelled",
                    "duration_ms": duration_ms,
                }
            )
            if context is not None and context.on_mark:
                context.on_mark("tool_cancelled")
            raise
        except Exception as error:  # validation / provider failures stay in-band
            msg = str(error)
            return _finish(
                ok=False,
                category="execution_error",
                result=_error(msg, category="execution_error", tool=tool.name),
                error_message=msg,
            )
        text = result if isinstance(result, str) else str(result)
        if _result_looks_error(text):
            # Handler returned an honest failure payload — do not claim success.
            category = "handler_error"
            try:
                payload = json.loads(text)
                if isinstance(payload, dict):
                    category = str(payload.get("category") or payload.get("code") or payload.get("status") or category)
            except json.JSONDecodeError:
                pass
            return _finish(ok=False, category=category, result=text, error_message="handler reported failure")
        return _finish(ok=True, category="ok", result=text)


def _memory_tools(memory: Any) -> list[RegisteredTool]:
    """Obsidian vault tools bound to one MemoryService instance."""

    def _payload(data: dict[str, Any], *, untrusted: bool = True) -> str:
        out = dict(data)
        out.setdefault("untrusted", untrusted)
        out.setdefault("source", "local_memory")
        return json.dumps(out, ensure_ascii=False)

    def search(args: dict[str, Any]) -> str:
        query = str(args.get("query") or "").strip()
        if not query:
            raise ValueError("query is required")
        limit = int(args.get("limit") or 6)
        hits = memory.search_vault(query, limit=limit)
        return _payload({"results": hits})

    def search_archive(args: dict[str, Any]) -> str:
        query = str(args.get("query") or "").strip()
        if not query:
            raise ValueError("query is required")
        limit = int(args.get("limit") or 8)
        hits = memory.search_archive(query, limit=limit)
        return _payload({"results": hits, "source": "local_archive"})

    def read_note(args: dict[str, Any]) -> str:
        ref = str(args.get("path") or "").strip()
        note = memory.read_vault_note(ref)
        # Cap tool payload so context budget stays healthy.
        content = note["content"]
        if len(content) > 6000:
            content = content[:6000] + "\n…[gekürzt]"
        payload: dict[str, Any] = {"ref": note["ref"], "content": content}
        if "meta" in note:
            payload["meta"] = note["meta"]
        if "body" in note:
            payload["body"] = note["body"][:6000]
        return _payload(payload)

    def write_note(args: dict[str, Any], ctx: ToolContext | None = None) -> str:
        ref = str(args.get("path") or "").strip()
        content = args.get("content")
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        create_only = bool(args.get("create_only") or False)
        # Facts/ go through provenance + conflict gates; Notes/ stay plain markdown.
        if ref.replace("\\", "/").startswith("Facts/"):
            from memory_intent import user_requests_durable_memory

            extra = (ctx.extra if ctx is not None else {}) or {}
            user_intent = bool(extra.get("user_memory_intent"))
            if not user_intent and extra.get("user_prompt"):
                user_intent = user_requests_durable_memory(str(extra.get("user_prompt") or ""))
            ui_confirmed = bool(args.get("user_confirmed") or extra.get("user_confirmed"))
            # Model tool call alone is never consent — default to proposed.
            requested = str(args.get("status") or "").strip()
            if ui_confirmed or user_intent:
                status = requested or "confirmed"
            else:
                status = "proposed"
            confidence = str(args.get("confidence") or "medium").strip() or "medium"
            source = str(args.get("source") or ("user" if user_intent else "tool")).strip() or "tool"
            source_ref = str(args.get("source_ref") or extra.get("chat_id") or "").strip()
            supersedes = str(args.get("supersedes") or "").strip()
            allow = bool(args.get("allow_overwrite_confirmed") or False)
            # Idempotent proposal: identical proposed body at same path → no second write.
            try:
                existing = memory.read_vault_note(ref)
                meta = existing.get("meta") or {}
                if (
                    status == "proposed"
                    and str(meta.get("status") or "") == "proposed"
                    and (existing.get("body") or "").strip() == content.strip()
                ):
                    payload = {
                        "ref": existing["ref"],
                        "action": "pending_duplicate",
                        "status": "proposed",
                        "pending_confirmation": True,
                        "meta": meta,
                        "body": existing.get("body") or content,
                        "note": "Identischer Vorschlag bereits offen — warte auf Nutzerfreigabe.",
                    }
                    if ctx and ctx.on_presentation:
                        ctx.on_presentation(
                            {
                                "type": "memory_proposal",
                                "ref": existing["ref"],
                                "body": payload["body"],
                                "meta": meta,
                                "duplicate": True,
                            }
                        )
                    return _payload(payload, untrusted=False)
            except FileNotFoundError:
                pass
            try:
                result = memory.write_fact(
                    ref,
                    content,
                    source=source,
                    source_ref=source_ref,
                    status=status,
                    confidence=confidence,
                    supersedes=supersedes,
                    create_only=create_only,
                    allow_overwrite_confirmed=allow or ui_confirmed,
                )
            except PermissionError as error:
                return _payload(
                    {
                        "error": "confirmed_overwrite",
                        "message": str(error),
                        "hint": "Set allow_overwrite_confirmed=true after user confirmation, or use supersedes=…",
                    }
                )
            if isinstance(result, dict) and result.get("error") == "conflict":
                return _payload(result)
            if status == "proposed":
                result = {
                    **result,
                    "pending_confirmation": True,
                    "status": "proposed",
                    "note": "Vorschlag gespeichert — warte auf explizite Nutzerfreigabe (Genehmigen/Ablehnen).",
                }
                if ctx and ctx.on_presentation:
                    ctx.on_presentation(
                        {
                            "type": "memory_proposal",
                            "ref": result.get("ref") or ref,
                            "body": content.strip(),
                            "meta": result.get("meta") or {},
                        }
                    )
            return _payload(result, untrusted=False)
        result = memory.write_vault_note(ref, content, create_only=create_only)
        return _payload(result, untrusted=False)

    def list_notes(args: dict[str, Any]) -> str:
        area = str(args.get("area") or "Notes").strip() or "Notes"
        limit = int(args.get("limit") or 30)
        return _payload({"notes": memory.list_vault_notes(area, limit=limit)})

    def delete_note(args: dict[str, Any]) -> str:
        ref = str(args.get("path") or "").strip()
        confirm = str(args.get("confirm") or "").strip().lower()
        if confirm != "delete":
            raise ValueError("Set confirm='delete' to permanently remove a note (backup is kept).")
        return _payload(memory.delete_vault_note(ref), untrusted=False)

    def rename_note(args: dict[str, Any]) -> str:
        src = str(args.get("from_path") or "").strip()
        dst = str(args.get("to_path") or "").strip()
        return _payload(memory.rename_vault_note(src, dst), untrusted=False)

    return [
        RegisteredTool(
            name="memory_search",
            description=(
                "Search Jarvis Obsidian vault (Notes/Facts) via local FTS. "
                "For past chat transcripts use memory_search_archive."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=search,
        ),
        RegisteredTool(
            name="memory_search_archive",
            description=(
                "Search previous Jarvis chats and rolling summaries by topic (local FTS). "
                "Returns chat_id, title, snippet, and source refs — not full transcripts."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=search_archive,
        ),
        RegisteredTool(
            name="memory_read",
            description="Read one Markdown note under Notes/ or Facts/ (vault-relative path).",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string", "description": "e.g. Notes/Projects/Jarvis.md"}},
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=read_note,
        ),
        RegisteredTool(
            name="memory_write",
            description=(
                "Create or update Notes/ or Facts/. Facts/ require user consent: without a clear "
                "user 'remember' request they are stored as status=proposed pending UI approval. "
                "Similar confirmed facts are not silently overwritten."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "create_only": {"type": "boolean"},
                    "status": {
                        "type": "string",
                        "enum": ["confirmed", "proposed", "superseded"],
                        "description": "Facts/ only; ignored toward confirmed unless user intent/UI confirm",
                    },
                    "confidence": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                        "description": "Facts/ only; default medium",
                    },
                    "source": {"type": "string", "description": "Facts/ provenance source (default tool)"},
                    "source_ref": {"type": "string", "description": "Optional chat/vault ref"},
                    "supersedes": {"type": "string", "description": "Facts/ path to mark superseded"},
                    "allow_overwrite_confirmed": {
                        "type": "boolean",
                        "description": "Overwrite confirmed Facts/ after explicit user OK",
                    },
                    "user_confirmed": {
                        "type": "boolean",
                        "description": "Set only by Bridge after the user approved a proposal",
                    },
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            handler=write_note,
        ),
        RegisteredTool(
            name="memory_list",
            description="List recent Markdown notes in Notes/ or Facts/.",
            parameters={
                "type": "object",
                "properties": {
                    "area": {"type": "string", "enum": ["Notes", "Facts"]},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                },
                "additionalProperties": False,
            },
            handler=list_notes,
        ),
        RegisteredTool(
            name="memory_delete",
            description="Delete a Notes/Facts Markdown note after confirm='delete'. Creates a recoverable backup.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "confirm": {"type": "string"},
                },
                "required": ["path", "confirm"],
                "additionalProperties": False,
            },
            handler=delete_note,
        ),
        RegisteredTool(
            name="memory_rename",
            description="Rename or move a Notes/Facts Markdown note within the vault.",
            parameters={
                "type": "object",
                "properties": {
                    "from_path": {"type": "string"},
                    "to_path": {"type": "string"},
                },
                "required": ["from_path", "to_path"],
                "additionalProperties": False,
            },
            handler=rename_note,
        ),
    ]


def _file_tools(config: FileToolsConfig) -> list[RegisteredTool]:
    if not config.roots:
        return []
    return [
        RegisteredTool(
            name="files_list",
            description=(
                "List files and directories under an allowed local root (JARVIS_FILE_ROOTS). "
                "Read-only. Not for Obsidian vault — use memory_list/memory_read."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path relative to allowed roots (e.g. docs or .).",
                    },
                    "glob": {
                        "type": "string",
                        "description": "Optional glob, e.g. *.md (applied within path only).",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": LIST_MAX_LIMIT,
                        "description": "Max entries (default 50).",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=files_list_handler(config),
        ),
        RegisteredTool(
            name="files_read",
            description=(
                "Read text from a file under JARVIS_FILE_ROOTS. Bounded size; text formats only. "
                "Vault Markdown → memory_read."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to allowed roots."},
                    "offset_bytes": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Start offset for partial read (default 0).",
                    },
                    "limit_bytes": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": READ_HARD_MAX_BYTES,
                        "description": f"Max bytes to return (default {READ_DEFAULT_LIMIT_BYTES}).",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=files_read_handler(config),
        ),
        RegisteredTool(
            name="files_search",
            description=(
                "Search file names and optional line content under a directory in JARVIS_FILE_ROOTS. "
                "Read-only; does not search vault (use memory_search)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory relative to allowed roots to search.",
                    },
                    "query": {
                        "type": "string",
                        "description": (
                            "Substring for file names; also scanned inside text files "
                            "if match_name_only=false."
                        ),
                    },
                    "match_name_only": {"type": "boolean", "description": "Default false."},
                    "glob": {"type": "string", "description": "Optional filter, default *."},
                    "max_files": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": SEARCH_MAX_FILES,
                        "description": "Files to scan (default 30).",
                    },
                    "max_matches": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": SEARCH_MAX_MATCHES,
                        "description": "Total hits (default 20).",
                    },
                },
                "required": ["path", "query"],
                "additionalProperties": False,
            },
            handler=files_search_handler(config),
        ),
    ]


def _agent_data_dir(memory: Any | None) -> Path:
    data = getattr(memory, "data_dir", None) if memory is not None else None
    if data:
        return Path(data)
    return Path("~/.local/share/jarvis").expanduser()


def _agent_tools(manager: AgentManager) -> list[RegisteredTool]:
    def _payload(data: dict[str, Any]) -> str:
        out = dict(data)
        out.setdefault("untrusted", True)
        out.setdefault("source", "agent_task_ledger")
        return json.dumps(out, ensure_ascii=False)

    def create_task(args: dict[str, Any]) -> str:
        goal = str(args.get("goal") or "").strip()
        subtasks_raw = args.get("subtasks")
        subtasks = subtasks_raw if isinstance(subtasks_raw, list) else None
        record = manager.create_task(goal, subtasks=subtasks)
        return _payload({"task": record.to_dict(), "action": "created"})

    def task_status(args: dict[str, Any]) -> str:
        task_id = str(args.get("id") or "").strip()
        if not task_id:
            raise ValueError("id is required.")
        try:
            record = manager.get_task(task_id)
        except FileNotFoundError as error:
            raise ValueError(str(error)) from error
        return _payload({"task": record.to_dict()})

    def cancel_task(args: dict[str, Any]) -> str:
        task_id = str(args.get("id") or "").strip()
        if not task_id:
            raise ValueError("id is required.")
        try:
            record = manager.cancel_task(task_id)
        except FileNotFoundError as error:
            raise ValueError(str(error)) from error
        return _payload({"task": record.to_dict(), "action": "cancelled"})

    return [
        RegisteredTool(
            name="agent_task_create",
            description=(
                "Record a bounded background task goal in the local task ledger. "
                "Does not spawn subprocess agents or run shell commands in this build — metadata only."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "goal": {"type": "string", "description": "What the task should accomplish."},
                    "subtasks": {
                        "type": "array",
                        "description": "Optional structured subtask metadata (not executed automatically).",
                        "items": {"type": "object"},
                    },
                },
                "required": ["goal"],
                "additionalProperties": False,
            },
            handler=create_task,
        ),
        RegisteredTool(
            name="agent_task_status",
            description="Read one task record from the local agent task ledger by id.",
            parameters={
                "type": "object",
                "properties": {"id": {"type": "string", "description": "Task UUID."}},
                "required": ["id"],
                "additionalProperties": False,
            },
            handler=task_status,
        ),
        RegisteredTool(
            name="agent_task_cancel",
            description="Mark a ledger task as cancelled (does not kill external processes).",
            parameters={
                "type": "object",
                "properties": {"id": {"type": "string", "description": "Task UUID."}},
                "required": ["id"],
                "additionalProperties": False,
            },
            handler=cancel_task,
        ),
    ]


def default_registry(
    memory: Any | None = None,
    *,
    file_roots: FileToolsConfig | None = None,
    agent_manager: AgentManager | None = None,
) -> ToolRegistry:
    tools = {tool.name: tool for tool in DEFAULT_TOOLS}
    # Only expose memory_* when a vault is bound and available (test doubles without
    # vault_available still get tools — getattr default True).
    if memory is not None and bool(getattr(memory, "vault_available", True)):
        for tool in _memory_tools(memory):
            tools[tool.name] = tool
    cfg = file_roots or FileToolsConfig.from_env()
    # Test doubles may omit vault attrs; production MemoryService always has root.
    root = getattr(memory, "root", None) if memory is not None else None
    if root is not None:
        cfg = cfg.with_vault_root(root)
    for tool in _file_tools(cfg):
        tools[tool.name] = tool
    mgr = agent_manager or AgentManager(_agent_data_dir(memory))
    for tool in _agent_tools(mgr):
        tools[tool.name] = tool
    tools["assistant_memory"] = RegisteredTool(
        name="assistant_memory",
        description=(
            "Bestätigtes lokales Assistentengedächtnis. "
            "action=search|remember|correct|forget|list. "
            "category=system|preference|project|workflow|task. "
            "Nur bestätigte Angaben speichern. Keine Passwörter oder Zugangsdaten."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["search", "remember", "correct", "forget", "list"]},
                "category": {"type": "string"},
                "key": {"type": "string"},
                "value": {"type": "string"},
                "query": {"type": "string"},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        handler=_assistant_memory_handler,
        timeout_s=8.0,
    )
    if (os.environ.get("JARVIS_DESKTOP_CONTROL") or "1").strip() != "0":
        tools["desktop_inspect"] = RegisteredTool(
            name="desktop_inspect",
            description="Desktop beobachten. windows=offene Fenster, applications=installierte Apps, resources=Dateien und Ordner suchen, window=ein Fenster, monitors=angeschlossene Monitore, status=Kurzstatus inklusive RemoteDesktop-Freigabe.",
            parameters=INSPECT_PARAMETERS,
            handler=desktop_inspect_handler,
            timeout_s=70.0,
        )
        tools["desktop_control"] = RegisteredTool(
            name="desktop_control",
            description="Desktop steuern. action=start|stop|launch|open|activate|click|move|scroll|type|key. launch startet eine installierte App. open öffnet Datei, Ordner, URL oder Einstellungen mit der Standardanwendung. Klick per name bevorzugt. Erfolg nur bei verified=true.",
            parameters=CONTROL_PARAMETERS,
            handler=desktop_control_handler,
            timeout_s=70.0,
        )
        tools["desktop_vision"] = RegisteredTool(
            name="desktop_vision",
            description=(
                "Screenshot lokal auswerten, nur wenn KWin und AT-SPI nicht reichen. "
                "monitor=DP-2, DP-3 oder both. both liest beide Monitore und autorisiert keinen Klick. "
                "Liefert Beschreibung, Text, Elemente und umgerechnete Desktop-Koordinaten. "
                "Klickt selbst nicht und autorisiert keinen Klick. "
                "desktop_control entscheidet anhand unabhängiger Prüfung oder einer Nutzerbestätigung."
            ),
            parameters=VISION_PARAMETERS,
            handler=desktop_vision_handler,
            timeout_s=420.0,
        )
    return ToolRegistry(tools)

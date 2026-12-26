"""Stdio client for the vendored computer-use-mcp backend.

Screenshots are not kept by default and image bytes are never returned to the model.
"""
from __future__ import annotations

import hashlib
import json
import os
import select
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
EXPECTED_SHA256 = "5440bf6784d4dc3cc69feb9afaaa05f5838fd5bfb34d7b35bdfa614245a8aedd"
VENDOR_BIN = ROOT / "vendor" / "computer-use-mcp" / "computer-use-mcp"
CACHE_BIN = ROOT / ".cache/research/desktop/npm-computer-use-mcp/unpacked/package/vendor/bin/computer-use-mcp"


class DesktopMcpError(RuntimeError):
    pass


def resolve_mcp_binary() -> Path:
    override = (os.environ.get("JARVIS_COMPUTER_USE_MCP") or "").strip()
    candidates = [Path(override).expanduser()] if override else []
    candidates.extend([VENDOR_BIN, CACHE_BIN])
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    raise DesktopMcpError("computer-use-mcp Binary fehlt. Erwartet unter vendor/computer-use-mcp/.")


def verify_mcp_binary(path: Path) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise DesktopMcpError("computer-use-mcp Binary hat eine unerwartete Prüfsumme.")


def _redact_content(content: Any, *, keep_image: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    texts: list[str] = []
    image_meta: dict[str, Any] = {"screenshot": False}
    items = content if isinstance(content, list) else []
    cleaned: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "image" or "data" in item and str(item.get("mimeType") or "").startswith("image/"):
            data = str(item.get("data") or "")
            image_meta = {
                "screenshot": True,
                "mime": item.get("mimeType") or "image/png",
                "bytes_b64": len(data),
                "kept": False,
            }
            if keep_image and data:
                image_meta["image_b64"] = data
            cleaned.append({"type": "text", "text": f"[Screenshot erfasst, {len(data)} Base64-Zeichen, nicht dauerhaft gespeichert.]"})
            continue
        text = str(item.get("text") or "")
        texts.append(text)
        cleaned.append({"type": "text", "text": text})
    return cleaned, {"texts": texts, **image_meta}


class DesktopMcpClient:
    def __init__(self, binary: Path | None = None) -> None:
        # Resolve on start so policy checks can construct a session before the helper is installed.
        self.binary = binary
        self.process: subprocess.Popen[str] | None = None
        self._next_id = 1
        self._stderr_path: Path | None = None
        self._stderr_handle = None

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self, log_dir: Path) -> None:
        if self.running:
            return
        if self.binary is None:
            self.binary = resolve_mcp_binary()
        if self.binary.resolve() in {VENDOR_BIN.resolve(), CACHE_BIN.resolve()}:
            verify_mcp_binary(self.binary)
        log_dir.mkdir(parents=True, exist_ok=True)
        self._stderr_path = log_dir / "mcp_stderr.txt"
        self._stderr_handle = open(self._stderr_path, "a", encoding="utf-8")
        stderr = self._stderr_handle
        env = os.environ.copy()
        env["COMPUTER_USE_MCP_PERSIST_PORTAL"] = "0"
        self.process = subprocess.Popen(
            [str(self.binary), "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
            bufsize=1,
            env=env,
        )
        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "jarvis", "version": "1"},
            },
            timeout_s=20,
        )
        self._notify("notifications/initialized")

    def stop(self) -> None:
        proc = self.process
        self.process = None
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream:
                    stream.close()
            except Exception:
                pass
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)
        if self._stderr_handle is not None:
            try:
                self._stderr_handle.close()
            except Exception:
                pass
            self._stderr_handle = None

    def call(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        timeout_s: float = 45.0,
        *,
        keep_image: bool = False,
    ) -> dict[str, Any]:
        if not self.running:
            raise DesktopMcpError("Desktop-Backend ist nicht gestartet.")
        response = self._request(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
            timeout_s=timeout_s,
        )
        if response.get("error"):
            raise DesktopMcpError(str(response["error"]))
        result = response.get("result") or {}
        cleaned, meta = _redact_content(result.get("content"), keep_image=keep_image)
        text = "\n".join(meta.get("texts") or [])
        public_meta = {k: v for k, v in meta.items() if k not in {"texts", "image_b64"}}
        payload = {
            "ok": not bool(result.get("isError")),
            "is_error": bool(result.get("isError")),
            "text": text,
            "content": cleaned,
            "screenshot": bool(meta.get("screenshot")),
            "screenshot_meta": public_meta,
        }
        if keep_image and meta.get("image_b64"):
            payload["image_b64"] = meta["image_b64"]
            payload["image_mime"] = meta.get("mime") or "image/png"
        return payload

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        assert self.process and self.process.stdin
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def _request(self, method: str, params: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        assert self.process and self.process.stdin and self.process.stdout
        request_id = self._next_id
        self._next_id += 1
        payload = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise DesktopMcpError(f"Desktop-Backend beendet ({self.process.returncode}).")
            remaining = max(0.0, deadline - time.time())
            ready, _, _ = select.select([self.process.stdout], [], [], remaining)
            if not ready:
                break
            line = self.process.stdout.readline()
            if not line:
                raise DesktopMcpError("Desktop-Backend hat die Verbindung geschlossen.")
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DesktopMcpError("Desktop-Backend lieferte ungültiges JSON.") from exc
            if message.get("id") == request_id:
                return message
        raise DesktopMcpError(f"Desktop-Backend Timeout bei {method}.")

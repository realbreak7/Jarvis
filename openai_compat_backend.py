"""OpenAI-compatible inference backend (llama-server Fast/Big; optional legacy LAMQ)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from inference_backend import (
    ChatRequest,
    ChatStreamState,
    InferenceConfig,
    Status,
    ToolCallAccumulator,
    REASONING_EFFORTS,
    DEFAULT_REASONING_EFFORT,
    max_tokens_for_effort,
)
from inference_flight import get_inference_flight


def _notify(callback: Status, message: str) -> None:
    if callback:
        callback(message)


def _reasoning_effort(value: str) -> str:
    level = (value or "").strip().lower()
    return level if level in REASONING_EFFORTS else DEFAULT_REASONING_EFFORT


class OpenAICompatBackend:
    """Streams /v1/chat/completions. Separates content from reasoning_content."""

    def __init__(self, config: InferenceConfig | None = None) -> None:
        self.config = config or InferenceConfig.from_env()
        self.http = httpx.AsyncClient(
            base_url=self.config.base_url,
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(10.0, read=None),
        )
        self._ready = False
        self._active_model = self.config.model

    @property
    def model_id(self) -> str:
        return self._active_model or self.config.model

    def set_active_model(self, model_id: str) -> None:
        """Sync to the id reported by the live server after a Fast/Big switch."""
        name = (model_id or "").strip()
        if not name:
            return
        self._active_model = name
        self._ready = True

    def mark_unready(self) -> None:
        self._ready = False

    async def ensure_ready(self, on_status: Status = None) -> None:
        if self._ready and self._active_model:
            return
        label = "llama-server" if self.config.compat == "llama" else "inference-server"
        _notify(on_status, f"Prüfe {label}...")
        attempts = 5
        last_error: BaseException | None = None
        response = None
        for attempt in range(1, attempts + 1):
            try:
                response = await self.http.get("/models", timeout=5.0)
                last_error = None
                break
            except httpx.HTTPError as error:
                last_error = error
                _notify(
                    on_status,
                    f"{label} noch nicht erreichbar ({attempt}/{attempts}) unter {self.config.base_url}...",
                )
                if attempt < attempts:
                    await asyncio.sleep(min(2.0, 0.4 * attempt))
        if last_error is not None or response is None:
            raise RuntimeError(
                f"{label} nicht erreichbar unter {self.config.base_url}. ({last_error})"
            ) from last_error
        if response.is_error:
            detail = response.text[:300]
            raise RuntimeError(f"{label} /models fehlgeschlagen ({response.status_code}): {detail}")
        payload = response.json()
        models = payload.get("data", payload if isinstance(payload, list) else [])
        names = {
            str(item.get("id") or item.get("name") or "")
            for item in models
            if isinstance(item, dict)
        } - {""}
        if not names:
            raise RuntimeError(f"{label} listet keine Modelle unter {self.config.base_url}.")
        if self._active_model in names:
            pass
        else:
            # llama-server advertises the GGUF id; accept the live listing after a switch.
            self._active_model = sorted(names)[0]
        self._ready = True
        _notify(on_status, f"Modell bereit: {self._active_model}")

    async def stream_chat(
        self,
        request: ChatRequest,
        *,
        state: ChatStreamState | None = None,
    ) -> AsyncIterator[str]:
        stream_state = state or ChatStreamState()
        tools_acc = ToolCallAccumulator()
        payload = self._payload(request)
        # Ask LAMQ for a final usage chunk so overlay jarvis_timing (prefill) can surface.
        payload.setdefault("stream_options", {})["include_usage"] = True
        got_content = False
        stream_state.note("client_request_start")
        # Single-flight: LAMQ CUDA admits one generation; queue here instead of 503.
        async with get_inference_flight().hold("stream_chat"):
            stream_state.note("flight_acquired")
            try:
                async with self.http.stream("POST", "/chat/completions", json=payload) as response:
                    stream_state.note("http_response_headers")
                    if response.is_error:
                        detail = (await response.aread()).decode("utf-8", "replace")[:300]
                        raise RuntimeError(_http_error_message(response.status_code, detail))
                    async for event in _iter_sse_json(response.aiter_bytes()):
                        if error := event.get("error"):
                            message = error.get("message", error) if isinstance(error, dict) else error
                            raise RuntimeError(f"Modell: {message}")
                        if usage := event.get("usage"):
                            _ingest_usage_timing(stream_state, usage)
                        for choice in event.get("choices") or []:
                            if not isinstance(choice, dict):
                                continue
                            if reason := choice.get("finish_reason"):
                                stream_state.finish_reason = str(reason)
                            delta = choice.get("delta") or {}
                            if not isinstance(delta, dict):
                                continue
                            reasoning = _pop_reasoning(delta)
                            if reasoning:
                                stream_state.reasoning_chars += len(reasoning)
                                stream_state.note("first_reasoning_token")
                                stream_state.note("last_reasoning_token", replace=True)
                            tools_acc.ingest(delta.get("tool_calls"))
                            content = delta.get("content")
                            if content:
                                got_content = True
                                stream_state.content_chars += len(str(content))
                                stream_state.note("first_content_token")
                                # Alias kept for existing voice_latency / S2S consumers.
                                stream_state.note("first_llm_token")
                                yield str(content)
            except httpx.HTTPError as error:
                raise RuntimeError(f"Modell-Stream fehlgeschlagen: {error}") from error
            finally:
                stream_state.tool_calls = tools_acc.finished()

        if got_content or stream_state.tool_calls:
            return

        # Empty visible output — never pretend success. Prefer a precise diagnosis.
        raise RuntimeError(_empty_completion_message(stream_state))

    async def aclose(self) -> None:
        await self.http.aclose()

    def _payload(self, request: ChatRequest) -> dict[str, Any]:
        from inference_backend import MIN_SAFE_TEMPERATURE, resolve_temperature

        effort = _reasoning_effort(request.reasoning_effort)
        if request.max_tokens is not None and isinstance(request.max_tokens, int) and request.max_tokens >= 1:
            limit = request.max_tokens
        else:
            limit = max_tokens_for_effort(effort, self.config.max_tokens)
        temp = request.temperature if request.temperature is not None else self.config.temperature
        if not isinstance(temp, (int, float)):
            temp = self.config.temperature
        temp = float(temp)
        if temp <= 0:
            temp = resolve_temperature(str(self.config.temperature)) or MIN_SAFE_TEMPERATURE
        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": request.messages,
            "stream": True,
            "temperature": temp,
            "max_tokens": limit,
        }
        if self.config.compat == "llama":
            # Qwen4 jinja: enable_thinking false; server launched with --reasoning off.
            body["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            body["reasoning_effort"] = effort
            if request.enable_thinking is False:
                body["chat_template_kwargs"] = {"enable_thinking": False}
                body["reasoning_effort"] = "none"
            if (
                request.max_thinking_tokens is not None
                and isinstance(request.max_thinking_tokens, int)
                and request.max_thinking_tokens >= 0
            ):
                body["max_thinking_tokens"] = request.max_thinking_tokens
        if request.tools:
            body["tools"] = request.tools
            body["tool_choice"] = request.normalized_tool_choice()
        return body


def _empty_completion_message(state: ChatStreamState) -> str:
    finish = state.finish_reason or "unknown"
    if state.reasoning_chars > 0 and finish == "length":
        return (
            "Modell hat das Token-Limit nur mit internem Reasoning gefüllt "
            f"(finish_reason=length, reasoning≈{state.reasoning_chars} Zeichen, content=0). "
            "Antwort wird erneut angefordert."
        )
    if state.reasoning_chars > 0:
        return (
            "Modell lieferte nur Reasoning ohne sichtbaren Inhalt "
            f"(finish_reason={finish}, reasoning≈{state.reasoning_chars} Zeichen)."
        )
    return f"Modell lieferte keine Antwort (finish_reason={finish})."


def _http_error_message(status: int, detail: str) -> str:
    """Map OpenAI-compatible HTTP failures to actionable Jarvis errors (no retry here)."""
    lower = detail.lower()
    if status == 503 or "model is busy" in lower or "server_overloaded" in lower:
        return (
            f"Modell beschäftigt (HTTP {status}). Eine andere Anfrage läuft noch — "
            f"warte und sende erneut. Details: {detail}"
        )
    if "out of memory" in lower or ("cuda" in lower and "memory" in lower):
        return (
            f"GPU-Speicher erschöpft (HTTP {status}). "
            f"Kontext kürzen oder Jarvis neu starten. Details: {detail}"
        )
    if status in (502, 504) or "unavailable" in lower:
        return f"Inferenz-Server nicht verfügbar (HTTP {status}): {detail}"
    return f"Inferenz-Fehler {status}: {detail}"


def _pop_reasoning(delta: dict[str, Any]) -> str:
    """Remove private reasoning fields from the delta; return concatenated text for diagnostics."""
    parts: list[str] = []
    for key in ("reasoning_content", "reasoning", "thinking", "reasoning_text"):
        value = delta.pop(key, None)
        if value:
            parts.append(str(value))
    return "".join(parts)


def _ingest_usage_timing(state: ChatStreamState, usage: Any) -> None:
    """Copy LAMQ overlay `jarvis_timing` from a final usage chunk when present."""
    if not isinstance(usage, dict):
        return
    timing = usage.get("jarvis_timing")
    if isinstance(timing, dict) and timing:
        state.server_timing.update(timing)
        return
    # Fallback: surface known numeric fields if a future server adds them flat.
    for key in ("prefill_ms", "prefill_seconds", "prompt_s", "thinking_tokens"):
        if key in usage and key not in state.server_timing:
            state.server_timing[key] = usage[key]


async def _iter_sse_json(byte_chunks: AsyncIterator[bytes]) -> AsyncIterator[dict[str, Any]]:
    """Parse SSE from possibly partial network chunks; stop on [DONE]."""
    buffer = ""
    async for chunk in byte_chunks:
        buffer += chunk.decode("utf-8", "replace")
        while True:
            split_at = _next_event_boundary(buffer)
            if split_at < 0:
                break
            raw_event, buffer = buffer[:split_at], buffer[split_at + 2:]
            data_lines: list[str] = []
            for line in raw_event.splitlines():
                if line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
            if not data_lines:
                continue
            data = "\n".join(data_lines).strip()
            if not data:
                continue
            if data == "[DONE]":
                return
            try:
                parsed = json.loads(data)
            except json.JSONDecodeError as error:
                raise RuntimeError(f"Ungültiges SSE-JSON vom inference-server: {data[:200]}") from error
            if isinstance(parsed, dict):
                yield parsed


def _next_event_boundary(buffer: str) -> int:
    for marker in ("\r\n\r\n", "\n\n"):
        index = buffer.find(marker)
        if index >= 0:
            return index
    return -1

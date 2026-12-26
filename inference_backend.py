"""Provider-independent inference contracts for Jarvis (one primary model)."""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

Status = Callable[[str], None] | None

REASONING_EFFORTS = ("low", "medium", "high")
DEFAULT_REASONING_EFFORT = "medium"
ToolChoice = Literal["auto", "none"]

DEFAULT_BASE_URL = "http://127.0.0.1:8098/v1"
# Placeholder until LlamaServerManager reports the live /v1/models id.
DEFAULT_MODEL = "local"
# Caps completion length so KV = len(prompt)+max_tokens stays off the 12 GB cliff.
DEFAULT_MAX_TOKENS = 1024
# Non-zero: legacy LAMQ Triton greedy (temp==0) double-KV OOM on 12 GB; keep floor for llama too.
DEFAULT_TEMPERATURE = 0.35
# Absolute floor unless JARVIS_LAMQ_ALLOW_GREEDY=1 (host must have measured headroom).
MIN_SAFE_TEMPERATURE = 0.01
# Primary stack is llama.cpp Fast/Big; "lamq" kept for optional legacy payloads.
DEFAULT_COMPAT = "llama"


def resolve_max_tokens(raw: str | None = None) -> int:
    """Parse JARVIS_LAMQ_MAX_TOKENS (alias JARVIS_INFERENCE_MAX_TOKENS). Minimum 1."""
    if raw is None:
        raw = os.getenv(
            "JARVIS_LAMQ_MAX_TOKENS",
            os.getenv("JARVIS_INFERENCE_MAX_TOKENS", str(DEFAULT_MAX_TOKENS)),
        )
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return DEFAULT_MAX_TOKENS
    return value if value >= 1 else DEFAULT_MAX_TOKENS


def resolve_temperature(raw: str | None = None) -> float:
    """Parse JARVIS_LAMQ_TEMP / JARVIS_INFERENCE_TEMP; clamp off greedy by default."""
    if raw is None:
        raw = os.getenv(
            "JARVIS_LAMQ_TEMP",
            os.getenv("JARVIS_INFERENCE_TEMP", str(DEFAULT_TEMPERATURE)),
        )
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        value = DEFAULT_TEMPERATURE
    if value < 0:
        value = DEFAULT_TEMPERATURE
    if value > 2:
        value = 2.0
    allow_greedy = os.getenv("JARVIS_LAMQ_ALLOW_GREEDY", "").strip().lower() in ("1", "true", "yes")
    if value == 0 and not allow_greedy:
        return MIN_SAFE_TEMPERATURE
    return value


@dataclass(frozen=True)
class InferenceConfig:
    """Local inference HTTP settings. Process ownership lives in llama_manager."""

    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    default_reasoning_effort: str = DEFAULT_REASONING_EFFORT
    api_key: str = "not-needed"
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    compat: str = DEFAULT_COMPAT

    @classmethod
    def from_env(cls) -> "InferenceConfig":
        effort = os.getenv("JARVIS_REASONING_EFFORT", DEFAULT_REASONING_EFFORT).strip().lower()
        if effort not in REASONING_EFFORTS:
            effort = DEFAULT_REASONING_EFFORT
        compat = os.getenv("JARVIS_INFERENCE_COMPAT", DEFAULT_COMPAT).strip().lower() or DEFAULT_COMPAT
        if compat not in ("llama", "lamq"):
            compat = DEFAULT_COMPAT
        base = os.getenv(
            "JARVIS_INFERENCE_BASE_URL",
            os.getenv("JARVIS_LLAMA_BASE_URL", DEFAULT_BASE_URL),
        ).rstrip("/")
        return cls(
            base_url=base,
            model=os.getenv("JARVIS_INFERENCE_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
            default_reasoning_effort=effort,
            api_key=os.getenv("JARVIS_INFERENCE_API_KEY", "not-needed"),
            max_tokens=resolve_max_tokens(),
            temperature=resolve_temperature(),
            compat=compat,
        )


@dataclass(frozen=True)
class ToolCall:
    """Completed structured tool call assembled from streamed deltas."""

    id: str
    name: str
    arguments: str  # JSON object text; may be incomplete if the stream aborted


@dataclass
class ToolCallAccumulator:
    """Builds ToolCall objects from OpenAI-style streaming tool_call deltas."""

    _parts: dict[int, dict[str, str]] = field(default_factory=dict)

    def ingest(self, deltas: Sequence[dict[str, Any]] | None) -> None:
        if not deltas:
            return
        for item in deltas:
            if not isinstance(item, dict):
                continue
            try:
                index = int(item.get("index", 0))
            except (TypeError, ValueError):
                index = 0
            slot = self._parts.setdefault(index, {"id": "", "name": "", "arguments": ""})
            if item_id := item.get("id"):
                slot["id"] = str(item_id)
            function = item.get("function") or {}
            if isinstance(function, dict):
                if name := function.get("name"):
                    slot["name"] = str(name)
                if "arguments" in function and function["arguments"] is not None:
                    slot["arguments"] += str(function["arguments"])

    def finished(self) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for index in sorted(self._parts):
            part = self._parts[index]
            name = part["name"].strip()
            if not name:
                continue
            calls.append(ToolCall(id=part["id"] or f"tool_{index}", name=name, arguments=part["arguments"]))
        return calls


def max_tokens_for_effort(effort: str, base: int | None = None) -> int:
    """Scale completion budget by reasoning effort so thinking cannot consume the whole limit.

    Measured on host: medium + max_tokens=1024 often ends finish=length with empty content
    after ~3k chars of reasoning_content. Extra KV for +512/+1024 tokens is modest vs weights.
    """
    limit = resolve_max_tokens() if base is None else max(1, int(base))
    level = (effort or "").strip().lower()
    if level == "high":
        return max(limit, min(limit * 2, 2048))
    if level == "medium":
        return max(limit, min(int(limit * 1.5), 1536))
    return limit


@dataclass
class ChatRequest:
    messages: list[dict[str, Any]]
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    tools: list[dict[str, Any]] | None = None
    tool_choice: ToolChoice | None = None
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int | None = None  # None → InferenceConfig.max_tokens (+ effort scaling)
    enable_thinking: bool | None = None  # None → backend default; False disables thinking channel
    max_thinking_tokens: int | None = None  # optional Inkling thinking-channel budget (CUDA serve)

    def normalized_tool_choice(self) -> ToolChoice | None:
        if not self.tools:
            return None
        choice = self.tool_choice or "auto"
        if choice not in ("auto", "none"):
            raise ValueError("Unsupported tool_choice. Use 'auto' or 'none' (not 'required').")
        return choice


@dataclass
class ChatStreamState:
    """Mutable stream side-channel. Reasoning text is counted, never yielded to the UI."""

    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    reasoning_chars: int = 0
    content_chars: int = 0
    # Monotonic perf_counter marks for TTFT decomposition (request-scoped).
    marks: dict[str, float] = field(default_factory=dict)
    # Optional server usage.jarvis_timing (prefill / generation) when LAMQ exposes it.
    server_timing: dict[str, Any] = field(default_factory=dict)
    # Optional sink for live pipeline marks (e.g. VoiceLatencyLog.mark).
    on_mark: Callable[[str], None] | None = None

    def note(self, name: str, *, replace: bool = False) -> None:
        """Record a request-scoped timestamp. `replace=True` updates (last_reasoning)."""
        if not replace and name in self.marks:
            return
        self.marks[name] = time.perf_counter()
        if self.on_mark is not None:
            self.on_mark(name)

    def stage_ms(self, start: str, end: str) -> float | None:
        if start not in self.marks or end not in self.marks:
            return None
        return round((self.marks[end] - self.marks[start]) * 1000.0, 1)


class InferenceBackend(Protocol):
    """Minimal chat backend: ready check + content-only streaming."""

    @property
    def model_id(self) -> str: ...

    async def ensure_ready(self, on_status: Status = None) -> None: ...

    def stream_chat(
        self,
        request: ChatRequest,
        *,
        state: ChatStreamState | None = None,
    ) -> AsyncIterator[str]:
        """Yield user-facing content deltas only. Never yields reasoning."""
        ...

    async def aclose(self) -> None: ...


def create_inference_backend(config: InferenceConfig | None = None) -> InferenceBackend:
    """Default factory: OpenAI-compatible llama-server (Fast/Big)."""
    from openai_compat_backend import OpenAICompatBackend

    return OpenAICompatBackend(config or InferenceConfig.from_env())

"""Serialize all local llama-server generation requests (max_concurrent=1).

Overlapping /v1/chat/completions calls otherwise return HTTP 503
`server_overloaded: model is busy`. This gate queues Jarvis-side callers
(chat, tool rounds, auto-title, smoke) onto one flight without raising
backend concurrency.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import TypeVar

T = TypeVar("T")


def _default_timeout() -> float:
    raw = os.getenv("JARVIS_INFERENCE_FLIGHT_TIMEOUT", "600").strip()
    try:
        value = float(raw)
    except ValueError:
        return 600.0
    return value if value > 0 else 600.0


class InferenceFlight:
    """Process-wide single-flight lock for completion requests only."""

    def __init__(self, acquire_timeout: float | None = None) -> None:
        self._lock = threading.Lock()
        self._holder: str | None = None
        self._since: float | None = None
        self.acquire_timeout = _default_timeout() if acquire_timeout is None else float(acquire_timeout)

    @property
    def holder(self) -> str | None:
        return self._holder

    def _acquire(self, purpose: str) -> None:
        if not self._lock.acquire(timeout=self.acquire_timeout):
            held = self._holder or "unknown"
            age = ""
            if self._since is not None:
                age = f", held for {time.monotonic() - self._since:.0f}s"
            raise RuntimeError(
                f"Inference busy: waited {self.acquire_timeout:.0f}s for '{purpose}' "
                f"(active: '{held}'{age}). llama-server admits one generation at a time."
            )
        self._holder = purpose
        self._since = time.monotonic()

    def _release(self) -> None:
        self._holder = None
        self._since = None
        self._lock.release()

    @contextmanager
    def sync_hold(self, purpose: str = "sync") -> Iterator[None]:
        self._acquire(purpose)
        try:
            yield
        finally:
            self._release()

    @asynccontextmanager
    async def hold(self, purpose: str = "async") -> AsyncIterator[None]:
        acquire_task = asyncio.create_task(asyncio.to_thread(self._acquire, purpose))
        try:
            await asyncio.shield(acquire_task)
        except asyncio.CancelledError:
            acquired = False
            try:
                await acquire_task
                acquired = True
            except Exception:
                acquired = False
            if acquired:
                self._release()
            raise
        try:
            yield
        finally:
            self._release()


_flight: InferenceFlight | None = None
_flight_lock = threading.Lock()


def get_inference_flight() -> InferenceFlight:
    """Shared singleton used by the OpenAI backend and LamqServerManager smoke."""
    global _flight
    with _flight_lock:
        if _flight is None:
            _flight = InferenceFlight()
        return _flight


def reset_inference_flight_for_tests() -> InferenceFlight:
    """Replace the singleton (unit tests only)."""
    global _flight
    with _flight_lock:
        _flight = InferenceFlight(acquire_timeout=2.0)
        return _flight

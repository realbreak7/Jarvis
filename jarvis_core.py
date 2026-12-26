"""Qt-unabhängige Anwendungssteuerung für JARVIS."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from llm_service import LLMService, PRESETS, Route

Status = Callable[[str], None] | None
RouteCallback = Callable[[Route], None] | None
PresentationCallback = Callable[[dict[str, object]], None] | None


class JarvisCoreError(RuntimeError):
    """Einheitlicher Fehler an der Grenze zwischen Core und Adapter."""


@dataclass(frozen=True)
class Anfrage:
    text: str
    modus: str = "fast"
    sprache: bool = False
    web_suche: bool | None = None
    reasoning_stufe: str | None = None
    bildkontext: str = ""
    speichere_langzeitgedaechtnis: bool = True
    verlauf: tuple[dict[str, str], ...] | None = None  # None → interner Sprachverlauf
    chat_id: str | None = None  # Archive chat → rolling summary + budgeted context


class JarvisCore:
    """Koordiniert Modus, LLM, Gedächtnis und Streaming ohne GUI-Abhängigkeit."""

    def __init__(self, llm: LLMService | None = None) -> None:
        self.llm = llm or LLMService()

    def normalisiere_modus(self, modus: str) -> str:
        return self.llm.resolve_preset(modus).key

    @property
    def verfügbare_modi(self) -> tuple[str, ...]:
        return tuple(PRESETS)

    async def vorbereiten(self, modus: str, on_status: Status = None) -> None:
        try:
            await self.llm.prepare(self.normalisiere_modus(modus), on_status)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            raise JarvisCoreError(str(error)) from error

    async def antwort_stream(self, anfrage: Anfrage, *, on_status: Status = None,
                              on_route: RouteCallback = None,
                              on_presentation: PresentationCallback = None,
                              on_timing: Callable[[str], None] | None = None) -> AsyncIterator[str]:
        text = anfrage.text.strip()
        if not text:
            return
        try:
            async for chunk in self.llm.stream_reply(
                text,
                preset=self.normalisiere_modus(anfrage.modus),
                voice=anfrage.sprache,
                web_search=anfrage.web_suche,
                reasoning_level=anfrage.reasoning_stufe,
                image_context=anfrage.bildkontext,
                history=list(anfrage.verlauf) if anfrage.verlauf is not None else None,
                chat_id=anfrage.chat_id,
                remember_turn=anfrage.speichere_langzeitgedaechtnis,
                on_status=on_status,
                on_route=on_route,
                on_presentation=on_presentation,
                on_timing=on_timing,
            ):
                yield chunk
        except asyncio.CancelledError:
            raise
        except Exception as error:
            raise JarvisCoreError(str(error)) from error

    async def schließen(self) -> None:
        await self.llm.aclose()

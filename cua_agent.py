"""STARK CUA: bestätigungspflichtiger Desktop-Agent über OpenRouter-Vision."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI

OPENROUTER = "https://openrouter.ai/api/v1"
MODELL = "anthropic/claude-3.5-sonnet"

WERKZEUGE: list[dict[str, Any]] = [
    {"type": "function", "function": {"name": "mouse_move", "description": "Bewegt den Mauszeiger auf Bildschirmkoordinaten.", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}, "dauer": {"type": "number", "minimum": 0, "maximum": 2}}, "required": ["x", "y"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "click", "description": "Klickt auf eine sichtbare Bildschirmposition.", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}, "taste": {"type": "string", "enum": ["left", "right"]}}, "required": ["x", "y"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "type_text", "description": "Schreibt Text in das aktuell fokussierte Eingabefeld.", "parameters": {"type": "object", "properties": {"text": {"type": "string", "maxLength": 10000}}, "required": ["text"], "additionalProperties": False}}},
]

SYSTEM_PROMPT = """Du bist STARK CUA, ein visueller Desktop-Agent.
Antworte ausschließlich auf Deutsch. Analysiere den Screenshot präzise und verwende nur die bereitgestellten Werkzeuge.
Führe pro Schritt genau eine nachvollziehbare UI-Aktion aus. Nutze keine Shell, keine Terminalbefehle und keine nicht bereitgestellten Werkzeuge.
Wenn das Ziel erreicht ist, antworte kurz ohne Werkzeugaufruf."""


@dataclass(frozen=True)
class Aktion:
    name: str
    argumente: dict[str, Any]


class DesktopExecutor:
    """Lokale, eng begrenzte Ausführung. Jeder Schritt wird außen bestätigt."""

    def __init__(self) -> None:
        try:
            import pyautogui
        except ImportError as error:
            raise RuntimeError("Für CUA fehlt pyautogui. Installiere requirements.txt.") from error
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.08
        self._gui = pyautogui

    def screenshot_data_url(self) -> str:
        image = self._gui.screenshot()
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    def ausführen(self, aktion: Aktion) -> None:
        if aktion.name in {"mouse_move", "click"}:
            self._prüfe_position(int(aktion.argumente["x"]), int(aktion.argumente["y"]))
        if aktion.name == "mouse_move":
            self._gui.moveTo(int(aktion.argumente["x"]), int(aktion.argumente["y"]), duration=float(aktion.argumente.get("dauer", 0.15)))
        elif aktion.name == "click":
            self._gui.click(int(aktion.argumente["x"]), int(aktion.argumente["y"]), button=aktion.argumente.get("taste", "left"))
        elif aktion.name == "type_text":
            self._schreibe(str(aktion.argumente["text"]))
        else:
            raise ValueError(f"Nicht erlaubtes CUA-Werkzeug: {aktion.name}")

    def _prüfe_position(self, x: int, y: int) -> None:
        breite, höhe = self._gui.size()
        if not 0 <= x < breite or not 0 <= y < höhe:
            raise ValueError(f"Koordinaten außerhalb des Bildschirms: {x}, {y}")

    def _schreibe(self, text: str) -> None:
        if len(text) > 10_000:
            raise ValueError("Text ist zu lang.")
        try:
            import pyperclip
            vorher = pyperclip.paste()
            pyperclip.copy(text)
            self._gui.hotkey("ctrl", "v")
            pyperclip.copy(vorher)
        except Exception:
            self._gui.write(text, interval=0.002)


class CUAAgent:
    """Vision → Tool-Plan → bestätigte lokale Aktion → neuer Screenshot."""

    def __init__(self, executor: DesktopExecutor | None = None, model: str | None = None) -> None:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY fehlt für STARK CUA.")
        self.client = AsyncOpenAI(api_key=api_key, base_url=OPENROUTER, timeout=90)
        self.executor = executor or DesktopExecutor()
        self.model = model or os.getenv("JARVIS_MODEL_CUA_AGENT", MODELL)

    async def plane(self, ziel: str) -> tuple[list[Aktion], str]:
        screenshot = await asyncio.to_thread(self.executor.screenshot_data_url)
        antwort = await self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            tools=WERKZEUGE,
            tool_choice="auto",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "text", "text": f"Ziel: {ziel}"}, {"type": "image_url", "image_url": {"url": screenshot, "detail": "high"}}]},
            ],
        )
        message = antwort.choices[0].message
        aktionen = [Aktion(call.function.name, json.loads(call.function.arguments or "{}")) for call in (message.tool_calls or [])]
        return aktionen, message.content or ""

    async def ausführen(self, ziel: str, bestätige: Callable[[Aktion], bool], *, max_schritte: int = 12) -> str:
        """Führt maximal zwölf einzeln bestätigte Schritte aus; jeder Zyklus sieht einen neuen Screenshot."""
        protokoll: list[str] = []
        for _ in range(max_schritte):
            aktionen, text = await self.plane(ziel)
            if not aktionen:
                return text or "Ziel erreicht."
            aktion = aktionen[0]
            if not bestätige(aktion):
                return f"Aktion abgebrochen: {aktion.name}."
            await asyncio.to_thread(self.executor.ausführen, aktion)
            protokoll.append(aktion.name)
            await asyncio.sleep(0.25)
        return "Maximale Schrittzahl erreicht: " + ", ".join(protokoll)

    async def aclose(self) -> None:
        await self.client.close()

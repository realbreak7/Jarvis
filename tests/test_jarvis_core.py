from __future__ import annotations

import asyncio
from types import SimpleNamespace
import unittest

from jarvis_core import Anfrage, JarvisCore
from llm_service import LLMService, MODEL, OllamaManager, PRESETS, Route
from inference_backend import InferenceConfig


class FakeLLM:
    def __init__(self) -> None:
        self.anfragen: list[tuple] = []
        self.histories: list[object] = []
        self.memory_flags: list[bool] = []
        self.geschlossen = False

    @staticmethod
    def resolve_preset(modus: str):
        return LLMService.resolve_preset(modus)

    async def prepare(self, modus: str, _status) -> None:
        self.anfragen.append(("prepare", modus))

    async def stream_reply(self, text: str, *, preset: str, voice: bool, web_search: bool | None,
                           reasoning_level: str | None, image_context: str, history=None,
                           chat_id=None, remember_turn: bool = True, on_status=None, on_route=None,
                           on_presentation=None, on_timing=None, tools=None, tool_choice=None):
        self.anfragen.append((text, preset, voice, web_search, reasoning_level, image_context))
        self.histories.append(history)
        self.memory_flags.append(remember_turn)
        if on_status:
            on_status("Denke nach...")
        if on_route:
            on_route(Route(PRESETS[preset], MODEL, False, "Test"))
        yield "Antwort "
        yield "fertig."

    async def aclose(self) -> None:
        self.geschlossen = True


class JarvisCoreTests(unittest.IsolatedAsyncioTestCase):
    def test_ein_modell_fuer_alle_modi(self) -> None:
        service = LLMService(
            memory=SimpleNamespace(shutdown=lambda: None),  # type: ignore[arg-type]
            backend=SimpleNamespace(model_id="local-fast"),  # type: ignore[arg-type]
        )
        self.assertEqual(MODEL, InferenceConfig.from_env().model)
        self.assertEqual(set(PRESETS), {"fast", "reasoning"})
        fast = service.route("Hallo", "fast")
        self.assertEqual((fast.model, fast.think), ("local-fast", "low"))
        # Reasoning-Stufe darf Fast nicht verändern
        self.assertEqual(service.route("Hallo", "fast", reasoning_level="high").think, "low")
        self.assertEqual(service.route("Hallo", "fast", voice=True, reasoning_level="high").think, "low")
        # Voice always forces low even when the chat preset would be medium/high.
        self.assertEqual(service.route("Hallo", "reasoning", voice=True, reasoning_level="high").think, "low")
        self.assertEqual(service.route("x", "reasoning").think, "medium")
        self.assertEqual(service.route("x", "reasoning", reasoning_level="HIGH").think, "high")
        self.assertEqual(service.route("x", "reasoning", reasoning_level="ultra").think, "medium")
        self.assertEqual(service.route("x", "coding").preset.key, "fast")
        self.assertTrue(service.route("Aktueller Preis", "fast").web)
        self.assertFalse(service.route("Aktueller Preis", "fast", web_search=False).web)

    def test_web_ergebnisse_werden_formatiert(self) -> None:
        results = [{"title": "Beispielquelle", "body": "Text", "href": "https://example.org/q", "domain": "example.org"}]
        context = LLMService._format_web_context(results)
        self.assertIn("Beispielquelle", context)
        self.assertIn("https://example.org/q", context)
        self.assertEqual(LLMService._format_web_context([]), "[Websuche nicht verfügbar oder ohne Ergebnisse.]")

    async def test_fehlendes_ollama_modell_laedt_nichts_herunter(self) -> None:
        """Legacy Ollama helper must never auto-pull (Vision orphan path)."""
        class Antwort:
            @staticmethod
            def json(): return {"models": []}
            @staticmethod
            def raise_for_status() -> None: return None

        class HTTP:
            posts: list[str] = []
            async def get(self, _pfad): return Antwort()
            async def post(self, pfad, **_kw):
                self.posts.append(pfad); raise AssertionError("kein Pull erlaubt")

        manager = object.__new__(OllamaManager)
        manager._ready = set(); manager._lock = asyncio.Lock(); manager.http = HTTP()
        async def daemon(_status): return None
        manager.ensure_daemon = daemon
        with self.assertRaisesRegex(RuntimeError, "nicht installiert"):
            await manager.ensure_model("legacy", None)

    def test_verlauf_wird_explizit_uebergeben(self) -> None:
        from context_builder import ContextBuilder, ContextBudget

        service = object.__new__(LLMService)
        service.history, service.history_chars = [{"role": "user", "content": "voice"}], 9000
        service.backend = SimpleNamespace(model_id="8.9GB")
        service.context_builder = ContextBuilder(None, ContextBudget(8192, 1024, 256))
        route = service.route("x", "reasoning")
        messages = service._messages(
            "neu",
            route,
            "",
            "",
            [{"role": "user", "content": "alt"}, {"role": "assistant", "content": "antwort"}],
        )
        self.assertEqual([m["content"] for m in messages[1:]], ["alt", "antwort", "neu"])

    async def test_abgebrochene_antwort_wird_nicht_erinnert(self) -> None:
        from context_builder import ContextBuilder, ContextBudget

        service = object.__new__(LLMService)
        remembered: list[str] = []
        service._remember = lambda p, a, keep_history=True: remembered.append(a)
        service.memory = SimpleNamespace(wait_until_ready=lambda t: True, context_for=lambda p, limit=4: "")
        service.backend = SimpleNamespace(model_id="8.9GB", ensure_ready=lambda *_: asyncio.sleep(0))
        service.history, service.history_chars = [], 9000
        service.last_tool_calls = []
        service.context_builder = ContextBuilder(service.memory, ContextBudget(8192, 1024, 256))
        service._summary_lock = asyncio.Lock()
        from tool_registry import default_registry

        service.tools = default_registry()

        async def stream(*_a, **_k):
            yield "teil"
            raise asyncio.CancelledError()

        service._stream = stream
        with self.assertRaises(asyncio.CancelledError):
            _ = [c async for c in service.stream_reply("hi", web_search=False, tools=[])]
        self.assertEqual(remembered, [])

    async def test_core_streamt_ohne_gui(self) -> None:
        fake = FakeLLM()
        core = JarvisCore(fake)
        antwort = [teil async for teil in core.antwort_stream(Anfrage("Test", "reasoner", True))]
        self.assertEqual("".join(antwort), "Antwort fertig.")
        self.assertEqual(fake.anfragen[0], ("Test", "reasoning", True, None, None, ""))
        self.assertEqual(fake.histories, [None])
        await core.schließen()
        self.assertTrue(fake.geschlossen)

    async def test_suche_stufe_und_verlauf_werden_weitergereicht(self) -> None:
        fake = FakeLLM()
        core = JarvisCore(fake)
        verlauf = ({"role": "user", "content": "a"},)
        _ = [t async for t in core.antwort_stream(Anfrage("Beweise", "reasoning", False, True, "high", verlauf=verlauf))]
        self.assertEqual(fake.anfragen[0], ("Beweise", "reasoning", False, True, "high", ""))
        self.assertEqual(fake.histories[0], list(verlauf))

    async def test_callbacks_werden_weitergereicht(self) -> None:
        fake = FakeLLM()
        core = JarvisCore(fake)
        stati: list[str] = []
        routen: list[Route] = []
        chunks = [t async for t in core.antwort_stream(Anfrage("Test", "reasoning"), on_status=stati.append, on_route=routen.append)]
        self.assertEqual(chunks, ["Antwort ", "fertig."])
        self.assertEqual(stati, ["Denke nach..."])
        self.assertEqual(routen[0].model, MODEL)

    async def test_stream_fehler_bleibt_sichtbar(self) -> None:
        class FehlerLLM(FakeLLM):
            async def stream_reply(self, *args, **kwargs):
                yield "Teilantwort"
                raise RuntimeError("Inkling-Verbindung verloren")

        stream = JarvisCore(FehlerLLM()).antwort_stream(Anfrage("Test"))
        self.assertEqual(await anext(stream), "Teilantwort")
        with self.assertRaisesRegex(Exception, "Inkling-Verbindung verloren"):
            await anext(stream)

    async def test_abbruch_wird_nicht_verschluckt(self) -> None:
        class AbbruchLLM(FakeLLM):
            async def stream_reply(self, *args, **kwargs):
                raise asyncio.CancelledError()
                yield "unerreichbar"

        with self.assertRaises(asyncio.CancelledError):
            _ = [t async for t in JarvisCore(AbbruchLLM()).antwort_stream(Anfrage("Test"))]

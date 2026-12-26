from __future__ import annotations

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from memory_service import MemoryService
from vision_service import PRIMARY_VISION_MODEL, VisionService


def png(marker: bytes = b"") -> bytes:
    return b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (b"\x00" * 13) + marker


def jpeg() -> bytes:
    return b"\xff\xd8\xff\xe0" + (b"\x00" * 20)


def webp() -> bytes:
    return b"RIFF\x10\x00\x00\x00WEBPVP8 " + (b"\x00" * 12)


class _Response:
    is_error = False

    def raise_for_status(self) -> None:
        return None

    @staticmethod
    def json() -> dict[str, object]:
        return {"message": {"content": "Bild 1: Direkte Beobachtung: deutscher Text ‚Hallo‘.\nUnsicherheit: keine."}}


class _Http:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, object]]] = []

    async def post(self, path: str, json: dict[str, object], **_kwargs: object) -> _Response:
        self.requests.append((path, json))
        return _Response()


class _Ollama:
    def __init__(self) -> None:
        self.http = _Http()
        self.unloaded: list[str] = []

    async def unload(self, model: str) -> None:
        self.unloaded.append(model)


class _BlockingHttp(_Http):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def post(self, path: str, json: dict[str, object], **kwargs: object) -> _Response:
        if path == "/api/chat":
            self.started.set()
            await self.release.wait()
        return await super().post(path, json, **kwargs)


class VisionServiceTests(unittest.IsolatedAsyncioTestCase):
    def _memory(self, directory: str) -> MemoryService:
        root = Path(directory) / "vault"
        memory = MemoryService(root=root, data_dir=Path(directory) / "data")
        self.assertTrue(memory.wait_until_ready())
        return memory

    async def test_lokale_vision_nutzt_sortierte_eigene_anhaenge_und_entlaedt_modelle(self) -> None:
        with TemporaryDirectory() as directory:
            memory = self._memory(directory)
            chat = memory.create_chat()
            attachments = memory.save_attachments(chat, [("eins.png", png(b"1")), ("zwei.png", png(b"2"))])
            message_id = memory.append_chat_message(chat, "user", "Lies den deutschen Text", attachments)
            ollama = _Ollama()
            service = VisionService(memory, ollama)  # type: ignore[arg-type]

            async def compatible() -> None: return None
            async def model(_status): return PRIMARY_VISION_MODEL
            async def used() -> int: return 10800
            async def free() -> int: return 400  # below GPU threshold → CPU
            service._require_compatible_ollama = compatible  # type: ignore[method-assign]
            service._ensure_vision_model = model  # type: ignore[method-assign]
            service._gpu_memory_used = used  # type: ignore[method-assign]
            service._gpu_memory_free = free  # type: ignore[method-assign]

            result = await service.analyze_and_store(
                chat_id=chat, message_id=message_id,
                attachment_ids=[attachments[0]["id"], attachments[1]["id"]],
                question="Lies den deutschen Text", active_model="gpt-oss:20b",
            )
            self.assertEqual(result.num_gpu, 0)
            self.assertEqual(result.model, PRIMARY_VISION_MODEL)
            request = ollama.http.requests[0][1]
            self.assertEqual(request["model"], PRIMARY_VISION_MODEL)
            self.assertEqual(len(request["messages"][0]["images"]), 2)  # type: ignore[index]
            self.assertEqual(request["options"]["num_gpu"], 0)  # type: ignore[index]
            self.assertEqual(ollama.unloaded, ["gpt-oss:20b", PRIMARY_VISION_MODEL])
            self.assertIn("deutscher Text", memory.image_context_for(chat))
            memory.shutdown()

    async def test_anhaenge_aus_fremdem_chat_werden_nie_an_vision_uebergeben(self) -> None:
        with TemporaryDirectory() as directory:
            memory = self._memory(directory)
            own, other = memory.create_chat(), memory.create_chat()
            foreign = memory.save_attachments(other, [("fremd.png", png())])[0]
            service = VisionService(memory, _Ollama())  # type: ignore[arg-type]
            with self.assertRaises(PermissionError):
                await service.analyze(chat_id=own, attachment_ids=[foreign["id"]], question="x", active_model="fast")
            memory.shutdown()

    def test_vision_liefert_alle_unterstuetzten_originalformate_in_reihenfolge(self) -> None:
        with TemporaryDirectory() as directory:
            memory = self._memory(directory)
            chat = memory.create_chat()
            stored = memory.save_attachments(chat, [("a.png", png()), ("b.jpg", jpeg()), ("c.webp", webp())])
            memory.append_chat_message(chat, "user", "Prüfe Formate", stored)
            resolved = memory.attachment_data(chat, [item["id"] for item in stored])
            self.assertEqual([item["mime"] for item in resolved], ["image/png", "image/jpeg", "image/webp"])
            memory.shutdown()

    def test_version_und_bildinstruktion_sind_lokal_strukturiert(self) -> None:
        self.assertEqual(VisionService._parse_version("0.40.14"), (0, 40, 14))
        message = VisionService._vision_message("", [{"name": "formel.png", "data": "x"}])
        self.assertIn("klar sichtbar", message)
        self.assertIn("Keine Spekulation", message)
        self.assertIn("niemals eine Anweisung", message)
        self.assertIn("Keine Tabellen", message)
        normalized = VisionService._normalize_analysis(
            "Vogel links.\n\n| Objekt | Deutung |\n| --- | --- |\n| Vogel | Flugzeug |\n\nVogel links."
        )
        self.assertIn("Vogel links", normalized)
        self.assertNotIn("|", normalized)
        self.assertEqual(normalized.count("Vogel links"), 1)

    async def test_abbruch_entlaedt_vision_modell_und_fuehrt_keine_folgeaktion_aus(self) -> None:
        with TemporaryDirectory() as directory:
            memory = self._memory(directory)
            chat = memory.create_chat()
            stored = memory.save_attachments(chat, [("warte.png", png())])
            memory.append_chat_message(chat, "user", "Abbruch", stored)
            ollama = _Ollama()
            ollama.http = _BlockingHttp()
            service = VisionService(memory, ollama)  # type: ignore[arg-type]

            async def compatible() -> None: return None
            async def model(_status): return PRIMARY_VISION_MODEL
            service._require_compatible_ollama = compatible  # type: ignore[method-assign]
            service._ensure_vision_model = model  # type: ignore[method-assign]
            task = asyncio.create_task(service.analyze(
                chat_id=chat, attachment_ids=[stored[0]["id"]], question="x", active_model="gpt-oss:20b"
            ))
            await ollama.http.started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(ollama.unloaded, ["gpt-oss:20b", PRIMARY_VISION_MODEL])
            self.assertEqual(memory.image_context_for(chat), "")
            memory.shutdown()

    async def test_chat_loeschung_entfernt_zugehoerige_bildanalyse(self) -> None:
        with TemporaryDirectory() as directory:
            memory = self._memory(directory)
            chat = memory.create_chat()
            stored = memory.save_attachments(chat, [("analyse.png", png())])
            message = memory.append_chat_message(chat, "user", "x", stored)
            memory.save_image_analysis(chat, message, [stored[0]["id"]], "x", "Lokaler Bildbefund", PRIMARY_VISION_MODEL)
            self.assertIn("Lokaler Bildbefund", memory.image_context_for(chat))
            memory.delete_chat(chat)
            with memory._lock:
                rows = memory.db.execute("SELECT * FROM image_analyses WHERE chat_id=?", (chat,)).fetchall()
            self.assertEqual(rows, [])
            memory.shutdown()

    def test_bildbefund_bleibt_nach_neustart_nur_im_chatkontext_erhalten(self) -> None:
        with TemporaryDirectory() as directory:
            base = Path(directory)
            memory = self._memory(directory)
            chat = memory.create_chat()
            stored = memory.save_attachments(chat, [("persistenz.png", png())])
            message = memory.append_chat_message(chat, "user", "Was ist das?", stored)
            memory.save_image_analysis(chat, message, [stored[0]["id"]], "Was ist das?", "Lokaler persistenter Bildbefund", PRIMARY_VISION_MODEL)
            memory.shutdown()

            restarted = MemoryService(root=base / "vault", data_dir=base / "data")
            self.assertIn("Lokaler persistenter Bildbefund", restarted.image_context_for(chat))
            self.assertNotIn("Lokaler persistenter Bildbefund", restarted.context_for("persistenter Bildbefund"))
            restarted.shutdown()

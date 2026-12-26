"""Qt-WebEngine-Adapter für die JARVIS-Desktopoberfläche."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QThread, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEnginePage
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication, QMainWindow

from drop_ingest import (
    dedupe_image_payloads,
    describe_payload,
    load_drop_image,
    normalize_drop_urls,
    prepare_image_bytes,
)
from island_overlay import IslandOverlay
from jarvis_core import Anfrage, JarvisCore
from llama_manager import LlamaServerManager, preset_to_slot
from llm_service import OllamaManager, Route
from memory_service import AttachmentValidationError
from presentation_ingest import build_file_presentation, build_url_presentation
from url_safety import validate_public_http_url
from qwen_tts_manager import QwenTTSServerManager
from qwen_tts_service import JarvisTTS
from stt_service import VoiceActivitySTT
from tts_service import SentenceStreamer
from vision_service import VisionService
from voice_latency import VoiceLatencyLog


INSTANCE_PORT = 47991
ASSET_DIR = Path(__file__).parent / "assets"
MAX_IMAGE_PAYLOAD = 8
DEFAULT_IMAGE_PROMPT = "Beschreibe die angehängten Bilder klar und hilfreich auf Deutsch."
UI_PRESETS = {"fast", "reasoning"}
UNCLEAR_SPEECH_REPLY = (
    "Entschuldigung, das habe ich gerade nicht verstanden. Kannst du das bitte wiederholen?"
)
# Persistence owners:
# - Archive transcript → Bridge append_chat_message (exactly once per role per successful turn)
# - Long-term Facts/daily diary → LLMService.remember_turn (only finished answers)
# Voice Core turns never touch archive chat_id; they only use remember_turn + ephemeral LLM history.


def _decode_browser_image(item: object) -> tuple[str, bytes]:
    """Decode a composer attachment ({name, data: dataURL}) into validated image bytes."""
    if not isinstance(item, dict):
        raise AttachmentValidationError("Ungültiger Bildanhang.")
    name = str(item.get("name") or "bild.png")
    data_url = str(item.get("data") or "")
    if "," not in data_url or not data_url.startswith("data:"):
        raise AttachmentValidationError(f"{name}: Kein gültiges Bilddaten-URL.")
    header, encoded = data_url.split(",", 1)
    if ";base64" not in header:
        raise AttachmentValidationError(f"{name}: Bilddaten sind nicht base64-kodiert.")
    try:
        raw = base64.b64decode(encoded, validate=False)
    except Exception as error:
        raise AttachmentValidationError(f"{name}: Bilddaten beschädigt.") from error
    print(f"[jarvis-drop] decode_browser name={name} header={header!r} {describe_payload(raw)}", flush=True)
    return prepare_image_bytes(name, raw)


def _frontend_script() -> str:
    """Concat modular UI scripts in load order (no external bundler)."""
    order = ("markdown.js", "core3d.js", "chat.js", "presentation.js", "views.js", "app.js")
    parts: list[str] = []
    for name in order:
        parts.append((ASSET_DIR / "js" / name).read_text(encoding="utf-8"))
    return "\n".join(parts)


def _page() -> str:
    """Baut die lokale Weboberfläche ein; keine externe UI-Abhängigkeit."""
    html = (ASSET_DIR / "app.html").read_text(encoding="utf-8")
    css = (ASSET_DIR / "app.css").read_text(encoding="utf-8")
    script = _frontend_script()
    three = (ASSET_DIR / "three.min.js").read_text(encoding="utf-8")
    # Early stub buffers Bridge events that arrive before the modular app.js binds.
    early = (
        "window.__jarvisQueue=window.__jarvisQueue||[];"
        "window.jarvisEvent=window.jarvisEvent||function(e,p){window.__jarvisQueue.push([e,p]);};"
    )
    return (html.replace("/* THREE_JS */", three)
                .replace("/* JARVIS_CSS */", css)
                .replace("/* JARVIS_JS */", early + "\n" + script))


class AsyncRuntime:
    """Eigener asyncio-Loop für Netzwerk, Modelle und Streaming."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, name="jarvis-async-runtime", daemon=True)
        self.thread.start()

    def submit(self, coroutine: Any) -> Future[Any]:
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop)

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=2)

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()


class GlobalHotkey:
    def __init__(self, on_voice: Any, on_fast: Any, on_big: Any, status: Any) -> None:
        self.on_voice = on_voice
        self.on_fast = on_fast
        self.on_big = on_big
        self.status = status
        self.listener: Any | None = None

    def start(self) -> None:
        def run() -> None:
            try:
                from pynput import keyboard

                self.listener = keyboard.GlobalHotKeys({
                    "<f13>": self.on_voice,
                    "<ctrl>+<shift>+j": self.on_voice,
                })
                self.listener.run()
            except Exception as error:
                self.status(f"HOTKEY OFFLINE: {error}")

        threading.Thread(target=run, name="jarvis-hotkey", daemon=True).start()

    def stop(self) -> None:
        if self.listener is not None:
            with contextlib.suppress(Exception):
                self.listener.stop()


class InterruptShortcut:
    """Wayland-capable Jarvis shortcuts via KDE kglobalaccel. Separate from Meta+Shift+F12."""

    def __init__(
        self,
        on_interrupt: Any,
        status: Any,
        on_fast: Any = None,
        on_big: Any = None,
        on_overlay: Any = None,
    ) -> None:
        self.on_interrupt = on_interrupt
        self.on_fast = on_fast
        self.on_big = on_big
        self.on_overlay = on_overlay
        self.status = status
        self.proc: subprocess.Popen[str] | None = None
        self._sock: socket.socket | None = None
        self._running = False
        self._pgup_armed = False
        runtime_raw = (os.environ.get("XDG_RUNTIME_DIR") or "").strip()
        if runtime_raw:
            runtime = Path(runtime_raw)
        else:
            runtime = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "jarvis"
            runtime.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(runtime, 0o700)
        self.path = runtime / "jarvis-interrupt.sock"

    def start(self) -> None:
        try:
            if self.path.exists():
                self.path.unlink()
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(str(self.path))
            with contextlib.suppress(OSError):
                os.chmod(self.path, 0o600)
            server.listen(4)
            server.settimeout(0.5)
            self._sock = server
        except OSError as error:
            self.status(f"STOP-SHORTCUT OFFLINE: {error}")
            return
        self._running = True
        threading.Thread(target=self._serve, name="jarvis-interrupt-sock", daemon=True).start()
        helper = Path(__file__).resolve().parent / "interrupt_shortcut.py"
        python = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable
        try:
            subprocess.run(
                [python, str(helper), "--unregister-legacy"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=4,
            )
            self.proc = subprocess.Popen(
                [python, "-u", str(helper), str(self.path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except OSError as error:
            self.status(f"STOP-SHORTCUT OFFLINE: {error}")
            return
        threading.Thread(target=self._watch_helper, name="jarvis-interrupt-helper", daemon=True).start()

    def _watch_helper(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        line = proc.stdout.readline()
        if line:
            print(f"[jarvis-interrupt] {line.strip()}", flush=True)
            if "registered" not in line:
                self.status(f"STOP-SHORTCUT OFFLINE: {line.strip()}")

    def _serve(self) -> None:
        while self._running and self._sock is not None:
            try:
                connection, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            try:
                payload = connection.recv(64)
            finally:
                connection.close()
            command = payload.decode("utf-8", "replace").strip()
            self.dispatch(command)

    def dispatch(self, command: str) -> None:
        if command == "interrupt":
            self.on_interrupt()
        elif command == "fast" and self.on_fast is not None:
            self.on_fast()
        elif command == "big" and self.on_big is not None:
            self.on_big()
        elif command == "overlay" and self.on_overlay is not None:
            self.on_overlay()

    def set_pgup(self, armed: bool) -> None:
        if armed == self._pgup_armed or self.proc is None or self.proc.stdin is None:
            return
        if self.proc.poll() is not None:
            return
        try:
            self.proc.stdin.write("arm-pgup\n" if armed else "disarm-pgup\n")
            self.proc.stdin.flush()
            self._pgup_armed = armed
        except OSError:
            self._pgup_armed = False

    def stop(self) -> None:
        self._running = False
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            with contextlib.suppress(Exception):
                self.proc.wait(timeout=2)
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
            self._sock = None
        with contextlib.suppress(OSError):
            self.path.unlink()


class SingleInstanceServer:
    def __init__(self, callback: Any) -> None:
        self.callback = callback
        self.socket: socket.socket | None = None
        self.running = False

    @staticmethod
    def notify_existing() -> bool:
        try:
            with socket.create_connection(("127.0.0.1", INSTANCE_PORT), timeout=0.2) as client:
                client.sendall(b"RAISE")
            return True
        except OSError:
            return False

    def start(self) -> bool:
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.socket.bind(("127.0.0.1", INSTANCE_PORT))
        except OSError:
            self.socket.close()
            self.socket = None
            return False
        self.socket.listen(4)
        self.running = True
        threading.Thread(target=self._run, name="jarvis-single-instance", daemon=True).start()
        return True

    def stop(self) -> None:
        self.running = False
        if self.socket is not None:
            with contextlib.suppress(OSError):
                self.socket.close()

    def _run(self) -> None:
        assert self.socket is not None
        while self.running:
            try:
                connection, _ = self.socket.accept()
                connection.close()
                self.callback()
            except OSError:
                return


_PRESENTATION_BLOCKED_PREFIXES = (
    Path("/etc"),
    Path("/usr"),
    Path("/proc"),
    Path("/sys"),
    Path("/dev"),
    Path("/root"),
)
_PRESENTATION_BLOCKED_NAMES = frozenset(
    {".env", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "credentials.json"}
)


def _presentation_path_allowed(path: Path) -> bool:
    """Local presentation may open user files, but not secret or system paths."""
    try:
        resolved = path.expanduser().resolve()
    except OSError:
        return False
    parts = set(resolved.parts)
    if ".ssh" in parts or ".gnupg" in parts:
        return False
    name = resolved.name.lower()
    if name in _PRESENTATION_BLOCKED_NAMES or name.startswith(".env.") or name.endswith(".env"):
        return False
    for prefix in _PRESENTATION_BLOCKED_PREFIXES:
        if resolved == prefix or prefix in resolved.parents:
            return False
    return True


class _JarvisPage(QWebEnginePage):
    """Keep the Bridge on the local shell. Embedded pages cannot navigate it away."""

    def acceptNavigationRequest(self, url: QUrl, nav_type: Any, is_main_frame: bool) -> bool:  # noqa: N802
        scheme = (url.scheme() or "").lower()
        host = (url.host() or "").lower()
        if is_main_frame:
            if scheme in {"", "about", "data", "qrc"}:
                return True
            return scheme in {"http", "https"} and host == "jarvis.local"
        if scheme in {"", "about", "data", "blob"}:
            return True
        if scheme not in {"http", "https"}:
            return False
        check = validate_public_http_url(url.toString(), resolve_dns=True)
        return bool(check.ok)


class Bridge(QObject):
    """Dünner Adapter: HUD-Ereignisse, Audio und Core-Streams."""

    js = Signal(str, str)
    raiseRequested = Signal()
    voiceToggleRequested = Signal()
    modelFastRequested = Signal()
    modelBigRequested = Signal()
    # STT/TTS/async worker threads → Qt main thread (QTimer + UI state must not run off-thread).
    ttsStatusReceived = Signal(str, object)
    sttStatusReceived = Signal(str)
    voiceTranscriptReceived = Signal(str)
    voiceRecordingDone = Signal()
    voiceSpeechStart = Signal()
    voiceSpeechEnd = Signal()
    voiceBargeIn = Signal()
    voiceResumeRequested = Signal()
    interruptRequested = Signal()
    overlayToggleRequested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.instance = SingleInstanceServer(lambda: self.raiseRequested.emit())
        self._secondary = not self.instance.start()
        if self._secondary:
            SingleInstanceServer.notify_existing()
            QTimer.singleShot(0, QApplication.instance().quit)
            return

        self.runtime = AsyncRuntime()
        self.core = JarvisCore()
        self.selected_model = "fast"
        self._model_switching = False
        self.search_enabled = False
        self.voice_active = False
        self.voice_queue: list[str] = []
        self.voice_streaming = False
        self._presentation_open = False
        self.state = "idle"
        self._job: Future[Any] | None = None
        self._prepare_job: Future[Any] | None = None
        self._stream_sequence = 0
        self._active_stream_id: int | None = None
        self._active_input_mode: str | None = None
        self._tts_active = False
        self._activity_sequence = 0
        self._active_activity_id = 0
        self._t0, self._ttft, self._ttfs = 0.0, False, True
        self._chat_id: str | None = None
        self._voice_latency = VoiceLatencyLog()
        self._stt_cold = True
        self._first_tts_enqueued = False
        self._pending_barge_listen = False
        # Continuous Core conversation: one click → listen loop until stop phrase / manual stop.
        self._voice_session = False
        self._voice_session_id = 0
        self._voice_resume_generation = 0
        self._voice_settle_ms = max(
            0, int(os.getenv("JARVIS_VOICE_SETTLE_MS", "350") or "350")
        )
        self._voice_settle_timer: QTimer | None = None
        self._tts_idle_handled = False
        self._unclear_apology_active = False
        self._mic_start_failures = 0
        self._boot_in_progress = False
        self._stop_listen = False
        self._interrupt_shortcut: InterruptShortcut | None = None

        self.ttsStatusReceived.connect(self._on_tts_status_main)
        self.sttStatusReceived.connect(self._on_stt_status_main)
        self.voiceTranscriptReceived.connect(self._on_voice_transcript_main)
        self.voiceRecordingDone.connect(self._on_voice_recording_done_main)
        self.voiceSpeechStart.connect(self._on_speech_start)
        self.voiceSpeechEnd.connect(self._on_speech_end)
        self.voiceBargeIn.connect(self._on_barge_in)
        self.voiceResumeRequested.connect(self._schedule_voice_resume)
        self.interruptRequested.connect(self.cancelStream)

        self.qwen_tts = QwenTTSServerManager()
        self.tts = JarvisTTS(
            manager=self.qwen_tts,
            on_status=lambda status, request_id=None: self.ttsStatusReceived.emit(
                status, request_id
            ),
            on_level=lambda level: self.emit("audio", {"level": level, "source": "tts"}),
            on_first_audio=self._on_tts_first_audio,
            on_timing=self._on_tts_timing,
        )
        self.voice = VoiceActivitySTT(
            on_transcript=lambda text: self.voiceTranscriptReceived.emit(text),
            on_status=lambda status: self.sttStatusReceived.emit(status),
            on_level=lambda level: self.emit("audio", {"level": level, "source": "stt"}),
            on_error=lambda error: self.emit("status", f"VOICE ERROR: {error}"),
            on_done=lambda: self.voiceRecordingDone.emit(),
            on_speech_start=lambda: self.voiceSpeechStart.emit(),
            on_speech_end=lambda: self.voiceSpeechEnd.emit(),
            on_barge_in=lambda: self.voiceBargeIn.emit(),
            # Rolling partials off in normal voice — they starve speculative/final Whisper.
        )
        # Hotkeys laufen im pynput-Thread; Signale serialisieren auf den Qt-Hauptthread.
        self.voiceToggleRequested.connect(self.toggleVoice)
        self.modelFastRequested.connect(lambda: self.setModel("fast"))
        self.modelBigRequested.connect(lambda: self.setModel("reasoning"))
        self.hotkey = GlobalHotkey(
            self.voiceToggleRequested.emit,
            self.modelFastRequested.emit,
            self.modelBigRequested.emit,
            self._status,
        )
        self.hotkey.start()
        self._interrupt_shortcut = InterruptShortcut(
            self.interruptRequested.emit,
            self._status,
            self.modelFastRequested.emit,
            self.modelBigRequested.emit,
            self.overlayToggleRequested.emit,
        )
        self._interrupt_shortcut.start()
        self._shortcut_timer = QTimer(self)
        self._shortcut_timer.setInterval(250)
        self._shortcut_timer.timeout.connect(self._sync_pgup_shortcut)
        self._shortcut_timer.start()
        self.voice.preload()
        self.llama = LlamaServerManager()
        # Attachment vision stays on Ollama CPU. Desktop screenshots use Fast with the Qwen3.5 projector.
        self.ollama = OllamaManager()
        self.vision = VisionService(self.core.llm.memory, self.ollama)
        self._bind_desktop_vision()
        future = self.runtime.submit(self._boot())
        future.add_done_callback(self._future_error)

    @Slot(str)
    def submitText(self, prompt: str) -> None:
        """Kompatibilität für ältere QWebChannel-Seiten: lokaler Fast-Text."""
        if (prompt := prompt.strip()):
            self.emit("user", {"text": prompt, "input_mode": "text"})
            self._start_stream(prompt, input_mode="text", preset="fast")

    @Slot(str, str)
    def submitChat(self, prompt: str, reasoning_level: str) -> None:
        """Der sichtbare Chat ist absichtlich immer an das primäre Textmodell gebunden."""
        if (prompt := prompt.strip()):
            self._submit_chat(prompt, reasoning_level)

    @Slot(str)
    def reportDropDiagnostics(self, encoded_diagnostics: str) -> None:
        """Log browser DataTransfer diagnostics from the composer (no secrets beyond URLs)."""
        try:
            payload = json.loads(encoded_diagnostics or "{}")
        except json.JSONDecodeError:
            print("[jarvis-drop] diagnostics: invalid JSON", flush=True)
            return
        print(f"[jarvis-drop] diagnostics: {json.dumps(payload, ensure_ascii=False)[:2000]}", flush=True)

    @Slot(str)
    def fetchDropImages(self, encoded_urls: str) -> None:
        """Resolve dropped http(s)/file image URLs into composer data-URLs (validated)."""
        try:
            raw = json.loads(encoded_urls or "[]")
        except json.JSONDecodeError:
            self.emit("attachmentInfo", {"message": "Drop-URLs ungültig."})
            return
        drop_id = ""
        if isinstance(raw, dict):
            drop_id = str(raw.get("drop_id") or "").strip()
            raw_urls = raw.get("urls") if isinstance(raw.get("urls"), list) else []
        else:
            raw_urls = raw
        if not drop_id:
            drop_id = f"bridge-{int(time.time() * 1000) % 10_000_000:x}"
        urls = normalize_drop_urls(raw_urls)
        print(f"[jarvis-drop] fetchDropImages drop_id={drop_id} urls={urls!r}", flush=True)
        if not urls:
            self.emit("attachmentInfo", {"message": "Keine Bild-URLs im Drop gefunden."})
            return

        async def run() -> None:
            loaded_pairs: list[tuple[str, bytes]] = []
            errors: list[str] = []
            seen_source_urls: set[str] = set()
            for url in urls:
                try:
                    name, data = await asyncio.to_thread(load_drop_image, url)
                    digest = hashlib.sha256(data).hexdigest()
                    print(
                        f"[jarvis-drop] loaded drop_id={drop_id} url={url!r} "
                        f"name={name!r} sha256={digest[:16]}… bytes={len(data)}",
                        flush=True,
                    )
                    loaded_pairs.append((name, data))
                    seen_source_urls.add(url)
                except AttachmentValidationError as error:
                    errors.append(str(error))
                except Exception as error:
                    errors.append(f"Drop fehlgeschlagen: {error}")
            unique = dedupe_image_payloads(loaded_pairs)
            loaded: list[dict[str, object]] = []
            for name, data, digest in unique:
                mime = {
                    ".png": "image/png",
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".webp": "image/webp",
                }.get(Path(name).suffix.lower(), "image/png")
                loaded.append(
                    {
                        "name": name,
                        "data": f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}",
                        "size": len(data),
                        # Full content hash so Bridge drops and FileReader drops share identity.
                        "fingerprint": f"sha256:{digest}",
                        "drop_id": drop_id,
                    }
                )
            print(
                f"[jarvis-drop] emit drop_id={drop_id} unique={len(loaded)} "
                f"raw={len(loaded_pairs)} sources={len(seen_source_urls)}",
                flush=True,
            )
            # Always settle the composer pending counter, even when every URL failed.
            self.emit("dropAttachments", {"images": loaded, "drop_id": drop_id})
            if errors:
                self.emit(
                    "attachmentInfo",
                    {
                        "message": errors[0]
                        if len(errors) == 1
                        else f"{len(errors)} Drop-Fehler. Erster: {errors[0]}"
                    },
                )

        future = self.runtime.submit(run())
        future.add_done_callback(self._future_error)

    @Slot(str, str, str)
    def submitChatWithImages(self, prompt: str, reasoning_level: str, encoded_images: str) -> None:
        """Store attachments, run local vision, then answer with the active text model + image context."""
        level = reasoning_level.lower() if reasoning_level.lower() in {"low", "medium", "high"} else "medium"
        question = (prompt or "").strip() or DEFAULT_IMAGE_PROMPT
        try:
            raw_images = json.loads(encoded_images or "[]")
        except json.JSONDecodeError:
            self.emit("assistantError", {"id": -1, "message": "Bilddaten konnten nicht gelesen werden."})
            return
        if not isinstance(raw_images, list) or not raw_images:
            self._submit_chat(question, level)
            return
        try:
            files = [_decode_browser_image(item) for item in raw_images]
        except AttachmentValidationError as error:
            self.emit("assistantError", {"id": -1, "message": str(error)})
            return
        except Exception as error:
            self.emit("assistantError", {"id": -1, "message": f"Bildanhang ungültig: {error}"})
            return
        if len(files) > MAX_IMAGE_PAYLOAD:
            self.emit("assistantError", {"id": -1, "message": "Pro Nachricht sind maximal acht Bilder erlaubt."})
            return

        self._interrupt_current(None)
        self._stream_sequence += 1
        request_id = self._stream_sequence
        self._begin_activity("Bereite Bildkontext vor", request_id)
        memory = self.core.llm.memory

        async def prepare() -> None:
            chat_id: str | None = None
            created_here = False
            stored: list[dict[str, str]] = []
            message_saved = False
            try:
                chat_id = self._chat_id
                if chat_id is None:
                    chat_id = await asyncio.to_thread(memory.create_chat)
                    created_here = True
                self._chat_id = chat_id
                history = await asyncio.to_thread(memory.chat_history, chat_id)
                prior_context = await asyncio.to_thread(memory.image_context_for, chat_id)
                stored = await asyncio.to_thread(memory.save_attachments, chat_id, files)
                message_id = await asyncio.to_thread(
                    memory.append_chat_message, chat_id, "user", question, stored
                )
                message_saved = True
                if request_id != self._stream_sequence:
                    return
                preview = [
                    {
                        "name": item["name"],
                        "data": raw_images[index].get("data", "") if index < len(raw_images) else "",
                    }
                    for index, item in enumerate(stored)
                ]
                self.emit(
                    "user",
                    {
                        "text": question,
                        "input_mode": "chat",
                        "images": preview,
                        "attachment_notice": f"{len(stored)} Bild(er) angehängt",
                    },
                )
                self._status_for(request_id, "Analysiere Bild")
                vision = await self.vision.analyze_and_store(
                    chat_id=chat_id,
                    message_id=message_id,
                    attachment_ids=[item["id"] for item in stored],
                    question=question,
                    active_model=self.core.llm.model,
                    on_status=lambda status: self._status_for(request_id, status),
                )
                if request_id != self._stream_sequence:
                    return
                image_context = "\n\n".join(
                    part for part in (prior_context, f"Aktueller Bildbefund:\n{vision.analysis}") if part
                )
                self._prepare_job = None
                self._start_stream(
                    question,
                    input_mode="chat",
                    preset="reasoning",
                    reasoning_level=level,
                    image_context=image_context,
                    chat_id=chat_id,
                    history=history,
                )
            except asyncio.CancelledError:
                if stored and chat_id and not message_saved:
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(memory.discard_attachments, chat_id, stored)
                if created_here and chat_id and not message_saved:
                    removed = False
                    with contextlib.suppress(Exception):
                        removed = await asyncio.to_thread(memory.delete_chat_if_empty, chat_id)
                    if removed and self._chat_id == chat_id:
                        self._chat_id = None
                raise
            except Exception as error:
                if stored and chat_id and not message_saved:
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(memory.discard_attachments, chat_id, stored)
                if created_here and chat_id and not message_saved:
                    removed = False
                    with contextlib.suppress(Exception):
                        removed = await asyncio.to_thread(memory.delete_chat_if_empty, chat_id)
                    if removed and self._chat_id == chat_id:
                        self._chat_id = None
                self._clear_activity()
                self.emit("assistantError", {"id": -1, "message": f"Bildanalyse fehlgeschlagen: {error}"})

        self._prepare_job = self.runtime.submit(prepare())

    def _submit_chat(self, prompt: str, reasoning_level: str) -> None:
        level = reasoning_level.lower() if reasoning_level.lower() in {"low", "medium", "high"} else "medium"
        self._interrupt_current(None)
        self._stream_sequence += 1
        request_id = self._stream_sequence
        self._begin_activity("Analysiere Anfrage", request_id)
        memory = self.core.llm.memory

        async def prepare() -> None:
            chat_id: str | None = None
            created_here = False
            try:
                chat_id = self._chat_id
                if chat_id is None:
                    chat_id = await asyncio.to_thread(memory.create_chat)
                    created_here = True
                self._chat_id = chat_id
                # Verlauf vor dem Anhängen der neuen Nachricht laden: so lässt sich jeder Archivchat fortsetzen.
                history = await asyncio.to_thread(memory.chat_history, chat_id)
                image_context = await asyncio.to_thread(memory.image_context_for, chat_id)
                await asyncio.to_thread(memory.append_chat_message, chat_id, "user", prompt, [])
                if request_id != self._stream_sequence:
                    return
                self.emit("user", {"text": prompt, "input_mode": "chat", "images": [], "attachment_notice": ""})
                self._prepare_job = None
                self._start_stream(prompt, input_mode="chat", preset="reasoning", reasoning_level=level,
                                   image_context=image_context, chat_id=chat_id, history=history)
            except asyncio.CancelledError:
                if created_here and chat_id:
                    removed = False
                    with contextlib.suppress(Exception):
                        removed = await asyncio.to_thread(memory.delete_chat_if_empty, chat_id)
                    if removed and self._chat_id == chat_id:
                        self._chat_id = None
                raise
            except Exception as error:
                if created_here and chat_id:
                    removed = False
                    with contextlib.suppress(Exception):
                        removed = await asyncio.to_thread(memory.delete_chat_if_empty, chat_id)
                    if removed and self._chat_id == chat_id:
                        self._chat_id = None
                self._clear_activity()
                self.emit("assistantError", {"id": -1, "message": f"Nachricht konnte nicht gespeichert werden: {error}"})

        self._prepare_job = self.runtime.submit(prepare())

    def _task_active(self) -> bool:
        return (
            self._active_stream_id is not None
            or self._tts_active
            or self.state in {"thinking", "speaking", "transcribing"}
            or getattr(self, "_stop_listen", False)
        )

    def _sync_pgup_shortcut(self) -> None:
        shortcut = getattr(self, "_interrupt_shortcut", None)
        if shortcut is None:
            return
        shortcut.set_pgup(self._task_active())

    @Slot()
    def cancelStream(self) -> None:
        """Bricht ausschließlich die aktuell laufende Ausgabe ab."""
        self._interrupt_current("Antwort abgebrochen.")

    @Slot()
    def prepareChat(self) -> None:
        # Chat loads Big — same VRAM teardown as F3; never leave Core listen half-open.
        # Mirror setModel: refuse while a completion or switch is already in flight.
        if self._job and not self._job.done():
            self._status("Chat-Vorbereitung während einer Antwort nicht möglich.")
            return
        if self._model_switching or self._boot_in_progress:
            self._status("Modellwechsel bereits aktiv.")
            return
        if self._voice_session:
            self._end_voice_session(reason="model_switch")

        async def run() -> None:
            await self._ensure_model_slot("big", self._status)
            await self.core.vorbereiten("reasoning", self._status)

        future = self.runtime.submit(run())
        future.add_done_callback(self._future_error)

    @Slot()
    def startNewChat(self) -> None:
        """Clears the active chat UI without creating an archive row until the first message."""
        self._interrupt_current(None)
        previous = self._chat_id
        self._chat_id = None

        async def reset() -> None:
            if previous:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(self.core.llm.memory.delete_chat_if_empty, previous)
            self.emit("chatStarted", {"id": None})

        future = self.runtime.submit(reset())
        future.add_done_callback(self._future_error)

    @Slot(str)
    def requestMemory(self, query: str = "") -> None:
        async def load() -> None:
            payload = await asyncio.to_thread(self.core.llm.memory.browse, query)
            self.emit("memory", payload)

        future = self.runtime.submit(load())
        future.add_done_callback(self._future_error)

    @Slot(str, str)
    def resolveMemoryProposal(self, ref: str, action: str) -> None:
        """Approve or reject a proposed Facts/*.md entry (explicit user consent)."""
        self.resolveMemoryProposalEdit(ref, action, "")

    @Slot(str, str, str)
    def resolveMemoryProposalEdit(self, ref: str, action: str, edited_body: str) -> None:
        async def run() -> None:
            memory = self.core.llm.memory
            act = (action or "").strip().lower()
            try:
                if act in {"approve", "confirm", "accept"}:
                    body = edited_body if edited_body.strip() else None
                    result = await asyncio.to_thread(memory.confirm_fact, ref, body=body)
                    self.emit(
                        "memoryProposalResolved",
                        {"ref": result.get("ref") or ref, "action": "approved", "result": result},
                    )
                elif act in {"reject", "deny", "delete"}:
                    result = await asyncio.to_thread(memory.reject_fact, ref)
                    self.emit(
                        "memoryProposalResolved",
                        {"ref": result.get("ref") or ref, "action": "rejected", "result": result},
                    )
                else:
                    self.emit("memoryProposalResolved", {"ref": ref, "action": "error", "message": f"Unbekannte Aktion: {action}"})
                    return
                payload = await asyncio.to_thread(memory.browse, "")
                self.emit("memory", payload)
            except Exception as error:
                self.emit(
                    "memoryProposalResolved",
                    {"ref": ref, "action": "error", "message": str(error)},
                )

        future = self.runtime.submit(run())
        future.add_done_callback(self._future_error)

    @Slot(str)
    def deleteVaultFact(self, ref: str) -> None:
        """User-initiated Facts delete from Gedächtnis (backup kept)."""

        async def run() -> None:
            try:
                result = await asyncio.to_thread(self.core.llm.memory.delete_vault_note, ref)
                self.emit("memory", await asyncio.to_thread(self.core.llm.memory.browse, ""))
                self.emit("status", f"Fakt gelöscht: {result.get('ref') or ref}")
            except Exception as error:
                self.emit("archiveError", f"Fakt konnte nicht gelöscht werden: {error}")

        future = self.runtime.submit(run())
        future.add_done_callback(self._future_error)

    @Slot()
    def requestArchive(self) -> None:
        async def load() -> None:
            self.emit("archive", await self._archive_payload())
        future = self.runtime.submit(load())
        future.add_done_callback(self._future_error)

    @Slot(str)
    def openArchiveChat(self, chat_id: str) -> None:
        self._interrupt_current(None)
        previous = self._chat_id

        async def load() -> None:
            if previous and previous != chat_id:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(self.core.llm.memory.delete_chat_if_empty, previous)
            chat = await asyncio.to_thread(self.core.llm.memory.get_chat, chat_id)
            self._chat_id = chat_id
            self.emit("chatLoaded", chat)

        future = self.runtime.submit(load())
        future.add_done_callback(self._future_error)

    @Slot(str)
    def deleteArchiveChat(self, chat_id: str) -> None:
        async def delete() -> None:
            try:
                await asyncio.to_thread(self.core.llm.memory.delete_chat, chat_id)
                if self._chat_id == chat_id:
                    self._chat_id = None
                self.emit("archive", await self._archive_payload())
            except Exception as error:
                self.emit("archiveError", f"Chat konnte nicht gelöscht werden: {error}")
        self.runtime.submit(delete())

    @Slot(str)
    def deleteArchiveDocument(self, ref: str) -> None:
        async def delete() -> None:
            try:
                await asyncio.to_thread(self.core.llm.memory.delete_archive_document, ref)
                self.emit("archive", await self._archive_payload())
            except Exception as error:
                self.emit("archiveError", f"Dokument konnte nicht gelöscht werden: {error}")
        self.runtime.submit(delete())

    async def _archive_payload(self) -> dict[str, object]:
        return {
            "chats": await asyncio.to_thread(self.core.llm.memory.list_chats),
            "documents": await asyncio.to_thread(self.core.llm.memory.list_archive_documents),
        }

    @Slot()
    def autoNameChats(self) -> None:
        """Auto-titles only default/auto chats; never overwrites title_state=manual."""
        async def name_all() -> None:
            memory = self.core.llm.memory
            candidates = await asyncio.to_thread(memory.title_candidates)
            self.emit("archiveNaming", {"total": len(candidates), "current": 0})
            for number, item in enumerate(candidates, 1):
                try:
                    title = await self.core.llm.title_chat(item["context"])
                    if title:
                        await asyncio.to_thread(
                            memory.set_auto_title, item["id"], title, allow_replace_auto=True
                        )
                except Exception as error:
                    self._status(f"Archivname fehlgeschlagen: {error}")
                self.emit("archiveNaming", {"total": len(candidates), "current": number})
            self.emit("archive", await self._archive_payload())
        self.runtime.submit(name_all())

    @Slot(str)
    def setModel(self, preset: str) -> None:
        # F2 → fast (Fast GGUF); F3 / Writing → reasoning (Big GGUF).
        if self._job and not self._job.done():
            self._status("Modellwechsel während einer Antwort nicht möglich.")
            return
        if self._model_switching or self._boot_in_progress:
            self._status("Modellwechsel bereits aktiv.")
            return
        # VRAM switch must not leave a Core listen session half-open.
        if self._voice_session:
            self._end_voice_session(reason="model_switch")
        self.selected_model = self.core.normalisiere_modus(preset if preset in UI_PRESETS else "fast")
        slot = preset_to_slot(self.selected_model)
        self.emit("modelPreset", {"preset": self.selected_model, "slot": slot})

        async def run() -> None:
            await self._ensure_model_slot(slot, self._status)

        future = self.runtime.submit(run())
        future.add_done_callback(self._future_error)

    @Slot(bool)
    def setSearchEnabled(self, enabled: bool) -> None:
        self.search_enabled = bool(enabled)
        self.emit("search", {"enabled": self.search_enabled})

    @Slot(bool)
    def setPresentationOpen(self, open: bool) -> None:
        """Frontend reports presentation visibility for voice dismiss phrases."""
        self._presentation_open = bool(open)

    @Slot(str)
    def presentLocalPath(self, path: str) -> None:
        """Classify a local file and push it into the presentation surface.

        Path normalization stays on the Qt thread; LibreOffice/MIME work runs on the
        async runtime so large Office drops do not freeze mic/nav. Failures always
        emit an ``unsupported`` presentation instead of crashing.
        """
        raw = str(path or "").strip()
        if not raw:
            self._presentation(
                {
                    "type": "unsupported",
                    "title": "Datei",
                    "filename": "",
                    "path": "",
                    "mime": "application/octet-stream",
                    "reason": "Kein Dateipfad übergeben.",
                    "openable": False,
                }
            )
            return
        # Accept both real paths and percent-encoded file:// URLs from desktop drops.
        if raw.lower().startswith("file:"):
            parsed = QUrl(raw)
            local = parsed.toLocalFile() if parsed.isValid() else ""
            raw = local or raw
        target = Path(raw).expanduser()
        with contextlib.suppress(OSError):
            target = target.resolve()
        if not _presentation_path_allowed(target):
            self._presentation(
                {
                    "type": "unsupported",
                    "title": target.name or "Datei",
                    "filename": target.name,
                    "path": "",
                    "mime": "application/octet-stream",
                    "reason": "Dieser Pfad ist aus Sicherheitsgründen gesperrt.",
                    "openable": False,
                }
            )
            return
        cache = Path.home() / ".cache" / "jarvis" / "present"

        async def run() -> None:
            try:
                payload = await asyncio.to_thread(build_file_presentation, target, cache_dir=cache)
            except Exception as error:
                payload = {
                    "type": "unsupported",
                    "title": target.name or str(target),
                    "filename": target.name,
                    "path": str(target),
                    "mime": "application/octet-stream",
                    "reason": f"Datei konnte nicht geladen werden: {error}",
                    "openable": target.is_file(),
                }
            self._presentation(payload)

        future = self.runtime.submit(run())
        error_cb = getattr(self, "_future_error", None)
        if callable(error_cb):
            future.add_done_callback(error_cb)

    @Slot(str)
    def presentUrl(self, url: str) -> None:
        """Open a public http(s) page inside the presentation iframe (SSRF-safe)."""
        self._presentation(build_url_presentation(str(url or ""), resolve_dns=True))

    @Slot(str)
    def openLocalPath(self, path: str) -> None:
        """Fallback: open an unsupported/oversized file with the desktop handler."""
        target = Path(str(path or "")).expanduser().resolve()
        if not target.is_file() or not _presentation_path_allowed(target):
            self._status(f"Datei nicht gefunden: {target}")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(target))):
            self._status(f"Konnte Datei nicht öffnen: {target.name}")

    @Slot(str)
    def openExternalUrl(self, url: str) -> None:
        """Open a public http(s) URL in the system browser (presentation fallback)."""
        check = validate_public_http_url(str(url or ""), resolve_dns=True)
        if not check.ok:
            self._status(check.error or "Nur öffentliche http(s)-Adressen können extern geöffnet werden.")
            return
        if not QDesktopServices.openUrl(QUrl(check.url)):
            self._status("Externe URL konnte nicht geöffnet werden.")

    @staticmethod
    def _is_presentation_dismiss(text: str) -> bool:
        """Voice close: 'Okay, reicht' (and close variants). Does not invent other commands."""
        return Bridge._is_voice_stop_phrase(text)

    @staticmethod
    def _is_voice_stop_phrase(text: str) -> bool:
        return Bridge._stop_phrase_kind(text) is not None

    @staticmethod
    def _stop_phrase_kind(text: str) -> str | None:
        """Spoken stop for continuous Core session / presentation dismiss."""
        cleaned = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text.casefold())
        normalized = " ".join(cleaned.split())
        words = set(normalized.split())
        named = any(name in words for name in ("jarvis", "javis", "jarwis"))
        stopped = any(word in words for word in ("stopp", "stop", "stoppe"))
        if named and stopped:
            return "hard"
        if normalized in {"okay reicht", "ok reicht", "o k reicht"}:
            return "soft"
        return None

    @staticmethod
    def _stop_listen_accepts(text: str) -> bool:
        """During thinking or speech, accept the stop phrases and short STT distortions."""
        if Bridge._is_voice_stop_phrase(text) or Bridge._contains_stop_phrase(text):
            return True
        cleaned = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text.casefold())
        words = cleaned.split()
        stop_words = {"stopp", "stop", "stoppe"}
        return 0 < len(words) <= 5 and any(word in stop_words for word in words)

    @staticmethod
    def _contains_stop_phrase(text: str) -> bool:
        cleaned = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text.casefold())
        normalized = " ".join(cleaned.split())
        if Bridge._is_voice_stop_phrase(text):
            return True
        return "okay reicht" in normalized or "ok reicht" in normalized

    @staticmethod
    def _is_hard_stop_phrase(text: str) -> bool:
        cleaned = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text.casefold())
        normalized = " ".join(cleaned.split())
        return Bridge._stop_phrase_kind(text) == "hard"

    def _tts_response_pending(self) -> bool:
        """True while spoken audio for the active voice stream is queued or playing."""
        return bool(
            self._tts_active
            or self.state == "speaking"
            or (self._first_tts_enqueued and self._active_stream_id is not None)
        )

    @Slot()
    def toggleVoice(self) -> None:
        """Core / hotkey: continuous conversation session (one click → listen loop)."""
        if self._voice_session:
            self._end_voice_session(reason="manual")
            return
        if self.voice_active:
            # Orphan listen without session — stop without starting continuous mode.
            self.voice_active = False
            with contextlib.suppress(Exception):
                self.voice.stop(join=False)
            self.emit("voice", {"active": False})
            self._clear_activity()
            self.set_state("idle")
            return
        # Starting a session interrupts any leftover playback first (no auto-resume).
        if self._tts_active or self.voice_streaming or self._tts_response_pending():
            self._pending_barge_listen = False
            self._interrupt_current("Antwort unterbrochen.")
        else:
            self._interrupt_current(None)
        self._start_voice_session()

    @Slot()
    def toggleVoiceOnce(self) -> None:
        """Chat mic: single listen → answer → idle (no continuous session)."""
        if self._voice_session:
            # Don't leave Core session half-alive if Chat mic is used mid-session.
            self._end_voice_session(reason="manual_once")
            return
        if self.voice_active:
            self.voice_active = False
            with contextlib.suppress(Exception):
                self.voice.stop(join=False)
            self.emit("voice", {"active": False})
            self._clear_activity()
            self.set_state("idle")
            return
        if self._tts_active or self.voice_streaming or self._tts_response_pending():
            self._voice_latency.interrupt()
            self._pending_barge_listen = True
            self._interrupt_current("Antwort unterbrochen.")
            return
        self._interrupt_current(None)
        self._begin_voice_listen(cold=self._stt_cold)

    def _voice_session_log(self, event: str, **meta: Any) -> None:
        """Timestamped session state transitions for runtime diagnosis."""
        payload = {
            "t": round(time.perf_counter(), 4),
            "session": self._voice_session_id,
            "active": self._voice_session,
            "state": self.state,
            "event": event,
            **meta,
        }
        print(f"[jarvis-voice-session] {json.dumps(payload, ensure_ascii=False)}", flush=True)

    def _start_voice_session(self) -> None:
        self._cancel_voice_settle()
        self._voice_session = True
        self._voice_session_id += 1
        self._pending_barge_listen = False
        self._tts_idle_handled = False
        self._mic_start_failures = 0
        self._voice_session_log("session_start")
        self.emit("voiceSession", {"active": True, "session": self._voice_session_id})
        self._begin_voice_listen(cold=self._stt_cold)

    def _end_voice_session(self, *, reason: str = "manual") -> None:
        """Stop continuous Core conversation and release mic/TTS work (non-blocking)."""
        self._cancel_voice_settle()
        was_session = self._voice_session
        self._voice_session = False
        self._pending_barge_listen = False
        self.voice_active = False
        self._tts_idle_handled = True
        self._unclear_apology_active = False
        self._voice_session_log("session_end", reason=reason)
        # Never join Whisper / wait on TTS teardown on the Qt UI thread.
        with contextlib.suppress(Exception):
            self.voice.stop(join=False)
        speaking = self._tts_active or self.voice_streaming or self._tts_response_pending()
        if speaking:
            self._voice_latency.interrupt()
            self._interrupt_current(None)
        elif self.voice_queue or self.voice_streaming:
            self.voice_queue.clear()
            self.voice_streaming = False
        self.emit("voice", {"active": False})
        if was_session:
            self.emit(
                "voiceSession",
                {"active": False, "reason": reason, "session": self._voice_session_id},
            )
        self._clear_activity()
        if self.state != "boot":
            self.set_state("idle")

    def _cancel_voice_settle(self) -> None:
        self._voice_resume_generation += 1
        timer = self._voice_settle_timer
        self._voice_settle_timer = None
        if timer is not None:
            with contextlib.suppress(Exception):
                timer.stop()
            with contextlib.suppress(Exception):
                timer.deleteLater()

    def _schedule_voice_resume(self) -> None:
        """After TTS finishes in a session: wait settle delay, then listen again.

        Safe from any thread: off the Qt GUI thread we bounce via voiceResumeRequested
        so QTimer is never created on the asyncio/STT/TTS workers.
        """
        app = QApplication.instance()
        if (
            app is not None
            and hasattr(self, "voiceResumeRequested")
            and QThread.currentThread() is not app.thread()
        ):
            self.voiceResumeRequested.emit()
            return
        if not self._voice_session:
            return
        self._cancel_voice_settle()
        generation = self._voice_resume_generation
        delay = max(0, int(self._voice_settle_ms))
        self._voice_session_log("schedule_resume", generation=generation, delay_ms=delay)
        if delay <= 0:
            self._voice_resume_after_settle(generation)
            return
        # singleShot must run on the Qt main thread (callers are Signal-marshalled).
        QTimer.singleShot(delay, lambda: self._voice_resume_after_settle(generation))

    def _voice_resume_after_settle(self, generation: int) -> None:
        if generation != self._voice_resume_generation:
            self._voice_session_log(
                "resume_skip_stale",
                generation=generation,
                current=self._voice_resume_generation,
            )
            return
        self._voice_settle_timer = None
        if not self._voice_session:
            return
        # Stale mic flag after NO SPEECH (status can arrive before on_done): stream already idle.
        if self.voice_active and getattr(self.voice, "mode", None) in {"idle", None}:
            self.voice_active = False
        # Gate on live ownership only — after TTS_IDLE, state may still read
        # "speaking" briefly; _tts_response_pending() would falsely block resume.
        # Live TTS / LLM ownership must not retry here — TTS_IDLE / _voice_done reschedule.
        if (
            self.voice_active
            or self._tts_active
            or self.voice_streaming
            or (self._first_tts_enqueued and self._active_stream_id is not None)
        ):
            self._voice_session_log(
                "resume_blocked",
                voice_active=self.voice_active,
                tts_active=self._tts_active,
                voice_streaming=self.voice_streaming,
                stream=self._active_stream_id,
            )
            return
        self._voice_session_log("resume_listen")
        self._begin_voice_listen(cold=False)

    def _busy_for_stop_listen(self) -> bool:
        return bool(
            self._active_stream_id is not None
            or self._tts_active
            or self.state in {"thinking", "speaking", "transcribing"}
        )

    def _end_stop_listen(self) -> None:
        """Close the interrupt mic without ending a later normal listen turn."""
        self._stop_listen = False
        self.voice_active = False
        with contextlib.suppress(Exception):
            from pcm_player import set_stop_listen_duck

            set_stop_listen_duck(False)
        # Duplex stays open during speech so the user can interrupt. After playback
        # ends it must close, or the next listen overlaps a second capture session.
        if getattr(self.voice, "mode", None) in {"listen", "barge", "duplex"}:
            with contextlib.suppress(Exception):
                self.voice.stop(join=False)

    def _begin_stop_listen(self) -> None:
        """Keep the mic open while Jarvis thinks or speaks, and cancel on ordinary speech."""
        if not (self._voice_session or self._active_input_mode == "voice"):
            return
        if getattr(self.voice, "mode", None) == "duplex" and self.voice_active:
            self._stop_listen = True
            return
        if getattr(self.voice, "mode", None) == "listen" and self._stop_listen and self.voice_active:
            return
        self._stop_listen = True
        self.voice_active = True
        try:
            starter = getattr(self.voice, "start_duplex", None)
            if callable(starter):
                starter()
            else:
                self.voice.start(stop_listen=True)
        except TypeError:
            self.voice.start()
        except Exception as error:
            self.voice_active = False
            self._stop_listen = False
            self._status(f"VOICE ERROR: {error}")

    def _begin_voice_listen(self, *, cold: bool = False) -> None:
        self._stop_listen = False
        try:
            from pcm_player import set_stop_listen_duck

            set_stop_listen_duck(False)
        except Exception:
            pass
        self._pending_barge_listen = False
        self._cancel_voice_settle()
        self._tts_idle_handled = False
        self._voice_latency.begin_turn(cold=cold, source="listen")
        self._voice_latency.mark("mic_open")
        self.voice_active = True
        self.emit("voice", {"active": True})
        self._begin_activity("Höre zu")
        self.set_state("listening")
        self._voice_session_log("mic_start", cold=cold)
        try:
            self.voice.start()
        except Exception as error:
            self.voice_active = False
            self.emit("voice", {"active": False})
            self._status(f"VOICE ERROR: {error}")
            self._voice_session_log("mic_start_error", error=str(error))
            if self._voice_session:
                self._mic_start_failures = int(getattr(self, "_mic_start_failures", 0) or 0) + 1
                if self._mic_start_failures >= 3:
                    self._end_voice_session(reason="mic_error")
                else:
                    # Retry after settle — do not leave a continuous session deaf.
                    self.set_state("error")
                    self._schedule_voice_resume()
            else:
                self.set_state("idle")
        else:
            self._mic_start_failures = 0

    @Slot(str, object)
    def _on_tts_status_main(self, status: str, stream_id: object) -> None:
        sid: int | None
        if stream_id is None or isinstance(stream_id, bool):
            sid = None
        else:
            try:
                sid = int(stream_id)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                sid = None
        self._tts_status(status, sid)

    @Slot(str)
    def _on_stt_status_main(self, status: str) -> None:
        self._stt_status(status)

    @Slot(str)
    def _on_voice_transcript_main(self, text: str) -> None:
        self._voice_transcript(text)

    @Slot()
    def _on_voice_recording_done_main(self) -> None:
        self._voice_done_recording()

    def _on_speech_start(self) -> None:
        self._voice_latency.mark("speech_detect")

    def _on_speech_end(self) -> None:
        self._voice_latency.mark("end_of_speech")

    def _on_stt_partial(self, text: str) -> None:
        """Rolling STT hint for latency/UI only — must never start the LLM."""
        if not (text := text.strip()):
            return
        self._voice_latency.mark("first_partial_transcript", partial_chars=len(text))

    def _on_barge_in(self) -> None:
        """User started speaking. Stop the current turn and keep capturing that utterance."""
        if not (
            self._tts_active
            or self.state in {"thinking", "speaking", "transcribing"}
            or self._active_stream_id is not None
        ):
            return
        self._voice_latency.interrupt()
        self._pending_barge_listen = True
        self._interrupt_current("Antwort unterbrochen.")

    def _on_tts_first_audio(self, stream_id: int | None) -> None:
        if stream_id is not None and stream_id != self._active_stream_id:
            return
        self._voice_latency.mark("first_audio_write")
        self._voice_latency.mark("playback_start")

    def _on_tts_timing(self, event: str, **payload: Any) -> None:
        """Lightweight Edge TTS stage marks for voice_latency.jsonl (first utterance only)."""
        request_id = payload.pop("request_id", None)
        if request_id is not None and request_id != self._active_stream_id:
            return
        at = payload.pop("at", None)
        if event in {"edge_wss_start", "edge_wss_end", "edge_first_mp3", "edge_first_pcm"}:
            mark_kwargs = {"at": at} if at is not None else {}
            self._voice_latency.mark(event, **mark_kwargs)
            return
        if event == "edge_retry":
            attempt = int(payload.get("attempt") or 1)
            self._voice_latency.update_meta(
                edge_retry_count=max(0, attempt - 1),
                edge_last_retry_delay_ms=payload.get("retry_delay_ms"),
            )
            return
        if event == "edge_stream_done":
            meta = {
                key: payload[key]
                for key in (
                    "edge_retry_count",
                    "edge_wss_attempts",
                    "edge_retry_delay_ms_total",
                    "tts_chars",
                )
                if key in payload
            }
            if meta:
                self._voice_latency.update_meta(**meta)
            return
        if event == "qwen_request_start":
            meta = {
                key: payload[key]
                for key in ("tts_chars", "language", "seed", "instruct_len")
                if key in payload
            }
            meta["tts_backend"] = "qwen"
            self._voice_latency.update_meta(**meta)
            if at is not None:
                self._voice_latency.mark(event, at=at)
            return
        if event == "qwen_first_pcm":
            mark_kwargs = {"at": at} if at is not None else {}
            self._voice_latency.mark(event, **mark_kwargs)

    async def _boot(self) -> None:
        """Start owned llama-server on Fast, then warm TTS. Drives boot UX."""
        self._boot_in_progress = True
        self.set_state("boot")
        self._boot_phase("welcome", "Systems check")
        await asyncio.sleep(0.35)
        self._boot_phase("systems", "Initializing systems")
        try:
            self._boot_phase("server", "Starting llama-server")
            await self._ensure_model_slot("fast", self._boot_status, boot=True)
            self._boot_phase("model", "Fast model ready")
            await self.core.vorbereiten("fast", self._boot_status)
            self._boot_phase("voice", "Warming speech")
            await asyncio.to_thread(self.tts.warm)
            self._boot_phase("ready", "Ready")
            self.set_state("idle")
            self.emit("boot", {"phase": "done", "message": "Ready", "ready": True})
            self.emit("modelPreset", {"preset": "fast", "slot": "fast"})
        except Exception as error:
            message = self._format_boot_failure(error)
            self.set_state("error")
            self.emit("boot", {"phase": "error", "message": message, "ready": False})
            self._status(message)
            self._desktop_notify("Jarvis Start fehlgeschlagen", message)
            raise
        finally:
            self._boot_in_progress = False

    async def _ensure_model_slot(
        self,
        slot: str,
        on_status: Any = None,
        *,
        boot: bool = False,
    ) -> dict[str, object]:
        """Exclusive Fast/Big load; updates OpenAI client model id + context budget."""
        from context_builder import ContextBudget
        from inference_backend import resolve_max_tokens

        if getattr(self.llama, "vision_lease_held", False) is True:
            raise RuntimeError(
                "Vision-Analyse läuft. Modellwechsel bleibt gesperrt, bis das vorherige Modell wiederhergestellt ist."
            )
        target = preset_to_slot(slot) if slot not in ("fast", "big") else slot  # type: ignore[arg-type]
        label = "Fast" if target == "fast" else "Big"
        already = self.llama.active_slot == target and self.llama.owned
        show_load_ui = not boot and not already
        self._model_switching = True
        if show_load_ui:
            self.set_state("boot")
            self.emit(
                "modelLoad",
                {"slot": target, "phase": "loading", "message": f"Lade {label}-Modell…"},
            )
        try:
            # Never run Qwen TTS alongside Big — stop owned TTS before switching away from Fast.
            if target == "big":
                await asyncio.to_thread(self.qwen_tts.stop_owned, on_status)
                self.tts.use_edge()
            result = await self.llama.ensure_slot(target, on_status)  # type: ignore[arg-type]
            backend = self.core.llm.backend
            model_id = result.get("model_id")
            if model_id and hasattr(backend, "set_active_model"):
                backend.set_active_model(str(model_id))
            elif hasattr(backend, "mark_unready"):
                backend.mark_unready()
            ctx = int(result.get("context") or (4096 if target == "fast" else 8192))
            margin = int(os.getenv("JARVIS_CONTEXT_SAFETY_MARGIN", "256"))
            self.core.llm.context_builder.budget = ContextBudget(
                context_limit=ctx,
                reserved_output=resolve_max_tokens(),
                safety_margin=max(64, margin),
            )
            self.selected_model = "reasoning" if target == "big" else "fast"
            if target == "fast":
                await self._ensure_qwen_tts(on_status)
            if show_load_ui or boot:
                self.emit(
                    "modelLoad",
                    {
                        "slot": target,
                        "phase": "done",
                        "message": f"{label} bereit",
                        "model_id": model_id,
                        "context": ctx,
                        "tts": self.tts.backend,
                    },
                )
            if show_load_ui:
                self.set_state("idle")
            return result
        except Exception:
            self.emit(
                "modelLoad",
                {"slot": target, "phase": "error", "message": f"{label}-Laden fehlgeschlagen"},
            )
            if show_load_ui:
                self.set_state("error")
            raise
        finally:
            self._model_switching = False

    def _bind_desktop_vision(self) -> None:
        from desktop_vision import bind_runtime

        def pause_gpu(on_status: Any = None) -> dict[str, Any]:
            was_ready = bool(self.qwen_tts.ready or self.qwen_tts.owned)
            if was_ready:
                self.qwen_tts.stop_owned(on_status)
            self.tts.use_edge()
            return {"tts_was_ready": was_ready, "prefer_qwen": bool(self.tts.prefer_qwen)}

        def resume_gpu(previous_slot: str | None, state: dict[str, Any], on_status: Any = None) -> None:
            if previous_slot != "fast" or not state.get("prefer_qwen"):
                return
            try:
                self.qwen_tts.ensure_running(on_status)
                self.tts.use_qwen()
            except Exception as error:  # noqa: BLE001
                self.tts.use_edge()
                message = f"Qwen TTS nach Vision nicht bereit: {error}"
                if on_status:
                    on_status(message)
                else:
                    self._status(message)

        def wait_idle() -> None:
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                if not (self._tts_active or self.voice_streaming or self._tts_response_pending()):
                    return
                time.sleep(0.1)

        self.llama.bind_vision_hooks(pause_gpu=pause_gpu, resume_gpu=resume_gpu, wait_idle=wait_idle)
        bind_runtime(self.llama)

    async def _ensure_qwen_tts(self, on_status: Any = None) -> None:
        """Start owned Qwen TTS after Fast; fall back to Edge on failure."""
        if not self.tts.prefer_qwen:
            self.tts.use_edge()
            return
        try:
            await asyncio.to_thread(self.qwen_tts.ensure_running, on_status)
            self.tts.use_qwen()
        except Exception as error:  # noqa: BLE001
            self.tts.use_edge()
            message = f"Qwen TTS Fallback auf Edge: {error}"
            if on_status:
                on_status(message)
            else:
                self._status(message)

    @staticmethod
    def _format_boot_failure(error: BaseException) -> str:
        text = str(error).strip() or error.__class__.__name__
        if len(text) > 480:
            text = text[:477].rstrip() + "..."
        if not text.lower().startswith("startup failed"):
            text = f"Startup failed: {text}"
        return text

    @staticmethod
    def _desktop_notify(title: str, body: str) -> None:
        """Best-effort notify-send for boot failures (launcher already exited 0)."""
        if not shutil.which("notify-send"):
            return
        with contextlib.suppress(Exception):
            subprocess.Popen(  # noqa: S603
                ["notify-send", "-a", "Jarvis", "-u", "critical", title, body[:500]],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )

    def _boot_phase(self, phase: str, message: str) -> None:
        self.emit("boot", {"phase": phase, "message": message, "ready": False})
        self._status(message)

    def _boot_status(self, status: str) -> None:
        self._status(status)
        self.emit("boot", {"phase": "progress", "message": status, "ready": False})

    @Slot()
    def retryBoot(self) -> None:
        """User-triggered recovery after a failed llama-server boot."""
        if getattr(self, "_boot_retrying", False):
            return
        self._boot_retrying = True
        self.set_state("boot")
        self.emit("boot", {"phase": "retry", "message": "Retrying model server...", "ready": False})

        async def run() -> None:
            try:
                await self._boot()
            finally:
                self._boot_retrying = False

        future = self.runtime.submit(run())
        future.add_done_callback(self._future_error)

    def shutdown(self) -> None:
        if self._secondary:
            return
        # Tear down continuous voice + presentation ownership before stopping audio servers.
        if self._voice_session or self.voice_active:
            with contextlib.suppress(Exception):
                self._end_voice_session(reason="shutdown")
        else:
            self._cancel_voice_settle()
            self._pending_barge_listen = False
            self.voice_active = False
            with contextlib.suppress(Exception):
                self.voice.stop(join=False)
        if self._presentation_open:
            self._presentation_open = False
            with contextlib.suppress(Exception):
                self.emit("presentationClose", {})
        self.hotkey.stop()
        shortcut = getattr(self, "_interrupt_shortcut", None)
        if shortcut is not None:
            shortcut.stop()
        self.instance.stop()
        for job in (self._prepare_job, self._job):
            if job and not job.done():
                job.cancel()
        self.tts.stop()
        with contextlib.suppress(Exception):
            self.qwen_tts.shutdown()
        with contextlib.suppress(Exception):
            from desktop_session import shutdown_session

            shutdown_session()
        with contextlib.suppress(Exception):
            self.llama.shutdown()
        with contextlib.suppress(Exception):
            future_ollama = self.runtime.submit(self.ollama.close())
            future_ollama.result(timeout=3)
        future = self.runtime.submit(self.core.schließen())
        with contextlib.suppress(Exception):
            future.result(timeout=3)
        self.runtime.stop()

    def emit(self, event: str, payload: Any) -> None:
        self.js.emit(event, json.dumps(payload))

    def _start_stream(self, prompt: str, *, input_mode: str, preset: str = "fast",
                      reasoning_level: str | None = None, image_context: str = "", chat_id: str | None = None,
                      done: Any | None = None, history: list[dict[str, str]] | None = None) -> None:
        self._interrupt_current(None)
        speak_response = input_mode == "voice"
        self._stream_sequence += 1
        stream_id = self._stream_sequence
        self._active_stream_id = stream_id
        self._active_input_mode = input_mode
        self._begin_activity("Analysiere Anfrage", stream_id)
        if speak_response:
            self.tts.activate(stream_id)
        else:
            self.tts.cancel()
        self._first_tts_enqueued = False

        def _dispatch_speech(text: str) -> None:
            if not self.tts.speak(text, stream_id):
                return
            if not self._first_tts_enqueued:
                self._first_tts_enqueued = True
                self._voice_latency.mark("first_tts_enqueue")

        streamer = SentenceStreamer(_dispatch_speech) if speak_response else None
        self._t0, self._ttft, self._ttfs = time.perf_counter(), False, not speak_response
        self.set_state("thinking")
        self.emit("assistantStart", {"id": stream_id, "input_mode": input_mode})
        if speak_response:
            self._begin_stop_listen()

        async def run() -> None:
            answer = ""
            first_token_at: float | None = None
            token_estimate = 0
            # After the first visible token, coalesce small SSE deltas into ~32ms / 48-char
            # batches. Measured generation is ~25 tok/s; per-delta QWebChannel+markdown
            # re-renders dominate UI overhead more than model throughput.
            pending_chunk = ""
            last_flush = 0.0
            coalesce_chars = 48
            coalesce_s = 0.032

            def flush_pending(*, force: bool = False) -> None:
                nonlocal pending_chunk, last_flush
                if not pending_chunk:
                    return
                now = time.perf_counter()
                if (
                    not force
                    and len(pending_chunk) < coalesce_chars
                    and (now - last_flush) < coalesce_s
                ):
                    return
                self.emit("assistantChunk", {"id": stream_id, "text": pending_chunk})
                pending_chunk = ""
                last_flush = now

            try:
                slot = preset_to_slot(preset)
                # Core/voice → Fast; chat/reasoning → Big. No auto voice escalation.
                await self._ensure_model_slot(slot, lambda status: self._status_for(stream_id, status))
                if stream_id != self._stream_sequence:
                    return
                self.set_state("thinking")
                print(
                    f"[jarvis-stream] start id={stream_id} mode={input_mode} slot={slot} chat={chat_id}",
                    flush=True,
                )
                def _on_timing(name: str) -> None:
                    if not speak_response:
                        return
                    # last_reasoning updates continuously; other marks are first-wins.
                    self._voice_latency.mark(
                        name, replace=(name == "last_reasoning_token")
                    )

                async for chunk in self.core.antwort_stream(
                    Anfrage(
                        prompt,
                        preset,
                        speak_response,
                        # Explicit bool: never auto-trigger ddgs when the UI toggle is off.
                        bool(self.search_enabled),
                        reasoning_level,
                        image_context,
                        verlauf=tuple(history) if history is not None else None,
                        chat_id=chat_id,
                    ),
                    on_status=lambda status: self._status_for(stream_id, status),
                    on_route=lambda route: self._route_for(stream_id, route),
                    on_presentation=lambda payload: self._presentation_for(stream_id, payload),
                    on_timing=_on_timing,
                ):
                    if stream_id != self._stream_sequence:
                        return
                    if not chunk:
                        continue
                    answer += chunk
                    token_estimate += len(re.findall(r"\w+|[^\s\w]", chunk, re.UNICODE))
                    if not self._ttft:
                        self._ttft = True
                        first_token_at = time.perf_counter()
                        ttft_ms = round((first_token_at - self._t0) * 1000)
                        print(f"[jarvis-stream] first_token id={stream_id} ttft_ms={ttft_ms}", flush=True)
                        self.emit("metrics", {"ttft": ttft_ms})
                        if speak_response:
                            self._voice_latency.mark("first_llm_token")
                        # Textausgaben bleiben bis zum Abschluss im realen
                        # Verarbeitungszustand; "answering" wäre kein Core-Zustand.
                        if not speak_response:
                            self.set_state("thinking")
                        self._activity("Formuliere Antwort", stream_id)
                        # First visible token: emit immediately (TTFT path).
                        # Feed TTS before UI coalesce so audible response is not delayed.
                        if streamer:
                            streamer.feed(chunk)
                        self.emit("assistantChunk", {"id": stream_id, "text": chunk})
                        last_flush = time.perf_counter()
                        continue
                    if streamer:
                        streamer.feed(chunk)
                    pending_chunk += chunk
                    flush_pending()

                flush_pending(force=True)
                if streamer:
                    streamer.flush()
                    # hybrid_rest: emit buffered remainder as one Qwen synth unit.
                    self.tts.flush_speech_chunks()
                if stream_id != self._stream_sequence:
                    return
                elapsed = max(time.perf_counter() - self._t0, 0.001)
                generation = max(time.perf_counter() - (first_token_at or self._t0), 0.001)
                metrics = {
                    "model_total_ms": round(elapsed * 1000),
                    "tokens": token_estimate,
                    "tokens_per_second": round(token_estimate / generation, 1),
                }
                print(
                    f"[jarvis-stream] done id={stream_id} total_ms={metrics['model_total_ms']} "
                    f"tokens≈{token_estimate} tps={metrics['tokens_per_second']}",
                    flush=True,
                )
                self.emit("metrics", metrics)
                self.emit("assistantDone", {"id": stream_id, "text": answer})
                # Archive owner: persist assistant once, only for this stream's chat_id.
                if chat_id and answer.strip():
                    await asyncio.to_thread(
                        self.core.llm.memory.append_chat_message, chat_id, "assistant", answer
                    )
                    await self._maybe_auto_title(chat_id)
                if not speak_response:
                    self._clear_activity(stream_id)
                    self._active_stream_id = None
                    self._active_input_mode = None
                    self.set_state("idle")
            except asyncio.CancelledError:
                raise
            except Exception as error:
                # Keep the UI recoverable: toast + idle, never leave a blank stream.
                print(f"[jarvis-stream] error id={stream_id}: {error}", flush=True)
                if stream_id == self._stream_sequence or stream_id == self._active_stream_id:
                    self.emit("assistantError", {"id": stream_id, "message": str(error)})
                    self._clear_activity(stream_id)
                    self._status(f"ERROR: {error}")
                    self._active_stream_id = None
                    self._active_input_mode = None
                    self.voice_streaming = False
                    self.voice_queue.clear()
                    self.set_state("idle")
                    # Continuous Core: do not leave session active with mic closed.
                    if speak_response and self._voice_session:
                        self._schedule_voice_resume()

        self._job = self.runtime.submit(run())
        self._job.add_done_callback(lambda future: self._stream_done(future, done, stream_id))

    def _stream_done(self, future: Future[Any], done: Any | None, stream_id: int) -> None:
        if future.cancelled():
            return
        if error := future.exception():
            if stream_id == self._active_stream_id:
                was_voice = self._active_input_mode == "voice"
                self.emit("assistantError", {"id": stream_id, "message": str(error)})
                self._clear_activity(stream_id)
                self._status(f"ERROR: {error}")
                self._active_stream_id = None
                self._active_input_mode = None
                self.voice_streaming = False
                self.voice_queue.clear()
                # Recover to idle so the shell stays usable after inference failures.
                self.set_state("idle")
                if was_voice and self._voice_session:
                    self._schedule_voice_resume()
            return
        if done and stream_id == self._active_stream_id:
            done()

    def _future_error(self, future: Future[Any]) -> None:
        if future.cancelled():
            return
        if error := future.exception():
            bootish = (
                getattr(self, "_boot_in_progress", False)
                or self.state == "boot"
                or getattr(self, "_boot_retrying", False)
            )
            if bootish:
                message = self._format_boot_failure(error)
                self.emit("boot", {"phase": "error", "message": message, "ready": False})
                self._status(message)
                # Launcher already exited 0 once the GUI is up — surface failures on desktop too.
                self._desktop_notify("Jarvis Start fehlgeschlagen", message)
            else:
                self._status(f"ERROR: {error}")
            self.set_state("error")

    async def _maybe_auto_title(self, chat_id: str) -> None:
        """One-shot auto title after the first usable exchange; never touches manual titles."""
        memory = self.core.llm.memory
        candidate = await asyncio.to_thread(memory.title_candidate, chat_id)
        if not candidate or candidate.get("title_state") == "manual":
            return
        # Only generate while still on the default placeholder title.
        if candidate.get("title_state") != "default":
            return
        try:
            title = await self.core.llm.title_chat(candidate["context"])
            if title:
                await asyncio.to_thread(memory.set_auto_title, chat_id, title)
        except Exception as error:
            self._status(f"Autotitel übersprungen: {error}")

    def _enqueue_voice_chunk(self, text: str) -> None:
        self.voice_queue.append(text)
        self._start_next_voice_chunk()

    @staticmethod
    def _usable_voice_transcript(text: str) -> bool:
        """Reject empty or punctuation-only STT output. Do not invent missing words."""
        cleaned = "".join(ch for ch in text.strip() if ch.isalnum() or ch.isspace())
        return bool(cleaned.strip())

    def _voice_transcript(self, text: str) -> None:
        if not (text := text.strip()):
            return
        if not Bridge._usable_voice_transcript(text):
            pending_barge = bool(getattr(self, "_pending_barge_listen", False))
            self._pending_barge_listen = False
            if pending_barge:
                self._stop_listen = False
            if self._voice_session and (pending_barge or not getattr(self, "_stop_listen", False)):
                self._handle_unclear_speech()
            return
        self._stt_cold = False
        stt_meta = getattr(self.voice, "_last_finalize_meta", None) or {}
        self._voice_latency.mark(
            "transcript_final",
            transcript_chars=len(text),
            **{k: v for k, v in stt_meta.items() if k not in {"replace"}},
        )
        # Duplex barge already cancelled the old turn. The finished utterance is the next request.
        # Explicit stop phrases still interrupt instead of starting a new answer.
        if getattr(self, "_stop_listen", False) or getattr(self, "_pending_barge_listen", False):
            already_cancelled = bool(getattr(self, "_pending_barge_listen", False))
            self._stop_listen = False
            self._pending_barge_listen = False
            if Bridge._stop_listen_accepts(text) or Bridge._is_voice_stop_phrase(text):
                if self._presentation_open and Bridge._is_voice_stop_phrase(text) and not Bridge._is_hard_stop_phrase(text):
                    self._presentation_open = False
                    self.emit("presentationClose", {})
                if already_cancelled:
                    if self._voice_session:
                        self._schedule_voice_resume()
                    return
                self._interrupt_current("Antwort abgebrochen.")
                return
        # „Jarvis, stopp“ always interrupts. „Okay, reicht“ still closes an open presentation first.
        if Bridge._is_hard_stop_phrase(text):
            if self._presentation_open:
                self._presentation_open = False
                self.emit("presentationClose", {})
            self._interrupt_current("Antwort abgebrochen.")
            return
        # Presentation-first: „Okay, reicht“ closes the 65% panel and keeps listening.
        # Session stop uses the same phrase only when no presentation is open
        # (or after the panel is already closed). Manual Core click still ends the session.
        if self._presentation_open and self._is_presentation_dismiss(text):
            self._presentation_open = False
            self.emit("presentationClose", {})
            self._voice_latency.finish(event="presentation_dismiss")
            if self._voice_session:
                self._schedule_voice_resume()
            return
        # Continuous session stop phrase — end cleanly without starting the LLM.
        if self._voice_session and self._is_voice_stop_phrase(text):
            self._voice_latency.finish(event="session_stop_phrase")
            self._end_voice_session(reason="stop_phrase")
            return
        self.set_state("thinking")
        self._enqueue_voice_chunk(text)

    def _voice_done_recording(self) -> None:
        self.voice_active = False
        if getattr(self, "_stop_listen", False) and not getattr(self, "_pending_barge_listen", False):
            if self._busy_for_stop_listen():
                self._begin_stop_listen()
            else:
                self._stop_listen = False
            return
        if getattr(self, "_pending_barge_listen", False):
            return
        if self._unclear_apology_active:
            # Apology TTS owns the turn; do not race-resume from on_done.
            return
        if not self.voice_streaming and not self.voice_queue:
            self.emit("voice", {"active": False})
            if self.state in {"listening", "transcribing"}:
                if self._voice_session:
                    # NO SPEECH / empty finalize while session is open — resume after settle.
                    self._schedule_voice_resume()
                else:
                    self.set_state("idle")

    def _handle_unclear_speech(self) -> None:
        """User spoke but STT produced no usable text — one short spoken apology, then listen."""
        if self._unclear_apology_active:
            return
        self._unclear_apology_active = True
        self._voice_latency.finish(event="unclear_speech")
        self._voice_session_log("unclear_speech_apology")
        self._speak_fixed_line(UNCLEAR_SPEECH_REPLY)

    def _speak_fixed_line(self, text: str) -> None:
        """Speak a fixed line via TTS without starting the LLM (session apology path)."""
        self._stream_sequence += 1
        stream_id = self._stream_sequence
        self._active_stream_id = stream_id
        self._active_input_mode = "voice"
        self._first_tts_enqueued = False
        self._tts_idle_handled = False
        self._t0, self._ttfs = time.perf_counter(), False
        self.tts.activate(stream_id)
        self.set_state("speaking")
        self._begin_activity("Spricht", stream_id)
        if self.tts.speak(text, stream_id):
            self._first_tts_enqueued = True
            self._voice_latency.begin_turn(cold=False, source="unclear_apology")
            self._voice_latency.mark("first_tts_enqueue")
            return
        self._unclear_apology_active = False
        self._active_stream_id = None
        self._active_input_mode = None
        self._clear_activity()
        if self._voice_session:
            self._schedule_voice_resume()
        else:
            self.set_state("idle")

    def _start_next_voice_chunk(self) -> None:
        if self.voice_streaming or not self.voice_queue:
            return
        self.voice_streaming = True
        text = self.voice_queue.pop(0)
        self.emit("user", {"text": text, "input_mode": "voice"})
        # Voice never binds to archive _chat_id (chat_id omitted → no append_chat_message).
        # Explicit low effort — chat UI reasoning controls must not apply to spoken turns.
        self._start_stream(
            text,
            input_mode="voice",
            preset="fast",
            reasoning_level="low",
            done=self._voice_done,
        )

    def _voice_done(self) -> None:
        self.voice_streaming = False
        self._start_next_voice_chunk()
        if self.voice_queue or self.voice_streaming:
            return
        # Short answers finish the LLM before Edge emits TTS_GENERATING/SPEAKING.
        # Clearing _active_stream_id here drops SPEAKING/first_audio and makes Core look
        # idle so a click cancels the still-pending utterance (no audible response).
        if self._tts_response_pending():
            return
        self._active_stream_id = None
        self._active_input_mode = None
        self._clear_activity()
        self.emit("voice", {"active": False})
        if self._voice_session:
            self._schedule_voice_resume()
        else:
            self.set_state("idle")

    def _status(self, status: str) -> None:
        self.emit("status", status)

    def _begin_activity(self, text: str, stream_id: int | None = None) -> int:
        self._activity_sequence += 1
        self._active_activity_id = self._activity_sequence
        self.emit("activity", {"id": self._active_activity_id, "text": text, "stream": stream_id})
        return self._active_activity_id

    def _activity(self, text: str, stream_id: int | None = None) -> None:
        if stream_id is not None and stream_id != self._active_stream_id:
            return
        self.emit("activity", {"id": self._active_activity_id, "text": text, "stream": stream_id})

    def _clear_activity(self, stream_id: int | None = None) -> None:
        if stream_id is not None and stream_id != self._active_stream_id:
            return
        self.emit("activity", {"id": self._active_activity_id, "text": "", "stream": stream_id})

    def _halt_for_interrupt(self) -> None:
        self._cancel_voice_settle()
        self._stop_listen = False
        with contextlib.suppress(Exception):
            from pcm_player import set_stop_listen_duck

            set_stop_listen_duck(False)
        with contextlib.suppress(Exception):
            from desktop_session import get_session

            get_session().request_interrupt()

    def _interrupt_current(self, message: str | None) -> None:
        work_active = (
            self._active_stream_id is not None
            or self._tts_active
            or self.state in {"thinking", "speaking", "transcribing"}
            or getattr(self, "_stop_listen", False)
        )
        if message is not None or work_active:
            halt = getattr(self, "_halt_for_interrupt", None)
            if callable(halt):
                halt()
            elif message is not None:
                self._cancel_voice_settle()
        keep_duplex = bool(
            getattr(self, "_pending_barge_listen", False)
            and getattr(self.voice, "mode", None) == "duplex"
        )
        if message is not None and not keep_duplex and (
            self.voice_active or getattr(self.voice, "mode", None) in {"listen", "barge", "duplex"}
        ):
            self.voice_active = False
            with contextlib.suppress(Exception):
                self.voice.stop(join=False)
        with contextlib.suppress(Exception):
            self.llama.request_vision_abort()
        if self._prepare_job and not self._prepare_job.done():
            self._prepare_job.cancel()
        self._prepare_job = None
        # Stop barge monitor; full listen is restarted by the caller when needed.
        if getattr(self.voice, "mode", None) == "barge" and not keep_duplex:
            with contextlib.suppress(Exception):
                self.voice.stop(join=False)
        stream_id = self._active_stream_id
        if stream_id is None:
            was_speaking = self._tts_active or self.state == "speaking"
            self.tts.cancel(wait=False)
            self._tts_active = False
            self._tts_idle_handled = True
            self._clear_activity()
            if self._pending_barge_listen and getattr(self.voice, "mode", None) == "duplex":
                # The barge utterance is still being recorded on the open duplex mic.
                self._voice_latency.interrupt_done()
                self._voice_latency.finish(event="interrupt")
                self.set_state("listening")
                return
            if self._pending_barge_listen and not was_speaking:
                # No audio teardown expected — open the mic immediately.
                self._voice_latency.interrupt_done()
                self._voice_latency.finish(event="interrupt")
                self._begin_voice_listen(cold=False)
                return
            # Explicit cancel must not leave a continuous session active with mic closed.
            # Silent interrupt (message is None) is used by _start_stream between turns —
            # ending the session there kills continuous Core voice on turn ≥2.
            if message is not None and self._voice_session and not self._pending_barge_listen:
                self._end_voice_session(reason="cancel")
            return
        self._stream_sequence += 1  # invalide Tokens und Callbacks des alten Streams
        self._active_stream_id = None
        was_voice = self._active_input_mode == "voice"
        self._active_input_mode = None
        if self._job and not self._job.done():
            self._job.cancel()
        # Fire-and-forget: waiting on PortAudio teardown freezes Core clicks.
        self.tts.cancel(stream_id, wait=False)
        self._tts_active = False
        self._tts_idle_handled = True
        if was_voice:
            self.voice_streaming = False
            self.voice_queue.clear()
        self._clear_activity()
        if message:
            self.emit("assistantError", {"id": stream_id, "message": message})
        self.set_state("idle")
        if message is not None and self._voice_session and not self._pending_barge_listen:
            self._end_voice_session(reason="cancel")

    def _status_for(self, stream_id: int, status: str) -> None:
        if stream_id != self._active_stream_id:
            return
        self._status(status)
        mapping = {
            "Suche im Web": "Durchsuche Internet",
            "Prüfe Quellen": "Prüfe Quellen",
            "Denke nach": "Analysiere Anfrage",
        }
        for needle, text in mapping.items():
            if needle in status:
                self._activity(text, stream_id)
                break

    def _route(self, route: Route) -> None:
        self.emit("route", {"model": route.label, "web": route.web, "reason": route.reason, "think": route.think})
        if self._active_input_mode == "voice":
            self._voice_latency.mark("route", think=route.think, voice=route.voice)

    def _route_for(self, stream_id: int, route: Route) -> None:
        if stream_id == self._active_stream_id:
            self._route(route)

    def _presentation(self, payload: dict[str, object]) -> None:
        """Push structured presentation payloads (search, media, docs, web) to the UI."""
        if str(payload.get("type") or "") == "memory_proposal":
            # Durable-fact consent UI — not the Core presentation surface.
            self.emit("memoryProposal", payload)
            return
        # Set before JS round-trip so „Okay, reicht“ dismisses the panel, not the session.
        self._presentation_open = True
        self.emit("presentation", payload)

    def _presentation_for(self, stream_id: int, payload: dict[str, object]) -> None:
        if stream_id == self._active_stream_id:
            self._presentation(payload)

    def set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self.emit("state", {"state": state})

    def _stt_status(self, status: str) -> None:
        self._status(status)
        if "LISTENING" in status:
            if getattr(self, "_stop_listen", False):
                return
            self._begin_activity("Höre zu")
            self.set_state("listening")
        elif "TRANSCRIBING" in status:
            if getattr(self, "_stop_listen", False):
                return
            self._activity("Transkribiere Sprache")
            self.set_state("transcribing")
        elif "UNCLEAR SPEECH" in status:
            if getattr(self, "_stop_listen", False):
                if self._busy_for_stop_listen():
                    self._begin_stop_listen()
                return
            pending_barge = bool(getattr(self, "_pending_barge_listen", False))
            self._pending_barge_listen = False
            if pending_barge:
                self._stop_listen = False
            self._clear_activity()
            self._handle_unclear_speech()
        elif "NO SPEECH" in status:
            if getattr(self, "_stop_listen", False):
                self.voice_active = False
                if self._busy_for_stop_listen():
                    self._begin_stop_listen()
                return
            self._clear_activity()
            # Mic already closed in STT; clear flag so settle is not resume_blocked
            # when this status arrives before voiceRecordingDone.
            self.voice_active = False
            if self._voice_session:
                self._schedule_voice_resume()
            else:
                self.set_state("idle")

    def _tts_status(self, status: str, stream_id: int | None = None) -> None:
        if stream_id is None and self._active_stream_id is not None:
            return
        if stream_id is not None and stream_id != self._active_stream_id:
            return
        self._status(status)
        if status == "TTS_GENERATING":
            self._tts_active = True
            self._tts_idle_handled = False
            self._activity("Generiere Sprachausgabe", stream_id)
        elif status == "SPEAKING":
            self._tts_active = True
            self._tts_idle_handled = False
            self._activity("Spricht", stream_id)
            self.set_state("speaking")
            if not self._ttfs:
                self._ttfs = True
                ttfs_ms = round((time.perf_counter() - self._t0) * 1000)
                self.emit("metrics", {"ttfs": ttfs_ms})
                print(f"[jarvis-stream] first_speech id={stream_id} ttfs_ms={ttfs_ms}", flush=True)
            # Keep one duplex mic open so ordinary speech can interrupt playback.
            if self._voice_session or self._active_input_mode == "voice":
                self._begin_stop_listen()
            elif os.getenv("JARVIS_STT_BARGE", "0").strip() not in {"0", "false", "False"}:
                try:
                    self.voice.start_barge_in()
                except Exception as error:
                    self._status(f"VOICE BARGE ERROR: {error}")
        elif status == "TTS_IDLE":
            self._tts_active = False
            # Stop-listen keeps the mic open during speech. It must not block
            # the normal post-TTS settle, or the session stays stuck on speaking.
            if self._pending_barge_listen and getattr(self.voice, "mode", None) == "duplex":
                # Playback stopped because the user spoke. Keep that utterance.
                self._tts_idle_handled = True
                self._first_tts_enqueued = False
                self.set_state("listening")
                return
            if getattr(self, "_stop_listen", False):
                Bridge._end_stop_listen(self)
            if getattr(self.voice, "mode", None) == "barge":
                with contextlib.suppress(Exception):
                    self.voice.stop(join=False)
            if self._pending_barge_listen:
                self._first_tts_enqueued = False
                self._tts_idle_handled = True
                self._voice_latency.interrupt_done()
                summary = self._voice_latency.finish(event="interrupt")
                if summary:
                    self.emit("metrics", {"voice_latency": summary.get("stages_ms", {})})
                self._begin_voice_listen(cold=False)
                return
            # Ignore stray TTS_IDLE from cancel/activate while a listen turn is active —
            # otherwise the latency turn is closed early and state gets confused.
            if self.voice_active or getattr(self.voice, "mode", None) == "listen":
                return
            # activate()/cancel() emit TTS_IDLE(None). After recording ends voice_active is
            # False; do not close a turn that still has LLM/TTS work in flight.
            if stream_id is None and (
                self.voice_streaming or self._first_tts_enqueued or self._active_input_mode == "voice"
            ):
                return
            # _idle_when_finished + _drop_slots can both emit IDLE; only settle once.
            if self._tts_idle_handled:
                self._voice_session_log("tts_idle_duplicate", stream=stream_id)
                return
            self._tts_idle_handled = True
            self._first_tts_enqueued = False
            summary = self._voice_latency.finish(event="tts_idle")
            if summary:
                self.emit("metrics", {"voice_latency": summary.get("stages_ms", {})})
            if not (self.voice_streaming or self.voice_queue):
                self._clear_activity(stream_id)
                if stream_id == self._active_stream_id:
                    self._active_stream_id = None
                    self._active_input_mode = None
                self.emit("voice", {"active": False})
                self._voice_session_log("tts_idle", stream=stream_id)
                was_apology = self._unclear_apology_active
                self._unclear_apology_active = False
                if self._voice_session:
                    # Clear speaking before settle so UI/pending flags match post-playback.
                    self.set_state("idle")
                    # Hands-free: acoustic settle, then listen again (mic stayed closed during TTS).
                    self._schedule_voice_resume()
                else:
                    self.set_state("idle")
                if was_apology:
                    self._voice_session_log("unclear_apology_done")
        elif status.startswith("TTS ERROR"):
            self._tts_active = False
            self._first_tts_enqueued = False
            self._tts_idle_handled = True
            self._unclear_apology_active = False
            if getattr(self.voice, "mode", None) == "barge":
                with contextlib.suppress(Exception):
                    self.voice.stop(join=False)
            if self._pending_barge_listen and getattr(self.voice, "mode", None) == "duplex":
                # Playback failed because the user spoke. Keep that utterance.
                self._tts_idle_handled = True
                self._first_tts_enqueued = False
                self.set_state("listening")
                return
            if self._pending_barge_listen:
                self._voice_latency.interrupt_done()
                self._voice_latency.finish(event="interrupt", error=status)
                self._begin_voice_listen(cold=False)
                return
            # Duplex keeps voice_active set during speech. A TTS failure must close
            # that capture and return to listening instead of leaving the session stuck.
            if getattr(self, "_stop_listen", False) or getattr(self.voice, "mode", None) == "duplex":
                Bridge._end_stop_listen(self)
            if self.voice_active or getattr(self.voice, "mode", None) == "listen":
                return
            self._voice_latency.finish(event="tts_error", error=status)
            self._clear_activity(stream_id)
            if stream_id == self._active_stream_id:
                self._active_stream_id = None
                self._active_input_mode = None
            if self._voice_session:
                self._status(status)
                self.set_state("idle")
                self._schedule_voice_resume()
            else:
                self.set_state("error")


def _application_icon() -> QIcon:
    """Prefer bundled multi-size icons so KDE/taskbar branding stays consistent."""
    icon = QIcon()
    icons_dir = ASSET_DIR / "icons"
    for size in (512, 256, 128, 64, 48, 32, 24, 22, 16):
        path = icons_dir / f"jarvis-{size}.png"
        if path.is_file():
            icon.addFile(str(path))
    scalable = icons_dir / "jarvis.svg"
    if scalable.is_file():
        icon.addFile(str(scalable))
    if icon.isNull():
        theme = QIcon.fromTheme("jarvis")
        if not theme.isNull():
            return theme
    return icon


class JarvisWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Jarvis")
        icon = _application_icon()
        if not icon.isNull():
            self.setWindowIcon(icon)
        self.resize(1440, 920)
        self._page_ready = False
        self._pending_js: list[tuple[str, str]] = []
        self.bridge = Bridge()
        self.bridge.raiseRequested.connect(self.bring_to_front)
        self.island: IslandOverlay | None = None
        if not getattr(self.bridge, "_secondary", False):
            self.island = IslandOverlay(on_activate=self.bring_to_front)
            self.bridge.overlayToggleRequested.connect(self.island.toggle)
            self.bridge.js.connect(self._forward_island)
            self.island.set_bridge_state(self.bridge.state)
        self.view = QWebEngineView(self)
        self.view.setPage(_JarvisPage(self.view))
        self.view.setStyleSheet("background:#111315;")
        self.setCentralWidget(self.view)
        self.channel = QWebChannel(self.view.page())
        self.channel.registerObject("jarvis", self.bridge)
        self.view.page().setWebChannel(self.channel)
        self.bridge.js.connect(self._send_js)
        self.view.loadFinished.connect(self._on_page_loaded)
        # GPU OOM (e.g. GGUF text + CUDA Whisper) can kill the Chromium GPU/render
        # process and leave a white window; reload the local shell instead.
        self.view.page().renderProcessTerminated.connect(self._on_render_process_terminated)
        self._load_ui()

    def _load_ui(self) -> None:
        self._page_ready = False
        self._pending_js.clear()
        self.view.setHtml(_page(), QUrl("https://jarvis.local/"))

    def _on_page_loaded(self, ok: bool) -> None:
        self._page_ready = bool(ok)
        if not self._page_ready:
            return
        pending = self._pending_js
        self._pending_js = []
        for event, payload in pending:
            self._dispatch_js(event, payload)

    def _on_render_process_terminated(self, _status: Any, _code: int) -> None:
        self.bridge.emit("assistantError", {
            "id": -1,
            "message": "Die Oberfläche wurde nach einem GPU-/Renderfehler neu geladen. "
                       "Prüfe VRAM (Whisper sollte auf CPU laufen; Fast/Big braucht die GPU).",
        })
        self.bridge.set_state("idle")
        QTimer.singleShot(0, self._load_ui)

    def _send_js(self, event: str, payload: str) -> None:
        if not self._page_ready:
            self._pending_js.append((event, payload))
            return
        self._dispatch_js(event, payload)

    def _dispatch_js(self, event: str, payload: str) -> None:
        self.view.page().runJavaScript(
            "window.jarvisEvent && window.jarvisEvent("
            f"{json.dumps(event)}, {payload});"
        )

    def _forward_island(self, event: str, payload: str) -> None:
        if self.island is None or event not in {"state", "audio"}:
            return
        self.island.apply_bridge_event(event, payload)

    def bring_to_front(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()
        with contextlib.suppress(Exception):
            from desktop_kwin import activate_window

            activate_window("Jarvis")

    def closeEvent(self, event: Any) -> None:
        if self.island is not None:
            self.island.shutdown()
        self.bridge.shutdown()
        super().closeEvent(event)


def launch() -> int:
    if SingleInstanceServer.notify_existing():
        # Visible even when stdout is redirected to the state log.
        print("Jarvis läuft bereits – vorhandenes Fenster wird fokussiert.", flush=True)
        return 0
    app = QApplication.instance() or QApplication([])
    # Match jarvis.desktop so KDE Wayland/X11 show the correct icon and allow pinning.
    app.setApplicationName("Jarvis")
    app.setApplicationDisplayName("Jarvis")
    app.setOrganizationName("Jarvis")
    app.setDesktopFileName("jarvis")
    icon = _application_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)
    window = JarvisWindow()
    window.show()
    return app.exec()

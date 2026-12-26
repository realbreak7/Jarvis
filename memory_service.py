"""Jarvis-Gedächtnis: SQLite-FTS5 (ms-Abfragen) + Obsidian-Markdown-Spiegel."""

from __future__ import annotations

import re
import sqlite3
import threading
import shutil
import os
import uuid
import base64
import mimetypes
import hashlib
import contextlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

from fact_provenance import (
    fact_meta_from_mapping,
    merge_fact_meta,
    parse_frontmatter,
    render_fact_document,
    significant_terms,
)

_STOP = {"bitte", "kannst", "jarvis", "ueber", "über", "diese", "dieser", "einen", "eine", "mein", "meine", "habe", "haben"}
_FACTS = [
    r"\b(?:ich heiße|mein name ist|nenn mich)\s+([^.!?]{2,80})",
    r"\b(?:ich mag|ich bevorzuge|mir ist wichtig|ich hasse)\s+([^.!?]{2,130})",
    r"\b(?:mein projekt|arbeite an)\s+([^.!?]{2,140})",
    r"\b(?:speicher dir|merk dir|erinnere dich)\s+([^.!?]{2,160})",
]

# Writable Obsidian areas (memory_* tools). Sync may also index extra read-only folders.
_VAULT_WRITE_AREAS = ("Notes", "Facts")
_VAULT_CORE_SYNC_AREAS = ("Notes", "Facts", "Conversations")
_VAULT_SKIP_DIRS = {".obsidian", ".trash", ".git", ".smart-env", "node_modules"}
_DEFAULT_VAULT = Path("~/Obsidian/JarvisMemory")


def resolve_memory_vault_root(explicit: Path | None = None) -> Path:
    """Resolve the Obsidian vault root without assuming a machine-specific layout.

    Order: constructor ``root`` → ``JARVIS_MEMORY_ROOT`` → default ``~/Obsidian/JarvisMemory``.
    """
    if explicit is not None:
        return Path(explicit).expanduser()
    env = (os.getenv("JARVIS_MEMORY_ROOT") or "").strip()
    if env:
        return Path(env).expanduser()
    return _DEFAULT_VAULT.expanduser()


def note_title_from_markdown(text: str, *, fallback: str = "") -> str:
    """Best-effort title from YAML title / first ATX heading / filename stem."""
    meta, body = parse_frontmatter(text or "")
    titled = str(meta.get("title") or "").strip()
    if titled:
        return titled[:160]
    for line in (body or text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip()
            if heading:
                return heading[:160]
    stem = Path(fallback).stem if fallback else ""
    return stem[:160] if stem else ""

MAX_ATTACHMENT_BYTES = 12 * 1024 * 1024
MAX_ATTACHMENTS_PER_MESSAGE = 8
MAX_ATTACHMENT_TOTAL_BYTES = 36 * 1024 * 1024
_IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
_MIME_TO_SUFFIX = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}


class AttachmentValidationError(ValueError):
    """Ein Bildanhang ist ungültig oder überschreitet eine lokale Grenze."""


def _image_mime(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24 and data[12:16] == b"IHDR":
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def normalize_image_filename(source_name: str, mime: str) -> tuple[str, str]:
    """Build a display name whose single extension matches the detected MIME type.

    Strips compound/misleading suffixes such as ``Photo.JPG.webp`` → ``Photo.webp``.
    """
    raw = Path(source_name).name.strip()[:180] or "bild"
    stem = raw
    while True:
        lowered = stem.lower()
        matched = False
        for suffix in (".jpeg", ".jpg", ".png", ".webp"):
            if lowered.endswith(suffix):
                stem = stem[: -len(suffix)]
                matched = True
                break
        if not matched:
            break
    stem = (stem.strip().rstrip(".") or "bild")[:160]
    suffix = _MIME_TO_SUFFIX[mime]
    return f"{stem}{suffix}", suffix


def validate_image_attachment(source_name: str, data: bytes) -> tuple[str, str, str]:
    """Validate size + magic bytes; normalize filename/MIME from the binary signature.

    Browser and file-manager drops often lie about extension (e.g. ``drop.png`` for JPEG).
    The signature is authoritative; unsupported or empty payloads are rejected.
    """
    label = Path(source_name).name.strip()[:180] or "bild"
    if not data:
        raise AttachmentValidationError(f"{label}: Die Bilddatei ist leer.")
    if len(data) > MAX_ATTACHMENT_BYTES:
        raise AttachmentValidationError(f"{label}: Bild ist größer als 12 MB.")
    detected = _image_mime(data)
    if detected is None:
        raise AttachmentValidationError(
            f"{label}: Kein unterstütztes Bildformat (Signatur). Erlaubt sind PNG, JPG und WEBP."
        )
    name, suffix = normalize_image_filename(label, detected)
    return name, detected, suffix


class MemoryService:
    """Nicht-blockierende Langzeiterinnerung mit Obsidian-kompatiblem Export."""

    def __init__(self, root: Path | None = None, data_dir: Path | None = None) -> None:
        self.root = resolve_memory_vault_root(root)
        self.vault_available = True
        self.vault_error = ""
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            for sub in _VAULT_CORE_SYNC_AREAS:
                (self.root / sub).mkdir(parents=True, exist_ok=True)
        except OSError as error:
            # Keep chat/FTS usable even if the Obsidian path is missing or unwritable.
            self.vault_available = False
            self.vault_error = str(error)
            print(
                f"[jarvis-memory] vault unavailable root={self.root} error={error}",
                flush=True,
            )
        # `data_dir` ist nur für isolierte Tests vorgesehen. Im Betrieb bleibt
        # der Pfad unverändert im JARVIS-eigenen Anwendungsordner.
        data = data_dir or Path("~/.local/share/jarvis").expanduser()
        self.data_dir = data
        self._ensure_managed_directory(data)
        self.attachments = data / "attachments"
        self._ensure_managed_directory(self.attachments)
        self.vault_backups = data / "vault_backups"
        self._ensure_managed_directory(self.vault_backups)
        self.db = sqlite3.connect(data / "memory.db", check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(
            "CREATE VIRTUAL TABLE IF NOT EXISTS mem USING fts5("
            "kind UNINDEXED, ref UNINDEXED, body, tokenize='unicode61 remove_diacritics 2');"
            "CREATE TABLE IF NOT EXISTS docs(ref TEXT PRIMARY KEY, mtime REAL);"
            "CREATE TABLE IF NOT EXISTS deleted_archive_items(kind TEXT NOT NULL, ref TEXT NOT NULL, deleted TEXT NOT NULL, PRIMARY KEY(kind, ref));"
            "CREATE TABLE IF NOT EXISTS chats(id TEXT PRIMARY KEY, title TEXT NOT NULL, created TEXT NOT NULL, updated TEXT NOT NULL, title_state TEXT NOT NULL DEFAULT 'default');"
            "CREATE TABLE IF NOT EXISTS chat_messages(id INTEGER PRIMARY KEY, chat_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, images TEXT NOT NULL DEFAULT '[]', created TEXT NOT NULL, FOREIGN KEY(chat_id) REFERENCES chats(id) ON DELETE CASCADE);"
            "CREATE TABLE IF NOT EXISTS image_analyses(id INTEGER PRIMARY KEY, chat_id TEXT NOT NULL, message_id INTEGER NOT NULL, attachment_ids TEXT NOT NULL, question TEXT NOT NULL, analysis TEXT NOT NULL, model TEXT NOT NULL, created TEXT NOT NULL, FOREIGN KEY(chat_id) REFERENCES chats(id) ON DELETE CASCADE, FOREIGN KEY(message_id) REFERENCES chat_messages(id) ON DELETE CASCADE);"
            "CREATE TABLE IF NOT EXISTS chat_summaries("
            "chat_id TEXT NOT NULL, version INTEGER NOT NULL, summary TEXT NOT NULL, "
            "covered_through_id INTEGER NOT NULL, created TEXT NOT NULL, "
            "PRIMARY KEY(chat_id, version), FOREIGN KEY(chat_id) REFERENCES chats(id) ON DELETE CASCADE);"
            "CREATE TABLE IF NOT EXISTS vault_audit("
            "id INTEGER PRIMARY KEY, action TEXT NOT NULL, ref TEXT NOT NULL, detail TEXT NOT NULL, created TEXT NOT NULL);"
        )
        self._lock = threading.RLock()
        self._migrate_chat_schema()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jarvis-memory")
        self._ready = threading.Event()
        self._sync_scheduled = False
        if self.vault_available:
            self._import_legacy_conversations()
            self.refresh()
        else:
            self._ready.set()

    def context_for(self, prompt: str, limit: int = 4) -> str:
        """Liefert kurze relevante Fakten/Notizen/Chatfragmente ohne Vault-Vollscan."""
        if not self.vault_available and not self.data_dir.exists():
            return ""
        self.refresh()  # Änderungen aus Obsidian werden im Hintergrund übernommen.
        terms = self._terms(prompt)
        fetch_n = max(limit * 3, limit + 4)
        with self._lock:
            if terms:
                query = " OR ".join(f'"{term}"*' for term in terms)
                # Prefer durable Facts/Notes over diary Conversations and chat/turn snippets
                # so a new conversation can still recall stored project codes etc.
                rows = self.db.execute(
                    "SELECT kind, ref, body FROM mem WHERE mem MATCH ? "
                    "ORDER BY (kind='fact') DESC, "
                    "(kind='doc' AND ref LIKE 'Facts/%') DESC, "
                    "(kind='doc' AND ref LIKE 'Notes/%') DESC, "
                    "(kind='doc') DESC, (kind='summary') DESC, "
                    "bm25(mem) LIMIT ?",
                    (query, fetch_n),
                ).fetchall()
            else:
                rows = self.db.execute(
                    "SELECT kind, ref, body FROM mem WHERE kind IN ('fact','doc') "
                    "ORDER BY (kind='fact') DESC, "
                    "(ref LIKE 'Facts/%') DESC, (ref LIKE 'Notes/%') DESC, rowid DESC LIMIT ?",
                    (fetch_n,),
                ).fetchall()
        lines: list[str] = []
        seen_bodies: set[str] = set()
        chat_used = 0
        for kind, ref, body in rows:
            if len(lines) >= limit:
                break
            kind_s = str(kind)
            ref_s = str(ref)
            body_s = str(body)
            # Drop FTS ghosts when Obsidian deleted/moved the file before sync finished.
            if kind_s == "doc":
                disk = self.root / ref_s
                if not disk.is_file():
                    continue
            # Unconfirmed proposals must not enter auto-context as durable knowledge.
            fact_status = ""
            if kind_s == "doc" and ref_s.startswith("Facts/"):
                meta_raw, _ = parse_frontmatter(body_s)
                if not meta_raw:
                    try:
                        path, _c = self.resolve_vault_path(ref_s)
                        if path.is_file():
                            meta_raw, _ = parse_frontmatter(
                                path.read_text(encoding="utf-8", errors="replace")
                            )
                    except (ValueError, OSError):
                        meta_raw = {}
                fact_status = str(meta_raw.get("status") or "")
                if fact_status in {"proposed", "superseded"}:
                    continue
            # At most one archive chat line so Facts/Notes stay dominant in the budget.
            if kind_s == "chat":
                if chat_used >= 1:
                    continue
                chat_used += 1
            # Distinguish source classes in the citation tag (facts / notes / archive / other).
            class_tag = self._source_class(kind_s, ref_s, status=fact_status)
            snippet = " ".join(body_s.split())[:300]
            key = snippet.casefold()
            if key in seen_bodies:
                continue
            seen_bodies.add(key)
            prov = self._provenance_label(kind_s, ref_s, body_s)
            label = f"{class_tag}|{kind_s}|{ref_s}"
            if prov:
                lines.append(f"- [{label}|{prov}] {snippet}")
            else:
                lines.append(f"- [{label}] {snippet}")
        return "\n".join(lines)

    @staticmethod
    def _source_class(kind: str, ref: str, *, status: str = "") -> str:
        """Stable retrieval class for citations (never mixes confirmed facts with raw notes)."""
        if kind == "doc" and ref.startswith("Facts/"):
            st = (status or "").strip().lower()
            if st == "proposed":
                return "unverified_fact"
            if st == "superseded":
                return "superseded_fact"
            return "confirmed_fact"
        if kind == "doc" and ref.startswith("Notes/"):
            return "user_note"
        if kind == "doc" and ref.startswith("Conversations/"):
            return "diary"
        if kind == "doc":
            return "obsidian_note"
        if kind == "chat":
            return "archive_chat"
        if kind == "summary":
            return "archive_summary"
        if kind == "fact":
            return "legacy_fact"
        if kind == "turn":
            return "diary_turn"
        return kind or "unknown"

    def remember_turn(self, user_text: str, assistant_text: str) -> None:
        self._pool.submit(self._store, user_text.strip(), assistant_text.strip())

    def append_chat_message(self, chat_id: str, role: str, content: str, images: list[dict[str, str]] | None = None) -> int:
        import json
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock:
            cursor = self.db.execute("INSERT INTO chat_messages(chat_id, role, content, images, created) VALUES(?,?,?,?,?)", (chat_id, role, content, json.dumps(images or []), now))
            message_id = int(cursor.lastrowid)
            self.db.execute("UPDATE chats SET updated=? WHERE id=?", (now, chat_id))
            # Index non-empty turns for FTS retrieval (archive remains source of truth).
            body = " ".join(str(content or "").split())
            if body and role in ("user", "assistant"):
                ref = f"{chat_id}:{message_id}"
                self.db.execute("DELETE FROM mem WHERE kind='chat' AND ref=?", (ref,))
                self.db.execute(
                    "INSERT INTO mem(kind, ref, body) VALUES('chat', ?, ?)",
                    (ref, f"[{role}] {body[:1200]}"),
                )
            self.db.commit()
            return message_id

    def save_attachments(self, chat_id: str, files: list[tuple[str, bytes]]) -> list[dict[str, str]]:
        if not files:
            return []
        if len(files) > MAX_ATTACHMENTS_PER_MESSAGE:
            raise AttachmentValidationError("Pro Nachricht sind maximal acht Bilder erlaubt.")
        if sum(len(data) for _, data in files) > MAX_ATTACHMENT_TOTAL_BYTES:
            raise AttachmentValidationError("Die Bilder einer Nachricht dürfen zusammen maximal 36 MB groß sein.")
        with self._lock:
            if self.db.execute("SELECT 1 FROM chats WHERE id=?", (chat_id,)).fetchone() is None:
                raise KeyError("Chat für Bildanhänge nicht gefunden.")
        folder = self._attachment_folder(chat_id)
        folder.mkdir(parents=True, exist_ok=True)
        stored: list[dict[str, str]] = []
        seen: set[str] = set()
        try:
            for source_name, data in files:
                display_name, mime, suffix = validate_image_attachment(source_name, data)
                digest = hashlib.sha256(data).hexdigest()
                if digest in seen:
                    raise AttachmentValidationError(f"{display_name}: Bild wurde mehrfach angehängt.")
                seen.add(digest)
                attachment_id = uuid.uuid4().hex
                path = folder / f"{attachment_id}{suffix}"
                path.write_bytes(data)
                stored.append({"id": attachment_id, "name": display_name, "mime": mime, "path": str(path), "sha256": digest})
        except Exception:
            for item in stored:
                with contextlib.suppress(OSError):
                    Path(item["path"]).unlink()
            with contextlib.suppress(OSError):
                if not any(folder.iterdir()):
                    folder.rmdir()
            raise
        return stored

    def discard_attachments(self, chat_id: str, attachments: list[dict[str, str]]) -> None:
        """Entfernt nur noch nicht gespeicherte Anhänge nach einem Folgefehler."""
        folder = self._attachment_folder(chat_id)
        for item in attachments:
            path = Path(str(item.get("path", ""))).resolve()
            if folder not in path.parents:
                continue
            with contextlib.suppress(OSError):
                path.unlink()
        with contextlib.suppress(OSError):
            if folder.exists() and not any(folder.iterdir()):
                folder.rmdir()

    def attachment_data(self, chat_id: str, attachment_ids: list[str]) -> list[dict[str, str]]:
        """Löst ausschließlich die eigenen Anhänge eines Chats in Anfragereihenfolge auf."""
        if not attachment_ids:
            return []
        requested = [str(item) for item in attachment_ids]
        if len(requested) != len(set(requested)):
            raise AttachmentValidationError("Ein Bildanhang wurde mehrfach referenziert.")
        with self._lock:
            rows = self.db.execute(
                "SELECT images FROM chat_messages WHERE chat_id=? AND role='user' ORDER BY id", (chat_id,)
            ).fetchall()
        import json
        known: dict[str, dict[str, str]] = {}
        for (encoded,) in rows:
            for item in json.loads(encoded):
                if isinstance(item, dict) and item.get("id"):
                    known[str(item["id"])] = item
        if any(item_id not in known for item_id in requested):
            raise PermissionError("Ein Bildanhang gehört nicht zu dieser Unterhaltung.")
        folder = self._attachment_folder(chat_id)
        result: list[dict[str, str]] = []
        for item_id in requested:
            item = known[item_id]
            path = Path(str(item.get("path", ""))).resolve()
            if folder not in path.parents:
                raise PermissionError("Ungültiger lokaler Bildanhang.")
            try:
                data = path.read_bytes()
            except OSError as error:
                raise FileNotFoundError(f"Bildanhang fehlt: {item.get('name', item_id)}") from error
            name, mime, _ = validate_image_attachment(str(item.get("name", "bild.png")), data)
            result.append({"id": item_id, "name": name, "mime": mime,
                           "data": base64.b64encode(data).decode("ascii")})
        return result

    def save_image_analysis(self, chat_id: str, message_id: int, attachment_ids: list[str], question: str,
                            analysis: str, model: str) -> None:
        """Speichert Vision-Resultate chatlokal, niemals im Obsidian-/Fakten-Speicher."""
        import json
        if not analysis.strip():
            raise ValueError("Leere Bildanalyse wird nicht gespeichert.")
        # Validiert zugleich Besitz und Dateiintegrität.
        self.attachment_data(chat_id, attachment_ids)
        with self._lock:
            row = self.db.execute(
                "SELECT 1 FROM chat_messages WHERE id=? AND chat_id=?", (message_id, chat_id)
            ).fetchone()
            if not row:
                raise KeyError("Nachricht für Bildanalyse nicht gefunden.")
            self.db.execute(
                "INSERT INTO image_analyses(chat_id,message_id,attachment_ids,question,analysis,model,created) VALUES(?,?,?,?,?,?,?)",
                (chat_id, message_id, json.dumps(attachment_ids), question, analysis, model,
                 datetime.now().isoformat(timespec="seconds")),
            )
            self.db.commit()

    def image_context_for(self, chat_id: str, limit: int = 2) -> str:
        """Liefert letzte chatlokale Vision-Befunde für Folgefragen nach einem Neustart."""
        with self._lock:
            rows = self.db.execute(
                "SELECT analysis FROM image_analyses WHERE chat_id=? ORDER BY id DESC LIMIT ?", (chat_id, limit)
            ).fetchall()
        if not rows:
            return ""
        blocks = [f"Bildbefund {number}:\n{text}" for number, (text,) in enumerate(reversed(rows), 1)]
        return "\n\n".join(blocks)

    def chat_history(self, chat_id: str, limit: int = 40) -> list[dict[str, str]]:
        """Letzte Text-Nachrichten eines Chats (älteste zuerst) als Modellverlauf."""
        with self._lock:
            rows = self.db.execute(
                "SELECT role,content FROM chat_messages WHERE chat_id=? AND trim(content)<>'' ORDER BY id DESC LIMIT ?",
                (chat_id, limit)).fetchall()
        return [{"role": role, "content": content} for role, content in reversed(rows) if role in ("user", "assistant")]

    def chat_history_detailed(
        self,
        chat_id: str,
        *,
        after_id: int | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Archive messages with ids (oldest first). Optional after_id skips summarized prefix."""
        with self._lock:
            if after_id is not None and after_id > 0:
                rows = self.db.execute(
                    "SELECT id, role, content FROM chat_messages "
                    "WHERE chat_id=? AND id>? AND trim(content)<>'' ORDER BY id ASC LIMIT ?",
                    (chat_id, after_id, limit),
                ).fetchall()
            else:
                rows = self.db.execute(
                    "SELECT id, role, content FROM chat_messages "
                    "WHERE chat_id=? AND trim(content)<>'' ORDER BY id DESC LIMIT ?",
                    (chat_id, limit),
                ).fetchall()
                rows = list(reversed(rows))
        return [
            {"id": int(msg_id), "role": role, "content": content}
            for msg_id, role, content in rows
            if role in ("user", "assistant", "system", "tool")
        ]

    def latest_chat_summary(self, chat_id: str) -> dict[str, Any] | None:
        """Newest rolling summary checkpoint for a chat (None if never summarized)."""
        with self._lock:
            row = self.db.execute(
                "SELECT version, summary, covered_through_id, created FROM chat_summaries "
                "WHERE chat_id=? ORDER BY version DESC LIMIT 1",
                (chat_id,),
            ).fetchone()
        if not row:
            return None
        version, summary, covered, created = row
        return {
            "chat_id": chat_id,
            "version": int(version),
            "summary": str(summary),
            "covered_through_id": int(covered),
            "created": str(created),
        }

    def save_chat_summary(self, chat_id: str, summary: str, covered_through_id: int) -> int:
        """Append a versioned summary checkpoint. Never overwrites prior versions."""
        text = " ".join(str(summary or "").split())
        if not text:
            raise ValueError("Leere Zusammenfassung")
        if covered_through_id < 1:
            raise ValueError("covered_through_id ungültig")
        now = datetime.now().isoformat(timespec="seconds")
        with self._lock:
            if self.db.execute("SELECT 1 FROM chats WHERE id=?", (chat_id,)).fetchone() is None:
                raise KeyError("Chat nicht gefunden.")
            row = self.db.execute(
                "SELECT COALESCE(MAX(version), 0) FROM chat_summaries WHERE chat_id=?", (chat_id,)
            ).fetchone()
            version = int(row[0] if row else 0) + 1
            self.db.execute(
                "INSERT INTO chat_summaries(chat_id, version, summary, covered_through_id, created) "
                "VALUES(?,?,?,?,?)",
                (chat_id, version, text[:12000], int(covered_through_id), now),
            )
            # Also index for FTS retrieval across chats.
            ref = f"summary:{chat_id}:v{version}"
            self.db.execute("DELETE FROM mem WHERE kind='summary' AND ref=?", (ref,))
            self.db.execute(
                "INSERT INTO mem(kind, ref, body) VALUES('summary', ?, ?)",
                (ref, text[:2000]),
            )
            self.db.commit()
            return version

    def list_chats(self, *, include_empty: bool = False) -> list[dict[str, str]]:
        """Archive listing. Empty chats are hidden by default (no premature Neuer-Chat rows)."""
        with self._lock:
            rows = self.db.execute("SELECT id,title,updated,title_state FROM chats ORDER BY updated DESC").fetchall()
            result = []
            for chat_id, title, updated, title_state in rows:
                preview = self.db.execute(
                    "SELECT content FROM chat_messages WHERE chat_id=? ORDER BY id LIMIT 1", (chat_id,)
                ).fetchone()
                if not include_empty and preview is None:
                    continue
                result.append({
                    "id": chat_id,
                    "title": title,
                    "title_state": title_state,
                    "updated": updated,
                    "preview": (preview[0] if preview else "")[:180],
                })
        return result

    def delete_chat_if_empty(self, chat_id: str) -> bool:
        """Removes a chat only when it has no messages. Safe for cancelled New-Chat / prepare races."""
        with self._lock:
            exists = self.db.execute("SELECT 1 FROM chats WHERE id=?", (chat_id,)).fetchone()
            if exists is None:
                return False
            has_messages = self.db.execute(
                "SELECT 1 FROM chat_messages WHERE chat_id=? LIMIT 1", (chat_id,)
            ).fetchone()
            if has_messages:
                return False
            self._delete_chat_locked(chat_id)
        folder = self._attachment_folder(chat_id)
        try:
            shutil.rmtree(folder)
        except FileNotFoundError:
            pass
        except OSError as error:
            raise RuntimeError(f"Bildanhänge konnten nicht gelöscht werden: {error}") from error
        return True

    def get_chat(self, chat_id: str) -> dict[str, object]:
        import json
        with self._lock:
            row = self.db.execute("SELECT id,title FROM chats WHERE id=?", (chat_id,)).fetchone()
            if not row:
                raise KeyError("Chat nicht gefunden.")
            messages = self.db.execute("SELECT role,content,images,created FROM chat_messages WHERE chat_id=? ORDER BY id", (chat_id,)).fetchall()
        return {"id": row[0], "title": row[1], "messages": [{"role": role, "content": content, "images": self._attach_data(json.loads(images)), "created": created} for role, content, images, created in messages]}

    def _delete_chat_locked(self, chat_id: str) -> None:
        row = self.db.execute("SELECT source_ref FROM chats WHERE id=?", (chat_id,)).fetchone()
        if row is None:
            raise KeyError("Chat nicht gefunden oder bereits gelöscht.")
        source_ref = row[0]
        try:
            if source_ref:
                self._tombstone_locked("legacy_conversation", source_ref)
                self.db.execute("DELETE FROM mem WHERE kind='doc' AND ref=?", (source_ref,))
                self.db.execute("DELETE FROM docs WHERE ref=?", (source_ref,))
            self.db.execute("DELETE FROM chat_summaries WHERE chat_id=?", (chat_id,))
            self.db.execute("DELETE FROM mem WHERE kind IN ('chat','summary') AND ref LIKE ?", (f"{chat_id}:%",))
            self.db.execute("DELETE FROM mem WHERE kind='summary' AND ref LIKE ?", (f"summary:{chat_id}:%",))
            self.db.execute("DELETE FROM chat_messages WHERE chat_id=?", (chat_id,))
            self.db.execute("DELETE FROM chats WHERE id=?", (chat_id,))
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise

    def delete_chat(self, chat_id: str) -> None:
        """Löscht genau einen persistierten Archivchat und seine Anhänge."""
        with self._lock:
            self._delete_chat_locked(chat_id)
        folder = self._attachment_folder(chat_id)
        try:
            shutil.rmtree(folder)
        except FileNotFoundError:
            pass
        except OSError as error:
            raise RuntimeError(f"Bildanhänge konnten nicht gelöscht werden: {error}") from error

    def list_archive_documents(self) -> list[dict[str, str]]:
        """Listet ausschließlich von JARVIS verwaltete Konversationsdokumente."""
        documents: list[dict[str, str]] = []
        root = self.root / "Conversations"
        for path in sorted(root.rglob("*.md"), key=lambda item: item.stat().st_mtime, reverse=True):
            ref = str(path.relative_to(self.root))
            if self._is_tombstoned("archive_document", ref) or self._is_tombstoned("legacy_conversation", ref):
                continue
            documents.append({"ref": ref, "name": path.name})
        return documents

    def delete_archive_document(self, ref: str) -> None:
        """Löscht ein einzelnes JARVIS-Konversationsdokument samt FTS-Eintrag."""
        path, ref = self._owned_conversation_path(ref)
        if not path.exists():
            raise FileNotFoundError("Archivdokument nicht gefunden oder bereits gelöscht.")
        try:
            path.unlink()
        except OSError as error:
            raise RuntimeError(f"Archivdokument konnte nicht gelöscht werden: {error}") from error
        with self._lock:
            try:
                self._tombstone_locked("archive_document", ref)
                self._tombstone_locked("legacy_conversation", ref)
                chat_ids = [row[0] for row in self.db.execute("SELECT id FROM chats WHERE source_ref=?", (ref,)).fetchall()]
                self.db.executemany("DELETE FROM chat_messages WHERE chat_id=?", [(chat_id,) for chat_id in chat_ids])
                self.db.executemany("DELETE FROM chats WHERE id=?", [(chat_id,) for chat_id in chat_ids])
                self.db.execute("DELETE FROM mem WHERE kind='doc' AND ref=?", (ref,))
                self.db.execute("DELETE FROM docs WHERE ref=?", (ref,))
                self.db.commit()
            except Exception:
                self.db.rollback()
                raise
        for chat_id in chat_ids:
            folder = self._attachment_folder(chat_id)
            if folder.exists():
                shutil.rmtree(folder)

    def rename_chat(self, chat_id: str, title: str) -> None:
        """Explizite Nutzerumbenennung: spätere Autotitel dürfen sie nie überschreiben."""
        title = " ".join(title.split())[:90]
        if not title:
            raise ValueError("Leerer Chatname")
        with self._lock:
            cursor = self.db.execute("UPDATE chats SET title=?,title_state='manual' WHERE id=?", (title, chat_id))
            if not cursor.rowcount:
                raise KeyError("Chat nicht gefunden.")
            self.db.commit()

    def set_auto_title(self, chat_id: str, title: str, *, allow_replace_auto: bool = False) -> bool:
        """Speichert einen Modellvorschlag, aber niemals über einem manuellen Titel."""
        title = " ".join(title.split())[:90]
        if not self.is_title_usable(title):
            raise ValueError("Ungültiger automatischer Chatname.")
        allowed = ("default", "auto") if allow_replace_auto else ("default",)
        with self._lock:
            placeholders = ",".join("?" for _ in allowed)
            cursor = self.db.execute(
                f"UPDATE chats SET title=?,title_state='auto',updated=? WHERE id=? AND title_state IN ({placeholders})",
                (title, datetime.now().isoformat(timespec="seconds"), chat_id, *allowed),
            )
            self.db.commit()
            return bool(cursor.rowcount)

    def title_candidate(self, chat_id: str) -> dict[str, str] | None:
        """Nur die ersten wenigen Textnachrichten für lokale Titelgeneratoren."""
        with self._lock:
            row = self.db.execute("SELECT title,title_state FROM chats WHERE id=?", (chat_id,)).fetchone()
            if not row or row[1] == "manual":
                return None
            messages = self.db.execute(
                "SELECT role,content FROM chat_messages WHERE chat_id=? AND trim(content)<>'' ORDER BY id LIMIT 4", (chat_id,)
            ).fetchall()
        if len(messages) < 2 or not any(role == "user" for role, _ in messages) or not any(role == "assistant" for role, _ in messages):
            return None
        context = "\n".join(f"{role.title()}: {' '.join(content.split())[:700]}" for role, content in messages)
        if len(context) < 40:
            return None
        return {"id": chat_id, "title": row[0], "title_state": row[1], "context": context[:2200]}

    def title_candidates(self, chat_ids: list[str] | None = None) -> list[dict[str, str]]:
        """Lädt Kandidaten nacheinander; keine vollständigen Chatverläufe im Speicher."""
        if chat_ids is None:
            chat_ids = [item["id"] for item in self.list_chats()]
        return [candidate for chat_id in chat_ids if (candidate := self.title_candidate(chat_id))]

    @staticmethod
    def is_title_usable(title: str) -> bool:
        words = re.findall(r"[\wäöüß-]+", title, re.IGNORECASE)
        generic = {"neuer chat", "allgemeine unterhaltung", "frage und antwort", "unterhaltung", "chat"}
        return 3 <= len(words) <= 8 and " ".join(words).casefold() not in generic

    def unnamed_chats(self) -> list[dict[str, object]]:
        return [self.get_chat(item["id"]) for item in self.list_chats() if item["title"] == "Neuer Chat"]

    def _import_legacy_conversations(self) -> None:
        """Importiert jede nicht gelöschte Obsidian-Quelle genau einmal."""
        for path in sorted((self.root / "Conversations").glob("*.md")):
            ref = str(path.relative_to(self.root))
            if self._is_tombstoned("legacy_conversation", ref):
                continue
            with self._lock:
                if self.db.execute("SELECT 1 FROM chats WHERE source_ref=?", (ref,)).fetchone():
                    continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if not text:
                continue
            chat_id = self.create_chat(source_ref=ref)
            self.set_auto_title(chat_id, f"Archiv {path.stem}", allow_replace_auto=True) if self.is_title_usable(f"Archiv {path.stem}") else None
            pairs = re.findall(r"\*\*User:\*\*\s*(.*?)\s*\*\*Jarvis:\*\*\s*(.*?)(?=\n## |\Z)", text, re.DOTALL)
            if pairs:
                for user, assistant in pairs:
                    self.append_chat_message(chat_id, "user", user.strip())
                    self.append_chat_message(chat_id, "assistant", assistant.strip())
            else:
                self.append_chat_message(chat_id, "assistant", text)

    @staticmethod
    def _attach_data(images: list[dict[str, str]]) -> list[dict[str, str]]:
        """Liefert Archivvorschauen ausschließlich aus lokal gespeicherten Dateien."""
        result: list[dict[str, str]] = []
        for image in images:
            item = dict(image)
            try:
                path = Path(item["path"])
                data = path.read_bytes()
                mime = item.get("mime") or _image_mime(data) or mimetypes.guess_type(path.name)[0] or "image/png"
                item = {key: value for key, value in item.items() if key in {"id", "name", "mime"}}
                item["mime"] = mime
                item["data"] = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
            except (OSError, KeyError):
                continue
            result.append(item)
        return result

    def browse(self, query: str = "", limit_per_area: int = 100) -> dict[str, object]:
        """Liest den echten Vault für die Oberfläche, ohne Beispieldaten."""
        if hasattr(self, "_pool"):
            self.refresh()
        needle = query.strip().casefold()
        areas: dict[str, list[dict[str, Any]]] = {}
        vault_ok = bool(getattr(self, "vault_available", True))
        if not vault_ok:
            return {
                "root": str(self.root),
                "areas": {name: [] for name in _VAULT_CORE_SYNC_AREAS},
                "proposed": [],
                "vault_available": False,
                "vault_error": getattr(self, "vault_error", ""),
            }
        browse_areas = list(_VAULT_CORE_SYNC_AREAS) + [
            name
            for name in self._extra_sync_area_names()
            if name not in _VAULT_CORE_SYNC_AREAS
        ]
        for area in browse_areas:
            root = self.root / area
            if not root.is_dir():
                areas[area] = []
                continue
            entries: list[dict[str, Any]] = []
            for path in sorted(root.rglob("*.md"), key=lambda item: item.stat().st_mtime, reverse=True):
                if any(part in _VAULT_SKIP_DIRS for part in path.parts):
                    continue
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if needle and needle not in path.name.casefold() and needle not in text.casefold():
                    continue
                ref = str(path.relative_to(self.root)).replace("\\", "/")
                fact_status = ""
                entry: dict[str, Any] = {
                    "path": ref,
                    "content": text,
                    "title": note_title_from_markdown(text, fallback=ref),
                }
                if area == "Facts":
                    meta_raw, body = parse_frontmatter(text)
                    if meta_raw:
                        meta = fact_meta_from_mapping(meta_raw)
                        entry["meta"] = meta.to_dict()
                        entry["body"] = body
                        entry["status"] = meta.status
                        fact_status = meta.status
                entry["source_class"] = self._source_class("doc", ref, status=fact_status)
                entries.append(entry)
                if len(entries) >= limit_per_area:
                    break
            areas[area] = entries
        proposed = [
            {
                "path": item["path"],
                "body": item.get("body") or item.get("content") or "",
                "meta": item.get("meta") or {},
            }
            for item in areas.get("Facts") or []
            if str(item.get("status") or "") == "proposed"
        ]
        return {
            "root": str(self.root),
            "areas": areas,
            "proposed": proposed,
            "vault_available": True,
            "vault_error": "",
        }

    def confirm_fact(self, ref: str, *, body: str | None = None) -> dict[str, Any]:
        """Promote a proposed Facts note to confirmed (optional body edit)."""
        path, clean = self.resolve_vault_path(ref)
        if not clean.startswith("Facts/"):
            raise ValueError("confirm_fact erfordert Facts/.")
        if not path.is_file():
            raise FileNotFoundError(f"Vorschlag nicht gefunden: {clean}")
        raw = path.read_text(encoding="utf-8", errors="replace")
        existing_meta, prev_body = parse_frontmatter(raw)
        text = (body if body is not None else prev_body).strip()
        if not text:
            raise ValueError("Fakt-Inhalt darf nicht leer sein.")
        return self.write_fact(
            clean,
            text,
            source=str(existing_meta.get("source") or "user"),
            source_ref=str(existing_meta.get("source_ref") or ""),
            status="confirmed",
            confidence=str(existing_meta.get("confidence") or "high"),
            supersedes=str(existing_meta.get("supersedes") or ""),
            allow_overwrite_confirmed=True,
        )

    def reject_fact(self, ref: str) -> dict[str, Any]:
        """Reject a proposed fact (delete with backup) or mark superseded confirmed notes."""
        path, clean = self.resolve_vault_path(ref)
        if not clean.startswith("Facts/"):
            raise ValueError("reject_fact erfordert Facts/.")
        if not path.is_file():
            raise FileNotFoundError(f"Fakt nicht gefunden: {clean}")
        meta_raw, _body = parse_frontmatter(path.read_text(encoding="utf-8", errors="replace"))
        status = str(meta_raw.get("status") or "confirmed")
        if status == "proposed":
            deleted = self.delete_vault_note(clean)
            return {
                "ref": clean,
                "action": "reject_delete",
                "backup": deleted.get("backup", ""),
            }
        # Non-proposed: mark superseded rather than hard-delete without confirm='delete'.
        meta = merge_fact_meta(meta_raw, status="superseded", touch_updated=True)
        document = render_fact_document(meta, _body.strip() + "\n")
        self.write_vault_note(clean, document)
        return {"ref": clean, "action": "reject_supersede", "meta": meta.to_dict()}

    def refresh(self) -> None:
        """Plant einen mtime-basierten Vault-Sync ein; Aufrufer werden nie blockiert."""
        if not getattr(self, "vault_available", True):
            if hasattr(self, "_ready"):
                self._ready.set()
            return
        if not hasattr(self, "_pool") or not hasattr(self, "_lock"):
            return
        with self._lock:
            if self._sync_scheduled:
                return
            self._sync_scheduled = True
            # Clear so wait_until_ready() waits for *this* pass, not a prior startup sync.
            self._ready.clear()
        self._pool.submit(self._sync_task)

    def wait_until_ready(self, timeout: float = 5.0) -> bool:
        """Wartet beim Start kurz auf den ersten Index, damit Kontext vorliegt."""
        return self._ready.wait(timeout)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True)
        with self._lock:
            self.db.close()

    def _store(self, user: str, assistant: str) -> None:
        """Diary + FTS turn only. Never silently promote regex matches to durable facts.

        Confirmed long-term facts must go through ``memory_write`` → ``Facts/…``
        (or Obsidian) so the user can correct/delete them deliberately.
        """
        if not user:
            return
        now = datetime.now()
        with self._lock:
            self.db.execute(
                "INSERT INTO mem(kind, ref, body) VALUES('turn', ?, ?)",
                (f"{now:%Y-%m-%d %H:%M}", f"User: {user}\nJarvis: {assistant}"),
            )
            self.db.commit()
        if not self.vault_available:
            return
        diary = self.root / "Conversations" / f"{now:%Y-%m-%d}.md"
        try:
            diary.parent.mkdir(parents=True, exist_ok=True)
            self._append(
                diary,
                f"\n## {now:%H:%M:%S}\n**User:** {user}\n\n**Jarvis:** {assistant}\n",
            )
        except OSError as error:
            print(f"[jarvis-memory] diary write failed: {error}", flush=True)
            return

    def _sync_task(self) -> None:
        try:
            self._sync_vault()
        finally:
            with self._lock:
                self._sync_scheduled = False
            self._ready.set()

    def _upsert_doc_locked(self, path: Path, ref: str) -> None:
        """Synchronously index one vault markdown file into FTS (caller may hold no lock)."""
        try:
            mtime = path.stat().st_mtime
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return
        # Facts: index body only so provenance YAML does not dilute FTS keywords.
        index_text = text
        if str(ref).startswith("Facts/"):
            _meta, body_only = parse_frontmatter(text)
            index_text = body_only if body_only.strip() else text
        with self._lock:
            if (
                self._is_tombstoned_locked("archive_document", ref)
                or self._is_tombstoned_locked("legacy_conversation", ref)
                or self._is_tombstoned_locked("vault_note", ref)
            ):
                self.db.execute("DELETE FROM mem WHERE kind='doc' AND ref=?", (ref,))
                self.db.execute("DELETE FROM docs WHERE ref=?", (ref,))
                self.db.commit()
                return
            self.db.execute("DELETE FROM mem WHERE kind='doc' AND ref=?", (ref,))
            self.db.executemany(
                "INSERT INTO mem(kind, ref, body) VALUES('doc', ?, ?)",
                [(ref, index_text[index:index + 800]) for index in range(0, len(index_text), 800)],
            )
            self.db.execute("INSERT OR REPLACE INTO docs VALUES(?, ?)", (ref, mtime))
            self.db.commit()

    def _extra_sync_area_names(self) -> list[str]:
        """Top-level vault folders beyond Notes/Facts/Conversations (read-only index)."""
        if not self.root.is_dir():
            return []
        names: list[str] = []
        for child in sorted(self.root.iterdir()):
            if child.is_symlink() or not child.is_dir():
                continue
            name = child.name
            if name in _VAULT_SKIP_DIRS or name in _VAULT_CORE_SYNC_AREAS:
                continue
            if name.startswith("."):
                continue
            names.append(name)
        # Optional allowlist/denylist via env (comma-separated). Empty = auto-discover.
        only = (os.getenv("JARVIS_MEMORY_EXTRA_AREAS") or "").strip()
        if only:
            wanted = {part.strip() for part in only.split(",") if part.strip()}
            names = [name for name in names if name in wanted]
        return names

    def _iter_vault_markdown(self) -> list[Path]:
        """All markdown files under sync areas (core + optional extra Obsidian folders)."""
        files: list[Path] = []
        area_names = list(_VAULT_CORE_SYNC_AREAS) + self._extra_sync_area_names()
        for name in area_names:
            root = self.root / name
            if not root.is_dir():
                continue
            for path in root.rglob("*.md"):
                # Skip nested Obsidian/system dirs that sometimes appear under areas.
                if any(part in _VAULT_SKIP_DIRS for part in path.parts):
                    continue
                if path.is_symlink():
                    continue
                try:
                    resolved = path.resolve()
                    resolved.relative_to(self.root.resolve())
                except (OSError, ValueError):
                    continue
                files.append(path)
        return files

    def _sync_vault(self) -> None:
        if not self.vault_available:
            return
        seen: set[str] = set()
        for path in self._iter_vault_markdown():
            try:
                ref = str(path.relative_to(self.root)).replace("\\", "/")
                mtime = path.stat().st_mtime
                seen.add(ref)
                with self._lock:
                    if (
                        self._is_tombstoned_locked("archive_document", ref)
                        or self._is_tombstoned_locked("legacy_conversation", ref)
                        or self._is_tombstoned_locked("vault_note", ref)
                    ):
                        self.db.execute("DELETE FROM mem WHERE kind='doc' AND ref=?", (ref,))
                        self.db.execute("DELETE FROM docs WHERE ref=?", (ref,))
                        self.db.commit()
                        continue
                    row = self.db.execute("SELECT mtime FROM docs WHERE ref=?", (ref,)).fetchone()
                    if row and row[0] == mtime:
                        continue
                self._upsert_doc_locked(path, ref)
            except OSError:
                continue
        # A write can finish after this scan listed files. Re-check disk before
        # treating a ref as stale, and index files that appeared during the scan.
        appeared: list[tuple[Path, str]] = []
        with self._lock:
            stale = []
            for row in self.db.execute("SELECT ref FROM docs").fetchall():
                ref = str(row[0])
                if ref in seen:
                    continue
                path = self.root / ref
                if path.is_file() and not path.is_symlink():
                    appeared.append((path, ref))
                    continue
                stale.append(ref)
            self.db.executemany("DELETE FROM mem WHERE kind='doc' AND ref=?", [(ref,) for ref in stale])
            self.db.executemany("DELETE FROM docs WHERE ref=?", [(ref,) for ref in stale])
        for path, ref in appeared:
            self._upsert_doc_locked(path, ref)
        with self._lock:
            # Legacy slice-0 `kind=fact` rows are not vault-backed; drop them so they cannot
            # outrank Notes/Facts docs forever after Obsidian became the source of truth.
            self.db.execute("DELETE FROM mem WHERE kind='fact'")
            self.db.commit()

    def create_chat(self, source_ref: str | None = None) -> str:
        chat_id, now = uuid.uuid4().hex, datetime.now().isoformat(timespec="seconds")
        with self._lock:
            self.db.execute("INSERT INTO chats(id,title,created,updated,source_ref,title_state) VALUES(?, ?, ?, ?, ?, 'default')", (chat_id, "Neuer Chat", now, now, source_ref))
            self.db.commit()
        return chat_id

    def _migrate_chat_schema(self) -> None:
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(chats)").fetchall()}
        if "source_ref" not in columns:
            self.db.execute("ALTER TABLE chats ADD COLUMN source_ref TEXT")
            self.db.commit()
        if "title_state" not in columns:
            self.db.execute("ALTER TABLE chats ADD COLUMN title_state TEXT NOT NULL DEFAULT 'default'")
            self.db.execute("UPDATE chats SET title_state='manual' WHERE title<>'Neuer Chat'")
            self.db.commit()
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS chat_summaries("
            "chat_id TEXT NOT NULL, version INTEGER NOT NULL, summary TEXT NOT NULL, "
            "covered_through_id INTEGER NOT NULL, created TEXT NOT NULL, "
            "PRIMARY KEY(chat_id, version), FOREIGN KEY(chat_id) REFERENCES chats(id) ON DELETE CASCADE)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS vault_audit("
            "id INTEGER PRIMARY KEY, action TEXT NOT NULL, ref TEXT NOT NULL, detail TEXT NOT NULL, created TEXT NOT NULL)"
        )
        self.db.commit()
        # Alpha-2.3-Importe trugen den Quellenpfad noch nicht. Der Titel erlaubt
        # eine verlustfreie Rückverknüpfung für die bestehenden Tagesprotokolle.
        rows = self.db.execute("SELECT id,title FROM chats WHERE source_ref IS NULL AND title LIKE 'Archiv %'").fetchall()
        for chat_id, title in rows:
            candidate = f"Conversations/{title.removeprefix('Archiv ').strip()}.md"
            if (self.root / candidate).is_file():
                self.db.execute("UPDATE chats SET source_ref=? WHERE id=?", (candidate, chat_id))
        # Bereits umbenannte Altimporte können nicht mehr über ihren Titel
        # zugeordnet werden. Die erste gespeicherte Nachricht liefert eine
        # eindeutige, lokale Rückverknüpfung zur ursprünglichen Markdown-Datei.
        unmapped = self.db.execute("SELECT id FROM chats WHERE source_ref IS NULL").fetchall()
        available = [path for path in (self.root / "Conversations").glob("*.md")]
        for (chat_id,) in unmapped:
            first = self.db.execute(
                "SELECT content FROM chat_messages WHERE chat_id=? ORDER BY id LIMIT 1", (chat_id,)
            ).fetchone()
            if not first or not first[0].strip():
                continue
            needle = first[0].strip()
            for path in available:
                ref = str(path.relative_to(self.root))
                if self.db.execute("SELECT 1 FROM chats WHERE source_ref=?", (ref,)).fetchone():
                    continue
                try:
                    if needle in path.read_text(encoding="utf-8", errors="replace"):
                        self.db.execute("UPDATE chats SET source_ref=? WHERE id=?", (ref, chat_id))
                        break
                except OSError:
                    continue
        self.db.commit()

    # --- Obsidian vault note management (Notes / Facts; Conversations stay archive-owned) ---

    _VAULT_AREAS = _VAULT_WRITE_AREAS

    def resolve_vault_path(self, ref: str) -> tuple[Path, str]:
        """Resolve a vault-relative Markdown path; reject traversal and Conversations writes."""
        if not self.vault_available:
            raise OSError(self.vault_error or f"Obsidian-Vault nicht verfügbar: {self.root}")
        raw = str(ref or "").strip().replace("\\", "/")
        if not raw or raw.startswith("/") or ".." in Path(raw).parts:
            raise ValueError("Ungültiger Vault-Pfad.")
        rel = Path(raw)
        if rel.suffix.lower() != ".md":
            raise ValueError("Nur Markdown-Dateien (.md) sind erlaubt.")
        if not rel.parts or rel.parts[0] not in self._VAULT_AREAS:
            raise ValueError("Pfad muss unter Notes/ oder Facts/ liegen.")
        root = self.root.resolve()
        path = (self.root / rel).resolve()
        if root not in path.parents and path != root:
            raise ValueError("Pfad liegt außerhalb des Vaults.")
        # Must stay inside an allowed area folder.
        area = (self.root / rel.parts[0]).resolve()
        if area not in path.parents and path != area:
            raise ValueError("Pfad liegt außerhalb des erlaubten Vault-Bereichs.")
        return path, str(rel).replace("\\", "/")

    def list_vault_notes(self, area: str = "Notes", *, limit: int = 100) -> list[dict[str, str]]:
        area = area.strip() or "Notes"
        if area not in self._VAULT_AREAS:
            raise ValueError("area muss Notes oder Facts sein.")
        base = (self.root / area).resolve()
        notes: list[dict[str, str]] = []
        for path in sorted(base.rglob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True):
            if any(part in _VAULT_SKIP_DIRS for part in path.parts):
                continue
            ref = str(path.relative_to(self.root)).replace("\\", "/")
            notes.append({"ref": ref, "name": path.name, "updated": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")})
            if len(notes) >= max(1, min(limit, 500)):
                break
        return notes

    def read_vault_note(self, ref: str) -> dict[str, Any]:
        path, clean = self.resolve_vault_path(ref)
        if not path.is_file():
            raise FileNotFoundError(f"Notiz nicht gefunden: {clean}")
        text = path.read_text(encoding="utf-8", errors="replace")
        payload: dict[str, Any] = {"ref": clean, "content": text}
        if clean.startswith("Facts/"):
            meta_raw, body = parse_frontmatter(text)
            if meta_raw:
                payload["meta"] = fact_meta_from_mapping(meta_raw).to_dict()
                payload["body"] = body
        return payload

    def write_vault_note(self, ref: str, content: str, *, create_only: bool = False) -> dict[str, str]:
        path, clean = self.resolve_vault_path(ref)
        text = str(content if content is not None else "")
        if len(text.encode("utf-8")) > 1_500_000:
            raise ValueError("Notiz ist zu groß (Limit 1.5 MB).")
        existed = path.is_file()
        if create_only and existed:
            raise FileExistsError(f"Notiz existiert bereits: {clean}")
        if existed:
            self._backup_vault_file(path, clean, action="write")
        path.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write(path, text)
        # Explicit Jarvis write clears a prior delete tombstone (intentional recreate).
        with self._lock:
            self._clear_tombstone_locked("vault_note", clean)
            self.db.commit()
        self._audit_vault("create" if not existed else "write", clean, f"bytes={len(text.encode('utf-8'))}")
        # Index immediately so a following new-chat turn can retrieve the note without
        # racing the background vault sync.
        self._upsert_doc_locked(path, clean)
        self.refresh()
        return {"ref": clean, "action": "create" if not existed else "write"}

    def write_fact(
        self,
        ref: str,
        body: str,
        *,
        source: str = "user",
        source_ref: str = "",
        status: str = "confirmed",
        confidence: str = "high",
        supersedes: str = "",
        create_only: bool = False,
        allow_overwrite_confirmed: bool = False,
    ) -> dict[str, Any]:
        """Write a Facts/*.md note with provenance frontmatter and conflict checks."""
        path, clean = self.resolve_vault_path(ref)
        if not clean.startswith("Facts/"):
            raise ValueError("write_fact erfordert einen Pfad unter Facts/.")
        body_text = str(body if body is not None else "").strip()
        if not body_text:
            raise ValueError("Fakt-Inhalt darf nicht leer sein.")

        existing_meta: dict[str, str] = {}
        existed = path.is_file()
        if existed:
            prev = path.read_text(encoding="utf-8", errors="replace")
            existing_meta, _prev_body = parse_frontmatter(prev)
            prev_status = str(existing_meta.get("status") or "confirmed")
            if prev_status == "confirmed" and not allow_overwrite_confirmed and not create_only:
                # Overwriting confirmed facts requires an explicit flag (user control).
                raise PermissionError(
                    "Bestätigter Fakt — setze allow_overwrite_confirmed=true zum Überschreiben "
                    "(Backup wird angelegt) oder speichere unter neuem Pfad / status=superseded."
                )

        conflicts = self.find_fact_conflicts(body_text, exclude_ref=clean if existed else None)
        supersedes_clean = ""
        if supersedes:
            try:
                _sp, supersedes_clean = self.resolve_vault_path(supersedes)
            except ValueError:
                supersedes_clean = str(supersedes).replace("\\", "/").strip()
        blocking = [
            c
            for c in conflicts
            if c.get("status") == "confirmed"
            and not allow_overwrite_confirmed
            # Explicit supersedes of that ref is the governed replacement path.
            and str(c.get("ref") or "") != supersedes_clean
        ]
        # proposed writes may coexist as warnings; confirmed duplicates need explicit force/supersede.
        if blocking and not existed and status != "proposed":
            return {
                "error": "conflict",
                "message": "Ähnliche bestätigte Fakten existieren bereits — nicht still überschrieben.",
                "conflicts": blocking,
                "untrusted": True,
                "hint": "Nutze anderen Pfad, status=proposed, supersedes=…, oder allow_overwrite_confirmed=true.",
            }

        meta = merge_fact_meta(
            existing_meta,
            source=source,
            source_ref=source_ref,
            status=status,
            confidence=confidence,
            supersedes=supersedes,
            touch_updated=True,
        )
        document = render_fact_document(meta, body_text + "\n")
        result = self.write_vault_note(clean, document, create_only=create_only)
        superseded_ref = ""
        if supersedes:
            superseded_ref = self._mark_fact_superseded(supersedes, by_ref=clean)
        out: dict[str, Any] = {
            **result,
            "meta": meta.to_dict(),
            "conflicts": conflicts,
            "untrusted": False,
            "note": "Fakt mit Provenienz gespeichert. Korrektur/Löschung über memory_write/memory_delete.",
        }
        if superseded_ref:
            out["superseded"] = superseded_ref
        return out

    def _mark_fact_superseded(self, ref: str, *, by_ref: str) -> str:
        """Mark an older Facts/*.md as superseded (best-effort; never raises on missing)."""
        try:
            path, clean = self.resolve_vault_path(ref)
        except ValueError:
            return ""
        if not clean.startswith("Facts/") or not path.is_file():
            return ""
        if clean == by_ref:
            return ""
        raw = path.read_text(encoding="utf-8", errors="replace")
        existing_meta, body = parse_frontmatter(raw)
        meta = merge_fact_meta(existing_meta, status="superseded", touch_updated=True)
        document = render_fact_document(meta, (body or "").strip() + "\n")
        self.write_vault_note(clean, document)
        return clean

    def _provenance_label(self, kind: str, ref: str, body: str) -> str:
        """Short citation tag for context_for lines (status/source/title)."""
        if kind == "doc" and ref.startswith("Facts/"):
            meta_raw, _ = parse_frontmatter(body)
            if not meta_raw:
                try:
                    path, _clean = self.resolve_vault_path(ref)
                    if path.is_file():
                        meta_raw, _ = parse_frontmatter(path.read_text(encoding="utf-8", errors="replace"))
                except (ValueError, OSError):
                    meta_raw = {}
            meta = fact_meta_from_mapping(meta_raw)
            parts = [f"status={meta.status}", f"conf={meta.confidence}"]
            if meta.source:
                parts.append(f"src={meta.source}")
            if meta.updated:
                parts.append(f"upd={meta.updated[:10]}")
            return " ".join(parts)
        if kind == "doc":
            title = note_title_from_markdown(body, fallback=ref)
            area = ref.split("/", 1)[0] if "/" in ref else "vault"
            parts = [f"src=obsidian", f"area={area}"]
            if title:
                parts.append(f"title={title}")
            return " ".join(parts)
        if kind == "chat" and ":" in ref:
            chat_id = ref.split(":", 1)[0]
            with self._lock:
                row = self.db.execute("SELECT title FROM chats WHERE id=?", (chat_id,)).fetchone()
            title = str(row[0]).strip() if row and row[0] else ""
            return f"title={title}" if title else f"chat={chat_id[:8]}"
        if kind == "summary" and ref.startswith("summary:"):
            parts = ref.split(":")
            chat_id = parts[1] if len(parts) >= 2 else ""
            with self._lock:
                row = self.db.execute("SELECT title FROM chats WHERE id=?", (chat_id,)).fetchone() if chat_id else None
            title = str(row[0]).strip() if row and row[0] else ""
            return f"title={title}" if title else "summary"
        return ""

    def find_fact_conflicts(self, text: str, *, exclude_ref: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
        """Find similar Facts/*.md documents (term overlap); never mutates."""
        terms = significant_terms(text) or self._terms(text)
        if not terms:
            return []
        self.refresh()
        match = " OR ".join(f'"{term}"*' for term in terms[:6])
        with self._lock:
            rows = self.db.execute(
                "SELECT ref, body FROM mem WHERE kind='doc' AND ref LIKE 'Facts/%' AND mem MATCH ? "
                "ORDER BY bm25(mem) LIMIT ?",
                (match, max(1, min(limit * 3, 20))),
            ).fetchall()
        conflicts: list[dict[str, Any]] = []
        needle = set(terms)
        for ref, body in rows:
            ref_s = str(ref)
            if exclude_ref and ref_s == exclude_ref:
                continue
            meta_raw, body_only = parse_frontmatter(str(body))
            # FTS body may be truncated; prefer live file for meta when possible.
            try:
                path, clean = self.resolve_vault_path(ref_s)
                if path.is_file():
                    meta_raw, body_only = parse_frontmatter(path.read_text(encoding="utf-8", errors="replace"))
                    ref_s = clean
            except ValueError:
                pass
            meta = fact_meta_from_mapping(meta_raw)
            overlap = needle.intersection(set(significant_terms(body_only or str(body))))
            if len(overlap) < 2 and not any(t in (body_only or str(body)).lower() for t in terms[:2]):
                continue
            conflicts.append(
                {
                    "ref": ref_s,
                    "status": meta.status,
                    "confidence": meta.confidence,
                    "updated": meta.updated,
                    "source": meta.source,
                    "overlap_terms": sorted(overlap)[:8],
                    "snippet": " ".join((body_only or str(body)).split())[:220],
                }
            )
            if len(conflicts) >= limit:
                break
        return conflicts

    def search_archive(self, query: str, *, limit: int = 8) -> list[dict[str, Any]]:
        """FTS over prior chat messages + rolling summaries with source references."""
        self.refresh()
        q = str(query or "").strip()
        terms = self._terms(q) or [w for w in re.findall(r"[\wäöüß]{3,}", q.lower())][:6]
        if not terms:
            # Require a topical query — never ungated recent-archive browse.
            return []
        lim = max(1, min(int(limit), 20))
        with self._lock:
            match = " OR ".join(f'"{term}"*' for term in terms)
            rows = self.db.execute(
                "SELECT kind, ref, body FROM mem WHERE kind IN ('chat','summary') AND mem MATCH ? "
                "ORDER BY bm25(mem) LIMIT ?",
                (match, lim),
            ).fetchall()
            hits: list[dict[str, Any]] = []
            for kind, ref, body in rows:
                chat_id = ""
                message_id = ""
                title = ""
                created = ""
                role = ""
                ref_s = str(ref)
                body_s = str(body)
                role_match = re.match(r"\[(user|assistant|system)\]\s*", body_s, re.IGNORECASE)
                if role_match:
                    role = role_match.group(1).lower()
                if kind == "chat" and ":" in ref_s:
                    chat_id, message_id = ref_s.split(":", 1)
                    row = self.db.execute(
                        "SELECT title FROM chats WHERE id=?", (chat_id,)
                    ).fetchone()
                    title = str(row[0]) if row else ""
                    crow = self.db.execute(
                        "SELECT created, role FROM chat_messages WHERE id=?", (message_id,)
                    ).fetchone()
                    if crow:
                        created = str(crow[0] or "")
                        role = str(crow[1] or role or "")
                elif kind == "summary" and ref_s.startswith("summary:"):
                    # summary:{chat_id}:v{n}
                    parts = ref_s.split(":")
                    if len(parts) >= 2:
                        chat_id = parts[1]
                        row = self.db.execute(
                            "SELECT title FROM chats WHERE id=?", (chat_id,)
                        ).fetchone()
                        title = str(row[0]) if row else ""
                hits.append(
                    {
                        "kind": kind,
                        "ref": ref_s,
                        "chat_id": chat_id,
                        "message_id": message_id,
                        "title": title,
                        "role": role,
                        "created": created,
                        "snippet": " ".join(body_s.split())[:400],
                        "source": f"archive:{kind}:{ref_s}",
                    }
                )
        return hits

    def delete_vault_note(self, ref: str) -> dict[str, str]:
        path, clean = self.resolve_vault_path(ref)
        if not path.is_file():
            raise FileNotFoundError(f"Notiz nicht gefunden: {clean}")
        backup = self._backup_vault_file(path, clean, action="delete")
        path.unlink()
        with contextlib.suppress(OSError):
            if path.parent != self.root and path.parent.is_dir() and not any(path.parent.iterdir()):
                path.parent.rmdir()
        with self._lock:
            self.db.execute("DELETE FROM mem WHERE kind='doc' AND ref=?", (clean,))
            self.db.execute("DELETE FROM docs WHERE ref=?", (clean,))
            # Prevent Obsidian trash / backup restore from silently re-entering FTS.
            self._tombstone_locked("vault_note", clean)
            self.db.commit()
        self._audit_vault("delete", clean, f"backup={backup}")
        return {"ref": clean, "action": "delete", "backup": backup}

    def rename_vault_note(self, src: str, dst: str) -> dict[str, str]:
        src_path, src_ref = self.resolve_vault_path(src)
        dst_path, dst_ref = self.resolve_vault_path(dst)
        if not src_path.is_file():
            raise FileNotFoundError(f"Notiz nicht gefunden: {src_ref}")
        if dst_path.exists():
            raise FileExistsError(f"Ziel existiert bereits: {dst_ref}")
        self._backup_vault_file(src_path, src_ref, action="rename")
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        src_path.replace(dst_path)
        with self._lock:
            self.db.execute("DELETE FROM mem WHERE kind='doc' AND ref=?", (src_ref,))
            self.db.execute("DELETE FROM docs WHERE ref=?", (src_ref,))
            self.db.commit()
        # Index destination immediately so retrieval does not race background sync.
        self._upsert_doc_locked(dst_path, dst_ref)
        self._audit_vault("rename", dst_ref, f"from={src_ref}")
        self.refresh()
        return {"ref": dst_ref, "from": src_ref, "action": "rename"}

    def search_vault(self, query: str, *, limit: int = 8) -> list[dict[str, str]]:
        """FTS search over vault docs / facts / notes (and chat snippets)."""
        self.refresh()
        terms = self._terms(query) or [w for w in re.findall(r"[\wäöüß]{3,}", query.lower())][:6]
        fetch_n = max(1, min(limit * 3, 40))
        with self._lock:
            if terms:
                match = " OR ".join(f'"{term}"*' for term in terms)
                rows = self.db.execute(
                    "SELECT kind, ref, body FROM mem WHERE mem MATCH ? "
                    "ORDER BY bm25(mem) LIMIT ?",
                    (match, fetch_n),
                ).fetchall()
            else:
                rows = self.db.execute(
                    "SELECT kind, ref, body FROM mem WHERE kind IN ('doc','summary') "
                    "ORDER BY rowid DESC LIMIT ?",
                    (fetch_n,),
                ).fetchall()
        results: list[dict[str, str]] = []
        for kind, ref, body in rows:
            if len(results) >= max(1, min(limit, 20)):
                break
            kind_s, ref_s, body_s = str(kind), str(ref), str(body)
            fact_status = ""
            if kind_s == "doc":
                if not (self.root / ref_s).is_file():
                    continue
                if ref_s.startswith("Facts/"):
                    meta_raw, _ = parse_frontmatter(body_s)
                    fact_status = str(meta_raw.get("status") or "")
                    if fact_status in {"proposed", "superseded"}:
                        continue
            results.append(
                {
                    "kind": kind_s,
                    "ref": ref_s,
                    "snippet": " ".join(body_s.split())[:400],
                    "source_class": self._source_class(kind_s, ref_s, status=fact_status),
                    "title": note_title_from_markdown(body_s, fallback=ref_s) if kind_s == "doc" else "",
                }
            )
        return results

    def find_duplicate_notes(self, *, limit: int = 20) -> list[dict[str, str]]:
        """Detect Notes/Facts with identical SHA-256 body (exact duplicates)."""
        digests: dict[str, list[str]] = {}
        for area in self._VAULT_AREAS:
            base = self.root / area
            if not base.is_dir():
                continue
            for path in base.rglob("*.md"):
                try:
                    data = path.read_bytes()
                except OSError:
                    continue
                digest = hashlib.sha256(data).hexdigest()
                ref = str(path.relative_to(self.root)).replace("\\", "/")
                digests.setdefault(digest, []).append(ref)
        dupes = [
            {"digest": digest[:12], "refs": ", ".join(refs)}
            for digest, refs in digests.items()
            if len(refs) > 1
        ]
        return dupes[: max(1, min(limit, 50))]

    def _backup_vault_file(self, path: Path, ref: str, *, action: str) -> str:
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        safe = ref.replace("/", "__")
        target = self.vault_backups / f"{stamp}_{action}_{safe}"
        try:
            shutil.copy2(path, target)
        except OSError as error:
            raise RuntimeError(f"Backup fehlgeschlagen: {error}") from error
        return str(target)

    def _audit_vault(self, action: str, ref: str, detail: str) -> None:
        with self._lock:
            self.db.execute(
                "INSERT INTO vault_audit(action, ref, detail, created) VALUES(?,?,?,?)",
                (action, ref, detail[:500], datetime.now().isoformat(timespec="seconds")),
            )
            self.db.commit()

    @staticmethod
    def _atomic_write(path: Path, text: str) -> None:
        tmp = path.with_name(path.name + ".jarvis-tmp")
        try:
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
        finally:
            with contextlib.suppress(OSError):
                if tmp.exists():
                    tmp.unlink()

    def _attachment_folder(self, chat_id: str) -> Path:
        folder = (self.attachments / chat_id).resolve()
        if self.attachments.resolve() not in folder.parents:
            raise ValueError("Ungültiger Chat-Anhangspfad.")
        return folder

    def _owned_conversation_path(self, ref: str) -> tuple[Path, str]:
        candidate = (self.root / ref).resolve()
        conversations = (self.root / "Conversations").resolve()
        if candidate.suffix.lower() != ".md" or conversations not in candidate.parents:
            raise ValueError("Nur JARVIS-Konversationsdokumente dürfen gelöscht werden.")
        return candidate, str(candidate.relative_to(self.root.resolve()))

    def _is_tombstoned(self, kind: str, ref: str) -> bool:
        with self._lock:
            return self._is_tombstoned_locked(kind, ref)

    def _is_tombstoned_locked(self, kind: str, ref: str) -> bool:
        return self.db.execute("SELECT 1 FROM deleted_archive_items WHERE kind=? AND ref=?", (kind, ref)).fetchone() is not None

    def _tombstone_locked(self, kind: str, ref: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO deleted_archive_items(kind,ref,deleted) VALUES(?,?,?)", (kind, ref, datetime.now().isoformat(timespec="seconds")))

    def _clear_tombstone_locked(self, kind: str, ref: str) -> None:
        self.db.execute("DELETE FROM deleted_archive_items WHERE kind=? AND ref=?", (kind, ref))

    @staticmethod
    def _ensure_managed_directory(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not path.is_dir() or not os.access(path, os.R_OK | os.W_OK | os.X_OK):
            raise PermissionError(f"JARVIS kann nicht in {path} schreiben.")

    @staticmethod
    def _append(path: Path, text: str) -> None:
        with path.open("a", encoding="utf-8") as file:
            file.write(text)

    @staticmethod
    def _terms(text: str) -> list[str]:
        words = re.findall(r"[\wäöüß]{4,}", text.lower())
        return [word for word in dict.fromkeys(words) if word not in _STOP][:8]

    @staticmethod
    def _facts(text: str) -> list[str]:
        found = [match.group(0).strip() for pattern in _FACTS for match in re.finditer(pattern, text, re.IGNORECASE)]
        return list(dict.fromkeys(found))[:10]

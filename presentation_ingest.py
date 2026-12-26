"""Classify local files / URLs for the Core presentation surface.

No claim of universal support: Office files convert to PDF only when LibreOffice
is available; oversized media falls back to an open/download payload.
"""

from __future__ import annotations

import base64
import mimetypes
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

# Soft caps keep data-URL payloads usable inside Qt WebEngine.
_MAX_INLINE_IMAGE = 12 * 1024 * 1024
_MAX_INLINE_PDF = 40 * 1024 * 1024
_MAX_INLINE_TEXT = 2 * 1024 * 1024
_MAX_INLINE_AV = 28 * 1024 * 1024

_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg", ".bmp", ".avif"}
_VIDEO_EXT = {".mp4", ".webm", ".ogg", ".ogv", ".mov", ".m4v"}
_AUDIO_EXT = {".mp3", ".wav", ".ogg", ".oga", ".m4a", ".aac", ".flac", ".opus"}
_PDF_EXT = {".pdf"}
_TEXT_EXT = {".txt", ".log", ".csv", ".json", ".xml", ".css", ".js", ".ts", ".py", ".sh", ".yml", ".yaml", ".toml", ".ini", ".cfg"}
_MARKDOWN_EXT = {".md", ".markdown", ".mdown"}
_OFFICE_EXT = {".docx", ".xlsx", ".pptx", ".odt", ".ods", ".odp", ".doc", ".xls", ".ppt"}
_HTML_EXT = {".html", ".htm"}


def _mime_for(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(str(path))
    if guessed:
        return guessed
    ext = path.suffix.lower()
    return {
        ".md": "text/markdown",
        ".markdown": "text/markdown",
        ".svg": "image/svg+xml",
        ".webp": "image/webp",
        ".avif": "image/avif",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    }.get(ext, "application/octet-stream")


def _data_url(mime: str, data: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _unsupported(path: Path, mime: str, reason: str, *, openable: bool = True) -> dict[str, Any]:
    return {
        "type": "unsupported",
        "title": path.name,
        "filename": path.name,
        "path": str(path),
        "mime": mime,
        "reason": reason,
        "openable": openable and path.is_file(),
    }


def libreoffice_bin() -> str | None:
    for name in ("soffice", "libreoffice"):
        found = shutil.which(name)
        if found:
            return found
    return None


def convert_office_to_pdf(source: Path, cache_dir: Path) -> Path | None:
    """Convert Office/ODF to PDF via LibreOffice when installed. Returns PDF path or None."""
    binary = libreoffice_bin()
    if not binary:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(tempfile.mkdtemp(prefix="jarvis-present-", dir=str(cache_dir)))
    try:
        completed = subprocess.run(
            [
                binary,
                "--headless",
                "--nologo",
                "--nolockcheck",
                "--nodefault",
                "--norestore",
                "--convert-to",
                "pdf",
                "--outdir",
                str(out_dir),
                str(source),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if completed.returncode != 0:
            return None
        pdf = out_dir / f"{source.stem}.pdf"
        if pdf.is_file():
            return pdf
        matches = list(out_dir.glob("*.pdf"))
        return matches[0] if matches else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def build_file_presentation(path: Path, *, cache_dir: Path | None = None) -> dict[str, Any]:
    """Build a Bridge presentation payload for a local file."""
    path = path.expanduser().resolve()
    if not path.is_file():
        return _unsupported(path, "application/octet-stream", "Datei nicht gefunden.", openable=False)

    mime = _mime_for(path)
    ext = path.suffix.lower()
    size = path.stat().st_size
    title = path.name

    if ext in _IMAGE_EXT or mime.startswith("image/"):
        if size > _MAX_INLINE_IMAGE:
            return _unsupported(path, mime, f"Bild zu groß für Inline-Anzeige (>{_MAX_INLINE_IMAGE // (1024 * 1024)} MB).")
        data = path.read_bytes()
        return {
            "type": "image",
            "title": title,
            "filename": title,
            "mime": mime if mime.startswith("image/") else "image/png",
            "src": _data_url(mime if mime.startswith("image/") else "image/png", data),
        }

    if ext in _PDF_EXT or mime == "application/pdf":
        if size > _MAX_INLINE_PDF:
            return _unsupported(path, mime, "PDF zu groß für Inline-Anzeige.")
        return {
            "type": "pdf",
            "title": title,
            "filename": title,
            "mime": "application/pdf",
            "src": _data_url("application/pdf", path.read_bytes()),
        }

    if ext in _VIDEO_EXT or mime.startswith("video/"):
        if size > _MAX_INLINE_AV:
            return _unsupported(path, mime, "Video zu groß für Inline-Wiedergabe; bitte extern öffnen.")
        return {
            "type": "video",
            "title": title,
            "filename": title,
            "mime": mime,
            "src": _data_url(mime, path.read_bytes()),
        }

    if ext in _AUDIO_EXT or mime.startswith("audio/"):
        if size > _MAX_INLINE_AV:
            return _unsupported(path, mime, "Audio zu groß für Inline-Wiedergabe; bitte extern öffnen.")
        return {
            "type": "audio",
            "title": title,
            "filename": title,
            "mime": mime,
            "src": _data_url(mime, path.read_bytes()),
        }

    if ext in _MARKDOWN_EXT or mime in {"text/markdown", "text/x-markdown"}:
        if size > _MAX_INLINE_TEXT:
            return _unsupported(path, mime, "Markdown-Datei zu groß.")
        text = path.read_text(encoding="utf-8", errors="replace")
        return {"type": "markdown", "title": title, "filename": title, "mime": "text/markdown", "text": text}

    if ext in _TEXT_EXT or mime.startswith("text/"):
        if size > _MAX_INLINE_TEXT:
            return _unsupported(path, mime, "Textdatei zu groß.")
        text = path.read_text(encoding="utf-8", errors="replace")
        return {"type": "text", "title": title, "filename": title, "mime": mime, "text": text}

    if ext in _HTML_EXT:
        if size > _MAX_INLINE_TEXT:
            return _unsupported(path, mime, "HTML-Datei zu groß.")
        # Prefer sandboxed srcdoc over executing remote scripts from disk.
        html = path.read_text(encoding="utf-8", errors="replace")
        return {"type": "html", "title": title, "filename": title, "mime": "text/html", "html": html}

    if ext in _OFFICE_EXT:
        cache = cache_dir or Path(tempfile.gettempdir()) / "jarvis-present"
        pdf = convert_office_to_pdf(path, cache)
        if pdf and pdf.is_file():
            if pdf.stat().st_size > _MAX_INLINE_PDF:
                return _unsupported(path, mime, "Konvertiertes PDF zu groß für Inline-Anzeige.")
            return {
                "type": "pdf",
                "title": title,
                "filename": title,
                "mime": "application/pdf",
                "src": _data_url("application/pdf", pdf.read_bytes()),
                "converted_from": ext.lstrip("."),
            }
        reason = (
            "Office-Dokument erkannt, aber LibreOffice/soffice ist nicht verfügbar "
            "oder die Konvertierung ist fehlgeschlagen."
        )
        return _unsupported(path, mime, reason)

    return _unsupported(path, mime, f"Kein Inline-Viewer für Typ „{mime}“ ({ext or 'ohne Endung'}).")


def build_url_presentation(
    url: str,
    *,
    title: str | None = None,
    resolve_dns: bool = True,
) -> dict[str, Any]:
    """Build a webpage presentation payload for public http(s) URLs only."""
    from urllib.parse import urlparse

    from url_safety import validate_public_http_url

    check = validate_public_http_url(url, resolve_dns=resolve_dns)
    if not check.ok:
        return {
            "type": "unsupported",
            "title": title or url,
            "filename": url,
            "path": url,
            "mime": "text/uri-list",
            "reason": check.error or "Nur öffentliche http(s)-Adressen können geöffnet werden.",
            "openable": False,
        }
    parsed = urlparse(check.url)
    return {
        "type": "webpage",
        "title": title or parsed.netloc or check.host,
        "url": check.url,
        "mime": "text/html",
    }

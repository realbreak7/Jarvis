"""Safe ingest of dropped image files/URLs for the chat composer.

Never trusts remote Content-Type alone. Temporary download files are always deleted.
Dolphin/local ``file://`` paths stay confined; browser http(s) downloads get SSRF checks
and optional AVIF/HEIC → PNG conversion via ffmpeg.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import ipaddress
import logging
import os
import socket
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urljoin, urlparse
from urllib.request import (
    HTTPErrorProcessor,
    HTTPHandler,
    HTTPSHandler,
    ProxyHandler,
    Request,
    build_opener,
)

from html_image_extract import (
    collapse_webpage_drop_urls,
    extract_primary_image_url,
    prioritize_drop_urls,
)
from memory_service import (
    MAX_ATTACHMENT_BYTES,
    AttachmentValidationError,
    validate_image_attachment,
)

_ALLOWED_SCHEMES = {"http", "https", "file"}
_MAX_REDIRECTS = 3
_URL_TIMEOUT_S = 20
_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 JarvisLocalDrop/1.1"
)
# Prefer formats we store natively; still accept AVIF from CDNs that only offer it.
_ACCEPT = "image/avif,image/webp,image/png,image/jpeg,image/*,*/*;q=0.8"
_HOME = Path.home().resolve()
_LOG = logging.getLogger("jarvis.drop")


@dataclass(frozen=True)
class _PinnedHttpTarget:
    """A DNS result which has passed the SSRF policy for one connection."""

    host: str
    port: int
    ip: str


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, target: _PinnedHttpTarget, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._create_connection = self._connect_to_pinned_ip(target)

    @staticmethod
    def _connect_to_pinned_ip(target: _PinnedHttpTarget):
        def connect(_address, timeout, source_address=None):
            return socket.create_connection((target.ip, target.port), timeout, source_address)

        return connect


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection pinned at TCP level, retaining hostname TLS validation."""

    def __init__(self, target: _PinnedHttpTarget, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._create_connection = _PinnedHTTPConnection._connect_to_pinned_ip(target)


class _PinnedHTTPHandler(HTTPHandler):
    def __init__(self, target: _PinnedHttpTarget) -> None:
        super().__init__()
        self._target = target

    def http_open(self, request):
        return self.do_open(lambda *args, **kwargs: _PinnedHTTPConnection(self._target, *args, **kwargs), request)


class _PinnedHTTPSHandler(HTTPSHandler):
    def __init__(self, target: _PinnedHttpTarget) -> None:
        super().__init__()
        self._target = target

    def https_open(self, request):
        return self.do_open(
            lambda *args, **kwargs: _PinnedHTTPSConnection(self._target, *args, **kwargs),
            request,
            context=self._context,
        )


class _NoRedirectErrorProcessor(HTTPErrorProcessor):
    """Return 3xx responses to the caller; never invoke urllib redirect handlers."""

    def http_response(self, request, response):
        return response

    https_response = http_response


def urlopen(request, timeout=_URL_TIMEOUT_S):
    """Open one request without redirects, optionally pinning its TCP peer.

    Keeping this small module-level seam preserves the existing offline download
    tests which replace ``drop_ingest.urlopen``. Production calls always supply
    a validated target.
    """
    target = getattr(request, "_jarvis_pinned_target", None)
    if target is None:
        raise AttachmentValidationError("Drop-Download ohne geprüfte Ziel-IP abgelehnt.")
    opener = build_opener(
        # Environment proxies would create a second, unpinned network hop.
        ProxyHandler({}),
        _PinnedHTTPHandler(target),
        _PinnedHTTPSHandler(target),
        _NoRedirectErrorProcessor(),
    )
    return opener.open(request, timeout=timeout)


def normalize_drop_urls(raw: list[object] | tuple[object, ...] | object) -> list[str]:
    """Deduplicate and normalize candidate drop URLs from the frontend."""
    if isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        items = [raw]
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item or "").strip()
        if not text:
            continue
        # Chrome DownloadURL: "mime:filename:https://..."
        if text.count(":") >= 2 and not text.startswith(("http://", "https://", "file://", "blob:", "data:")):
            parts = text.split(":", 2)
            if len(parts) == 3 and parts[2].startswith(("http://", "https://", "file://")):
                text = parts[2].strip()
        if text.startswith("<") and text.endswith(">"):
            text = text[1:-1].strip()
        if text in seen:
            continue
        seen.add(text)
        out.append(text)
    return collapse_webpage_drop_urls(prioritize_drop_urls(out))[:8]


def dedupe_image_payloads(
    items: list[tuple[str, bytes]],
) -> list[tuple[str, bytes, str]]:
    """Keep first occurrence of each SHA-256 image payload; quiet-skip duplicates.

    Returns ``(name, data, sha256_hex)`` triples. Different images that share a
    filename are preserved; identical bytes under different names are collapsed.
    """
    unique: list[tuple[str, bytes, str]] = []
    seen: set[str] = set()
    for name, data in items:
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            print(
                f"[jarvis-drop] dedupe skip name={name!r} sha256={digest[:16]}…",
                flush=True,
            )
            continue
        seen.add(digest)
        unique.append((name, data, digest))
    return unique


def describe_payload(data: bytes, *, limit: int = 16) -> str:
    """Short diagnostic for logs/errors: kind + hex prefix."""
    kind = sniff_image_kind(data)
    prefix = data[:limit].hex() if data else ""
    ascii_hint = "".join(chr(b) if 32 <= b < 127 else "." for b in data[:24])
    return f"kind={kind} bytes={len(data)} hex={prefix} ascii={ascii_hint!r}"


def sniff_image_kind(data: bytes) -> str:
    """Classify payload by magic bytes (not filename)."""
    if not data:
        return "empty"
    if data.lstrip().startswith((b"<!DOCTYPE", b"<html", b"<HTML", b"<head", b"<HEAd", b"<?xml")):
        return "html"
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24 and data[12:16] == b"IHDR":
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if _is_isobmff_brand(data, {b"avif", b"avis"}):
        return "avif"
    if _is_isobmff_brand(data, {b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1"}):
        # mif1 alone can be AVIF or HEIF — prefer avif when 'avif' also present.
        if b"avif" in data[8:64]:
            return "avif"
        return "heif"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if data.startswith(b"BM"):
        return "bmp"
    return "unknown"


def prepare_image_bytes(source_name: str, data: bytes) -> tuple[str, bytes]:
    """Validate/normalize image bytes; convert AVIF/HEIF → PNG when needed.

    Used by browser downloads and composer data-URLs. Local Dolphin files that are
    already PNG/JPEG/WebP pass through unchanged aside from filename normalization.
    """
    label = Path(source_name).name.strip()[:180] or "drop.bin"
    if not data:
        raise AttachmentValidationError(f"{label}: Die Bilddatei ist leer.")
    if len(data) > MAX_ATTACHMENT_BYTES:
        raise AttachmentValidationError(f"{label}: Bild ist größer als 12 MB.")

    kind = sniff_image_kind(data)
    _LOG.info("prepare_image name=%s %s", label, describe_payload(data))
    print(f"[jarvis-drop] prepare name={label} {describe_payload(data)}", flush=True)

    if kind == "html":
        raise AttachmentValidationError(
            f"{label}: Empfangenes Drop ist HTML, kein Bild ({describe_payload(data)})."
        )  # Callers that have a page URL should use load_drop_image (HTML recovery).
    if kind in {"png", "jpeg", "webp"}:
        display, _mime, _suffix = validate_image_attachment(label, data)
        return display, data
    if kind in {"avif", "heif", "gif", "bmp"}:
        png_data = _ffmpeg_to_png(data, kind=kind)
        display, _mime, _suffix = validate_image_attachment(label, png_data)
        return display, png_data
    raise AttachmentValidationError(
        f"{label}: Kein unterstütztes Bildformat (Signatur). "
        f"Erlaubt sind PNG, JPG, WEBP und AVIF/HEIF (Konvertierung). "
        f"Diagnose: {describe_payload(data)}"
    )


def load_drop_image(url: str) -> tuple[str, bytes]:
    """Fetch/read one dropped image URL into validated (name, bytes)."""
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "").lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise AttachmentValidationError(f"Nicht unterstützte Drop-URL ({scheme or 'ohne Schema'}).")
    if scheme == "file":
        return _load_local_file(parsed)
    return _download_remote(url, parsed)


def _load_local_file(parsed) -> tuple[str, bytes]:
    path = Path(unquote(parsed.path)).expanduser()
    if parsed.netloc and parsed.netloc not in {"localhost", "127.0.0.1", ""}:
        raise AttachmentValidationError("Fremde file://-Hosts sind nicht erlaubt.")
    try:
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise AttachmentValidationError(f"Lokale Drop-Datei nicht lesbar: {path.name}") from error
    if not resolved.is_file():
        raise AttachmentValidationError(f"{resolved.name}: ist keine Datei.")
    if not _path_is_allowed(resolved):
        raise AttachmentValidationError(f"{resolved.name}: Pfad außerhalb erlaubter Bereiche.")
    try:
        size = resolved.stat().st_size
    except OSError as error:
        raise AttachmentValidationError(f"{resolved.name}: Dateistatistik fehlgeschlagen.") from error
    if size > MAX_ATTACHMENT_BYTES:
        raise AttachmentValidationError(f"{resolved.name}: Bild ist größer als 12 MB.")
    data = resolved.read_bytes()
    name = resolved.name or "drop.bin"
    return prepare_image_bytes(name, data)


def _path_is_allowed(path: Path) -> bool:
    for root in (_HOME, Path("~/.local/share/jarvis").expanduser().resolve()):
        try:
            path.relative_to(root)
            return True
        except ValueError:
            continue
    media = Path("/run/media") / os.environ.get("USER", "")
    if media.exists():
        try:
            path.relative_to(media.resolve())
            return True
        except ValueError:
            pass
    return False


def _download_remote(url: str, parsed) -> tuple[str, bytes]:
    _assert_safe_http_url(url, parsed)
    data, final_url, content_type, status = _http_get_bytes(url)
    print(
        f"[jarvis-drop] downloaded status={status} ctype={content_type!r} "
        f"final={final_url!r} {describe_payload(data)}",
        flush=True,
    )
    kind = sniff_image_kind(data)
    ctype = (content_type or "").lower()
    if kind == "html" or "text/html" in ctype:
        # Browser often drops the article URL; recover the primary image from the page.
        image_url = extract_primary_image_url(data, final_url)
        print(f"[jarvis-drop] html_page_recovered image_url={image_url}", flush=True)
        return _download_remote_image_only(image_url)
    name = _name_from_url(final_url) or "drop.bin"
    return prepare_image_bytes(name, data)


def _download_remote_image_only(url: str) -> tuple[str, bytes]:
    """Fetch a candidate image URL; never recurse into another HTML page."""
    parsed = urlparse(url.strip())
    _assert_safe_http_url(url, parsed)
    data, final_url, content_type, status = _http_get_bytes(url)
    print(
        f"[jarvis-drop] image_fetch status={status} ctype={content_type!r} "
        f"final={final_url!r} {describe_payload(data)}",
        flush=True,
    )
    if sniff_image_kind(data) == "html" or "text/html" in (content_type or "").lower():
        raise AttachmentValidationError(
            f"Extrahierte Bild-URL liefert erneut HTML statt Bilddaten: {final_url}"
        )
    name = _name_from_url(final_url) or "drop.bin"
    return prepare_image_bytes(name, data)


def _assert_safe_http_url(url: str, parsed=None) -> _PinnedHttpTarget:
    """Resolve and validate a URL, then return the IP pinned for this request.

    A hostname with even one non-global DNS answer is rejected outright. This
    avoids accepting a mixed answer and later connecting to a private address.
    """
    parsed = parsed or urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise AttachmentValidationError(f"Nicht unterstützte Drop-URL ({scheme or 'ohne Schema'}).")
    host = (parsed.hostname or "").lower()
    if not host:
        raise AttachmentValidationError("Drop-URL ohne Host.")
    if host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".localhost"):
        raise AttachmentValidationError("Lokale HTTP-Drops sind nicht erlaubt.")
    # Block obvious metadata / link-local names.
    if host in {"metadata.google.internal", "metadata"}:
        raise AttachmentValidationError("Drop-Ziel ist nicht erlaubt.")
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as error:
        raise AttachmentValidationError("Drop-URL enthält einen ungültigen Port.") from error
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as error:
        raise AttachmentValidationError(f"Drop-Host nicht auflösbar: {host}") from error
    allowed_ips: list[str] = []
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise AttachmentValidationError(f"Drop-Ziel zeigt auf privates Netz ({ip}).")
        allowed_ips.append(str(ip))
    if not allowed_ips:
        raise AttachmentValidationError(f"Drop-Host nicht auflösbar: {host}")
    # Pin to a validated answer. The connection classes never look up ``host``.
    return _PinnedHttpTarget(host=host, port=port, ip=allowed_ips[0])


def _http_get_bytes(url: str) -> tuple[bytes, str, str | None, int]:
    current = url
    for redirects in range(_MAX_REDIRECTS + 1):
        target = _assert_safe_http_url(current)
        request = Request(
            current,
            headers={"User-Agent": _USER_AGENT, "Accept": _ACCEPT},
            method="GET",
        )
        # The local urlopen wrapper uses this resolved object rather than asking
        # DNS again. Keeping it on Request preserves its normal call signature.
        request._jarvis_pinned_target = target
        try:
            with urlopen(request, timeout=_URL_TIMEOUT_S) as response:  # noqa: S310 — scheme constrained and pinned
                status = getattr(response, "status", 200) or 200
                if status in {301, 302, 303, 307, 308}:
                    nxt = response.headers.get("Location")
                    if not nxt:
                        raise AttachmentValidationError("Drop-URL-Weiterleitung ohne Ziel.")
                    next_url = urljoin(current, nxt)
                    next_parsed = urlparse(next_url)
                    if (urlparse(current).scheme or "").lower() == "https" and (
                        next_parsed.scheme or ""
                    ).lower() == "http":
                        raise AttachmentValidationError("HTTPS-Drop darf nicht auf HTTP weiterleiten.")
                    if redirects >= _MAX_REDIRECTS:
                        raise AttachmentValidationError("Zu viele Weiterleitungen beim Drop-Download.")
                    # Validate every destination before its request is constructed.
                    _assert_safe_http_url(next_url, next_parsed)
                    current = next_url
                    continue
                if status >= 400:
                    raise AttachmentValidationError(f"Drop-Download fehlgeschlagen (HTTP {status}).")
                content_type = response.headers.get("Content-Type")
                tmp: Path | None = None
                try:
                    with tempfile.NamedTemporaryFile(prefix="jarvis-drop-", suffix=".bin", delete=False) as handle:
                        tmp = Path(handle.name)
                        total = 0
                        while True:
                            chunk = response.read(64 * 1024)
                            if not chunk:
                                break
                            total += len(chunk)
                            if total > MAX_ATTACHMENT_BYTES:
                                raise AttachmentValidationError("Drop-Bild ist größer als 12 MB.")
                            handle.write(chunk)
                    data = tmp.read_bytes()
                finally:
                    if tmp is not None:
                        with contextlib.suppress(OSError):
                            tmp.unlink(missing_ok=True)
                final = response.geturl() if hasattr(response, "geturl") else current
                # The custom error processor disables implicit redirects. A
                # changed final URL would therefore be unexpected and unsafe.
                if final != current:
                    raise AttachmentValidationError("Unerwartete automatische Weiterleitung beim Drop-Download.")
                return data, final, content_type, status
        except HTTPError as error:
            raise AttachmentValidationError(f"Drop-Download fehlgeschlagen (HTTP {error.code}).") from error
        except URLError as error:
            raise AttachmentValidationError(f"Drop-Download nicht erreichbar: {error.reason}") from error
        except TimeoutError as error:
            raise AttachmentValidationError("Drop-Download Zeitüberschreitung.") from error
    raise AttachmentValidationError("Zu viele Weiterleitungen beim Drop-Download.")


def _name_from_url(url: str) -> str:
    path = unquote(urlparse(url).path or "")
    name = Path(path).name
    if not name or "." not in name:
        return "drop.bin"
    return name.split("?")[0][:180]


def _is_isobmff_brand(data: bytes, brands: set[bytes]) -> bool:
    if len(data) < 12 or data[4:8] != b"ftyp":
        return False
    major = data[8:12]
    if major in brands:
        return True
    # Compatible brands follow; scan a small window.
    window = data[8:96]
    return any(brand in window for brand in brands)


def _ffmpeg_to_png(data: bytes, *, kind: str) -> bytes:
    """Decode AVIF/HEIF/GIF/BMP via ffmpeg into PNG bytes. Always cleans temp files."""
    suffix = { "avif": ".avif", "heif": ".heic", "gif": ".gif", "bmp": ".bmp"}.get(kind, ".bin")
    src_path: Path | None = None
    dst_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix="jarvis-in-", suffix=suffix, delete=False) as src:
            src_path = Path(src.name)
            src.write(data)
        with tempfile.NamedTemporaryFile(prefix="jarvis-out-", suffix=".png", delete=False) as dst:
            dst_path = Path(dst.name)
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src_path),
            "-frames:v",
            "1",
            str(dst_path),
        ]
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
        except FileNotFoundError as error:
            raise AttachmentValidationError(
                f"AVIF/HEIF-Konvertierung benötigt ffmpeg (nicht gefunden)."
            ) from error
        except subprocess.TimeoutExpired as error:
            raise AttachmentValidationError("Bildkonvertierung Zeitüberschreitung.") from error
        if completed.returncode != 0 or not dst_path.is_file() or dst_path.stat().st_size < 32:
            detail = (completed.stderr or completed.stdout or "").strip()[:200]
            raise AttachmentValidationError(
                f"Bildformat {kind.upper()} konnte nicht nach PNG konvertiert werden. {detail}"
            )
        png = dst_path.read_bytes()
        if sniff_image_kind(png) != "png":
            raise AttachmentValidationError(f"Konvertierung lieferte ungültiges PNG ({describe_payload(png)}).")
        if len(png) > MAX_ATTACHMENT_BYTES:
            raise AttachmentValidationError("Konvertiertes Bild ist größer als 12 MB.")
        return png
    finally:
        for path in (src_path, dst_path):
            if path is not None:
                with contextlib.suppress(OSError):
                    path.unlink(missing_ok=True)

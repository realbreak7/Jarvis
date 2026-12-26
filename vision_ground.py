"""Independent checks for visual click targets.

Vision may propose a target. This module corroborates the proposal with
AT-SPI or local Tesseract OCR. A second Vision answer is not evidence.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def screenshot_id(image: bytes) -> str:
    return hashlib.sha256(image).hexdigest()


def normalize_label(text: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-zÄÖÜäöüß]+", " ", text or "")
    return " ".join(cleaned.casefold().split())


def labels_match(left: str, right: str) -> bool:
    a = normalize_label(left)
    b = normalize_label(right)
    if not a or not b:
        return False
    return a == b or a in b or b in a


def tessdata_dir() -> Path:
    override = (os.environ.get("JARVIS_TESSDATA") or "").strip()
    if override:
        return Path(override)
    root = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    return root / "jarvis" / "tessdata"


def ocr_language() -> str | None:
    """Use deu+eng from the user tessdata directory. Never fall back to another language."""
    if ocr_language_error():
        return None
    return "deu+eng"


def ocr_language_error() -> str | None:
    binary = shutil.which("tesseract")
    if not binary:
        return "Tesseract ist nicht installiert. OCR-Grounding ist nicht verfügbar."
    folder = tessdata_dir()
    missing = [name for name in ("deu", "eng") if not (folder / f"{name}.traineddata").is_file()]
    if missing:
        return (
            "Deutsche und englische OCR-Daten fehlen ("
            + ", ".join(missing)
            + f"). Erwartet in {folder}. Es wird keine andere Sprache verwendet."
        )
    return None


def _ocr_env() -> dict[str, str]:
    env = dict(os.environ)
    env["TESSDATA_PREFIX"] = str(tessdata_dir())
    return env


def ocr_words(image: bytes) -> list[dict[str, Any]]:
    """Read visible text with deu+eng. Missing language data yields no OCR evidence."""
    if ocr_language_error():
        return []
    words = _ocr_tsv(image)
    bright = _bright_text_png(image)
    if bright:
        words.extend(_ocr_tsv(bright))
    return _dedupe_words(words)


def _ocr_tsv(image: bytes) -> list[dict[str, Any]]:
    lang = ocr_language()
    binary = shutil.which("tesseract")
    if not lang or not binary or not image:
        return []
    handle, path = tempfile.mkstemp(prefix="jarvis-ocr-", suffix=".png")
    try:
        with open(handle, "wb") as handle_file:
            handle_file.write(image)
        output = subprocess.check_output(
            [
                binary,
                path,
                "stdout",
                "--tessdata-dir",
                str(tessdata_dir()),
                "-l",
                lang,
                "--psm",
                "6",
                "-c",
                "tessedit_create_tsv=1",
            ],
            text=True,
            timeout=12,
            stderr=subprocess.DEVNULL,
            env=_ocr_env(),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    finally:
        try:
            Path(path).unlink()
        except OSError:
            pass
    lines = output.splitlines()
    if not lines or not lines[0].startswith("level\t"):
        return []
    words: list[dict[str, Any]] = []
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) < 12:
            continue
        text = parts[11].strip()
        if not text:
            continue
        try:
            conf = float(parts[10])
            left = int(float(parts[6]))
            top = int(float(parts[7]))
            width = int(float(parts[8]))
            height = int(float(parts[9]))
        except ValueError:
            continue
        if conf < 50 or width <= 0 or height <= 0:
            continue
        words.append(
            {
                "text": text,
                "conf": conf,
                "box": [left, top, left + width, top + height],
            }
        )
    return words


def _bright_text_png(image: bytes) -> bytes | None:
    """Turn light UI text into dark text so Tesseract can read dark screens."""
    try:
        from PySide6.QtCore import QBuffer, QByteArray, QIODevice
        from PySide6.QtGui import QImage
    except Exception:
        return None
    source = QImage.fromData(image)
    if source.isNull():
        return None
    gray = source.convertToFormat(QImage.Format.Format_Grayscale8)
    width, height = gray.width(), gray.height()
    out = QImage(width, height, QImage.Format.Format_Grayscale8)
    src = gray.constBits()
    dst = out.bits()
    src_stride = gray.bytesPerLine()
    dst_stride = out.bytesPerLine()
    for y in range(height):
        src_row = y * src_stride
        dst_row = y * dst_stride
        for x in range(width):
            value = src[src_row + x]
            dst[dst_row + x] = 0 if value > 170 else 255
    blob = QByteArray()
    buffer = QBuffer(blob)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not out.save(buffer, "PNG"):
        return None
    return bytes(blob)


def _dedupe_words(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for word in words:
        box = word.get("box") or []
        text = normalize_label(str(word.get("text") or ""))
        duplicate = False
        for existing in kept:
            other = existing.get("box") or []
            if (
                text
                and text == normalize_label(str(existing.get("text") or ""))
                and len(box) == 4
                and len(other) == 4
                and _overlaps([int(v) for v in box], other, margin=4)
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(word)
    return kept


_ATSPI_CONTROL_ROLES = {
    "button",
    "push button",
    "toggle button",
    "check box",
    "radio button",
    "link",
    "menu item",
    "page tab",
    "combo box",
}


def atspi_has_label(
    label: str,
    *,
    box: list[Any] | None = None,
    window: dict[str, Any] | None = None,
) -> bool:
    """True only for an exact control in the active window whose bounds overlap the target."""
    needle = normalize_label(label)
    if not needle or not box or len(box) != 4 or not isinstance(window, dict):
        return False
    title = str(window.get("title") or "").strip()
    app = str(window.get("app") or "").strip()
    if not title:
        return False
    try:
        from desktop_a11y import find_named_controls

        hits = find_named_controls(label, limit=16)
    except Exception:
        return False
    target = [int(v) for v in box]
    matches = 0
    for hit in hits:
        name = normalize_label(str(hit.get("name") or ""))
        role = str(hit.get("role") or "").strip().casefold()
        hit_app = str(hit.get("app") or "").strip()
        if name != needle or role not in _ATSPI_CONTROL_ROLES or not hit_app:
            continue
        if not _same_window(str(hit.get("window") or ""), title):
            continue
        if app and not _same_app(hit_app, app):
            continue
        bounds = hit.get("bounds") or []
        if len(bounds) != 4 or not _overlaps(target, bounds, margin=12):
            continue
        matches += 1
    # Two overlapping controls with the same name are not independent proof.
    return matches == 1


def _same_window(frame: str, title: str) -> bool:
    left = frame.strip().casefold()
    right = title.strip().casefold()
    if not left or not right:
        return False
    return left == right or right.startswith(left + " ")


def _same_app(atspi_app: str, window_app: str) -> bool:
    left = atspi_app.strip().casefold()
    right = window_app.strip().casefold()
    if not left or not right:
        return False
    return left == right or left in right or right in left


def glyph_ambiguous(text: str) -> bool:
    compact = re.sub(r"[^0-9A-Za-z]+", "", text or "")
    return len(compact) >= 2 and set(compact.casefold()) <= {"i", "l", "1"}


def ground_elements(
    elements: list[dict[str, Any]],
    *,
    image: bytes,
    crop: dict[str, int] | None,
    ocr: list[dict[str, Any]] | None = None,
    atspi_lookup: Any = None,
    window: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    words = ocr if ocr is not None else ocr_words(image)
    lookup = atspi_lookup or atspi_has_label
    crop_x = int((crop or {}).get("x") or 0)
    crop_y = int((crop or {}).get("y") or 0)
    grounded: list[dict[str, Any]] = []
    ocr_error = None if ocr is not None else ocr_language_error()
    for element in elements:
        item = dict(element)
        item.pop("click_safe", None)
        label = str(item.get("label") or "").strip()
        box = ((item.get("box") or {}).get("image")) or []
        desktop_box = ((item.get("box") or {}).get("desktop")) or []
        evidence: list[str] = []
        uncertain = bool(item.get("text_uncertain")) or glyph_ambiguous(label)
        if label and not uncertain and lookup(label, box=desktop_box, window=window):
            evidence.append("atspi")
        if label and not uncertain and len(box) == 4 and (
            _ocr_supports(label, box, words, crop_x, crop_y)
            or _ocr_crop_supports(label, box, image, crop_x, crop_y)
        ):
            evidence.append("ocr")
        item["grounding"] = evidence
        item["text_uncertain"] = uncertain
        if ocr_error:
            item["ocr_error"] = ocr_error
        item["grounded"] = bool(evidence) and not uncertain and bool(item.get("box")) and bool(item.get("center"))
        item["needs_confirmation"] = not item["grounded"]
        grounded.append(item)
    return grounded


def region_changed(before: bytes, after: bytes, box: list[int] | tuple[int, ...], *, margin: int = 8, limit: float = 18.0) -> bool:
    """True when the target region no longer matches the analyzed screenshot."""
    if not before or not after or len(box) != 4:
        return True
    from PySide6.QtGui import QImage

    old = QImage.fromData(before)
    new = QImage.fromData(after)
    if old.isNull() or new.isNull() or old.size() != new.size():
        return True
    x1 = max(0, int(box[0]) - margin)
    y1 = max(0, int(box[1]) - margin)
    x2 = min(old.width() - 1, int(box[2]) + margin)
    y2 = min(old.height() - 1, int(box[3]) + margin)
    if x2 <= x1 or y2 <= y1:
        return True
    total = 0.0
    count = 0
    step = 2
    for y in range(y1, y2 + 1, step):
        for x in range(x1, x2 + 1, step):
            a = old.pixelColor(x, y)
            b = new.pixelColor(x, y)
            total += abs(a.red() - b.red()) + abs(a.green() - b.green()) + abs(a.blue() - b.blue())
            count += 3
    if count == 0:
        return True
    return (total / count) > limit


def _ocr_crop_supports(label: str, image_box: list[Any], image: bytes, crop_x: int, crop_y: int) -> bool:
    """OCR only the proposed box of the same screenshot. Full-monitor OCR can miss a small control."""
    if not image or len(image_box) != 4 or ocr_language_error():
        return False
    try:
        from PySide6.QtCore import QBuffer, QByteArray, QIODevice
        from PySide6.QtGui import QImage
    except Exception:
        return False
    source = QImage.fromData(image)
    if source.isNull():
        return False
    margin = 8
    x1 = max(0, int(image_box[0]) - crop_x - margin)
    y1 = max(0, int(image_box[1]) - crop_y - margin)
    x2 = min(source.width(), int(image_box[2]) - crop_x + margin)
    y2 = min(source.height(), int(image_box[3]) - crop_y + margin)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return False
    crop = source.copy(x1, y1, x2 - x1, y2 - y1)
    blob = QByteArray()
    buffer = QBuffer(blob)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not crop.save(buffer, "PNG"):
        return False
    words = ocr_words(bytes(blob))
    return _ocr_supports(label, [0, 0, x2 - x1, y2 - y1], words, 0, 0)


def _ocr_supports(label: str, image_box: list[Any], words: list[dict[str, Any]], crop_x: int, crop_y: int) -> bool:
    local = [
        int(image_box[0]) - crop_x,
        int(image_box[1]) - crop_y,
        int(image_box[2]) - crop_x,
        int(image_box[3]) - crop_y,
    ]
    hits: list[str] = []
    for word in words:
        box = word.get("box") or []
        if len(box) == 4 and _overlaps(local, box, margin=12):
            hits.append(str(word.get("text") or ""))
    if not hits:
        return False
    joined = " ".join(hits)
    if labels_match(joined, label):
        return True
    needed = normalize_label(label).split()
    seen = set(normalize_label(joined).split())
    return bool(needed) and all(token in seen for token in needed)


def _overlaps(a: list[int], b: list[Any], *, margin: int) -> bool:
    return not (
        int(a[2]) + margin < int(b[0])
        or int(b[2]) + margin < int(a[0])
        or int(a[3]) + margin < int(b[1])
        or int(b[3]) + margin < int(a[1])
    )

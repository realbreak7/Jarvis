"""Local screenshot interpretation for desktop requests.

Vision describes the image. Fast decides the desktop action after the analysis.
The image request runs only after the requesting generation has finished.
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from desktop_session import get_session
from vision_coords import CoordinateError, build_transform
from vision_result import extract_json_object, validate_vision_payload
from web_tools import ToolContext

_RUNTIME: Any = None

VISION_PROMPT = """Du analysierst einen lokalen Screenshot. Antworte ausschließlich mit einem JSON-Objekt und schließe es vollständig.
Koordinaten sind normalisiert von 0 bis 1000, Ursprung oben links. Behaupte nicht, die Werte seien Pixel.
Felder:
- description: kurze Beschreibung der sichtbaren Oberfläche
- answer: Antwort auf die Nutzerfrage
- visible_text: höchstens 8 kurze sichtbare Texte
- elements: nur Elemente zur Nutzerfrage, höchstens 4, mit label, role, box [x1,y1,x2,y2], confidence 0..1, text_uncertain
- uncertainty: kurze Unsicherheit, sonst leerer String
Erfinde keine Elemente. Wenn ein Text unsicher ist, setze text_uncertain auf true.
Nutzerfrage: {question}
KWin/AT-SPI Hinweise:
{hints}
"""

VISION_RETRY_PROMPT = """Die vorherige Antwort war kein vollständiges JSON. Antworte jetzt nur mit einem geschlossenen JSON-Objekt.
Felder: description, answer, visible_text (höchstens 5 kurze Texte), elements (höchstens 3), uncertainty.
Koordinaten 0 bis 1000. Erfinde nichts.
Nutzerfrage: {question}
"""


def bind_runtime(manager: Any) -> None:
    global _RUNTIME
    _RUNTIME = manager


def runtime() -> Any:
    return _RUNTIME


def list_monitors() -> list[dict[str, Any]]:
    try:
        output = subprocess.check_output(["kscreen-doctor", "-o"], text=True, timeout=4)
    except (FileNotFoundError, subprocess.SubprocessError):
        return []
    output = re.sub(r"\x1b\[[0-9;]*m", "", output)
    monitors: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in output.splitlines():
        header = re.match(r"Output:\s+\d+\s+(\S+)", line)
        if header:
            if current and current.get("width"):
                monitors.append(current)
            current = {"name": header.group(1)}
            continue
        if current is None:
            continue
        geo = re.search(r"Geometry:\s+(-?\d+),(-?\d+)\s+(\d+)x(\d+)", line)
        if geo:
            current["x"] = int(geo.group(1))
            current["y"] = int(geo.group(2))
            current["width"] = int(geo.group(3))
            current["height"] = int(geo.group(4))
        scale = re.search(r"Scale:\s+([0-9.]+)", line)
        if scale:
            current["scale"] = float(scale.group(1))
    if current and current.get("width"):
        monitors.append(current)
    return monitors


def image_size(data: bytes) -> tuple[int, int]:
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        width = int.from_bytes(data[16:20], "big")
        height = int.from_bytes(data[20:24], "big")
        if width > 0 and height > 0:
            return width, height
    raise CoordinateError("Screenshot-Größe konnte nicht gelesen werden.")


def crop_png(data: bytes, crop: dict[str, int]) -> bytes:
    """Crop a PNG with Qt, which Jarvis already ships. No extra image library."""
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    from PySide6.QtGui import QImage

    image = QImage.fromData(data)
    if image.isNull():
        raise CoordinateError("Screenshot konnte nicht gelesen werden.")
    x = int(crop["x"])
    y = int(crop["y"])
    width = int(crop["width"])
    height = int(crop["height"])
    cropped = image.copy(x, y, width, height)
    if cropped.isNull():
        raise CoordinateError("Bildausschnitt ist leer.")
    blob = QByteArray()
    buffer = QBuffer(blob)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not cropped.save(buffer, "PNG"):
        raise CoordinateError("Bildausschnitt konnte nicht gespeichert werden.")
    return bytes(blob)


def analyze_image(
    *,
    image: bytes,
    question: str,
    hints: str,
    transform_args: dict[str, Any],
    mime: str = "image/png",
) -> dict[str, Any]:
    manager = runtime()
    if manager is None:
        raise RuntimeError("Vision-Laufzeit ist nicht verbunden.")
    width, height = image_size(image)
    transform = build_transform(
        image_width=width,
        image_height=height,
        monitors=list_monitors(),
        crop=None,
        capture_width=int(transform_args.get("capture_width") or width),
        capture_height=int(transform_args.get("capture_height") or height),
        origin_x=transform_args.get("origin_x"),
        origin_y=transform_args.get("origin_y"),
        monitor_name=str(transform_args.get("monitor_name") or ""),
    )
    question_text = question.strip() or "Beschreibe die Oberfläche."
    prompt = VISION_PROMPT.format(question=question_text, hints=hints[:1500])

    def infer(base_url: str) -> str:
        return _chat_vision_json(base_url, prompt, question_text, image, mime)

    raw = manager.run_native_vision(infer, transform_args.get("on_status"))
    payload = extract_json_object(raw)
    result = validate_vision_payload(payload, transform, question=question)
    result["raw_validated"] = True
    return result


def desktop_vision_handler(args: dict[str, Any], ctx: ToolContext | None = None) -> str:
    from desktop_tools import _bind_turn, _compact_result, _json

    if not _bind_turn(ctx):
        return _json({"ok": False, "cancelled": True, "error": "Abgebrochen.", "status": "cancelled"})
    question = str(args.get("question") or "").strip()
    query = str(args.get("query") or "").strip()
    monitor = str(args.get("monitor") or "").strip()
    if not monitor:
        monitor = _monitor_from_text(" ".join((question, query)))
    session = get_session()
    if ctx is not None and ctx.on_status:
        ctx.on_status("Prüfe Desktop...")
    try:
        if session._stop_blocks_this_turn():
            return _json({"ok": False, "error": "Notfall-Stopp ist aktiv. Vision ändert daran nichts."})
        captured = session.capture_for_vision(query, monitor=monitor)
        if not captured.get("ok"):
            return _json(captured)
        monitor_image = captured["image"]
        image = monitor_image
        width, height = image_size(image)
        crop = _crop_arg(args, width, height)
        capture_width, capture_height = width, height
        if crop is not None:
            image = crop_png(image, crop)
            width, height = image_size(image)
        _maybe_keep(image)
        hints = _hints(captured)
        on_status = ctx.on_status if ctx is not None else None
        if on_status:
            on_status("Analysiere Screenshot...")
        # Crop coordinates are relative to the analyzed image. The transform
        # still uses the original capture size for monitor matching, then the
        # crop origin is applied in image space before the monitor scale.
        result = _analyze_with_crop(
            image=image,
            question=question,
            hints=hints,
            capture_width=capture_width,
            capture_height=capture_height,
            crop=crop,
            on_status=on_status,
            origin_x=None if captured.get("survey") else captured.get("origin_x"),
            origin_y=None if captured.get("survey") else captured.get("origin_y"),
            monitor_name="" if captured.get("survey") else str(captured.get("monitor_name") or ""),
        )
        result["observation"] = hints[:700]
        result["active_window"] = _public_window(captured.get("active_window"))
        result["monitor_name"] = captured.get("monitor_name")
        result["monitors"] = captured.get("monitors") or []
        from vision_ground import ground_elements, ocr_language_error, screenshot_id

        result["screenshot_id"] = screenshot_id(monitor_image)
        result["captured_at"] = captured.get("captured_at")

        ocr_error = ocr_language_error()
        if ocr_error:
            result["ocr_error"] = ocr_error
        abort = getattr(runtime(), "_vision_abort", None)
        if (abort is not None and abort.is_set()) or session._interrupted():
            return _json({"ok": False, "error": "Vision-Analyse wurde abgebrochen.", "status": "cancelled"})
        if captured.get("survey"):
            result["survey"] = True
            result["click_blocked"] = True
            space = dict(result.get("coordinate_space") or {})
            space["reliable"] = False
            space["reason"] = "Beide Monitore wurden erfasst. Aus dieser Übersicht wird kein Klickpunkt abgeleitet."
            result["coordinate_space"] = space
            for element in result.get("elements") or []:
                if isinstance(element, dict):
                    element["grounded"] = False
                    element["needs_confirmation"] = True
            result["needs_confirmation"] = True
        else:
            result["elements"] = ground_elements(
                result.get("elements") or [],
                image=monitor_image,
                crop=None,
                window=captured.get("active_window") if isinstance(captured.get("active_window"), dict) else None,
            )
            result["needs_confirmation"] = any(
                isinstance(element, dict) and element.get("needs_confirmation") for element in result["elements"]
            )
        result.pop("click_safe", None)
        if session._stop_blocks_this_turn():
            result["input_blocked"] = True
            for element in result["elements"]:
                if isinstance(element, dict):
                    element["grounded"] = False
                    element["needs_confirmation"] = True
        session.remember_vision(result, monitor_image)
        public = dict(result)
        public.pop("image", None)
        _log_vision_result(public)
        return _json(_compact_result(public))
    except Exception as exc:  # noqa: BLE001
        if session.input_armed and session._stop_blocks_this_turn():
            session.input_armed = False
        print("[jarvis-vision] " + json.dumps({"ok": False, "error": str(exc)[:300]}, ensure_ascii=False), flush=True)
        return _json({"ok": False, "error": str(exc), "status": "error"})
    finally:
        captured_image = locals().get("image")
        if isinstance(captured_image, (bytes, bytearray)):
            del captured_image


def _analyze_with_crop(
    *,
    image: bytes,
    question: str,
    hints: str,
    capture_width: int,
    capture_height: int,
    crop: dict[str, int] | None,
    on_status: Any,
    origin_x: Any = None,
    origin_y: Any = None,
    monitor_name: str = "",
) -> dict[str, Any]:
    manager = runtime()
    if manager is None:
        raise RuntimeError("Vision-Laufzeit ist nicht verbunden.")
    width, height = image_size(image)
    # The model sees `image`. Crop metadata maps that view back onto the capture.
    transform = build_transform(
        image_width=capture_width,
        image_height=capture_height,
        monitors=list_monitors(),
        crop=crop,
        capture_width=capture_width,
        capture_height=capture_height,
        origin_x=None if origin_x is None else int(origin_x),
        origin_y=None if origin_y is None else int(origin_y),
        monitor_name=monitor_name,
    )
    question_text = question or "Beschreibe die Oberfläche."
    prompt = VISION_PROMPT.format(question=question_text, hints=hints[:1500])

    def infer(base_url: str) -> str:
        abort = getattr(manager, "_vision_abort", None)
        if abort is not None and abort.is_set():
            raise RuntimeError("Vision-Analyse wurde abgebrochen.")
        return _chat_vision_json(base_url, prompt, question_text, image, "image/png")

    raw = manager.run_native_vision(infer, on_status)
    payload = extract_json_object(raw)
    result = validate_vision_payload(payload, transform, question=question)
    result["analyzed_image"] = {"width": width, "height": height}
    return result


def _chat_vision(base_url: str, prompt: str, image: bytes, mime: str) -> str:
    manager = runtime()
    abort = getattr(manager, "_vision_abort", None) if manager is not None else None
    if abort is not None and abort.is_set():
        raise RuntimeError("Vision-Analyse wurde abgebrochen.")
    model = "local"
    model_id = getattr(manager, "active_model_id", None) if manager is not None else None
    if isinstance(model_id, str) and model_id.strip():
        model = model_id
    data_url = f"data:{mime};base64," + base64.b64encode(image).decode("ascii")
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": 1024,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    request = Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer not-needed"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=90) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"Vision-Anfrage fehlgeschlagen: HTTP {exc.code} {detail}") from exc
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        manager = runtime()
        abort = getattr(manager, "_vision_abort", None) if manager is not None else None
        if abort is not None and abort.is_set():
            raise RuntimeError("Vision-Analyse wurde abgebrochen.") from exc
        raise RuntimeError(f"Vision-Anfrage fehlgeschlagen: {exc}") from exc
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError("Vision-Antwort ohne Inhalt.")
    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
    text = str(content).strip()
    if abort is not None and abort.is_set():
        raise RuntimeError("Vision-Analyse wurde abgebrochen.")
    if not text:
        raise RuntimeError("Vision-Antwort ist leer.")
    finish = str(choices[0].get("finish_reason") or "")
    if finish == "length":
        raise RuntimeError("Vision-Antwort wurde abgeschnitten.")
    return text


def _chat_vision_json(base_url: str, prompt: str, question: str, image: bytes, mime: str) -> str:
    """Return one complete JSON object. Retry once on the same Fast server if the reply is truncated."""
    try:
        raw = _chat_vision(base_url, prompt, image, mime)
        extract_json_object(raw)
        return raw
    except ValueError:
        pass
    except RuntimeError as exc:
        if "abgeschnitten" not in str(exc):
            raise
    retry = VISION_RETRY_PROMPT.format(question=question.strip() or "Beschreibe die Oberfläche.")
    raw = _chat_vision(base_url, retry, image, mime)
    extract_json_object(raw)
    return raw


def _crop_arg(args: dict[str, Any], width: int, height: int) -> dict[str, int] | None:
    keys = ("crop_x", "crop_y", "crop_width", "crop_height")
    if not any(args.get(key) is not None for key in keys):
        return None
    crop = {
        "x": int(args.get("crop_x") or 0),
        "y": int(args.get("crop_y") or 0),
        "width": int(args.get("crop_width") or width),
        "height": int(args.get("crop_height") or height),
    }
    if crop["x"] < 0 or crop["y"] < 0 or crop["width"] <= 0 or crop["height"] <= 0:
        raise CoordinateError("Ungültiger Bildausschnitt.")
    if crop["x"] + crop["width"] > width or crop["y"] + crop["height"] > height:
        raise CoordinateError("Bildausschnitt liegt außerhalb des Screenshots.")
    return crop


def _monitor_from_text(text: str) -> str:
    lowered = (text or "").lower()
    if any(token in lowered for token in ("beide", "beiden", "beide monitore", "allen monitoren", "both")):
        return "both"
    if "dp-2" in lowered:
        return "DP-2"
    if "dp-3" in lowered:
        return "DP-3"
    return ""


def _hints(captured: dict[str, Any]) -> str:
    active = captured.get("active_window") or {}
    title = ""
    if isinstance(active, dict):
        title = str(active.get("title") or "")
    observation = str(captured.get("observation") or "")
    monitor = str(captured.get("monitor_name") or "")
    prefix = f"Monitor: {monitor}\n" if monitor else ""
    return f"{prefix}Aktives Fenster: {title}\n{observation}".strip()


def _log_vision_result(result: dict[str, Any]) -> None:
    elements = []
    for element in result.get("elements") or []:
        if not isinstance(element, dict):
            continue
        elements.append(
            {
                "label": element.get("label"),
                "grounded": element.get("grounded"),
                "grounding": element.get("grounding"),
                "needs_confirmation": element.get("needs_confirmation"),
                "center": element.get("center"),
                "box": ((element.get("box") or {}).get("desktop")),
            }
        )
    payload = {
        "ok": result.get("ok"),
        "screenshot_id": result.get("screenshot_id"),
        "needs_confirmation": result.get("needs_confirmation"),
        "description": str(result.get("description") or "")[:180],
        "coordinate_space": result.get("coordinate_space"),
        "elements": elements[:12],
    }
    print("[jarvis-vision] " + json.dumps(payload, ensure_ascii=False), flush=True)


def _public_window(window: Any) -> dict[str, Any] | None:
    if not isinstance(window, dict):
        return None
    return {"title": window.get("title"), "app": window.get("app")}


def _maybe_keep(image: bytes) -> None:
    if (os.getenv("JARVIS_DESKTOP_KEEP_SCREENSHOTS") or "0").strip() != "1":
        return
    folder = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "jarvis" / "vision"
    folder.mkdir(parents=True, exist_ok=True)
    os.chmod(folder, 0o700)
    path = folder / "last.png"
    path.write_bytes(image)
    os.chmod(path, 0o600)


VISION_PARAMETERS = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "query": {"type": "string"},
        "monitor": {"type": "string"},
        "crop_x": {"type": "integer"},
        "crop_y": {"type": "integer"},
        "crop_width": {"type": "integer"},
        "crop_height": {"type": "integer"},
    },
    "required": ["question"],
    "additionalProperties": False,
}

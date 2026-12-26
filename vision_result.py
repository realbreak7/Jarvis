"""Validate structured native Vision output and attach converted coordinates."""
from __future__ import annotations

import json
import re
from typing import Any

from vision_coords import CoordinateError, ImageTransform, convert_box

_CONFUSABLE = (
    ("il1", "i1"),
    ("i11ust", "illust"),
    ("save", "safe"),
    ("close", "chose"),
    ("löschen", "loschen"),
    ("größe", "grosse"),
)


def extract_json_object(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if not raw:
        raise ValueError("Vision-Antwort ist leer.")
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, re.DOTALL)
    candidate = fenced.group(1) if fenced else raw
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Vision-Antwort enthält kein JSON-Objekt.")
    try:
        payload = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError("Vision-Antwort ist kein gültiges JSON.") from exc
    if not isinstance(payload, dict):
        raise ValueError("Vision-Antwort muss ein JSON-Objekt sein.")
    return payload


def validate_vision_payload(
    payload: dict[str, Any],
    transform: ImageTransform,
    *,
    question: str = "",
) -> dict[str, Any]:
    description = str(payload.get("description") or "").strip()
    answer = str(payload.get("answer") or description).strip()
    if not description and not answer:
        raise ValueError("Vision-Antwort enthält keine Beschreibung.")
    visible = payload.get("visible_text") or []
    if not isinstance(visible, list):
        raise ValueError("visible_text muss eine Liste sein.")
    texts = [str(item).strip() for item in visible if str(item).strip()]
    elements_in = payload.get("elements") or []
    if not isinstance(elements_in, list):
        raise ValueError("elements muss eine Liste sein.")

    elements: list[dict[str, Any]] = []
    rejected: list[str] = []
    for index, item in enumerate(elements_in):
        if not isinstance(item, dict):
            rejected.append(f"Element {index} ist kein Objekt.")
            continue
        label = str(item.get("label") or item.get("text") or "").strip()
        role = str(item.get("role") or "").strip()
        # Model confidence is a self-report. It never authorizes a click.
        confidence = _confidence(item.get("confidence"))
        uncertain_text = bool(item.get("text_uncertain")) or _text_is_ambiguous(label, question)
        box_raw = item.get("box") or item.get("bbox")
        converted: dict[str, Any] | None = None
        center: dict[str, int] | None = None
        if not (isinstance(box_raw, list) and len(box_raw) == 4):
            rejected.append(f"{label or index}: Bounding Box fehlt.")
            continue
        try:
            converted = convert_box(box_raw, transform)
            center = converted["center"]
        except (CoordinateError, TypeError, ValueError) as exc:
            rejected.append(f"{label or index}: {exc}")
            continue
        elements.append(
            {
                "label": label,
                "role": role,
                "description": str(item.get("description") or label).strip(),
                "model_confidence": confidence,
                "text_uncertain": uncertain_text,
                "box": converted,
                "center": center,
                "uncertainty": "Text ist nicht sicher gelesen." if uncertain_text else "",
            }
        )

    uncertainty = str(payload.get("uncertainty") or "").strip()
    if any(item["text_uncertain"] for item in elements) and "Il1" not in uncertainty:
        uncertainty = (uncertainty + " Ähnliche Zeichen wie Il1 sind nicht sicher unterschieden.").strip()
    return {
        "ok": True,
        "description": description or answer,
        "answer": answer or description,
        "visible_text": texts[:40],
        "elements": elements[:20],
        "uncertainty": uncertainty,
        "source_image": {"width": transform.image_width, "height": transform.image_height},
        "coordinate_space": transform.as_dict(),
        "model_click_safe_ignored": "click_safe" in payload or any(
            isinstance(item, dict) and "click_safe" in item for item in elements_in
        ),
        "rejected": rejected[:8],
        "model_claimed_pixels": _claimed_pixels(payload),
    }


def _confidence(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number > 1.0 and number <= 100.0:
        number = number / 100.0
    if number < 0.0 or number > 1.0:
        return None
    return number


def _claimed_pixels(payload: dict[str, Any]) -> bool:
    blob = json.dumps(payload, ensure_ascii=False).lower()
    return "pixel" in blob


def _text_is_ambiguous(label: str, question: str) -> bool:
    """Exact similar-glyph text stays uncertain. Do not invent a reading."""
    asked = question.casefold()
    seen = label.casefold()
    traps = ("il1", "i1l", "i11ust", "illust")
    compact = "".join(ch for ch in seen if ch.isalnum())
    if len(compact) >= 2 and set(compact) <= {"i", "l", "1"}:
        return True
    if any(token in asked for token in ("il1", "i1l", "i11ust")):
        return True
    if any(token in seen for token in traps) and any(token in asked for token in ("genau", "exakt", "buchstab")):
        return True
    return False

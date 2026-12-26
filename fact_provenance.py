"""Obsidian-readable YAML frontmatter for durable Jarvis facts (no PyYAML dependency)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

_ALLOWED_STATUS = frozenset({"confirmed", "proposed", "superseded"})
_ALLOWED_CONFIDENCE = frozenset({"high", "medium", "low"})
_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n?", re.DOTALL)


@dataclass
class FactMeta:
    jarvis_type: str = "fact"
    source: str = "user"  # user | tool | obsidian | import
    source_ref: str = ""
    created: str = ""
    updated: str = ""
    status: str = "confirmed"  # confirmed | proposed | superseded
    confidence: str = "high"  # high | medium | low
    supersedes: str = ""

    def normalized(self) -> "FactMeta":
        status = self.status if self.status in _ALLOWED_STATUS else "confirmed"
        confidence = self.confidence if self.confidence in _ALLOWED_CONFIDENCE else "medium"
        source = (self.source or "user").strip() or "user"
        return FactMeta(
            jarvis_type="fact",
            source=source[:80],
            source_ref=(self.source_ref or "")[:200],
            created=self.created or "",
            updated=self.updated or "",
            status=status,
            confidence=confidence,
            supersedes=(self.supersedes or "").strip()[:200],
        )

    def to_dict(self) -> dict[str, str]:
        data = asdict(self.normalized())
        return {k: str(v) for k, v in data.items() if v}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Split optional YAML frontmatter from markdown body."""
    raw = text if isinstance(text, str) else ""
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        return {}, raw
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip().strip("\"'")
        if key:
            meta[key] = value
    body = raw[match.end() :]
    return meta, body


def fact_meta_from_mapping(data: dict[str, Any] | None) -> FactMeta:
    data = data or {}
    return FactMeta(
        source=str(data.get("source") or "user"),
        source_ref=str(data.get("source_ref") or ""),
        created=str(data.get("created") or ""),
        updated=str(data.get("updated") or ""),
        status=str(data.get("status") or "confirmed"),
        confidence=str(data.get("confidence") or "high"),
        supersedes=str(data.get("supersedes") or ""),
    ).normalized()


def merge_fact_meta(
    existing: dict[str, str] | None,
    *,
    source: str | None = None,
    source_ref: str | None = None,
    status: str | None = None,
    confidence: str | None = None,
    supersedes: str | None = None,
    touch_updated: bool = True,
) -> FactMeta:
    base = fact_meta_from_mapping(existing)
    now = utc_now_iso()
    created = base.created or now
    updated = now if touch_updated else (base.updated or now)
    return FactMeta(
        source=source if source is not None else base.source,
        source_ref=source_ref if source_ref is not None else base.source_ref,
        created=created,
        updated=updated,
        status=status if status is not None else base.status,
        confidence=confidence if confidence is not None else base.confidence,
        supersedes=supersedes if supersedes is not None else base.supersedes,
    ).normalized()


def render_fact_document(meta: FactMeta, body: str) -> str:
    meta = meta.normalized()
    if not meta.created:
        meta = FactMeta(**{**asdict(meta), "created": utc_now_iso(), "updated": utc_now_iso()}).normalized()
    if not meta.updated:
        meta = FactMeta(**{**asdict(meta), "updated": meta.created}).normalized()
    lines = ["---"]
    for key, value in meta.to_dict().items():
        # Keep values single-line for Obsidian friendliness.
        safe = " ".join(str(value).split())
        lines.append(f"{key}: {safe}")
    lines.append("---")
    lines.append("")
    body_text = (body or "").lstrip("\n")
    if body_text and not body_text.endswith("\n"):
        body_text += "\n"
    return "\n".join(lines) + body_text


def significant_terms(text: str, *, limit: int = 8) -> list[str]:
    words = re.findall(r"[\wäöüßÄÖÜ]{4,}", (text or "").lower())
    stop = {
        "bitte",
        "jarvis",
        "diese",
        "dieser",
        "einen",
        "eine",
        "mein",
        "meine",
        "fakt",
        "notiz",
        "dass",
        "nicht",
        "oder",
        "und",
        "für",
        "auch",
        "sich",
        "wird",
        "sind",
        "haben",
        "nach",
    }
    out: list[str] = []
    for word in words:
        if word in stop or word in out:
            continue
        out.append(word)
        if len(out) >= limit:
            break
    return out

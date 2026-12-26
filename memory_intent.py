"""Detect explicit user intent to store durable Facts (not model tool consent)."""

from __future__ import annotations

import re

# German + common English remember phrasing. Conservative: requires clear ask.
_REMEMBER = re.compile(
    r"(?:"
    r"\bmerk(?:e|t)?\s+dir\b|"
    r"\berinnere\s+dich\b|"
    r"\bspeicher(?:e|n)?\s+(?:dir\s+)?(?:das|dies|mein|den|die|als)\b|"
    r"\bspeicher(?:e)?\s+(?:unter\s+)?facts?\b|"
    r"\bals\s+fakt\b|"
    r"\bdauerhaft\s+(?:merken|speichern|notieren)\b|"
    r"\bremember\s+(?:that|this|my)\b|"
    r"\bdon'?t\s+forget\b|"
    r"\bsave\s+(?:this|that)\s+(?:as\s+)?(?:a\s+)?fact\b|"
    r"\bnotiere\s+(?:dir\s+)?(?:das|dies)\b"
    r")",
    re.IGNORECASE,
)


def user_requests_durable_memory(text: str) -> bool:
    """True only when the user clearly asks to persist a durable fact."""
    raw = " ".join(str(text or "").split())
    if len(raw) < 8:
        return False
    return bool(_REMEMBER.search(raw))

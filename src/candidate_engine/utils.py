from __future__ import annotations

from typing import Iterable, Optional


def norm(s: Optional[str]) -> str:
    return (s or "").strip().lower()


def contains_any(text: str, terms: Iterable[str]) -> bool:
    t = norm(text)
    return any(term.lower() in t for term in terms)


def detect_voltage(*texts: str) -> str:
    joined = " ".join(norm(t) for t in texts if t)
    if "medium voltage" in joined or "medium-voltage" in joined:
        return "medium_voltage"
    if "high voltage" in joined or "high-voltage" in joined:
        return "high_voltage"
    if "low voltage" in joined or "low-voltage" in joined:
        return "low_voltage"
    return "unknown"


def clamp01(x: float) -> float:
    if x < 0:
        return 0.0
    if x > 1:
        return 1.0
    return x

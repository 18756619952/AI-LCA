from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

try:
    from src.core.unit_registry import canonical_unit, deterministic_unit_factor
except Exception:  # pragma: no cover - fallback for standalone registry use
    canonical_unit = None  # type: ignore[assignment]
    deterministic_unit_factor = None  # type: ignore[assignment]


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _unit_key(value: Any) -> str:
    if canonical_unit is not None:
        try:
            canonical = canonical_unit(value)
            if canonical:
                return _norm(canonical)
        except Exception:
            pass
    return _norm(value)


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "unit_bridge_profiles.json"


def load_unit_bridge_profiles(path: str | Path | None = None) -> list[dict[str, Any]]:
    p = Path(path) if path else _default_config_path()
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    profiles = data.get("profiles") if isinstance(data, dict) else data
    return profiles if isinstance(profiles, list) else []


def find_unit_bridge(
    *,
    flow_name: str,
    from_unit: str,
    to_unit: str,
    profiles: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    profiles = profiles if profiles is not None else load_unit_bridge_profiles()
    flow = _norm(flow_name)
    src = _unit_key(from_unit)
    dst = _unit_key(to_unit)
    for profile in profiles:
        if _unit_key(profile.get("from_unit")) != src or _unit_key(profile.get("to_unit")) != dst:
            continue
        patterns = profile.get("flow_patterns") or []
        if any(_norm(p) and _norm(p) in flow for p in patterns):
            return profile
    if deterministic_unit_factor is not None:
        for profile in profiles:
            if _unit_key(profile.get("to_unit")) != dst:
                continue
            scale = deterministic_unit_factor(src, profile.get("from_unit"))
            if scale is None:
                continue
            patterns = profile.get("flow_patterns") or []
            if not any(_norm(p) and _norm(p) in flow for p in patterns):
                continue
            out = dict(profile)
            out["factor"] = float(scale) * float(profile.get("factor"))
            out["from_unit"] = from_unit
            out["unit_scale_bridge"] = {
                "source_unit": src,
                "profile_from_unit": _unit_key(profile.get("from_unit")),
                "scale_to_profile_from_unit": scale,
            }
            return out
    return None

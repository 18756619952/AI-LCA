from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from src.core.unit_registry import unit_dimension as core_unit_dimension


def norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def slug(value: Any, default: str = "run") -> str:
    text = re.sub(r"[^A-Za-z0-9_]+", "_", str(value or "").strip())
    return re.sub(r"_+", "_", text).strip("_") or default


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_value(row.get(k)) for k in fields})


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return value


def load_yaml(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    try:
        import yaml  # type: ignore
    except Exception:
        return {}
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def first_present(*values: Any) -> Any:
    for value in values:
        if value not in (None, "", [], {}):
            return value
    return None


def nested_get(obj: dict[str, Any], *paths: list[str] | tuple[str, ...]) -> Any:
    for path in paths:
        cur: Any = obj
        ok = True
        for key in path:
            if not isinstance(cur, dict) or key not in cur:
                ok = False
                break
            cur = cur.get(key)
        if ok and cur not in (None, "", [], {}):
            return cur
    return None


def unit_dimension(unit: Any) -> str:
    core_dim = core_unit_dimension(unit)
    if core_dim not in {"unknown", "count_or_unknown"}:
        return core_dim
    if core_dim == "count_or_unknown":
        return "unit"
    u = norm(unit)
    if u in {"kg", "kilogram", "kilograms", "g", "gram", "grams", "t", "ton", "tonne", "tonnes", "mg"}:
        return "mass"
    if u in {"kwh", "kw h", "mwh", "mj", "gj", "j", "btu", "mmbtu", "kilowatt hour", "megajoule"}:
        return "energy"
    if u in {"l", "liter", "litre", "liters", "litres", "m3", "m^3", "cubic meter", "cubic meters", "cubic metre", "cubic metres", "gal", "gallon"}:
        return "volume"
    if u in {
        "tkm",
        "ton kilometer",
        "ton-kilometer",
        "tonne kilometre",
        "tonne-kilometer",
        "tonne-km",
        "tonne km",
        "ton-km",
        "ton km",
        "kgkm",
        "kg-km",
    }:
        return "transport_service"
    if u in {"m2", "square meter", "square metre", "ha", "hectare"}:
        return "area"
    if u in {"m2a", "m2year", "m2 year", "ha year", "hayear"}:
        return "area_time"
    if u in {"unit", "item", "piece", "pieces"}:
        return "unit"
    return "unknown"


def safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value or "").strip().replace(",", "")
    if not text:
        return default
    try:
        return float(text)
    except Exception:
        return default

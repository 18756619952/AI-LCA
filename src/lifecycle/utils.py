from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

def read_json(path: str | Path) -> Any:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8"))

def write_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())

def safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        text = str(value).strip().replace(",", "")
        if not text:
            return None
        return float(text)
    except Exception:
        return None

def as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if value is None:
        return {}
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
            return {"raw_value": parsed}
        except Exception:
            return {"raw_value": value}
    return {"raw_value": value}

def as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return parsed
            return [parsed]
        except Exception:
            return [value]
    return [value]

def get_mapping_records(mapping: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """Return mapping records plus the top-level key used.

    Supports legacy and current shapes:
      - {"requests": [...]}
      - {"records": [...]}
      - {"mapping_records": [...]}
      - {"data": {"requests": [...]}}
    """
    for key in ("requests", "records", "mapping_records"):
        value = mapping.get(key)
        if isinstance(value, list):
            return [x for x in value if isinstance(x, dict)], key
    data = mapping.get("data")
    if isinstance(data, dict):
        for key in ("requests", "records", "mapping_records"):
            value = data.get(key)
            if isinstance(value, list):
                return [x for x in value if isinstance(x, dict)], f"data.{key}"
    return [], ""

def set_mapping_records(mapping: dict[str, Any], records: list[dict[str, Any]], key_path: str) -> dict[str, Any]:
    if not key_path:
        mapping["requests"] = records
        return mapping
    if key_path.startswith("data."):
        _, key = key_path.split(".", 1)
        mapping.setdefault("data", {})[key] = records
    else:
        mapping[key_path] = records
    return mapping

def get_bundle_records(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(bundle.get("structured_lci"), dict):
        value = bundle["structured_lci"].get("records")
        if isinstance(value, list):
            return [x for x in value if isinstance(x, dict)]
    for key in ("records", "lci_records"):
        value = bundle.get(key)
        if isinstance(value, list):
            return [x for x in value if isinstance(x, dict)]
    return []

def record_id(record: dict[str, Any]) -> str:
    return str(record.get("record_id") or record.get("id") or "").strip()

def flow_name(record: dict[str, Any]) -> str:
    for key in ("raw_flow_name", "canonical_flow_name", "flow_name", "name"):
        value = record.get(key)
        if value:
            return str(value)
    md = as_dict(record.get("metadata"))
    for key in ("raw_flow_name", "canonical_flow_name", "flow_name", "name"):
        value = md.get(key)
        if value:
            return str(value)
    return ""

def metadata(record: dict[str, Any]) -> dict[str, Any]:
    md = as_dict(record.get("metadata"))
    record["metadata"] = md
    return md

def merged_record_view(mapping_record: dict[str, Any], bundle_record: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merged non-destructive view; mapping fields win over bundle fields."""
    out: dict[str, Any] = {}
    if isinstance(bundle_record, dict):
        out.update(bundle_record)
        out_md = as_dict(bundle_record.get("metadata"))
    else:
        out_md = {}
    out.update(mapping_record)
    merged_md = {}
    merged_md.update(out_md)
    merged_md.update(as_dict(mapping_record.get("metadata")))
    out["metadata"] = merged_md
    return out

def index_by_record_id(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out = {}
    for rec in records:
        rid = record_id(rec)
        if rid:
            out[rid] = rec
    return out

def canonical_unit(value: Any) -> str:
    text = normalize_text(value)
    aliases = {
        "kilogram": "kg",
        "kg": "kg",
        "gram": "g",
        "g": "g",
        "kilowatt hour": "kwh",
        "kilowatt-hour": "kwh",
        "kwh": "kwh",
        "megajoule": "mj",
        "mj": "mj",
        "ton kilometer": "tkm",
        "ton-kilometer": "tkm",
        "tonne kilometer": "tkm",
        "tonne-kilometer": "tkm",
        "tkm": "tkm",
    }
    return aliases.get(text, text)

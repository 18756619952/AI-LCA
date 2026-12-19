from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

from .schema import canonical_hash, sha256_file, utc_now


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any, *, overwrite: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)
    return path


def write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fields})
    return path


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


def append_index(path: Path, row: dict[str, Any], *, unique_key: str) -> None:
    existing: list[dict[str, Any]] = []
    if path.exists():
        raw = read_json(path)
        existing = raw if isinstance(raw, list) else []
    if any(str(item.get(unique_key)) == str(row.get(unique_key)) for item in existing):
        raise FileExistsError(f"duplicate {unique_key}: {row.get(unique_key)}")
    existing.append(row)
    write_json(path, existing)


def read_state(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "state.json"
    if not path.exists():
        raise FileNotFoundError(f"HITL run state is missing: {path}")
    return read_json(path)


def write_state(run_dir: Path, state: dict[str, Any]) -> None:
    state["updated_at"] = utc_now()
    write_json(run_dir / "state.json", state)


def add_event(run_dir: Path, *, entity_id: str, new_state: str, actor: str, reason: str, previous_state: str | None = None) -> None:
    path = run_dir / "state_events.json"
    events = read_json(path) if path.exists() else []
    if not isinstance(events, list):
        events = []
    events.append({
        "entity_id": entity_id,
        "previous_state": previous_state,
        "new_state": new_state,
        "actor": actor,
        "timestamp": utc_now(),
        "reason": reason,
    })
    write_json(path, events)


def file_manifest(root: Path, files: list[Path]) -> list[dict[str, str]]:
    out = []
    for path in files:
        out.append({"path": str(path.relative_to(root)), "sha256": sha256_file(path)})
    return out


def content_hash(path: Path) -> str:
    return sha256_file(path) if path.is_file() else canonical_hash(read_json(path))

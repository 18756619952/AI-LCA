from __future__ import annotations

"""Guarded XLSX import adapter for the existing HITL JSON workflow.

The adapter reads simple, flat XLSX templates (first worksheet, header row 1)
with the Python standard library. It archives the submitted workbook before
validation, then hands validated rows to the existing schema and workflow
imports. It never creates a review or consensus decision on behalf of experts.
"""

from pathlib import Path
from typing import Any
import json
import re
import shutil
import zipfile
import xml.etree.ElementTree as ET

from .io import read_state
from .reviews import import_review
from .schema import ValidationError, sha256_file, validate_independent_proposal, validate_review
from .tasks import FrozenPhaseError, import_independent_submission

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main", "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships", "p": "http://schemas.openxmlformats.org/package/2006/relationships"}


def _col_index(cell_ref: str) -> int:
    letters = re.match(r"[A-Z]+", cell_ref or "")
    if not letters:
        raise ValidationError(f"invalid XLSX cell reference: {cell_ref}")
    result = 0
    for char in letters.group(0):
        result = result * 26 + ord(char) - 64
    return result - 1


def _sheet_xml(archive: zipfile.ZipFile) -> str:
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    first = workbook.find("m:sheets/m:sheet", NS)
    if first is None:
        raise ValidationError("XLSX contains no worksheet")
    rid = first.attrib.get(f"{{{NS['r']}}}id")
    rel = next((x for x in rels if x.attrib.get("Id") == rid), None)
    if rel is None:
        raise ValidationError("XLSX first worksheet relationship is missing")
    target = rel.attrib.get("Target", "")
    target = target.lstrip("/")
    if not target.startswith("xl/"):
        target = "xl/" + target
    return target


def read_flat_xlsx(path: Path) -> list[dict[str, str]]:
    """Read first-sheet values from a flat workbook; reject formulas and duplicate headers."""
    try:
        with zipfile.ZipFile(path) as archive:
            sheet_path = _sheet_xml(archive)
            shared: list[str] = []
            if "xl/sharedStrings.xml" in archive.namelist():
                root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
                shared = ["".join(node.itertext()) for node in root.findall("m:si", NS)]
            root = ET.fromstring(archive.read(sheet_path))
    except (OSError, zipfile.BadZipFile, KeyError, ET.ParseError) as exc:
        raise ValidationError(f"cannot read XLSX submission: {type(exc).__name__}: {exc}") from exc
    matrix: list[list[str]] = []
    for row in root.findall("m:sheetData/m:row", NS):
        cells: list[str] = []
        for cell in row.findall("m:c", NS):
            if cell.find("m:f", NS) is not None:
                raise ValidationError("XLSX submissions must contain values only; formulas are not accepted")
            idx = _col_index(cell.attrib.get("r", ""))
            while len(cells) <= idx:
                cells.append("")
            value = cell.find("m:v", NS)
            inline = cell.find("m:is", NS)
            raw = value.text if value is not None and value.text is not None else ""
            if cell.attrib.get("t") == "s" and raw:
                raw = shared[int(raw)]
            elif cell.attrib.get("t") == "inlineStr" and inline is not None:
                raw = "".join(inline.itertext())
            cells[idx] = raw.strip()
        matrix.append(cells)
    if not matrix:
        raise ValidationError("XLSX first worksheet is empty")
    def stable_header(value: str) -> str:
        match = re.search(r"\(([a-z][a-z0-9_]*)\)\s*$", value.strip(), re.I)
        return match.group(1) if match else value.strip()

    header_row = next((i for i, row in enumerate(matrix[:10]) if {"expert_id", "case_id"}.issubset({stable_header(x) for x in row}) and ({"proposal_id", "strategy_id"} & {stable_header(x) for x in row})), None)
    if header_row is None:
        raise ValidationError("no recognized HITL header row found in the first 10 worksheet rows")
    headers = [value.strip() for value in matrix[header_row]]
    headers = [stable_header(value) for value in headers]
    while headers and not headers[-1]:
        headers.pop()
    if not headers or len(headers) != len(set(headers)):
        raise ValidationError("XLSX header row is empty or contains duplicate column names")
    records = []
    for row_number, values in enumerate(matrix[header_row + 1:], start=header_row + 2):
        if not any(value.strip() for value in values):
            continue
        padded = values + [""] * max(0, len(headers) - len(values))
        if any(padded[len(headers):]):
            raise ValidationError(f"row {row_number} has values outside the header columns")
        records.append(dict(zip(headers, padded[:len(headers)])))
    return records


INDEPENDENT_COLUMNS = {
    "workbook_marker", "task_id", "expert_id", "case_id", "functional_unit", "system_boundary",
    "hotspot_record_ids", "hotspot_context", "proposal_id", "strategy_description", "mechanism",
    "target_material_or_process", "applicability_conditions", "parameter_suggestions_json", "evidence_json",
    "functional_or_boundary_change_note",
}
REVIEW_REQUIRED_COLUMNS = {
    "workbook_marker", "task_id", "case_id", "expert_id", "strategy_id", "strategy_version",
    "hotspot_record_ids", "strategy_summary", "parameter_summary", "evidence_summary",
    "technical_validity_rating", "technical_validity_reason",
    "functional_equivalence_rating", "functional_equivalence_reason",
    "boundary_consistency_rating", "boundary_consistency_reason",
    "parameter_credibility_rating", "parameter_credibility_reason",
    "practical_feasibility_rating", "practical_feasibility_reason",
    "final_decision", "final_reason", "review_id",
}


def _require_columns(row: dict[str, str], allowed: set[str], kind: str) -> None:
    unknown = sorted(set(row) - allowed)
    missing = sorted(allowed - set(row))
    if unknown or missing:
        raise ValidationError(f"{kind} XLSX columns mismatch; unknown={unknown}, missing={missing}")


def _json_cell(value: str, field: str) -> Any:
    if not value.strip():
        return []
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"{field} must contain valid JSON: {exc}") from exc


def _archive_original(run_dir: Path, source: Path, kind: str) -> tuple[Path, str]:
    digest = sha256_file(source)
    dest_dir = run_dir / "excel_submissions_original"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{kind}_{digest[:16]}{source.suffix.lower()}"
    if dest.exists() and sha256_file(dest) != digest:
        raise ValidationError("archived submission hash collision")
    if not dest.exists():
        shutil.copy2(source, dest)
    if sha256_file(dest) != digest:
        raise ValidationError("archived XLSX hash does not match submitted file")
    return dest, digest


def import_independent_xlsx(run_dir: Path, source: Path, *, allow_late: bool = False) -> dict[str, Any]:
    _archived, digest = _archive_original(run_dir, source, "independent")
    state = read_state(run_dir)
    if state.get("independent_phase_locked") and not allow_late:
        raise FrozenPhaseError("independent phase is locked; XLSX import is not allowed")
    rows = read_flat_xlsx(source)
    if len(rows) != 1:
        raise ValidationError("one independent-task workbook must contain exactly one proposal row")
    row = rows[0]
    _require_columns(row, INDEPENDENT_COLUMNS, "independent")
    if row.get("workbook_marker") not in {"REAL_TASK", "TEST_FIXTURE"}:
        raise ValidationError("workbook_marker must be REAL_TASK or TEST_FIXTURE")
    proposal = validate_independent_proposal({
        "proposal_id": row.get("proposal_id"), "expert_id": row.get("expert_id"), "case_id": row.get("case_id"),
        "hotspot_record_ids": [x.strip() for x in row.get("hotspot_record_ids", "").split(",") if x.strip()],
        "strategy_description": row.get("strategy_description"),
        "parameter_suggestions": _json_cell(row.get("parameter_suggestions_json", ""), "parameter_suggestions_json"),
        "evidence": _json_cell(row.get("evidence_json", ""), "evidence_json"),
        "mechanism": row.get("mechanism", ""), "target_material_or_process": row.get("target_material_or_process", ""),
        "applicability_conditions": row.get("applicability_conditions", ""),
        "functional_or_boundary_change_note": row.get("functional_or_boundary_change_note", ""),
    })
    temp = run_dir / "excel_submissions_original" / f"validated_independent_{digest[:16]}.json"
    temp.write_text(json.dumps(proposal, ensure_ascii=False, indent=2), encoding="utf-8")
    imported = import_independent_submission(run_dir, temp, allow_late=allow_late, actor="excel_adapter")
    imported.update({"source_sha256": digest, "archived_original": str(_archived)})
    return imported


def import_review_xlsx(run_dir: Path, source: Path) -> dict[str, Any]:
    _archived, digest = _archive_original(run_dir, source, "review")
    state = read_state(run_dir)
    if state.get("workflow_mode") != "system_first" and not state.get("independent_phase_locked"):
        raise FrozenPhaseError("system review import requires a locked independent phase")
    rows = read_flat_xlsx(source)
    if not rows:
        raise ValidationError("system-review workbook contains no review rows")
    task_manifest = run_dir / "system_review_task_manifest.json"
    if not task_manifest.exists():
        raise ValidationError("system review task manifest is missing")
    manifest = json.loads(task_manifest.read_text(encoding="utf-8"))
    validated: list[dict[str, Any]] = []
    seen_review_ids: set[str] = set()
    keys = ("technical_validity", "functional_equivalence", "boundary_consistency", "parameter_credibility", "practical_feasibility")
    allowed = REVIEW_REQUIRED_COLUMNS | {f"{key}_conditions" for key in keys} | {"revision_changes_json"}
    for index, row in enumerate(rows, start=1):
        unknown = sorted(set(row) - allowed)
        missing = sorted(REVIEW_REQUIRED_COLUMNS - set(row))
        if unknown or missing:
            raise ValidationError(f"review XLSX row {index} columns mismatch; unknown={unknown}, missing={missing}")
        if row.get("workbook_marker") not in {"REAL_TASK", "TEST_FIXTURE"}:
            raise ValidationError("workbook_marker must be REAL_TASK or TEST_FIXTURE")
        task = next((item for item in manifest if item.get("task_id") == row.get("task_id")), None)
        if task is None or task.get("expert_id") != row.get("expert_id") or task.get("strategy_id") != row.get("strategy_id"):
            raise ValidationError("task_id/expert_id/strategy_id do not match an exported system review task")
        dimensions = {key: {"rating": row.get(f"{key}_rating"), "reason": row.get(f"{key}_reason", ""), "conditions": row.get(f"{key}_conditions", "")} for key in keys}
        revision_changes = _json_cell(row.get("revision_changes_json", ""), "revision_changes_json")
        if not isinstance(revision_changes, list) or any(not isinstance(item, dict) for item in revision_changes):
            raise ValidationError("revision_changes_json must be a JSON array of change objects")
        review = validate_review({
            "review_id": row.get("review_id"), "expert_id": row.get("expert_id"), "case_id": row.get("case_id"),
            "strategy_id": row.get("strategy_id"), "strategy_version": int(row.get("strategy_version", "0") or 0),
            "dimensions": dimensions, "final_decision": row.get("final_decision"), "final_reason": row.get("final_reason", ""),
            "revision_changes": revision_changes,
        })
        if review["review_id"] in seen_review_ids:
            raise ValidationError(f"duplicate review_id in XLSX: {review['review_id']}")
        seen_review_ids.add(review["review_id"])
        validated.append(review)
    imported = []
    for index, review in enumerate(validated, start=1):
        temp = run_dir / "excel_submissions_original" / f"validated_review_{digest[:16]}_{index}.json"
        temp.write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
        imported.append(import_review(run_dir, temp, actor="excel_adapter"))
    return {"status": "IMPORTED", "review_count": len(imported), "items": imported, "source_sha256": digest, "archived_original": str(_archived)}

"""Simple schema validator for interpreted LCI CSV records."""
from __future__ import annotations

from typing import Any, Dict, List

REQUIRED_COLUMNS = ["record_id", "stage", "flow_name", "flow_type", "direction", "amount", "unit", "process_name", "notes", "source_basis"]
VALID_DIRECTIONS = {"input", "output", "emission", "waste", ""}
VALID_FLOW_TYPES = {"material", "energy", "fuel", "nutrient", "transport", "emission", "product", "co_product", "waste", "chemical", "unknown", ""}


def validate_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    for idx, record in enumerate(records, start=1):
        rid = record.get("record_id") or f"row_{idx}"
        for col in REQUIRED_COLUMNS:
            if col not in record:
                errors.append({"record_id": rid, "field": col, "message": "Missing required column"})
        if not str(record.get("flow_name", "")).strip():
            errors.append({"record_id": rid, "field": "flow_name", "message": "Empty flow_name"})
        try:
            float(str(record.get("amount", "")).replace(",", ""))
        except Exception:
            errors.append({"record_id": rid, "field": "amount", "message": f"Amount is not numeric: {record.get('amount')}"})
        direction = str(record.get("direction", "")).lower().strip()
        if direction not in VALID_DIRECTIONS:
            warnings.append({"record_id": rid, "field": "direction", "message": f"Unusual direction: {direction}"})
        flow_type = str(record.get("flow_type", "")).lower().strip()
        if flow_type not in VALID_FLOW_TYPES:
            warnings.append({"record_id": rid, "field": "flow_type", "message": f"Unusual flow_type: {flow_type}"})
        if "/" in str(record.get("unit", "")) and not str(record.get("source_basis", "")).strip():
            warnings.append({"record_id": rid, "field": "source_basis", "message": "Ratio unit detected but source_basis is empty"})
    return {"errors": errors, "warnings": warnings, "error_count": len(errors), "warning_count": len(warnings)}


def validate_interpreted_records(
    records: List[Dict[str, Any]],
    *,
    functional_unit: str | None = None,
    system_boundary: str | None = None,
    product_name: str | None = None,
) -> Dict[str, Any]:
    """Compatibility wrapper for front-end LCI interpretation reports.

    The current validator is record-level. The optional metadata arguments are
    accepted so callers can keep a stable API while metadata-specific validation
    is added later.
    """
    result = validate_records(records)
    warnings = list(result.get("warnings") or [])
    if not functional_unit:
        warnings.append({"record_id": "__metadata__", "field": "functional_unit", "message": "Functional unit is missing or uncertain"})
    if not system_boundary:
        warnings.append({"record_id": "__metadata__", "field": "system_boundary", "message": "System boundary is missing or uncertain"})
    if not product_name:
        warnings.append({"record_id": "__metadata__", "field": "product_name", "message": "Product name is missing or uncertain"})
    result["warnings"] = warnings
    result["warning_count"] = len(warnings)
    return result

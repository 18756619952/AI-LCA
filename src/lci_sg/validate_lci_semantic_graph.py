#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REQUIRED_TOP_LEVEL = [
    "schema_version",
    "product",
    "goal_and_scope",
    "functional_unit",
    "records",
    "conversion_graph",
    "supply_mode_plan",
    "allocation_plan",
    "mapping_plan",
    "assumptions",
    "review_items",
    "validity",
]


def _err(errors: list[str], msg: str) -> None:
    errors.append(msg)


def validate(data: dict[str, Any]) -> tuple[bool, list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    for key in REQUIRED_TOP_LEVEL:
        if key not in data:
            _err(errors, f"missing_top_level:{key}")
    if data.get("schema_version") != "lci_semantic_graph_v1":
        _err(errors, f"unsupported_schema_version:{data.get('schema_version')}")
    records = data.get("records")
    if not isinstance(records, list) or not records:
        _err(errors, "records_empty_or_not_list")
        records = []
    seen = set()
    for i, r in enumerate(records, start=1):
        if not isinstance(r, dict):
            _err(errors, f"record_{i}_not_object")
            continue
        rid = r.get("record_id")
        if not rid:
            _err(errors, f"record_{i}_missing_record_id")
        elif rid in seen:
            _err(errors, f"duplicate_record_id:{rid}")
        seen.add(rid)
        for key in ["raw", "semantic", "quantity", "supply_mode", "mapping", "audit"]:
            if key not in r or not isinstance(r.get(key), dict):
                _err(errors, f"record_{rid}_missing_section:{key}")
    fu = data.get("functional_unit") if isinstance(data.get("functional_unit"), dict) else {}
    if not (fu.get("resolved") or {}).get("node"):
        _err(errors, "functional_unit.resolved.node_missing")
    cg = data.get("conversion_graph") if isinstance(data.get("conversion_graph"), dict) else {}
    validation = cg.get("validation") if isinstance(cg.get("validation"), dict) else {}
    if validation.get("has_path_to_fu") is False:
        warnings.append("conversion_graph_has_no_path_to_fu")
    if validation.get("unresolved_conversion_gaps") not in (None, 0, "0"):
        warnings.append(f"unresolved_conversion_gaps:{validation.get('unresolved_conversion_gaps')}")
    validity = data.get("validity") if isinstance(data.get("validity"), dict) else {}
    if not validity.get("result_class"):
        warnings.append("validity.result_class_missing")
    return not errors, errors, warnings


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate an LCI Semantic Graph v1 JSON artifact.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-report")
    ap.add_argument("--fail-on-warning", action="store_true")
    args = ap.parse_args()
    p = Path(args.input)
    data = json.loads(p.read_text(encoding="utf-8"))
    ok, errors, warnings = validate(data)
    report = {"valid": ok and not (args.fail_on_warning and warnings), "errors": errors, "warnings": warnings, "input": str(p)}
    if args.output_report:
        out = Path(args.output_report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("LCI-SG validation")
    print("  input:", p)
    print("  valid:", report["valid"])
    print("  errors:", len(errors))
    print("  warnings:", len(warnings))
    for e in errors:
        print("  ERROR:", e)
    for w in warnings:
        print("  WARNING:", w)
    if not report["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

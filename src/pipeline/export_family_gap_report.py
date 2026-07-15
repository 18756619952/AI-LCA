#!/usr/bin/env python3
from __future__ import annotations

"""Export unknown-but-typed ontology gaps for a completed baseline mapping.

The report is intentionally audit-only. It records rows that fell into typed
unknown families, any selected proxy, and optional LCIA contribution metadata.
It never mutates the ontology registry.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from src.mapping.provider_family_contracts import build_provider_family_contract


def load_json(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    return data if isinstance(data, dict) else {}


def save_json(path: str | Path, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def mapping_records(mapping: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("requests", "records", "mapping_records", "items"):
        val = mapping.get(key)
        if isinstance(val, list):
            return [x for x in val if isinstance(x, dict)]
    return []


def bundle_records(bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    structured = bundle.get("structured_lci") if isinstance(bundle.get("structured_lci"), dict) else {}
    records = structured.get("records") if isinstance(structured.get("records"), list) else []
    return {str(r.get("record_id")): r for r in records if isinstance(r, dict) and r.get("record_id")}


def contribution_by_record(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in result.get("flow_contributions") or []:
        if not isinstance(row, dict):
            continue
        md = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        rid = str(md.get("record_id") or row.get("record_id") or "")
        if rid:
            out[rid] = row
    return out


def selected_provider(row: dict[str, Any]) -> dict[str, Any] | None:
    for key in ("selected_candidate", "final_selected_provider", "canonical_provider", "provider"):
        val = row.get(key)
        if isinstance(val, dict) and val:
            return val
    if any(row.get(k) for k in ("provider_name", "provider_reference_product", "provider_unit", "provider_location")):
        return {
            "candidate_name": row.get("provider_name"),
            "reference_product_name": row.get("provider_reference_product"),
            "reference_unit": row.get("provider_unit"),
            "location": row.get("provider_location"),
            "candidate_id": row.get("provider_id") or row.get("mapped_candidate_id"),
        }
    return None


def flow_name(row: dict[str, Any], bundle_row: dict[str, Any] | None = None) -> str:
    for obj in (row, bundle_row or {}):
        for key in ("raw_flow_name", "canonical_flow_name", "flow_name", "name"):
            val = obj.get(key) if isinstance(obj, dict) else None
            if val not in (None, "", [], {}):
                return str(val)
    return ""


def should_suggest_new_family(contract: dict[str, Any], contribution: dict[str, Any] | None) -> bool:
    if not contract.get("unknown_fallback"):
        return False
    pct = contribution.get("contribution_fraction") if isinstance(contribution, dict) else None
    try:
        if pct is not None and float(pct) >= 0.01:
            return True
    except Exception:
        pass
    return contract.get("route_type") == "unknown_review"


def build_report(mapping: dict[str, Any], bundle: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    brecs = bundle_records(bundle)
    contribs = contribution_by_record(result)
    records: list[dict[str, Any]] = []
    typed_counts: dict[str, int] = {}
    for row in mapping_records(mapping):
        rid = str(row.get("record_id") or row.get("row_id") or "")
        bundle_row = brecs.get(rid, {})
        hints = row.get("mapping_contract") if isinstance(row.get("mapping_contract"), dict) else {}
        contract = hints.get("provider_family_contract") if isinstance(hints.get("provider_family_contract"), dict) else None
        if not isinstance(contract, dict):
            contract = row.get("provider_family_contract") if isinstance(row.get("provider_family_contract"), dict) else None
        if not isinstance(contract, dict):
            contract = build_provider_family_contract(bundle_row or row, row if isinstance(row, dict) else {})
        if not contract.get("unknown_fallback"):
            continue

        selected = selected_provider(row)
        contribution = contribs.get(rid)
        secondary = str(contract.get("secondary_family") or "")
        typed_counts[secondary] = typed_counts.get(secondary, 0) + 1
        records.append({
            "record_id": rid,
            "flow_name": flow_name(row, bundle_row),
            "primary_family": contract.get("primary_family"),
            "typed_fallback": secondary,
            "route_type": contract.get("route_type"),
            "unit_dimensions": contract.get("unit_dimensions") or [],
            "proxy_policy": contract.get("proxy_policy"),
            "direct_allowed": contract.get("direct_allowed"),
            "decision": row.get("resolution_decision") or row.get("decision"),
            "review_state": row.get("review_state"),
            "risk_level": (
                row.get("risk_level")
                or (
                    row.get("calculation_policy", {}).get("risk_level")
                    if isinstance(row.get("calculation_policy"), dict)
                    else None
                )
            ),
            "selected_proxy": selected,
            "lcia_contribution": {
                "impact": contribution.get("impact") if isinstance(contribution, dict) else None,
                "impact_unit": result.get("impact_unit"),
                "contribution_fraction": contribution.get("contribution_fraction") if isinstance(contribution, dict) else None,
                "contribution_percent": contribution.get("contribution_percent") if isinstance(contribution, dict) else None,
            },
            "llm_family_proposal": row.get("llm_family_proposal"),
            "suggest_new_secondary_family": should_suggest_new_family(contract, contribution),
            "suggestion_criteria": [
                "repeated_unknown_rows",
                "high_lcia_contribution",
                "existing_family_would_mislead_retrieval",
                "special_unit_compartment_or_supply_logic_needed",
                "canonical_dictionary_needed",
            ],
        })
    return {
        "schema_version": "family_gap_report_v1",
        "purpose": "audit unknown-but-typed LCI rows without mutating ontology registry",
        "unknown_row_count": len(records),
        "typed_fallback_counts": typed_counts,
        "registry_mutation_allowed": False,
        "records": records,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Export unknown-but-typed ontology family gap report.")
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--result", default=None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    report = build_report(load_json(args.mapping), load_json(args.bundle), load_json(args.result))
    save_json(args.output, report)
    print("Family gap report exported")
    print(f"  output: {args.output}")
    print(f"  unknown_row_count: {report.get('unknown_row_count')}")
    print(f"  typed_fallback_counts: {report.get('typed_fallback_counts')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

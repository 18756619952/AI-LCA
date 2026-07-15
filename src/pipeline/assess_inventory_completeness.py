#!/usr/bin/env python3
"""Assess final result validity from lifecycle governance output."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def lower(x: Any) -> str:
    return str(x or "").lower()


def assess(governance: Dict[str, Any], result: Dict[str, Any] | None = None, supply_mode_plan: Dict[str, Any] | None = None) -> Dict[str, Any]:
    records = governance.get("records") or []
    unresolved = [r for r in records if r.get("affects_inventory_completeness") is True and not r.get("can_enter_bw2")]
    proxy = [r for r in records if lower(r.get("calculation_path")) == "proxy_database_mapping"]
    medium_high = [r for r in records if lower(r.get("risk_level")) in {"medium", "high", "very_high", "critical"} and r.get("requires_calculation")]
    imputed = [r for r in records if "imputed" in lower(r.get("calculation_path"))]
    biosphere = [r for r in records if lower(r.get("calculation_path")) == "biosphere_flow_mapping"]
    direct = [r for r in records if lower(r.get("calculation_path")) == "direct_database_mapping"]
    assumption_rows = [r for r in records if r.get("conversion_assumption_required") is True or lower(r.get("result_grade_effect")) == "screening_with_assumption"]

    result_meta = result.get("metadata", {}) if isinstance(result, dict) else {}
    bridge_messages = result_meta.get("bridge_messages") or [] if isinstance(result_meta, dict) else []
    bridge_assumption_count = sum(1 for m in bridge_messages if "requires_review" in str(m).lower() or "assumption" in str(m).lower())

    supply_mode_assumptions = []
    if isinstance(supply_mode_plan, dict):
        supply_mode_assumptions = [r for r in (supply_mode_plan.get("records") or []) if isinstance(r, dict) and r.get("assumption_required")]

    if unresolved:
        result_class = "diagnostic_only_incomplete_inventory"
        can_report_final_lca = False
    elif imputed:
        result_class = "imputed_lca"
        can_report_final_lca = True
    elif assumption_rows or bridge_assumption_count or supply_mode_assumptions:
        result_class = "screening_lca_with_assumption"
        can_report_final_lca = True
    elif proxy or medium_high:
        result_class = "screening_lca_with_proxy"
        can_report_final_lca = True
    else:
        result_class = "verified_lca"
        can_report_final_lca = True

    total_impact = None
    impact_unit = None
    if isinstance(result, dict):
        total_impact = result.get("total_impact") or result.get("score") or result.get("impact")
        impact_unit = result.get("impact_unit") or result.get("unit")

    return {
        "schema_version": "result_validity_provider_finalizer",
        "result_class": result_class,
        "can_report_final_lca": can_report_final_lca,
        "total_impact": total_impact,
        "impact_unit": impact_unit,
        "unresolved_required_count": len(unresolved),
        "unresolved_required_records": unresolved,
        "direct_database_mapping_count": len(direct),
        "proxy_database_mapping_count": len(proxy),
        "biosphere_mapped_count": len(biosphere),
        "imputed_factor_count": len(imputed),
        "imputed_factor_records": imputed,
        "medium_or_higher_risk_count": len(medium_high),
        "conversion_assumption_count": len(assumption_rows) + bridge_assumption_count,
        "conversion_assumption_records": assumption_rows,
        "supply_mode_assumption_count": len(supply_mode_assumptions),
        "supply_mode_assumption_records": supply_mode_assumptions,
        "risk_records": medium_high,
        "interpretation_note": (
            "BW2 execution alone is not treated as proof of final LCA validity. "
            "Required inventory completeness and calculation-path risk are assessed after calculation."
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--governance-report", required=True)
    ap.add_argument("--result", required=False)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--supply-mode-plan", required=False)
    ap.add_argument("--fail-if-not-final", action="store_true")
    args = ap.parse_args()

    governance = load_json(args.governance_report)
    result = load_json(args.result) if args.result and Path(args.result).exists() else None
    supply_mode_plan = load_json(args.supply_mode_plan) if args.supply_mode_plan and Path(args.supply_mode_plan).exists() else None
    out = assess(governance, result, supply_mode_plan)
    dump_json(args.output_json, out)

    print("Result validity assessment complete")
    print(f"  output_json: {args.output_json}")
    print(f"  result_class: {out['result_class']}")
    print(f"  can_report_final_lca: {out['can_report_final_lca']}")
    if out.get("total_impact") is not None:
        print(f"  total_impact: {out.get('total_impact')} {out.get('impact_unit') or ''}".rstrip())
    print(f"  unresolved_required_count: {out['unresolved_required_count']}")
    print(f"  direct_database_mapping_count: {out['direct_database_mapping_count']}")
    print(f"  proxy_database_mapping_count: {out['proxy_database_mapping_count']}")
    print(f"  biosphere_mapped_count: {out['biosphere_mapped_count']}")
    if args.fail_if_not_final and not out["can_report_final_lca"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

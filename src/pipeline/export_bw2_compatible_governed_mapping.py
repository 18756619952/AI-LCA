#!/usr/bin/env python3
"""
Export a BW2-builder-compatible mapping from lifecycle governance output.

Purpose
-------
The lifecycle governance layer (v4) can determine that a required record is
computable (direct/proxy/biosphere), but the legacy BW2 bundle builder still
reads older fields such as decision, resolution_decision, review_state, and
mapped_candidate_id. This adapter reconciles the governed calculation pathway
back into those legacy fields so build_bw2_ready_bundle.py can consume it.

This is not a flow-specific patch. It is a schema adapter between:
  lifecycle governance schema -> legacy BW2 builder mapping schema.

It does not search databases and does not invent providers. It only promotes
records that already have sufficient provider/biosphere evidence according to
lifecycle governance.
"""
from __future__ import annotations

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.pipeline.semantic_contract_spine import contract_excludes_from_provider_mapping, apply_contract_exclusion_to_mapping_record

DIRECT_PATHS = {"direct_database_mapping"}
PROXY_PATHS = {"proxy_database_mapping"}
BIOSPHERE_PATHS = {"biosphere_flow_mapping"}
STRUCTURAL_PATHS = {"structural_excluded"}
IMPUTED_PATHS = {"literature_imputed_factor", "engineering_estimate_factor"}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def mapping_records_container(data: Any) -> Tuple[List[Dict[str, Any]], str]:
    if isinstance(data, dict):
        for key in ("requests", "records", "mapping_records", "items"):
            value = data.get(key)
            if isinstance(value, list):
                return value, key
    if isinstance(data, list):
        return data, "__root_list__"
    return [], ""


def get_record_id(r: Dict[str, Any]) -> str:
    return str(r.get("record_id") or r.get("id") or r.get("row_id") or "")


def first_nonempty(*values: Any) -> Any:
    for v in values:
        if v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        return v
    return None


def nested_get(d: Dict[str, Any], path: Iterable[str]) -> Any:
    cur: Any = d
    for p in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(p)
    return cur


def select_best_candidate(r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    # Prefer explicit selected-like fields first.
    for key in ("selected_candidate", "selected_provider", "mapped_candidate", "provider"):
        obj = r.get(key)
        if isinstance(obj, dict):
            return obj

    # Then use mapped_candidate_id/provider_id to find matching resolution candidate.
    wanted_ids = {
        str(x)
        for x in (
            r.get("mapped_candidate_id"),
            r.get("candidate_id"),
            r.get("provider_id"),
            nested_get(r, ["provider", "activity_id"]),
            nested_get(r, ["provider", "provider_id"]),
        )
        if x
    }
    candidates = r.get("resolution_candidates") or r.get("candidates") or []
    if isinstance(candidates, list):
        for c in candidates:
            if not isinstance(c, dict):
                continue
            ids = {str(x) for x in (c.get("candidate_id"), c.get("provider_id"), c.get("activity_id")) if x}
            if wanted_ids and ids.intersection(wanted_ids):
                return c
        # Otherwise first resolved candidate is the best available evidence.
        for c in candidates:
            if isinstance(c, dict) and str(c.get("provider_resolution_status") or "").lower() == "resolved":
                return c
        if candidates and isinstance(candidates[0], dict):
            return candidates[0]
    return None


def candidate_id(candidate: Optional[Dict[str, Any]], r: Dict[str, Any]) -> Optional[str]:
    if candidate is None:
        return first_nonempty(r.get("mapped_candidate_id"), r.get("candidate_id"), r.get("provider_id"))
    return first_nonempty(
        candidate.get("candidate_id"),
        candidate.get("provider_id"),
        candidate.get("activity_id"),
        r.get("mapped_candidate_id"),
        r.get("candidate_id"),
        r.get("provider_id"),
    )


def inject_provider_fields(r: Dict[str, Any], candidate: Optional[Dict[str, Any]]) -> bool:
    cid = candidate_id(candidate, r)
    if not cid:
        return False

    c = candidate or {}
    r["mapped_candidate_id"] = cid
    r["candidate_id"] = cid
    r["provider_id"] = first_nonempty(c.get("provider_id"), cid)
    r["provider_resolution_status"] = "resolved"

    provider_name = first_nonempty(
        c.get("candidate_name"),
        c.get("provider_name"),
        c.get("activity_name"),
        r.get("provider_name"),
        r.get("mapped_dataset"),
    )
    if provider_name:
        r["provider_name"] = provider_name
        r["mapped_dataset"] = provider_name

    ref_product = first_nonempty(
        c.get("reference_product_name"),
        c.get("reference_product"),
        r.get("reference_product_name"),
    )
    if ref_product:
        r["reference_product_name"] = ref_product

    ref_unit = first_nonempty(c.get("reference_unit"), c.get("unit"), r.get("reference_unit"))
    if ref_unit:
        r["reference_unit"] = ref_unit

    location = first_nonempty(c.get("location"), c.get("provider_location"), r.get("provider_location"))
    if location:
        r["provider_location"] = location
        r["location"] = location

    r["provider"] = {
        "status": "resolved",
        "activity_id": cid,
        "provider_id": r.get("provider_id"),
        "activity_name": provider_name,
        "reference_product": ref_product,
        "unit": ref_unit,
        "location": location,
        "source": "lifecycle_governance_clean_adapter",
    }
    return True


def read_governance_rows(report_json: Optional[Path], report_csv: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}

    if report_json and report_json.exists():
        data = load_json(report_json)
        candidates: List[Any] = []
        if isinstance(data, dict):
            for key in ("records", "items", "governance_records", "rows", "record_reports"):
                if isinstance(data.get(key), list):
                    candidates = data[key]
                    break
            if not candidates and isinstance(data.get("record_results"), list):
                candidates = data["record_results"]
        elif isinstance(data, list):
            candidates = data
        for x in candidates:
            if isinstance(x, dict):
                rid = str(x.get("record_id") or x.get("id") or "")
                if rid:
                    rows[rid] = x

    if report_csv and report_csv.exists():
        with report_csv.open(newline="", encoding="utf-8-sig") as f:
            for x in csv.DictReader(f):
                rid = str(x.get("record_id") or x.get("id") or "")
                if rid:
                    base = rows.get(rid, {})
                    base.update({k: v for k, v in x.items() if v not in (None, "")})
                    rows[rid] = base
    return rows


def truthy(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    return str(v).strip().lower() in {"1", "true", "yes", "y"}


def apply_governance_to_record(r: Dict[str, Any], g: Dict[str, Any]) -> Tuple[str, str]:
    path = str(g.get("calculation_path") or "").strip()
    role = str(g.get("record_role") or "").strip()
    risk = str(g.get("risk_level") or "").strip() or str(r.get("risk_level") or "").strip()
    source_reason = str(g.get("status_reason") or "")

    # Preserve lifecycle fields for audit.
    r.setdefault("lifecycle_governance", {})
    if isinstance(r["lifecycle_governance"], dict):
        r["lifecycle_governance"].update(g)

    # N56_SEMANTIC_CONTRACT_SPINE_BW2_ADAPTER_V1
    # If contract/governance says this is excluded, never inject provider fields.
    if contract_excludes_from_provider_mapping(r) or (str(g.get("can_enter_bw2")).lower() in {"false", "0", "no"} and path not in BIOSPHERE_PATHS):
        if path in STRUCTURAL_PATHS or role in {"product_output", "coproduct_output", "normalization_intermediate", "foreground_connector", "informational_record"} or contract_excludes_from_provider_mapping(r):
            apply_contract_exclusion_to_mapping_record(r, source="bw2_adapter_semantic_contract")
            return "finalized_structural_exclusion_by_contract", source_reason

    if path in DIRECT_PATHS:
        ok = inject_provider_fields(r, select_best_candidate(r))
        if ok:
            r["decision"] = "accept"
            r["resolution_decision"] = "accept"
            r["review_state"] = "direct_accept"
            r["mapping_quality"] = "direct"
            r["risk_level"] = risk if risk and risk != "none" else "low"
            r["needs_attention"] = False
            r["final_status_source"] = "lifecycle_governance_clean_provider_finalizer"
            return "promoted_direct_for_bw2", source_reason
        return "direct_missing_provider_after_governance", source_reason

    if path in PROXY_PATHS:
        ok = inject_provider_fields(r, select_best_candidate(r))
        if ok:
            r["decision"] = "accept"
            r["resolution_decision"] = "accept"
            r["review_state"] = "proxy_review_accept"
            r["mapping_quality"] = first_nonempty(r.get("mapping_quality"), "functional_proxy")
            r["risk_level"] = risk if risk and risk != "none" else "medium"
            r["needs_attention"] = str(r["risk_level"]).lower() in {"medium", "high", "very_high", "critical"}
            r["final_status_source"] = "lifecycle_governance_clean_provider_finalizer"
            return "promoted_proxy_for_bw2", source_reason
        return "proxy_missing_provider_after_governance", source_reason

    if path in BIOSPHERE_PATHS or role == "biosphere_emission":
        r["decision"] = "accept"
        r["resolution_decision"] = "accept"
        r["review_state"] = "biosphere_exchange_candidate"
        r["mapping_quality"] = "biosphere_flow_mapping"
        r["risk_level"] = risk if risk and risk != "none" else "low"
        r["needs_attention"] = False
        r["final_status_source"] = "lifecycle_governance_clean_biosphere_finalizer"
        return "finalized_biosphere_for_bw2", source_reason

    if path in STRUCTURAL_PATHS or role in {"product_output", "coproduct_output", "normalization_intermediate", "foreground_connector", "informational_record"}:
        r["decision"] = "exclude"
        r["resolution_decision"] = "exclude"
        r["review_state"] = "structural_non_input_excluded"
        r["mapping_quality"] = "not_applicable_structural"
        r["risk_level"] = "none"
        r["needs_attention"] = False
        r["final_status_source"] = "lifecycle_governance_clean_structural_finalizer"
        return "finalized_structural_exclusion", source_reason

    if path in IMPUTED_PATHS:
        r["decision"] = "accept"
        r["resolution_decision"] = "accept"
        r["review_state"] = "external_factor_imputed"
        r["mapping_quality"] = "external_factor"
        r["risk_level"] = risk if risk else "very_high"
        r["needs_attention"] = True
        r["final_status_source"] = "lifecycle_governance_clean_imputation_finalizer"
        md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
        md["resolution_decision"] = "accept"
        md["review_state"] = "external_factor_imputed"
        md["mapping_quality"] = "external_factor"
        md["risk_level"] = r["risk_level"]
        md["bw2_inclusion_status"] = "included_external_factor"
        md["bw2_inclusion_reason"] = "source_alignment_external_factor_rule"
        cp = md.get("calculation_policy") if isinstance(md.get("calculation_policy"), dict) else {}
        cp.update({
            "include_in_mapping": False,
            "include_in_calculation": True,
            "calculation_route": path,
            "mapping_quality": "external_factor",
            "risk_level": r["risk_level"],
            "required_human_check": True,
            "policy_source": "lifecycle_governance_clean_imputation_finalizer",
        })
        md["calculation_policy"] = cp
        r["metadata"] = md
        r["calculation_policy"] = cp
        return "finalized_external_factor_not_bw2", source_reason

    return "no_governance_change", source_reason


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping", required=True, type=Path)
    ap.add_argument("--governance-json", required=False, type=Path)
    ap.add_argument("--governance-csv", required=False, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    args = ap.parse_args()

    data = load_json(args.mapping)
    out = deepcopy(data)
    records, container_key = mapping_records_container(out)
    if not records:
        raise RuntimeError(f"No mapping records found in {args.mapping}; top-level type={type(out).__name__}")

    gov = read_governance_rows(args.governance_json, args.governance_csv)
    if not gov:
        raise RuntimeError("No governance records found. Provide --governance-json or --governance-csv from lifecycle governance v4.")

    actions: Dict[str, int] = {}
    details: List[Dict[str, Any]] = []
    for r in records:
        rid = get_record_id(r)
        g = gov.get(rid)
        if not g:
            action, reason = "no_governance_record", ""
        else:
            before = {
                "decision": r.get("decision"),
                "resolution_decision": r.get("resolution_decision"),
                "review_state": r.get("review_state"),
                "mapped_candidate_id": r.get("mapped_candidate_id"),
            }
            action, reason = apply_governance_to_record(r, g)
            after = {
                "decision": r.get("decision"),
                "resolution_decision": r.get("resolution_decision"),
                "review_state": r.get("review_state"),
                "mapped_candidate_id": r.get("mapped_candidate_id"),
            }
            details.append({
                "record_id": rid,
                "flow_name": first_nonempty(r.get("raw_flow_name"), r.get("canonical_flow_name"), r.get("flow_name"), r.get("name")),
                "record_role": g.get("record_role"),
                "calculation_path": g.get("calculation_path"),
                "action": action,
                "reason": reason,
                "before": before,
                "after": after,
            })
        actions[action] = actions.get(action, 0) + 1

    write_json(args.output, out)
    report = {
        "tool": "export_bw2_compatible_governed_mapping_clean",
        "input_mapping": str(args.mapping),
        "governance_json": str(args.governance_json) if args.governance_json else None,
        "governance_csv": str(args.governance_csv) if args.governance_csv else None,
        "output_mapping": str(args.output),
        "records_total": len(records),
        "actions": actions,
        "details": details,
    }
    write_json(args.report, report)

    print("BW2-compatible governed mapping exported")
    print(f"  input_mapping: {args.mapping}")
    print(f"  output_mapping: {args.output}")
    print(f"  report: {args.report}")
    print(f"  records_total: {len(records)}")
    print(f"  actions: {actions}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

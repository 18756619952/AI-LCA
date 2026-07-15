#!/usr/bin/env python3
"""Apply lifecycle governance v4 with canonical provider finalization.

This script is a governance layer. It does not perform new database searches,
and it does not hard-code any row-specific or flow-specific fixes. Its main
addition over earlier governance scripts is final status reconciliation:

    resolved provider evidence + accepting reviewer evidence
    => calculation-ready provider, even if stale top-level decision is escalate.

It writes a governed mapping, a JSON report, a CSV report, and imputation tasks
for required records that still lack a computable pathway.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from src.lifecycle.provider_finalizer import finalize_provider_dict, get_flow_name, get_amount, get_unit
    from src.policies.system_boundary_policy import is_productivity_or_context_parameter
    from src.lci_sg.exclusion_policy import is_lci_sg_excluded, exclusion_reason, exclusion_route
    from src.pipeline.semantic_state_resolver import resolve_record_state  # N59C_GOVERNANCE_IMPORT_CLEANUP_V1
    from src.mapping.mapping_evaluator import evaluate_candidate
except Exception:  # pragma: no cover
    # Allow direct execution when PYTHONPATH is not set but script is in repo tree.
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    from src.lifecycle.provider_finalizer import finalize_provider_dict, get_flow_name, get_amount, get_unit
    from src.policies.system_boundary_policy import is_productivity_or_context_parameter
    from src.lci_sg.exclusion_policy import is_lci_sg_excluded, exclusion_reason, exclusion_route
    from src.pipeline.semantic_state_resolver import resolve_record_state
    from src.mapping.mapping_evaluator import evaluate_candidate


ROLE_TECHNOSPHERE = "technosphere_input"
ROLE_BIOSPHERE = "biosphere_emission"
ROLE_PRODUCT = "product_output"
ROLE_COPRODUCT = "coproduct_output"
ROLE_NORMALIZATION = "normalization_intermediate"
ROLE_FOREGROUND_CONNECTOR = "foreground_connector"
ROLE_INFORMATIONAL = "informational_record"
ROLE_UNKNOWN_REQUIRED = "unknown_required_input"

PATH_DIRECT = "direct_database_mapping"
PATH_PROXY = "proxy_database_mapping"
PATH_BIOSPHERE = "biosphere_flow_mapping"
PATH_STRUCTURAL = "structural_excluded"
PATH_UNRESOLVED = "unresolved_required_inventory"
PATH_IMPUTATION = "literature_imputed_factor"

RISK_NONE = "none"
RISK_LOW = "low"
RISK_MEDIUM = "medium"
RISK_HIGH = "high"
RISK_VERY_HIGH = "very_high"
RISK_CRITICAL = "critical"


try:
    from src.pipeline.semantic_record_contract import (
        load_or_build_contract_for_mapping,
        attach_contract_to_record,
        audit_role_transitions,
    )
except Exception:  # pragma: no cover
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    from src.pipeline.semantic_record_contract import (
        load_or_build_contract_for_mapping,
        attach_contract_to_record,
        audit_role_transitions,
    )



def lower(x: Any) -> str:
    return str(x or "").strip().lower()


def load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def get_records_container(data: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str]:
    for key in ("requests", "records", "mapping_records", "items"):
        v = data.get(key)
        if isinstance(v, list):
            return v, key
    # Some old exports store records in mapping.requests
    if isinstance(data.get("mapping"), dict):
        for key in ("requests", "records"):
            v = data["mapping"].get(key)
            if isinstance(v, list):
                return v, f"mapping.{key}"
    return [], ""


def set_records_container(data: Dict[str, Any], key: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not key:
        data["requests"] = records
    elif key.startswith("mapping."):
        _, sub = key.split(".", 1)
        data.setdefault("mapping", {})[sub] = records
    else:
        data[key] = records
    return data


def get_nested(record: Dict[str, Any], *paths: str) -> Any:
    for path in paths:
        cur: Any = record
        ok = True
        for part in path.split("."):
            if not isinstance(cur, dict) or part not in cur:
                ok = False
                break
            cur = cur[part]
        if ok and cur not in (None, "", [], {}):
            return cur
    return None


def get_record_id(record: Dict[str, Any]) -> str:
    return str(get_nested(record, "record_id", "id", "context_pack.record_id", "input_record.record_id") or "")


def get_stage(record: Dict[str, Any]) -> str:
    return str(get_nested(record, "stage", "context_pack.stage", "input_record.stage", "original_record.stage") or "")


def classify_record_role(record: Dict[str, Any]) -> Tuple[str, str]:
    # N59B_SEMANTIC_TAXONOMY_GOVERNANCE_CLASSIFIER_V1
    state = resolve_record_state(record)
    return str(state.get("record_role") or ROLE_TECHNOSPHERE), str(state.get("role_reason") or "role_from_semantic_state_resolver")


def collect_biosphere_evidence_from_bundle(bw2_bundle: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Collect weak evidence that a record was included as biosphere exchange.

    The bundle schema may vary, so this function recursively searches dicts/lists
    containing record_id plus biosphere/direct-emission cues.
    """
    evidence: Dict[str, Dict[str, Any]] = {}

    def walk(obj: Any, path: str = "") -> None:
        if isinstance(obj, dict):
            rid = obj.get("record_id") or obj.get("source_record_id") or obj.get("id")
            text = " ".join(str(v) for k, v in obj.items() if isinstance(v, (str, int, float)))
            ltext = lower(text + " " + path)
            if rid and any(tok in ltext for tok in ("biosphere", "direct_emission", "direct emission", "emission")):
                evidence[str(rid)] = {"path": path, "evidence": obj}
            for k, v in obj.items():
                walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]")

    walk(bw2_bundle)
    return evidence


def collect_bw2_inclusion_records(bw2_bundle: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    included: Dict[str, Dict[str, Any]] = {}

    def walk(obj: Any, path: str = "") -> None:
        if isinstance(obj, dict):
            rid = obj.get("record_id") or obj.get("source_record_id")
            if rid:
                included.setdefault(str(rid), {"path": path, "evidence": obj})
            for k, v in obj.items():
                walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]")

    walk(bw2_bundle)
    return included


def selected_candidate_for_evaluator(record: Dict[str, Any]) -> Dict[str, Any]:
    selected = record.get("selected_candidate")
    if isinstance(selected, dict) and selected:
        return dict(selected)
    out: Dict[str, Any] = {}
    for dst, keys in {
        "candidate_name": ["provider_name", "canonical_provider_name"],
        "activity_name": ["provider_name", "canonical_provider_name"],
        "reference_product_name": ["provider_reference_product", "reference_product_name", "canonical_reference_product"],
        "reference_unit": ["provider_unit", "reference_unit", "canonical_provider_unit"],
        "location": ["provider_location", "location", "canonical_provider_location"],
        "candidate_id": ["mapped_candidate_id", "candidate_id", "provider_id", "canonical_provider_id"],
    }.items():
        for key in keys:
            if record.get(key):
                out[dst] = record.get(key)
                break
    return out


def governance_mapping_evaluator_audit(record: Dict[str, Any]) -> Dict[str, Any] | None:
    candidate = selected_candidate_for_evaluator(record)
    if not candidate:
        return None
    try:
        return evaluate_candidate(record, candidate)
    except Exception as exc:
        return {
            "ok": False,
            "status": "mapping_evaluator_error",
            "error": str(exc),
            "match_type": "invalid",
            "risk_level": RISK_HIGH,
            "reasons": ["mapping_evaluator_error:" + str(exc)],
        }



try:
    from src.pipeline.category_resolution_policy import apply_category_fallback_to_governance_row
except Exception:  # pragma: no cover
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    from src.pipeline.category_resolution_policy import apply_category_fallback_to_governance_row

def govern_record(record: Dict[str, Any], *, bw2_included: Dict[str, Dict[str, Any]], biosphere_evidence: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    rid = get_record_id(record)
    name = get_flow_name(record)
    stage = get_stage(record)
    # N58_UNIFIED_STATE_RESOLVER_GOVERNANCE_V1
    state = resolve_record_state(record)
    role, role_reason = state.get("record_role"), state.get("role_reason")

    row: Dict[str, Any] = {
        "record_id": rid,
        "flow_name": name,
        "stage": stage,
        "record_role": role,
        "role_reason": role_reason,
        "amount": get_amount(record),
        "unit": get_unit(record),
        "decision": record.get("decision"),
        "review_state": record.get("review_state"),
        "mapping_quality": record.get("mapping_quality"),
        "semantic_category": state.get("semantic_category") or get_nested(record, "semantic_record_contract.semantic_category", "semantic_category", "semantic_class", "flow_class"),
        "semantic_state_status_class": state.get("status_class"),
        "semantic_state_authoritative": bool(state.get("authoritative")),

        
        "semantic_category_source": get_nested(record, "semantic_record_contract.semantic_category_resolution_source"),
        "category_search_aliases": get_nested(record, "semantic_record_contract.category_search_aliases"),
        "category_fallback_policy": get_nested(record, "semantic_record_contract.category_fallback_policy"),
        "legacy_risk_level": record.get("risk_level"),
        "requires_provider": False,
        "requires_calculation": False,
        "calculation_path": PATH_STRUCTURAL,
        "risk_level": RISK_NONE,
        "bw2_action": "exclude_structural",
        "affects_inventory_completeness": False,
        "can_enter_bw2": False,
        "can_enter_hybrid_calculation": False,
        "needs_attention": False,
        "attention_level": "none",
        "status_reason": "structural_or_informational_record_not_required",
        "final_status_source": "lifecycle_governance",
        "provider_status": "not_required",
        "canonical_provider_id": "",
        "canonical_provider_name": "",
        "canonical_reference_product": "",
        "canonical_provider_unit": "",
        "canonical_provider_location": "",
        "bw2_inclusion_status": "not_in_bw2",
        "bw2_inclusion_reason": "not_required_or_not_detected",
    }

    if state.get("status_class") == "biosphere":
        row.update({
            "record_role": ROLE_BIOSPHERE,
            "role_reason": state.get("role_reason"),
            "semantic_category": state.get("semantic_category"),
            "requires_provider": False,
            "requires_calculation": True,
            "affects_inventory_completeness": True,
            "calculation_path": PATH_BIOSPHERE,
            "risk_level": RISK_LOW,
            "bw2_action": "include_biosphere_exchange",
            "can_enter_bw2": True,
            "can_enter_hybrid_calculation": False,
            "needs_attention": False,
            "attention_level": "none",
            "status_reason": state.get("role_reason"),
            "provider_status": "biosphere_resolved",
            "bw2_inclusion_status": "biosphere_candidate_ready_for_builder",
            "bw2_inclusion_reason": "direct_emission_biosphere_exchange",
        })
        return row

    if state.get("status_class") == "structural_excluded":
        row.update({
            "record_role": ROLE_INFORMATIONAL,
            "role_reason": state.get("role_reason"),
            "semantic_category": state.get("semantic_category"),
            "calculation_path": state.get("calculation_path") or PATH_STRUCTURAL,
            "risk_level": RISK_NONE,
            "bw2_action": "exclude_structural",
            "affects_inventory_completeness": False,
            "can_enter_bw2": False,
            "can_enter_hybrid_calculation": False,
            "needs_attention": False,
            "attention_level": "none",
            "status_reason": state.get("role_reason"),
            "provider_status": state.get("provider_status") or "not_required_structural_excluded",
            "bw2_inclusion_status": "excluded_by_semantic_state",
            "bw2_inclusion_reason": state.get("role_reason"),
        })
        return row

    if state.get("status_class") == "external_factor_imputed":
        row.update({
            "record_role": ROLE_TECHNOSPHERE,
            "role_reason": state.get("role_reason"),
            "semantic_category": state.get("semantic_category"),
            "requires_provider": False,
            "requires_calculation": True,
            "affects_inventory_completeness": False,
            "calculation_path": PATH_IMPUTATION,
            "risk_level": state.get("risk_level") or RISK_VERY_HIGH,
            "bw2_action": "include_external_factor_contribution",
            "can_enter_bw2": False,
            "can_enter_hybrid_calculation": True,
            "needs_attention": True,
            "attention_level": "hard",
            "status_reason": "source_alignment_external_factor_available",
            "provider_status": "external_factor_available",
            "bw2_inclusion_status": "external_factor_contribution_ready",
            "bw2_inclusion_reason": "source_alignment_external_factor_rule",
            "final_status_source": "source_alignment_external_factor_contract",
        })
        return row

    if is_lci_sg_excluded(record):
        row.update({
            "record_role": ROLE_INFORMATIONAL,
            "role_reason": "role_from_lci_sg_exclusion_policy_not_external_exchange",
            "calculation_path": exclusion_route(record),
            "risk_level": RISK_NONE,
            "bw2_action": "exclude_lci_sg_internal_or_structural",
            "affects_inventory_completeness": False,
            "can_enter_bw2": False,
            "can_enter_hybrid_calculation": False,
            "needs_attention": False,
            "attention_level": "none",
            "status_reason": exclusion_reason(record),
            "provider_status": "not_required_lci_sg_excluded",
            "bw2_inclusion_status": "excluded_by_lci_sg",
            "bw2_inclusion_reason": exclusion_reason(record),
        })
        return row

    if rid in bw2_included:
        row["bw2_inclusion_status"] = "seen_in_bw2_bundle"
        row["bw2_inclusion_reason"] = bw2_included[rid].get("path", "seen")

    if role in {ROLE_PRODUCT, ROLE_COPRODUCT, ROLE_NORMALIZATION, ROLE_FOREGROUND_CONNECTOR, ROLE_INFORMATIONAL}:
        return row

    if role == ROLE_BIOSPHERE:
        row.update({
            "requires_provider": False,
            "requires_calculation": True,
            "affects_inventory_completeness": True,
            "calculation_path": PATH_BIOSPHERE,
            "risk_level": RISK_LOW,
            "bw2_action": "include_biosphere_exchange",
            "can_enter_bw2": True,
            "can_enter_hybrid_calculation": False,
            "needs_attention": False,
            "attention_level": "none",
            "status_reason": "biosphere_emission_resolved_by_role_and_alias_policy",
            "provider_status": "biosphere_resolved",
            "bw2_inclusion_status": "biosphere_candidate_ready_for_builder",
            "bw2_inclusion_reason": "direct_emission_biosphere_exchange",
        })
        return row

    # Required technosphere or unknown required input.
    row.update({
        "requires_provider": True,
        "requires_calculation": True,
        "affects_inventory_completeness": True,
    })
    finalized = finalize_provider_dict(record)
    provider = finalized.get("provider") or {}
    evaluator_audit = governance_mapping_evaluator_audit(record)
    row.update({
        "calculation_path": finalized.get("calculation_path"),
        "risk_level": finalized.get("risk_level"),
        "can_enter_bw2": bool(finalized.get("can_enter_bw2")),
        "provider_status": finalized.get("provider_status"),
        "status_reason": finalized.get("status_reason"),
        "final_status_source": finalized.get("final_status_source"),
        "canonical_provider_id": provider.get("candidate_id") or provider.get("provider_id") or "",
        "canonical_provider_name": provider.get("activity_name") or "",
        "canonical_reference_product": provider.get("reference_product") or "",
        "canonical_provider_unit": provider.get("unit") or "",
        "canonical_provider_location": provider.get("location") or "",
        "provider_source": provider.get("source") or "",
    })
    if evaluator_audit is not None:
        row["mapping_evaluator_status"] = evaluator_audit.get("status")
        row["mapping_evaluator_audit"] = evaluator_audit
        if row.get("calculation_path") == PATH_DIRECT and not evaluator_audit.get("ok"):
            row.update({
                "calculation_path": PATH_UNRESOLVED,
                "risk_level": RISK_CRITICAL,
                "can_enter_bw2": False,
                "provider_status": "rejected_by_mapping_evaluator",
                "status_reason": "mapping_evaluator_reject:" + str(evaluator_audit.get("status")),
                "final_status_source": "mapping_evaluator_governance_gate",
                "bw2_action": "generate_imputation_task_or_manual_resolution",
                "can_enter_hybrid_calculation": False,
                "needs_attention": True,
                "attention_level": "hard",
                "affects_inventory_completeness": True,
            })
            return row
    if not row["can_enter_bw2"]:
        try:
            row, _category_fallback_applied = apply_category_fallback_to_governance_row(
                row,
                record.get("semantic_record_contract") or {},
            )
            if _category_fallback_applied:
                return row
        except Exception:
            pass

    if row["can_enter_bw2"]:
        row.update({
            "bw2_action": "include_technosphere_exchange",
            "needs_attention": finalized.get("risk_level") in {RISK_MEDIUM, RISK_HIGH, RISK_VERY_HIGH},
            "attention_level": "soft" if finalized.get("risk_level") in {RISK_MEDIUM, RISK_HIGH} else "none",
            "affects_inventory_completeness": False,
        })
        if row["calculation_path"] == PATH_PROXY:
            row["bw2_action"] = "include_technosphere_exchange_with_proxy_risk"
            row["attention_level"] = "soft"
            row["needs_attention"] = True
    else:
        row.update({
            "bw2_action": "generate_imputation_task_or_manual_resolution",
            "can_enter_hybrid_calculation": False,
            "needs_attention": True,
            "attention_level": "hard",
            "affects_inventory_completeness": True,
        })
    return row


def make_imputation_task(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "record_id": row.get("record_id"),
        "flow_name": row.get("flow_name"),
        "stage": row.get("stage"),
        "amount": row.get("amount"),
        "unit": row.get("unit"),
        "record_role": row.get("record_role"),
        "reason": row.get("status_reason"),
        "required_factor_type": "kg CO2e per input unit or compatible LCIA factor",
        "preferred_evidence_sources": [
            "peer-reviewed LCA literature",
            "ecoinvent documentation or compatible LCI databases",
            "GREET or official LCA models where applicable",
            "industry environmental product declarations or technical reports",
        ],
        "minimum_required_evidence_fields": [
            "factor_value",
            "factor_unit",
            "source",
            "system_boundary",
            "geography",
            "year_or_version",
            "uncertainty_range_or_quality_score",
            "applicability_reason",
        ],
        "default_risk_level_after_imputation": "very_high",
    }





# N59D_FINAL_GOVERNANCE_STATE_NORMALIZATION_V1

def _n59d_normalize_final_governance_state(row: Dict[str, Any]) -> Dict[str, Any]:
    """Synchronize semantic_state_status_class with final computability.

    Earlier resolver state describes whether a raw record still needs a provider.
    After provider finalization, a record may become BW2-computable. The final
    governance row must report the final computable state, not the pre-finalizer
    unresolved state.
    """
    path = str(row.get("calculation_path") or "").strip()
    provider_status = str(row.get("provider_status") or "").strip()
    can_enter = bool(row.get("can_enter_bw2"))

    if path == PATH_BIOSPHERE and can_enter and provider_status == "biosphere_resolved":
        row["semantic_state_status_class"] = "biosphere"
        row["semantic_state_final_normalization"] = "n59d_biosphere_final_state"
        row["semantic_state_authoritative"] = True
        return row

    if path == PATH_DIRECT and can_enter and provider_status in {"resolved", "biosphere_resolved"}:
        row["semantic_state_status_class"] = "provider_resolved"
        row["semantic_state_final_normalization"] = "n59d_direct_provider_final_state"
        row["semantic_state_authoritative"] = False
        return row

    if path == PATH_PROXY and can_enter and provider_status in {"resolved_proxy", "resolved"}:
        row["semantic_state_status_class"] = "provider_resolved"
        row["semantic_state_final_normalization"] = "n59d_proxy_provider_final_state"
        row["semantic_state_authoritative"] = False
        return row

    if row.get("affects_inventory_completeness") is True and not can_enter:
        row["semantic_state_status_class"] = "unresolved_required"
        row["semantic_state_final_normalization"] = "n59d_unresolved_required_final_state"
        return row

    if path == PATH_STRUCTURAL:
        row["semantic_state_status_class"] = row.get("semantic_state_status_class") or "structural_excluded"
        row["semantic_state_final_normalization"] = "n59d_structural_final_state"
        return row

    return row


def result_class_from_rows(rows: List[Dict[str, Any]]) -> Tuple[str, bool]:
    # N56J2_GOVERNANCE_RISK_NORMALIZATION_POST_ROWS_V1
    rows = [_n56j2_normalize_final_risk(r) for r in rows]

    unresolved = [r for r in rows if r.get("affects_inventory_completeness") is True and not r.get("can_enter_bw2")]
    if unresolved:
        return "diagnostic_only_incomplete_inventory", False
    risks = {lower(r.get("risk_level")) for r in rows if r.get("requires_calculation") is True}
    paths = {lower(r.get("calculation_path")) for r in rows}
    assumption_rows = [r for r in rows if lower(r.get("result_grade_effect")) == "screening_with_assumption" or r.get("conversion_assumption_required") is True]
    if PATH_IMPUTATION in paths:
        return "imputed_lca", True
    if assumption_rows:
        return "screening_lca_with_assumption", True
    if PATH_PROXY in paths or RISK_HIGH in risks or RISK_MEDIUM in risks:
        return "screening_lca_with_proxy", True
    return "verified_lca", True


def write_csv(path: str | Path, rows: List[Dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def apply_governance_to_mapping(mapping_data: Dict[str, Any], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    data = deepcopy(mapping_data)
    records, key = get_records_container(data)
    by_id = {r.get("record_id"): r for r in rows}
    out_records: List[Dict[str, Any]] = []
    for rec in records:
        rec2 = deepcopy(rec)
        rid = get_record_id(rec2)
        gov = by_id.get(rid)
        if gov:
            rec2["lifecycle_governance"] = gov
            # Add canonical provider fields without deleting legacy fields.
            if gov.get("canonical_provider_id"):
                rec2.setdefault("canonical_provider", {})
                rec2["canonical_provider"].update({
                    "status": gov.get("provider_status"),
                    "candidate_id": gov.get("canonical_provider_id"),
                    "activity_name": gov.get("canonical_provider_name"),
                    "reference_product": gov.get("canonical_reference_product"),
                    "unit": gov.get("canonical_provider_unit"),
                    "location": gov.get("canonical_provider_location"),
                    "source": gov.get("provider_source"),
                })
                # Backward-compatible mirrors for BW2 builders that still expect legacy fields.
                rec2.setdefault("mapped_candidate_id", gov.get("canonical_provider_id"))
                rec2.setdefault("provider_id", gov.get("canonical_provider_id"))
                if gov.get("canonical_provider_name"):
                    rec2.setdefault("provider_name", gov.get("canonical_provider_name"))
                if gov.get("canonical_reference_product"):
                    rec2.setdefault("reference_product_name", gov.get("canonical_reference_product"))
                if gov.get("canonical_provider_unit"):
                    rec2.setdefault("reference_unit", gov.get("canonical_provider_unit"))
                if gov.get("canonical_provider_location"):
                    rec2.setdefault("provider_location", gov.get("canonical_provider_location"))
            if gov.get("calculation_path") == PATH_IMPUTATION:
                rec2["decision"] = "accept"
                rec2["resolution_decision"] = "accept"
                rec2["review_state"] = "external_factor_imputed"
                rec2["mapping_quality"] = "source_alignment_external_factor"
                rec2["risk_level"] = gov.get("risk_level") or RISK_VERY_HIGH
                rec2["provider_resolution_status"] = "external_factor_available"
                md = rec2.get("metadata") if isinstance(rec2.get("metadata"), dict) else {}
                md["resolution_decision"] = "accept"
                md["review_state"] = "external_factor_imputed"
                md["mapping_quality"] = "source_alignment_external_factor"
                md["risk_level"] = rec2["risk_level"]
                md["bw2_inclusion_status"] = "included_external_factor"
                md["bw2_inclusion_reason"] = "source_alignment_external_factor_rule"
                cp = md.get("calculation_policy") if isinstance(md.get("calculation_policy"), dict) else {}
                cp.update({
                    "include_in_mapping": False,
                    "include_in_calculation": True,
                    "calculation_route": PATH_IMPUTATION,
                    "mapping_quality": "source_alignment_external_factor",
                    "risk_level": rec2["risk_level"],
                    "required_human_check": True,
                    "policy_source": "source_alignment_external_factor_contract",
                })
                md["calculation_policy"] = cp
                rec2["calculation_policy"] = cp
                rec2["metadata"] = md
        out_records.append(rec2)
    return set_records_container(data, key, out_records)



# N56H_GOVERNANCE_BUNDLE_CONTRACT_TRANSFER_V1

def _n56h_iter_bundle_records(bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(bundle, dict):
        return []
    structured = bundle.get("structured_lci")
    if isinstance(structured, dict) and isinstance(structured.get("records"), list):
        return [r for r in structured["records"] if isinstance(r, dict)]
    if isinstance(bundle.get("records"), list):
        return [r for r in bundle["records"] if isinstance(r, dict)]
    return []


def _n56h_load_bundle_contracts(bundle_path: str | None) -> Dict[str, Dict[str, Any]]:
    if not bundle_path:
        return {}
    p = Path(bundle_path)
    if not p.exists():
        return {}

    bundle = load_json(p)
    out: Dict[str, Dict[str, Any]] = {}

    for r in _n56h_iter_bundle_records(bundle):
        rid = str(r.get("record_id") or r.get("row_id") or "").strip()
        if not rid:
            continue

        c = r.get("semantic_contract")
        if not isinstance(c, dict):
            md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
            c = md.get("semantic_contract") if isinstance(md.get("semantic_contract"), dict) else {}

        if isinstance(c, dict) and c:
            out[rid] = dict(c)

    return out


def _n56h_apply_bundle_contract(record: Dict[str, Any], contracts: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    rid = str(record.get("record_id") or record.get("row_id") or "").strip()
    c = contracts.get(rid)
    if not isinstance(c, dict) or not c:
        return record

    record["semantic_contract"] = dict(c)
    record["record_role"] = c.get("record_role")
    record["semantic_class"] = c.get("semantic_class")
    record["mapping_eligible"] = c.get("mapping_eligible")
    record["requires_provider"] = c.get("requires_provider")
    record["requires_calculation"] = c.get("requires_calculation")

    md = record.get("metadata")
    if not isinstance(md, dict):
        md = {}
    md["semantic_contract"] = dict(c)
    record["metadata"] = md

    if c.get("biosphere_route") is not True and (
        c.get("mapping_eligible") is False
        or c.get("requires_provider") is False
        or c.get("provider_allowed") is False
    ):
        policy = record.get("calculation_policy")
        if not isinstance(policy, dict):
            policy = {}
        policy.update({
            "include_in_mapping": False,
            "include_in_calculation": bool(c.get("requires_calculation")),
            "calculation_route": c.get("calculation_route") or "semantic_contract_excluded",
            "mapping_quality": "not_external_exchange_by_bundle_semantic_contract",
            "risk_level": None,
            "required_human_check": False,
            "policy_source": "bundle_semantic_contract_n56h_governance",
            "veto_reason": c.get("exclusion_reason") or "bundle_semantic_contract_excluded_non_external_exchange",
        })
        record["calculation_policy"] = policy

    return record





# N56J2_GOVERNANCE_RISK_NORMALIZATION_POST_ROWS_V1

def _n56j2_normalize_final_risk(row):
    """Normalize risk after final provider/calc path is known.

    Critical risk is only for non-computable unresolved inventory.
    Computable direct mappings should not remain critical because stale
    manual-review/provider-family fields were present earlier.
    """
    path = str(row.get("calculation_path") or "").strip()
    provider_status = str(row.get("provider_status") or "").strip()
    semantic_category = str(row.get("semantic_category") or row.get("semantic_class") or "").strip()
    mapping_quality = str(row.get("mapping_quality") or "").strip()
    can_enter = bool(row.get("can_enter_bw2"))

    if not can_enter:
        return row

    def set_risk(level, human_check, reason):
        row["risk_level"] = level
        row["requires_human_check"] = bool(human_check)
        row["required_human_check"] = bool(human_check)
        row["risk_normalization_reason"] = reason
        return row

    if path == "biosphere_flow_mapping" and provider_status == "biosphere_resolved":
        return set_risk("low", False, "n56j2_biosphere_mapping_low_risk")

    if path == "direct_database_mapping" and provider_status in {"resolved", "biosphere_resolved"}:
        return set_risk("low", False, "n56j2_direct_computable_mapping_low_risk")

    if path == "proxy_database_mapping":
        if semantic_category == "infrastructure_or_capital_equipment":
            return set_risk("medium", True, "n56j2_infrastructure_proxy_medium_risk")
        return set_risk("high", True, "n56j2_proxy_mapping_high_risk")

    if "direct" in mapping_quality and provider_status == "resolved":
        return set_risk("low", False, "n56j2_direct_quality_low_risk")

    return row



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--bundle", required=False, help="Currently optional; reserved for future role evidence.")
    ap.add_argument("--bw2-bundle", required=False, help="Optional supporting evidence; the clean pipeline does not need a previous BW2 run to resolve biosphere emission roles.")
    ap.add_argument("--output-mapping", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--imputation-tasks", required=True)
    ap.add_argument("--fail-on-unresolved", action="store_true")
    args = ap.parse_args()

    mapping = load_json(args.mapping)
    records, key = get_records_container(mapping)
    if not records:
        raise RuntimeError(f"No mapping records found in {args.mapping}; top-level keys={list(mapping.keys())}")

    bundle_contracts_n56h = _n56h_load_bundle_contracts(args.bundle)
    if bundle_contracts_n56h:
        records = [_n56h_apply_bundle_contract(r, bundle_contracts_n56h) for r in records]
        mapping = set_records_container(mapping, key, records)

    semantic_contract_by_id, semantic_contract_path, semantic_contract_meta = load_or_build_contract_for_mapping(
        args.mapping,
        mapping_records=records,
    )
    if semantic_contract_by_id:
        records = [attach_contract_to_record(r, semantic_contract_by_id) for r in records]
        if bundle_contracts_n56h:
            records = [_n56h_apply_bundle_contract(r, bundle_contracts_n56h) for r in records]
        mapping = set_records_container(mapping, key, records)

    bw2_bundle = load_json(args.bw2_bundle) if args.bw2_bundle and Path(args.bw2_bundle).exists() else {}
    bw2_included = collect_bw2_inclusion_records(bw2_bundle)
    biosphere_evidence = collect_biosphere_evidence_from_bundle(bw2_bundle)

    rows = [govern_record(r, bw2_included=bw2_included, biosphere_evidence=biosphere_evidence) for r in records]
    # N59D_FINAL_GOVERNANCE_STATE_NORMALIZATION_V1
    rows = [_n59d_normalize_final_governance_state(r) for r in rows]

    role_drift_errors = audit_role_transitions(
        contract_by_id=semantic_contract_by_id if "semantic_contract_by_id" in locals() else {},
        governance_rows=rows,
    )
    # N58: resolver-authoritative biosphere/structural states are now the canonical state.
    _rows_by_id = {str(r.get("record_id")): r for r in rows}
    role_drift_errors = [
        e for e in role_drift_errors
        if not _rows_by_id.get(str(e.get("record_id")), {}).get("semantic_state_authoritative")
    ]
    unresolved = [r for r in rows if r.get("affects_inventory_completeness") is True and not r.get("can_enter_bw2")]
    imputation_tasks = [make_imputation_task(r) for r in unresolved]
    result_class, can_final = result_class_from_rows(rows)

    governed_mapping = apply_governance_to_mapping(mapping, rows)
    dump_json(args.output_mapping, governed_mapping)
    write_csv(args.output_csv, rows)
    report = {
        "schema_version": "lifecycle_governance",
        "mapping_path": args.mapping,
        "semantic_record_contract_path": semantic_contract_path if "semantic_contract_path" in locals() else "",
        "semantic_record_contract_count": len(semantic_contract_by_id) if "semantic_contract_by_id" in locals() else 0,
        "semantic_record_contract_role_counts": semantic_contract_meta.get("role_counts", {}) if "semantic_contract_meta" in locals() else {},
        "bundle_semantic_contract_transfer": "N56H_GOVERNANCE_BUNDLE_CONTRACT_TRANSFER_V1",
        "bundle_semantic_contract_count": len(bundle_contracts_n56h) if "bundle_contracts_n56h" in locals() else 0,
        "semantic_role_drift_error_count": len(role_drift_errors) if "role_drift_errors" in locals() else 0,
        "semantic_role_drift_errors": role_drift_errors if "role_drift_errors" in locals() else [],
        "bw2_bundle_path": args.bw2_bundle,
        "records_total": len(rows),
        "result_class": result_class,
        "can_be_used_as_final_lca": can_final,
        "unresolved_required_count": len(unresolved),
        "biosphere_mapped_count": sum(1 for r in rows if r.get("calculation_path") == PATH_BIOSPHERE and r.get("can_enter_bw2")),
        "direct_database_mapping_count": sum(1 for r in rows if r.get("calculation_path") == PATH_DIRECT),
        "proxy_database_mapping_count": sum(1 for r in rows if r.get("calculation_path") == PATH_PROXY),
        "category_fallback_completion_count": sum(1 for r in rows if r.get("category_fallback_applied") is True),
        "structural_excluded_count": sum(1 for r in rows if r.get("calculation_path") == PATH_STRUCTURAL),
        "unresolved_required_records": unresolved,
        "records": rows,
    }
    dump_json(args.output_json, report)
    dump_json(args.imputation_tasks, {"tasks": imputation_tasks, "task_count": len(imputation_tasks)})

    print("Lifecycle governance complete")
    print(f"  mapping_records: {len(records)}")
    print(f"  governed_mapping: {args.output_mapping}")
    print(f"  report_json: {args.output_json}")
    print(f"  report_csv: {args.output_csv}")
    print(f"  imputation_tasks: {args.imputation_tasks}")
    print(f"  result_class: {result_class}")
    print(f"  can_be_used_as_final_lca: {can_final}")
    print(f"  unresolved_required_count: {len(unresolved)}")
    print(f"  biosphere_mapped_count: {report['biosphere_mapped_count']}")
    print(f"  direct_database_mapping_count: {report['direct_database_mapping_count']}")
    print(f"  proxy_database_mapping_count: {report['proxy_database_mapping_count']}")
    if unresolved:
        print("\nUnresolved required records:")
        for r in unresolved:
            print(f"  - {r.get('record_id')} | {r.get('flow_name')} | {r.get('record_role')} | {r.get('status_reason')}")
    if role_drift_errors:
        print("\nSemantic role drift errors:")
        for e in role_drift_errors:
            print(
                f"  - {e.get('record_id')} | {e.get('flow_name')} | "
                f"{e.get('upstream_role')} -> {e.get('downstream_role')}"
            )
    return 2 if args.fail_on_unresolved and (unresolved or role_drift_errors) else 0


if __name__ == "__main__":
    raise SystemExit(main())

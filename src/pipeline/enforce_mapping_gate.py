#!/usr/bin/env python3
from __future__ import annotations

"""
Enforce final mapping gate and normalize direct/proxy/risk labels.

Purpose
-------
This script makes the mapping audit internally consistent before the BW2 bundle
is built. It does not search ecoinvent and does not calculate LCIA.

Policy
------
1. A final non-accept gate cannot become direct_accept.
2. proxy_accept / functional_proxy / broad_proxy cannot become mapping_quality=direct.
3. low/none confidence or required_human_check means needs_attention=True.
4. accept records without a selected provider are escalated, except direct
   biosphere exchanges already handled by the biosphere mapper.
5. Older reviewer packets that were produced before a selected candidate existed
   are preserved as historical audit metadata, but are not allowed to override a
   newer candidate selector result.

This fixes the common inconsistency:
    old llm_reviewer_result = reject because "No selected candidate..."
    later llm_candidate_selector_result = accept/proxy_accept with selected candidate
    final record = accept
The old reviewer remains visible, but final_gate.source becomes candidate_selector.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any

from src.lci_sg.exclusion_policy import apply_lci_sg_exclusion, is_lci_sg_excluded
from src.pipeline.semantic_contract_spine import apply_contract_exclusion_to_mapping_record, contract_excludes_from_provider_mapping
from src.pipeline.semantic_state_resolver import resolve_record_state, apply_state_to_mapping_record
from src.core.semantic_taxonomy import classify_record as classify_taxonomy_record  # N59B_SEMANTIC_TAXONOMY_GATE_SPECIALIZED_CLASS_V1
from src.core.unit_registry import unit_dimension  # N59C_REMOVE_ACTIVE_LEGACY_RULE_DRIFT_V1
from src.mapping.mapping_evaluator import evaluate_candidate
from src.mapping.lci_ontology_registry import ROUTE_BIOSPHERE_FLOW, ROUTE_UNKNOWN_REVIEW

RISK_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
PROXY_MATCH_TYPES = {"proxy", "functional_proxy", "broad_proxy", "generic_proxy"}
DIRECT_MATCH_TYPES = {"direct", "synonym", "exact", "close_synonym"}
REVIEWER_HARD_BLOCK_DECISIONS = {"reject", "invalid", "no_match", "non_accept"}


def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def s(x: Any) -> str:
    return str(x or "").strip()


def n(x: Any) -> str:
    return s(x).lower()


def risk_max(*values: Any) -> str | None:
    best = "none"
    for v in values:
        vv = n(v)
        if vv in RISK_ORDER and RISK_ORDER[vv] > RISK_ORDER[best]:
            best = vv
    return None if best == "none" else best


def cp(req: dict[str, Any]) -> dict[str, Any]:
    val = req.get("calculation_policy")
    if not isinstance(val, dict):
        val = {}
        req["calculation_policy"] = val
    return val


def selected(req: dict[str, Any]) -> dict[str, Any] | None:
    val = req.get("selected_candidate")
    return val if isinstance(val, dict) and val else None


def evaluator_audit(req: dict[str, Any]) -> dict[str, Any] | None:
    cand = selected(req)
    if not cand:
        return None
    try:
        return evaluate_candidate(req, cand)
    except Exception as exc:
        return {
            "ok": False,
            "status": "mapping_evaluator_error",
            "error": str(exc),
            "match_type": "invalid",
            "risk_level": "high",
            "reasons": ["mapping_evaluator_error:" + str(exc)],
        }


def ontology_policy_from_record(req: dict[str, Any], audit: dict[str, Any] | None = None) -> dict[str, Any]:
    if isinstance(audit, dict) and isinstance(audit.get("ontology_policy"), dict):
        return dict(audit.get("ontology_policy") or {})
    mc = req.get("mapping_contract")
    contract = mc.get("provider_family_contract") if isinstance(mc, dict) else None
    if isinstance(contract, dict):
        return {
            "route_type": contract.get("route_type"),
            "primary_family": contract.get("primary_family"),
            "secondary_family": contract.get("secondary_family"),
            "direct_allowed": bool(contract.get("direct_allowed", True)),
            "proxy_policy": contract.get("proxy_policy"),
            "unknown_fallback": bool(contract.get("unknown_fallback")),
            "aggregate_flow": bool(contract.get("aggregate_flow")),
            "aggregate_proxy_policy": contract.get("aggregate_proxy_policy"),
            "aggregate_flow_audit": contract.get("aggregate_flow_audit"),
            "family_gap_audit": contract.get("family_gap_audit"),
        }
    rm = req.get("retrieval_metadata")
    profile = rm.get("ontology_profile") if isinstance(rm, dict) else None
    if isinstance(profile, dict):
        return {
            "route_type": profile.get("route_type"),
            "primary_family": profile.get("primary_family"),
            "secondary_family": profile.get("secondary_family"),
            "direct_allowed": bool(profile.get("direct_allowed", True)),
            "proxy_policy": profile.get("proxy_policy"),
            "unknown_fallback": bool(profile.get("unknown_fallback")),
            "aggregate_flow": bool(profile.get("aggregate_flow")),
            "aggregate_proxy_policy": profile.get("aggregate_proxy_policy"),
            "aggregate_flow_audit": profile.get("aggregate_flow_audit"),
        }
    return {}


def ontology_review_required_policy(ontology: dict[str, Any]) -> tuple[bool, str | None, str | None]:
    if not isinstance(ontology, dict) or not ontology:
        return False, None, None
    route_type = n(ontology.get("route_type"))
    if route_type == ROUTE_UNKNOWN_REVIEW or ontology.get("unknown_fallback"):
        return True, "high", "unknown_but_typed_family_requires_review"
    if ontology.get("aggregate_flow"):
        return True, "high", "aggregate_flow_requires_reviewed_proxy"
    if ontology.get("direct_allowed") is False:
        return True, "medium", "ontology_direct_not_allowed"
    return False, None, None


def is_biosphere_accept(req: dict[str, Any]) -> bool:
    c = req.get("calculation_policy") if isinstance(req.get("calculation_policy"), dict) else {}
    state = n(req.get("review_state"))
    route = n(c.get("calculation_route"))
    quality = n(c.get("mapping_quality"))
    ftype = n(req.get("flow_type"))
    direction = n(req.get("direction"))
    mc = req.get("mapping_contract")
    contract = mc.get("provider_family_contract") if isinstance(mc, dict) else None
    if isinstance(contract, dict) and contract.get("route_type") == ROUTE_BIOSPHERE_FLOW:
        return True
    return (
        "biosphere" in state
        or "biosphere" in route
        or "biosphere" in quality
        or (("biosphere" in ftype or "emission" in ftype or "emission" in direction) and route == "brightway2_biosphere_exchange")
    )


def stale_preselection_reviewer(req: dict[str, Any]) -> bool:
    reviewer = req.get("llm_reviewer_result")
    selector = req.get("llm_candidate_selector_result")
    if not isinstance(reviewer, dict) or not isinstance(selector, dict):
        return False
    rationale = n(reviewer.get("rationale"))
    return bool(selected(req)) and (
        "no selected candidate" in rationale
        or "selected candidate was available" in rationale
        or "selected candidate was not available" in rationale
    )


def _candidate_identity_text(candidate: dict[str, Any] | None) -> str:
    if not isinstance(candidate, dict) or not candidate:
        return ""
    parts = []
    for key in (
        "candidate_id",
        "provider_id",
        "activity_id",
        "candidate_name",
        "activity_name",
        "provider_name",
        "reference_product_name",
        "reference_product",
        "provider_reference_product",
    ):
        if candidate.get(key) not in (None, "", [], {}):
            parts.append(str(candidate.get(key)))
    return " | ".join(n(x) for x in parts if x)


def reviewer_current_candidate_mismatch(req: dict[str, Any]) -> bool:
    """Detect reviewer packets attached to a previous selected candidate.

    This is deliberately conservative. A reviewer reject still blocks the row
    unless the packet itself names a different candidate id/name than the
    current selected candidate.
    """
    reviewer = req.get("llm_reviewer_result")
    cand = selected(req)
    if not isinstance(reviewer, dict) or not reviewer or not cand:
        return False

    current_ids = {
        n(cand.get(key))
        for key in ("candidate_id", "provider_id", "activity_id")
        if n(cand.get(key))
    }
    reviewer_ids = {
        n(reviewer.get(key))
        for key in ("candidate_id", "provider_id", "activity_id", "selected_candidate_id")
        if n(reviewer.get(key))
    }
    if current_ids and reviewer_ids and current_ids.isdisjoint(reviewer_ids):
        return True

    reviewer_text = n(json.dumps(reviewer, ensure_ascii=False))
    current_text = _candidate_identity_text(cand)
    quoted = [
        m.group(1).strip().lower()
        for m in re.finditer(r"selected candidate\s+['\"]([^'\"]+)['\"]", reviewer_text)
        if m.group(1).strip()
    ]
    if quoted:
        current_names = [
            n(cand.get(key))
            for key in (
                "candidate_name",
                "activity_name",
                "provider_name",
                "reference_product_name",
                "reference_product",
                "provider_reference_product",
            )
            if n(cand.get(key))
        ]
        for old_name in quoted:
            if old_name and not any(old_name in cur or cur in old_name for cur in current_names):
                return True

    return bool(current_text and "selected candidate" in reviewer_text and current_text not in reviewer_text and quoted)


def reviewer_hard_blocks(req: dict[str, Any]) -> bool:
    reviewer = req.get("llm_reviewer_result")
    if not isinstance(reviewer, dict) or not reviewer or stale_preselection_reviewer(req):
        return False
    if repaired_direct_selector_resolves_reviewer_block(req):
        return False
    decision = n(reviewer.get("decision"))
    match_type = n(reviewer.get("match_type"))
    return decision in REVIEWER_HARD_BLOCK_DECISIONS or match_type == "invalid"


def repaired_direct_selector_resolves_reviewer_block(req: dict[str, Any]) -> bool:
    selector = req.get("llm_candidate_selector_result")
    if not isinstance(selector, dict) or not selector:
        return False
    has_repair_trace = isinstance(selector.get("query_repair_audit"), dict)
    has_changed_candidate_trace = reviewer_current_candidate_mismatch(req)
    reviewer = req.get("llm_reviewer_result") if isinstance(req.get("llm_reviewer_result"), dict) else {}
    reviewer_text = n(json.dumps(reviewer, ensure_ascii=False))
    audit = evaluator_audit(req)
    evaluator_resolves_policy_conflict = (
        "forbidden" in reviewer_text
        and isinstance(audit, dict)
        and audit.get("ok")
        and isinstance(audit.get("candidate_constraint_audit"), dict)
        and audit.get("candidate_constraint_audit", {}).get("ok") is True
    )
    if not has_repair_trace and not has_changed_candidate_trace and not evaluator_resolves_policy_conflict:
        return False
    selector_decision = n(selector.get("decision"))
    if selector_decision not in {"accept", "proxy_accept"}:
        return False
    if not isinstance(audit, dict) or not audit.get("ok"):
        return False
    if has_changed_candidate_trace:
        return True
    if selector_decision != "accept":
        return False
    return n(audit.get("match_type")) in DIRECT_MATCH_TYPES


def latest_gate(req: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str]:
    selector = req.get("llm_candidate_selector_result")
    reviewer = req.get("llm_reviewer_result")

    if reviewer_hard_blocks(req) and not repaired_direct_selector_resolves_reviewer_block(req):
        return "structured_reviewer", reviewer if isinstance(reviewer, dict) else None, "reviewer_hard_block_preserved"

    if selected(req) and n(req.get("provider_family_contract_status")) in {
        "compatible_selected_provider",
        "compatible_candidate_selected",
    }:
        audit = evaluator_audit(req)
        if isinstance(audit, dict) and audit.get("ok"):
            return "provider_family_contract", {
                "decision": "accept",
                "match_type": audit.get("match_type") or "direct",
                "risk_level": audit.get("risk_level") or req.get("risk_level") or "low",
                "required_human_check": bool(audit.get("required_human_check")),
                "mapping_evaluator_status": audit.get("status"),
            }, "provider_family_contract_valid_candidate_after_selector_non_accept"

    if isinstance(selector, dict) and selector:
        selector_decision = n(selector.get("decision"))
        selector_has_candidate = bool(selected(req))
        if selector_has_candidate and selector_decision in {"accept", "proxy_accept"}:
            audit = evaluator_audit(req)
            if audit is None or audit.get("ok"):
                return "candidate_selector", selector, "selector_accept_with_selected_candidate"

    if isinstance(reviewer, dict) and reviewer and not stale_preselection_reviewer(req) and not repaired_direct_selector_resolves_reviewer_block(req):
        reviewer_decision = n(reviewer.get("decision"))
        if reviewer_decision in {"reject", "escalate", "invalid", "non_accept", "no_match"}:
            return "structured_reviewer", reviewer, "reviewer_non_accept_preserved"

    if isinstance(selector, dict) and selector:
        return "candidate_selector", selector, "latest_selector_result"

    if isinstance(reviewer, dict) and reviewer and not stale_preselection_reviewer(req) and not repaired_direct_selector_resolves_reviewer_block(req):
        return "structured_reviewer", reviewer, "latest_reviewer_result"

    return "existing_record", None, "no_final_gate_packet"


def provider_text(req: dict[str, Any]) -> str:
    c = selected(req) or {}
    parts = [
        req.get("raw_flow_name"),
        req.get("canonical_flow_name"),
        req.get("flow_name"),
        req.get("stage"),
        c.get("candidate_name"),
        c.get("provider_name"),
        c.get("reference_product_name"),
        c.get("provider_reference_product"),
    ]
    return " ".join(n(x) for x in parts if x is not None)


def category_proxy_required(req: dict[str, Any]) -> tuple[bool, str | None, str | None]:
    text = provider_text(req)
    flow = " ".join(n(req.get(k)) for k in ("raw_flow_name", "canonical_flow_name", "flow_name"))
    stage = n(req.get("stage"))

    if any(t in flow for t in ("yeast", "amylase", "enzyme")):
        return True, "functional_proxy", "bio_or_enzyme_input_requires_proxy_label"

    if "calcium carbonate" in flow and "soil ph raising agent" in text and any(t in stage + " " + text for t in ("farm", "agricultur", "soil", "liming", "ph raising")):
        return True, "functional_proxy", "agricultural_liming_material_contextual_proxy"

    if "freight" in flow and ("unspecified" in text or "market group" in text):
        return True, "functional_proxy", "generic_freight_market_proxy"

    if "electricity" in flow and any(v in text for v in ("medium voltage", "high voltage", "low voltage")):
        # Voltage-level grid markets are often acceptable contextual matches;
        # keep direct only when the selector/reviewer called it direct with high confidence.
        return False, None, None

    return False, None, None


def mark_escalate(req: dict[str, Any], reason: str, gate_source: str, gate: dict[str, Any] | None) -> None:
    req["resolution_decision"] = "escalate"
    req["decision"] = "escalate"
    req["review_state"] = "manual_review_queue"
    req["mapping_path"] = f"final_mapping_gate:{reason}"
    req["needs_attention"] = True
    req["risk_level"] = "high"
    policy = cp(req)
    policy.update({
        "include_in_calculation": False,
        "calculation_route": "not_yet_resolved",
        "mapping_quality": reason,
        "risk_level": "high",
        "required_human_check": True,
        "policy_source": "final_mapping_gate_v1",
    })
    req["final_mapping_gate"] = {
        "source": gate_source,
        "decision": (gate or {}).get("decision"),
        "match_type": (gate or {}).get("match_type"),
        "confidence": (gate or {}).get("confidence"),
        "status": "blocked",
        "reason": reason,
    }


def mark_accept(req: dict[str, Any], mapping_quality: str, risk: str | None, required_human: bool, gate_source: str, gate: dict[str, Any] | None, reason: str) -> None:
    req["resolution_decision"] = "accept"
    req["decision"] = "accept"

    eval_audit = req.get("mapping_evaluator_audit") if isinstance(req.get("mapping_evaluator_audit"), dict) else {}
    ontology = ontology_policy_from_record(req, eval_audit)
    ontology_required, ontology_risk, ontology_reason = ontology_review_required_policy(ontology)
    if ontology_required:
        required_human = True
        if mapping_quality in {"direct", "synonym"}:
            mapping_quality = "functional_proxy"
        risk = risk_max(risk, ontology_risk)

    direct = mapping_quality in {"direct", "synonym"} and not required_human and (risk in {None, "low"})
    req["review_state"] = "direct_accept" if direct else "proxy_review_accept"
    req["risk_level"] = risk
    req["needs_attention"] = bool(required_human or (risk in {"medium", "high", "critical"}))

    policy = cp(req)
    current_route = n(policy.get("calculation_route"))
    route = policy.get("calculation_route") or "brightway2"
    if current_route in {"not_yet_resolved", "semantic_contract_excluded", "excluded_by_deterministic_veto"}:
        route = "brightway2"
    policy.update({
        "include_in_calculation": True,
        "calculation_route": route,
        "mapping_quality": "direct" if direct else mapping_quality,
        "risk_level": risk,
        "required_human_check": bool(required_human),
        "policy_source": "final_mapping_gate_v1",
        "ontology_review_reason": ontology_reason or (ontology.get("proxy_policy") if ontology and required_human else policy.get("ontology_review_reason")),
    })

    req["final_mapping_gate"] = {
        "source": gate_source,
        "decision": (gate or {}).get("decision"),
        "match_type": (gate or {}).get("match_type"),
        "confidence": (gate or {}).get("confidence"),
        "status": "accepted",
        "reason": reason,
        "mapping_quality": policy["mapping_quality"],
        "risk_level": risk,
        "required_human_check": bool(required_human),
    }

    reviewer = req.get("llm_reviewer_result")
    if gate_source != "structured_reviewer" and isinstance(reviewer, dict) and n(reviewer.get("decision")) in {"reject", "escalate", "invalid", "non_accept", "no_match"}:
        req["stale_reviewer_result_before_gate_recovery"] = dict(reviewer)
        req["llm_reviewer_result"] = {
            "reviewer_backend": "post_selector_final_gate_recovery",
            "used_llm": bool(reviewer.get("used_llm")),
            "decision": "accept",
            "match_type": policy["mapping_quality"],
            "confidence": "high" if not required_human and risk in {None, "low"} else "medium",
            "rationale": (
                "An earlier non-accept reviewer state was superseded by a later final gate with a selected candidate "
                "and successful evaluator checks."
            ),
            "required_human_check": bool(required_human),
            "stale_non_accept_before_selection": True,
        }
        req["reviewer_final_reasons"] = [
            "final_gate_recovery:accept",
            f"final_gate_source:{gate_source}",
            f"final_gate_reason:{reason}",
            f"mapping_evaluator_status:{(gate or {}).get('mapping_evaluator_status') or (req.get('mapping_evaluator_audit') or {}).get('status') or 'not_recorded'}",
            f"mapping_quality:{policy['mapping_quality']}",
            f"risk_level:{risk}",
        ]



# N56H_GATE_BUNDLE_CONTRACT_TRANSFER_V1

def _n56h_iter_bundle_records(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(bundle, dict):
        return []

    structured = bundle.get("structured_lci")
    if isinstance(structured, dict) and isinstance(structured.get("records"), list):
        return [r for r in structured["records"] if isinstance(r, dict)]

    if isinstance(bundle.get("records"), list):
        return [r for r in bundle["records"] if isinstance(r, dict)]

    return []


def _n56h_load_bundle_contracts(bundle_path: Path | None) -> dict[str, dict[str, Any]]:
    if bundle_path is None or not bundle_path.exists():
        return {}

    bundle = load_json(bundle_path)
    out: dict[str, dict[str, Any]] = {}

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


def _n56h_inject_bundle_contract(req: dict[str, Any], contract_by_id: dict[str, dict[str, Any]]) -> bool:
    rid = str(req.get("record_id") or req.get("row_id") or "").strip()
    c = contract_by_id.get(rid)
    if not isinstance(c, dict) or not c:
        return False

    # Bundle contract is the highest-priority semantic source for role/eligibility.
    # N56I preserves more specific provider-unit contracts such as freight transport.
    _n56i_preserve_pre_bundle_contract(req)
    c = _n56i_merge_bundle_contract(req, c)
    req["semantic_contract"] = dict(c)
    req["record_role"] = c.get("record_role")
    req["semantic_class"] = c.get("semantic_class")
    req["mapping_eligible"] = c.get("mapping_eligible")
    req["requires_provider"] = c.get("requires_provider")
    req["requires_calculation"] = c.get("requires_calculation")

    md = req.get("metadata")
    if not isinstance(md, dict):
        md = {}
    md["semantic_contract"] = dict(c)
    req["metadata"] = md

    # If the contract excludes provider mapping, make this explicit before gate logic.
    if c.get("biosphere_route") is not True and (
        c.get("mapping_eligible") is False
        or c.get("requires_provider") is False
        or c.get("provider_allowed") is False
    ):
        policy = req.get("calculation_policy")
        if not isinstance(policy, dict):
            policy = {}
        policy.update({
            "include_in_mapping": False,
            "include_in_calculation": bool(c.get("requires_calculation")),
            "calculation_route": c.get("calculation_route") or "semantic_contract_excluded",
            "mapping_quality": "not_external_exchange_by_bundle_semantic_contract",
            "risk_level": None,
            "required_human_check": False,
            "policy_source": "bundle_semantic_contract_n56h",
            "veto_reason": c.get("exclusion_reason") or "bundle_semantic_contract_excluded_non_external_exchange",
        })
        req["calculation_policy"] = policy

    return True





# N56I_SPECIALIZED_PROVIDER_CONTRACT_GATE_V1

def _n56i_l(x: Any) -> str:
    return str(x or "").strip().lower()


def _n56i_json_text(x: Any) -> str:
    # N59C_REMOVE_ACTIVE_LEGACY_RULE_DRIFT_V1
    # Do not serialize arbitrary records. Only flatten explicitly supplied,
    # provider-candidate text fields. This prevents context_pack or metadata
    # from contaminating source-row classification.
    if isinstance(x, dict):
        parts: list[str] = []
        allowed = [
            "candidate_name",
            "name",
            "activity_name",
            "reference_product_name",
            "reference_product",
            "reference_unit",
            "unit",
            "object_type",
        ]
        for key in allowed:
            v = x.get(key)
            if isinstance(v, (str, int, float)):
                parts.append(str(v))
        return " ".join(parts).lower()
    return str(x or "").lower()




# N59C_REMOVE_ACTIVE_LEGACY_RULE_DRIFT_V1
# Removed dead N58B0 local source-unit/source-class helper block.
# Source-row specialization is delegated to src.core.semantic_taxonomy.

def _n56i_existing_specialized_class(req: dict[str, Any]) -> str:
    # N59B_SEMANTIC_TAXONOMY_GATE_SPECIALIZED_CLASS_V1
    # Specialized source class now comes from the central taxonomy only.
    # This prevents local/context JSON scans from contaminating source rows.
    state = classify_taxonomy_record(req)
    if state.semantic_category in {"freight_transport_service", "infrastructure_or_capital_equipment"}:
        return state.semantic_category
    return ""


def _n56i_preserve_pre_bundle_contract(req: dict[str, Any]) -> None:
    c = req.get("semantic_contract")
    if isinstance(c, dict) and c.get("contract_type") == "provider_unit_dimension_contract":
        req["provider_unit_contract"] = dict(c)


def _n56i_merge_bundle_contract(req: dict[str, Any], bundle_contract: dict[str, Any]) -> dict[str, Any]:
    c = dict(bundle_contract)
    specialized = _n56i_existing_specialized_class(req)
    if specialized and c.get("semantic_class") in {None, "", "generic_technosphere_input"}:
        c["semantic_class"] = specialized
    return c


def _n56i_candidates(req: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for key in ["selected_candidate", "final_selected_provider", "provider"]:
        v = req.get(key)
        if isinstance(v, dict) and v:
            out.append(v)

    for key in ["resolution_candidates", "candidates"]:
        v = req.get(key)
        if isinstance(v, list):
            out.extend([x for x in v if isinstance(x, dict)])

    return out


def _n56i_selected_candidate(req: dict[str, Any]) -> dict[str, Any]:
    mid = str(req.get("mapped_candidate_id") or req.get("candidate_id") or req.get("provider_id") or "")
    cands = _n56i_candidates(req)

    if mid:
        for c in cands:
            cid = str(c.get("candidate_id") or c.get("provider_id") or c.get("id") or "")
            if cid == mid:
                return c

    for c in cands:
        if _n56i_l(c.get("provider_resolution_status")) == "resolved" or c.get("provider_id") or c.get("candidate_id"):
            return c

    return {}


def _n56i_candidate_text(c: dict[str, Any]) -> str:
    return _n56i_json_text({
        "candidate_name": c.get("candidate_name"),
        "name": c.get("name"),
        "activity_name": c.get("activity_name"),
        "reference_product_name": c.get("reference_product_name"),
        "reference_product": c.get("reference_product"),
        "reference_unit": c.get("reference_unit"),
        "unit": c.get("unit"),
        "object_type": c.get("object_type"),
        "metadata": c.get("metadata"),
    })


def _n56i_is_transport_candidate(c: dict[str, Any]) -> bool:
    # N59C_REMOVE_ACTIVE_LEGACY_RULE_DRIFT_V1
    txt = _n56i_candidate_text(c)
    unit = c.get("reference_unit") or c.get("unit")
    unit_is_transport_service = unit_dimension(unit) == "transport_service"
    text_is_transport_service = (
        "transport" in txt
        and "freight" in txt
        and any(tok in txt for tok in ["lorry", "truck", "unspecified", "rail", "barge", "pipeline"])
    )
    return (
        unit_is_transport_service
        or (_n56i_l(c.get("object_type")) == "transport_service" and text_is_transport_service)
    )


def _n56i_is_infrastructure_candidate(c: dict[str, Any]) -> bool:
    # N59C_REMOVE_ACTIVE_LEGACY_RULE_DRIFT_V1
    txt = _n56i_candidate_text(c)
    unit = c.get("reference_unit") or c.get("unit")
    return (
        unit_dimension(unit) == "count_or_unknown"
        and any(tok in txt for tok in ["plant", "facility", "equipment", "infrastructure", "fermentation plant", "construction"])
    )


def _n56i_accept_record(req: dict[str, Any], cand: dict[str, Any], *, semantic_class: str, mapping_quality: str, risk_level: str, reason: str) -> str:
    try:
        evaluation = evaluate_candidate(req, cand)
    except Exception as exc:
        evaluation = {
            "ok": False,
            "status": "mapping_evaluator_error",
            "error": str(exc),
            "match_type": "invalid",
            "risk_level": "high",
            "reasons": ["mapping_evaluator_error:" + str(exc)],
        }
    if evaluation is not None and not evaluation.get("ok"):
        mark_escalate(req, "mapping_evaluator_reject:" + str(evaluation.get("status")), "mapping_evaluator", evaluation)
        req["mapping_evaluator_audit"] = evaluation
        return "blocked_mapping_evaluator_identity_gate"

    cid = cand.get("candidate_id") or cand.get("provider_id") or cand.get("id") or req.get("mapped_candidate_id")

    req["semantic_class"] = semantic_class
    req["decision"] = "accept"
    req["resolution_decision"] = "accept"
    req["review_state"] = "direct_accept" if risk_level == "low" else "proxy_review_accept"
    req["mapping_quality"] = mapping_quality
    req["risk_level"] = risk_level
    req["needs_attention"] = risk_level not in {"none", "low"}
    req["mapped_candidate_id"] = cid
    req["candidate_id"] = cid
    req["provider_id"] = cand.get("provider_id") or cid
    req["provider_resolution_status"] = "resolved"
    req["selected_candidate"] = cand

    reviewer = req.get("llm_reviewer_result")
    if isinstance(reviewer, dict) and str(reviewer.get("decision") or "").lower() in {"reject", "invalid", "no_match"}:
        req["stale_reviewer_result_before_gate_recovery"] = dict(reviewer)
        req["llm_reviewer_result"] = {
            "reviewer_backend": "post_selector_specialized_gate_recovery",
            "used_llm": bool(reviewer.get("used_llm")),
            "decision": "accept",
            "match_type": "direct" if mapping_quality == "direct" else "proxy",
            "confidence": "high" if risk_level in {"none", "low"} else "medium",
            "rationale": (
                "An earlier non-accept reviewer state occurred before a valid selected candidate was available. "
                "The specialized provider contract gate later accepted the candidate after evaluator checks."
            ),
            "required_human_check": risk_level not in {"none", "low"},
            "stale_non_accept_before_selection": True,
        }
        req["reviewer_final_reasons"] = [
            "specialized_gate_recovery:accept",
            f"specialized_gate_reason:{reason}",
            f"mapping_evaluator_status:{evaluation.get('status') if isinstance(evaluation, dict) else 'not_run'}",
            f"mapping_quality:{mapping_quality}",
            f"risk_level:{risk_level}",
        ]

    c = req.get("semantic_contract")
    if isinstance(c, dict):
        c = dict(c)
        c["semantic_class"] = semantic_class
        c["mapping_eligible"] = True
        c["requires_provider"] = True
        c["requires_calculation"] = True
        c["provider_allowed"] = True
        req["semantic_contract"] = c

    policy = req.get("calculation_policy")
    if not isinstance(policy, dict):
        policy = {}
    policy.update({
        "include_in_mapping": True,
        "include_in_calculation": True,
        "calculation_route": "brightway2",
        "mapping_quality": mapping_quality,
        "risk_level": risk_level,
        "required_human_check": risk_level not in {"none", "low"},
        "policy_source": "n56i_specialized_provider_contract_gate",
        "veto_reason": None,
    })
    req["calculation_policy"] = policy

    req["final_mapping_gate"] = {
        "source": "n56i_specialized_provider_contract_gate",
        "status": "accepted",
        "decision": "accept",
        "reason": reason,
        "mapping_quality": mapping_quality,
        "risk_level": risk_level,
        "required_human_check": risk_level not in {"none", "low"},
        "mapping_evaluator_status": evaluation.get("status") if isinstance(evaluation, dict) else None,
    }
    if evaluation is not None:
        req["mapping_evaluator_audit"] = evaluation

    return reason


def _n56i_accept_by_specialized_contract(req: dict[str, Any]) -> str:
    cls = _n56i_existing_specialized_class(req)
    cand = _n56i_selected_candidate(req)
    if not cand:
        return ""

    if cls == "freight_transport_service" and _n56i_is_transport_candidate(cand):
        return _n56i_accept_record(
            req,
            cand,
            semantic_class="freight_transport_service",
            mapping_quality="direct",
            risk_level="low",
            reason="accepted_transport_service_provider_unit_contract",
        )

    if cls == "infrastructure_or_capital_equipment" and _n56i_is_infrastructure_candidate(cand):
        return _n56i_accept_record(
            req,
            cand,
            semantic_class="infrastructure_or_capital_equipment",
            mapping_quality="infrastructure_unit_direct_or_functional_proxy",
            risk_level="medium",
            reason="accepted_infrastructure_unit_provider_contract",
        )

    return ""



def enforce_one(req: dict[str, Any]) -> str:
    if not isinstance(req, dict):
        return "skip_non_dict"

    # N58_UNIFIED_STATE_RESOLVER_GATE_V1
    # One authoritative state resolver runs before legacy gate logic.
    state = resolve_record_state(req)

    if state.get("status_class") == "biosphere":
        apply_state_to_mapping_record(req, state, source="n58_gate_semantic_state_resolver")
        req["final_mapping_gate"] = {
            "source": "n58_gate_semantic_state_resolver",
            "status": "accepted",
            "decision": "accept",
            "reason": state.get("role_reason"),
            "mapping_quality": "biosphere_flow_mapping",
            "risk_level": "low",
            "required_human_check": False,
        }
        return "n58_biosphere_state_accept"

    if state.get("status_class") == "structural_excluded":
        apply_state_to_mapping_record(req, state, source="n58_gate_semantic_state_resolver")
        req["final_mapping_gate"] = {
            "source": "n58_gate_semantic_state_resolver",
            "status": "excluded",
            "decision": "exclude",
            "reason": state.get("role_reason"),
            "mapping_quality": "not_external_exchange_by_semantic_state",
            "risk_level": "none",
            "required_human_check": False,
        }
        return "n58_structural_state_exclude"

    # N56_SEMANTIC_CONTRACT_SPINE_GATE_V1
    # A semantic-contract excluded row cannot be revived by selector or gate fields.
    if contract_excludes_from_provider_mapping(req):
        apply_contract_exclusion_to_mapping_record(req, source="final_mapping_gate_v1_semantic_contract")
        return "kept_semantic_contract_excluded"

    # N56I_SPECIALIZED_PROVIDER_CONTRACT_GATE_V1
    specialized_accept = _n56i_accept_by_specialized_contract(req)
    if specialized_accept:
        return specialized_accept

    # LCI-SG executor has already decided that this record is not an
    # external technosphere exchange. Keep this as a resolved structural
    # exclusion even if a downstream selector/reviewer produced a non-accept
    # packet for audit purposes.
    if is_lci_sg_excluded(req):
        apply_lci_sg_exclusion(req, source="final_mapping_gate_v2_lci_sg_exclusion_override")
        return "kept_lci_sg_excluded"

    if req.get("resolution_decision") == "exclude" or req.get("decision") == "exclude":
        return "kept_exclude"

    gate_source, gate, gate_reason = latest_gate(req)
    decision = n((gate or {}).get("decision"))
    match_type = n((gate or {}).get("match_type"))
    confidence = n((gate or {}).get("confidence"))
    gate_risk = n((gate or {}).get("risk_level"))
    gate_required_human = bool((gate or {}).get("required_human_check"))

    if stale_preselection_reviewer(req) or repaired_direct_selector_resolves_reviewer_block(req):
        req["superseded_reviewer_audit"] = {
            "source": "llm_reviewer_result",
            "reason": "reviewer_was_run_before_or_for_a_previous_selected_candidate",
            "old_decision": req.get("llm_reviewer_result", {}).get("decision"),
            "old_match_type": req.get("llm_reviewer_result", {}).get("match_type"),
            "old_confidence": req.get("llm_reviewer_result", {}).get("confidence"),
            "current_selected_candidate": selected(req),
        }

    # Biosphere exchange mapping is not a technosphere provider decision.
    if is_biosphere_accept(req):
        policy = cp(req)
        policy.update({
            "include_in_calculation": True,
            "calculation_route": "brightway2_biosphere_exchange",
            "mapping_quality": policy.get("mapping_quality") or "direct_biosphere_emission",
            "risk_level": None,
            "required_human_check": False,
            "policy_source": "final_mapping_gate_v1_biosphere_override",
        })
        req["resolution_decision"] = "accept"
        req["decision"] = "accept"
        req["review_state"] = "biosphere_exchange_candidate"
        req["risk_level"] = None
        req["needs_attention"] = False
        req["final_mapping_gate"] = {
            "source": "biosphere_policy",
            "status": "accepted",
            "reason": "direct_biosphere_exchange_not_technosphere_mapping",
            "supersedes_technosphere_reviewer": True,
        }
        return "kept_biosphere"

    # Provider required for accepted technosphere calculations.
    if (req.get("resolution_decision") or req.get("decision")) == "accept" and not selected(req):
        mark_escalate(req, "accept_without_selected_candidate", gate_source, gate)
        return "blocked_missing_provider"

    eval_audit = evaluator_audit(req)

    non_accept_gate = decision in {"reject", "escalate", "invalid", "non_accept", "no_match"}
    if non_accept_gate:
        mark_escalate(req, f"gate_{decision}", gate_source, gate)
        return "blocked_non_accept_gate"

    category_proxy, category_quality, category_reason = category_proxy_required(req)

    # Decide direct/proxy quality.
    existing_policy = cp(req)
    existing_quality = n(existing_policy.get("mapping_quality"))
    existing_risk = n(req.get("risk_level") or existing_policy.get("risk_level"))

    proxy_by_gate = (
        decision == "proxy_accept"
        or match_type in PROXY_MATCH_TYPES
        or "proxy" in existing_quality
        or category_proxy
    )

    ontology = ontology_policy_from_record(req, eval_audit)
    ontology_required, ontology_risk, ontology_reason = ontology_review_required_policy(ontology)
    if ontology_required:
        proxy_by_gate = True
        category_reason = ontology_reason or category_reason

    if proxy_by_gate:
        mapping_quality = category_quality or (match_type if match_type in PROXY_MATCH_TYPES else existing_quality if "proxy" in existing_quality else "functional_proxy")
        risk = risk_max(gate_risk, existing_risk, "medium")
        required = True if mapping_quality in {"broad_proxy", "generic_proxy", "functional_proxy"} else gate_required_human
        if ontology_required:
            mapping_quality = "functional_proxy" if mapping_quality in {"", "direct", "synonym"} else mapping_quality
            risk = risk_max(risk, ontology_risk)
            required = True
        if eval_audit is not None and not eval_audit.get("ok"):
            mark_escalate(req, "mapping_evaluator_reject:" + str(eval_audit.get("status")), "mapping_evaluator", eval_audit)
            req["mapping_evaluator_audit"] = eval_audit
            return "blocked_mapping_evaluator_identity_gate"
        if eval_audit is not None:
            req["mapping_evaluator_audit"] = eval_audit
        if confidence in {"low", "none", ""}:
            required = True
            risk = risk_max(risk, "high")
        mark_accept(req, mapping_quality, risk, required, gate_source, gate, category_reason or "proxy_or_contextual_match")
        return "accepted_proxy_label"

    # Direct only when final gate supports it or no final gate exists but existing policy is already direct.
    if decision in {"accept", ""} and (match_type in DIRECT_MATCH_TYPES or (not gate and existing_quality == "direct")):
        if eval_audit is not None and not eval_audit.get("ok"):
            mark_escalate(req, "mapping_evaluator_reject:" + str(eval_audit.get("status")), "mapping_evaluator", eval_audit)
            req["mapping_evaluator_audit"] = eval_audit
            return "blocked_mapping_evaluator_identity_gate"
        if eval_audit is not None:
            req["mapping_evaluator_audit"] = eval_audit
        risk = risk_max(gate_risk, existing_risk, "low")
        required = gate_required_human or confidence in {"low", "none"}
        if required:
            risk = risk_max(risk, "medium")
        mark_accept(req, "direct", risk, required, gate_source, gate, gate_reason)
        return "accepted_direct_label"

    # Accept but uncertain/blank match type: keep calculation only as reviewed proxy.
    if (req.get("resolution_decision") or req.get("decision")) == "accept":
        risk = risk_max(gate_risk, existing_risk, "medium")
        required = True
        quality = match_type if match_type and match_type not in {"direct", "synonym"} else "uncertain_accept_requires_review"
        mark_accept(req, quality, risk, required, gate_source, gate, "uncertain_accept_forced_attention")
        return "accepted_uncertain_attention"

    return "kept_other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input mapping JSON.")
    ap.add_argument("--bundle", default=None, help="Pipeline result bundle carrying semantic_contract records.")
    ap.add_argument("--output", required=True, help="Output gated mapping JSON.")
    ap.add_argument("--report", default=None, help="Optional gate report JSON.")
    args = ap.parse_args()

    mapping_path = Path(args.input)
    mapping = load_json(mapping_path)

    bundle_contracts = _n56h_load_bundle_contracts(Path(args.bundle)) if args.bundle else {}

    counts: dict[str, int] = {}
    changed_records: list[dict[str, Any]] = []

    for req in mapping.get("requests", []):
        if not isinstance(req, dict):
            continue

        contract_injected = _n56h_inject_bundle_contract(req, bundle_contracts)

        before = {
            "decision": req.get("decision"),
            "resolution_decision": req.get("resolution_decision"),
            "review_state": req.get("review_state"),
            "risk_level": req.get("risk_level"),
            "needs_attention": req.get("needs_attention"),
            "calculation_policy": dict(req.get("calculation_policy") or {}),
        }
        action = enforce_one(req)
        counts[action] = counts.get(action, 0) + 1
        after = {
            "decision": req.get("decision"),
            "resolution_decision": req.get("resolution_decision"),
            "review_state": req.get("review_state"),
            "risk_level": req.get("risk_level"),
            "needs_attention": req.get("needs_attention"),
            "calculation_policy": dict(req.get("calculation_policy") or {}),
            "final_mapping_gate": req.get("final_mapping_gate"),
        }
        if before != after:
            changed_records.append({
                "record_id": req.get("record_id"),
                "flow_name": req.get("raw_flow_name") or req.get("canonical_flow_name") or req.get("flow_name"),
                "action": action,
                "bundle_contract_injected": contract_injected,
                "before": before,
                "after": after,
            })

    mapping.setdefault("metadata", {})
    if isinstance(mapping["metadata"], dict):
        mapping["metadata"]["final_mapping_gate"] = {
            "policy_source": "final_mapping_gate_v1",
            "bundle_contract_transfer": "N56H_GATE_BUNDLE_CONTRACT_TRANSFER_V1",
            "bundle_contract_count": len(bundle_contracts),
            "counts": counts,
            "changed_records": len(changed_records),
        }

    out = Path(args.output)
    save_json(out, mapping)

    report_path = Path(args.report) if args.report else out.with_suffix(".final_gate_report.json")
    save_json(report_path, {
        "input": str(mapping_path),
        "output": str(out),
        "policy_source": "final_mapping_gate_v1",
        "bundle_contract_transfer": "N56H_GATE_BUNDLE_CONTRACT_TRANSFER_V1",
        "bundle_contract_count": len(bundle_contracts),
        "counts": counts,
        "changed_records": changed_records,
    })

    print("Saved gated mapping:", out)
    print("Saved gate report:", report_path)
    print("Gate actions:", counts)
    print("Changed records:", len(changed_records))


if __name__ == "__main__":
    main()

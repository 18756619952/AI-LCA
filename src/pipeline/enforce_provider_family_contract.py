#!/usr/bin/env python3
from __future__ import annotations
# N63_CONTRACT_FIRST_RETRIEVAL_SELECTOR_PROVIDER_ROOT_V1

"""Enforce provider-family contracts on selected mapping records.

This script is designed as a pipeline-level safety layer after candidate
selection and before mapping gate/governance.  It blocks silent cross-family
proxy acceptance and optionally promotes the best compatible candidate from the
existing candidate list when the selected provider violates the contract.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from src.mapping.provider_family_contracts import (
    attach_contract_to_policy,
    build_provider_family_contract,
)
from src.mapping.mapping_evaluator import evaluate_candidate


# N60B_PROVIDER_CONTRACT_SEMANTIC_STATE_PREFILTER_V1
from src.pipeline.semantic_state_resolver import (
    resolve_record_state,
    apply_state_to_mapping_record,
)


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


def mapping_records(doc: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ["records", "mapping_records", "requests", "items"]:
        if isinstance(doc.get(key), list):
            return [r for r in doc[key] if isinstance(r, dict)]
    return []


def set_mapping_records(doc: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    out = dict(doc)
    for key in ["records", "mapping_records", "requests", "items"]:
        if isinstance(out.get(key), list):
            out[key] = records
            return out
    out["records"] = records
    return out


def bundle_records(bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    slci = bundle.get("structured_lci") if isinstance(bundle.get("structured_lci"), dict) else {}
    recs = slci.get("records") if isinstance(slci.get("records"), list) else []
    return {str(r.get("record_id")): r for r in recs if isinstance(r, dict) and r.get("record_id")}


def rid(r: dict[str, Any]) -> str:
    return str(r.get("record_id") or r.get("source_record_id") or "")


def is_excluded_or_biosphere(r: dict[str, Any]) -> bool:
    # Legacy text fallback only. Main prefilter uses semantic_state_resolver below.
    text = " ".join(str(r.get(k) or "").lower() for k in ["decision", "review_state", "mapping_quality", "mapping_path", "calculation_route"])
    return "lci_sg_excluded" in text or "structural_non_input" in text or "biosphere" in text


# N60B_PROVIDER_CONTRACT_SEMANTIC_STATE_PREFILTER_V1

def merge_record_for_semantic_state(mapping_record: dict[str, Any], bundle_record: dict[str, Any]) -> dict[str, Any]:
    """Merge bundle semantics with mapping-stage fields without losing metadata.

    Selector/provider stages may temporarily mark structural/biosphere records as
    manual_review_queue. The authoritative semantic contract lives in the bundle,
    so provider-family checks must resolve state from a merged view.
    """
    if not isinstance(bundle_record, dict):
        bundle_record = {}
    if not isinstance(mapping_record, dict):
        mapping_record = {}

    merged = dict(bundle_record)
    merged.update(mapping_record)

    bmd = bundle_record.get("metadata") if isinstance(bundle_record.get("metadata"), dict) else {}
    rmd = mapping_record.get("metadata") if isinstance(mapping_record.get("metadata"), dict) else {}
    if bmd or rmd:
        md = dict(bmd)
        md.update(rmd)
        merged["metadata"] = md

    # Preserve bundle semantic_contract if the mapping record lacks one.
    if not isinstance(merged.get("semantic_contract"), dict) and isinstance(bundle_record.get("semantic_contract"), dict):
        merged["semantic_contract"] = bundle_record["semantic_contract"]

    return merged


def semantic_prefilter_state(mapping_record: dict[str, Any], bundle_record: dict[str, Any]) -> dict[str, Any]:
    merged = merge_record_for_semantic_state(mapping_record, bundle_record)
    return resolve_record_state(merged)


def should_skip_provider_family_by_state(state: dict[str, Any]) -> bool:
    return str(state.get("status_class") or "") in {"structural_excluded", "biosphere"}


def apply_provider_family_skip(record: dict[str, Any], state: dict[str, Any], contract: dict[str, Any]) -> dict[str, Any]:
    out = dict(record)
    out = apply_state_to_mapping_record(out, state, source="n60b_provider_contract_semantic_prefilter")
    out["provider_family_contract"] = contract
    out["provider_family_contract_status"] = "skipped_structural_or_biosphere"
    out["provider_family_contract_skip_reason"] = state.get("role_reason")
    out["provider_family_contract_prefilter"] = {
        "source": "semantic_state_resolver",
        "status_class": state.get("status_class"),
        "record_role": state.get("record_role"),
        "semantic_category": state.get("semantic_category"),
        "calculation_path": state.get("calculation_path"),
        "provider_status": state.get("provider_status"),
    }
    return out


def selected_candidate_from_record(r: dict[str, Any]) -> dict[str, Any] | None:
    for key in ["selected_candidate", "canonical_provider", "final_selected_provider", "selected_provider"]:
        v = r.get(key)
        if isinstance(v, dict):
            return v
    mapped_id = str(r.get("mapped_candidate_id") or r.get("candidate_id") or r.get("provider_id") or "").strip()
    if mapped_id:
        for c in candidate_list(r):
            cid = str(c.get("candidate_id") or c.get("provider_id") or c.get("id") or "").strip()
            if cid == mapped_id:
                return c
    mapped_dataset = str(r.get("mapped_dataset") or "").strip().lower()
    if mapped_dataset:
        for c in candidate_list(r):
            cname = str(c.get("candidate_name") or c.get("activity_name") or c.get("provider_name") or "").strip().lower()
            if cname and (cname == mapped_dataset or cname in mapped_dataset or mapped_dataset in cname):
                return c
    # Treat provider fields on the record itself as a candidate snapshot.
    if any(r.get(k) for k in ["provider_name", "canonical_provider_name", "provider_reference_product", "activity_name"]):
        return r
    return None


def candidate_list(r: dict[str, Any]) -> list[dict[str, Any]]:
    # N60_CONTRACT_CONSUMING_CATEGORY_RETRIEVAL_V1
    for key in ["resolution_candidates", "candidates", "candidate_list", "ranked_candidates", "provider_candidates"]:
        v = r.get(key)
        if isinstance(v, list):
            candidates = [x for x in v if isinstance(x, dict)]
            if candidates:
                return candidates
    selector = r.get("llm_candidate_selector_result")
    if isinstance(selector, dict):
        pool = selector.get("candidate_pool_order")
        if isinstance(pool, list):
            return [x for x in pool if isinstance(x, dict)]
    return []


# N63_CONTRACT_FIRST_RETRIEVAL_SELECTOR_PROVIDER_ROOT_V1
def provider_contract_may_promote_candidate(r: dict[str, Any]) -> tuple[bool, str]:
    """Allow contract-valid deterministic recovery after selector non-accept.

    The LLM selector is a reviewer, but the provider-family contract/evaluator is
    the executable safety layer.  A selector reject may be caused by polluted
    identity terms or overly narrow location reasoning; promotion is still safe
    when the later evaluator can prove a candidate satisfies the family,
    identity, unit, and domain gates.  Bad cross-family proxies remain blocked by
    ``evaluate_candidate`` and deterministic vetoes before this promotion is
    applied.
    """
    decision = str(r.get("resolution_decision") or r.get("decision") or "").strip().lower()
    mapping_path = str(r.get("mapping_path") or "").strip().lower()
    selector_result = r.get("llm_candidate_selector_result")

    if decision == "exclude":
        return False, "selector_or_mapping_decision_is_exclude"
    if isinstance(selector_result, dict) and decision in {"escalate", "reject"}:
        selector_decision = str(selector_result.get("decision") or selector_result.get("status") or "").strip().lower()
        selector_match_type = str(selector_result.get("match_type") or "").strip().lower()
        llm_used = selector_result.get("llm_used")
        explicit_llm_non_accept = bool(llm_used is True and (
            selector_decision in {"reject", "invalid", "no_match", "non_accept", "escalate"}
            or selector_match_type == "invalid"
        ))
        if explicit_llm_non_accept:
            if selected_candidate_from_record(r) is None and candidate_list(r):
                return True, "selector_no_selection_non_accept_may_be_recovered_by_contract_valid_candidate"
            if candidate_list(r):
                return True, "selector_non_accept_candidate_pool_may_be_recovered_by_contract_valid_candidate"
            return False, "selector_llm_non_accept_requires_query_repair_or_external_factor"
        return True, "selector_non_accept_may_be_recovered_by_contract_valid_candidate"
    if mapping_path.startswith("llm_candidate_selector_escalate"):
        return True, "selector_escalation_may_be_recovered_by_contract_valid_candidate"

    return True, "promotion_allowed"


def evaluator_audit_for_candidate(r: dict[str, Any], c: dict[str, Any] | None, contract: dict[str, Any], *, record: dict[str, Any] | None = None) -> dict[str, Any]:
    if not isinstance(c, dict) or not c:
        return {
            "ok": False,
            "status": "no_selected_provider",
            "match_type": "invalid",
            "risk_level": "high",
            "reasons": ["no_selected_provider"],
            "provider_family_audit": {
                "compatible": False,
                "status": "no_selected_provider",
                "reasons": ["no_selected_provider"],
                "warnings": [],
                "contract": contract,
            },
        }
    state_input = dict(record or r)
    hints = dict(state_input.get("mapping_contract") or {})
    hints["provider_family_contract"] = contract
    hints["provider_family"] = contract.get("flow_family")
    hints["flow_family"] = contract.get("flow_family")
    hints["allowed_provider_family_terms"] = contract.get("allowed_provider_family_terms")
    hints["forbidden_provider_family_terms"] = contract.get("forbidden_provider_family_terms")
    state_input["mapping_contract"] = hints
    return evaluate_candidate(state_input, c)


def choose_best_evaluator_candidate(
    candidates: list[dict[str, Any]],
    contract: dict[str, Any],
    *,
    record: dict[str, Any],
) -> tuple[int | None, dict[str, Any] | None, list[dict[str, Any]]]:
    audits: list[dict[str, Any]] = []
    for i, c in enumerate(candidates):
        audit = evaluator_audit_for_candidate(record, c, contract, record=record)
        audits.append({
            "index": i,
            "candidate": {k: c.get(k) for k in ["candidate_name", "activity_name", "reference_product_name", "reference_product", "location"]},
            "audit": audit,
        })
        if audit.get("ok"):
            cc = dict(c)
            cc["mapping_evaluator_audit"] = audit
            cc["provider_family_contract_audit"] = audit.get("provider_family_audit")
            return i, cc, audits
    return None, None, audits


def accept_with_candidate(r: dict[str, Any], c: dict[str, Any], index: int | None, audit: dict[str, Any]) -> dict[str, Any]:
    out = dict(r)
    out["decision"] = "accept"
    ontology = audit.get("ontology_policy") if isinstance(audit.get("ontology_policy"), dict) else {}
    ontology_review_required = bool(
        ontology.get("direct_allowed") is False
        or ontology.get("unknown_fallback")
        or ontology.get("aggregate_flow")
        or str(ontology.get("route_type") or "") == "unknown_review"
    )
    q = str(out.get("mapping_quality") or "")
    if ontology_review_required:
        out["review_state"] = "proxy_review_accept"
        out["mapping_quality"] = "functional_proxy" if q in {"", "direct", "synonym"} else q
        out["risk_level"] = "high" if ontology.get("unknown_fallback") or ontology.get("aggregate_flow") else "medium"
    elif "proxy" in q or c.get("proxy_family") or c.get("_semantic_policy_class"):
        out["review_state"] = out.get("review_state") if str(out.get("review_state") or "").endswith("accept") else "proxy_review_accept"
        out["mapping_quality"] = out.get("mapping_quality") or "functional_proxy"
    else:
        out["review_state"] = "direct_accept"
        out["mapping_quality"] = out.get("mapping_quality") or "direct"
    out["selected_candidate"] = c
    out["selected_index"] = index
    cid = c.get("candidate_id") or c.get("provider_id")
    out["mapped_candidate_id"] = cid
    out["provider_id"] = cid
    out["provider_resolution_status"] = "resolved" if cid else out.get("provider_resolution_status")
    out["resolution_decision"] = "accept"
    out["mapping_evaluator_audit"] = audit
    out["provider_family_contract_audit"] = audit.get("provider_family_audit") if isinstance(audit.get("provider_family_audit"), dict) else audit
    out["provider_family_contract_status"] = "compatible_candidate_selected"
    out["provider_name"] = c.get("candidate_name") or c.get("activity_name") or c.get("provider_name") or out.get("provider_name")
    out["provider_reference_product"] = c.get("reference_product_name") or c.get("reference_product") or out.get("provider_reference_product")
    out["provider_unit"] = c.get("reference_unit") or c.get("unit") or out.get("provider_unit")
    out["provider_location"] = c.get("location") or out.get("provider_location")
    out["calculation_policy"] = {
        "include_in_calculation": True,
        "calculation_route": "brightway2",
        "mapping_quality": out.get("mapping_quality") or "direct",
        "risk_level": out.get("risk_level") or audit.get("risk_level") or "low",
        "policy_source": "provider_family_contract_v2_mapping_evaluator_consistent_accept",
        "required_human_check": bool(ontology_review_required),
        "include_in_mapping": True,
        "ontology_review_reason": ontology.get("proxy_policy") if ontology_review_required else None,
    }
    return out


def block_record(r: dict[str, Any], contract: dict[str, Any], audit: dict[str, Any], compatible_audits: list[dict[str, Any]]) -> dict[str, Any]:
    out = dict(r)
    out["decision"] = "escalate"
    out["review_state"] = "manual_review_queue"
    out["mapping_quality"] = "provider_family_contract_violation"
    out["risk_level"] = "high"
    out["mapping_evaluator_audit"] = audit
    out["provider_family_contract_audit"] = audit.get("provider_family_audit") if isinstance(audit.get("provider_family_audit"), dict) else audit
    out["provider_family_contract"] = contract
    out["provider_family_contract_status"] = "blocked_no_compatible_provider"
    out["manual_review_reason"] = "No selected or fallback candidate satisfies provider-family contract; cross-family proxy is forbidden."
    out["compatible_candidate_audits"] = compatible_audits[:20]
    return out



# N60_CONTRACT_CONSUMING_CATEGORY_RETRIEVAL_V1
def block_retrieval_no_candidates(r: dict[str, Any], contract: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    out = dict(r)
    out["decision"] = "escalate"
    out["review_state"] = "manual_review_queue"
    out["mapping_quality"] = "retrieval_no_candidates"
    out["risk_level"] = "high"
    out["mapping_evaluator_audit"] = audit
    out["provider_family_contract_audit"] = audit.get("provider_family_audit") if isinstance(audit.get("provider_family_audit"), dict) else audit
    out["provider_family_contract"] = contract
    out["provider_family_contract_status"] = "blocked_retrieval_no_candidates"
    out["manual_review_reason"] = "Retrieval returned no provider candidates for a required external technosphere record."
    out.setdefault("retrieval_diagnostic", {})["candidate_count"] = 0
    out.setdefault("retrieval_diagnostic", {})["failure_attribution"] = "retrieval_no_candidates"
    return out


def enforce(mapping: dict[str, Any], policy_doc: dict[str, Any], bundle: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    policies = policy_doc.get("policies") if isinstance(policy_doc.get("policies"), dict) else {}
    brecs = bundle_records(bundle)
    out_records: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    report_records: list[dict[str, Any]] = []

    for rec in mapping_records(mapping):
        record_id = rid(rec)
        b = brecs.get(record_id, {})
        policy = policies.get(record_id) if isinstance(policies.get(record_id), dict) else {}
        state_input = merge_record_for_semantic_state(rec, b)
        policy = attach_contract_to_policy(policy, state_input)
        contract = policy.get("provider_family_contract") or build_provider_family_contract(state_input, policy)

        # N60B_PROVIDER_CONTRACT_SEMANTIC_STATE_PREFILTER_V1
        # Provider-family contract is only meaningful for required technosphere
        # provider records. Structural exclusions and biosphere flows must be
        # filtered before candidate_count / retrieval_no_candidates checks.
        state = semantic_prefilter_state(rec, b)
        if should_skip_provider_family_by_state(state):
            nr = apply_provider_family_skip(rec, state, contract)
            out_records.append(nr)
            counts["skipped_structural_or_biosphere"] = counts.get("skipped_structural_or_biosphere", 0) + 1
            report_records.append({
                "record_id": record_id,
                "action": "skipped_structural_or_biosphere",
                "semantic_state_status_class": state.get("status_class"),
                "semantic_category": state.get("semantic_category"),
                "calculation_path": state.get("calculation_path"),
                "reason": state.get("role_reason"),
            })
            continue

        selected = selected_candidate_from_record(rec)
        state_for_eval = merge_record_for_semantic_state(rec, b)
        state_for_eval.setdefault("mapping_contract", {})
        if isinstance(state_for_eval.get("mapping_contract"), dict):
            state_for_eval["mapping_contract"]["provider_family_contract"] = contract
            state_for_eval["mapping_contract"]["provider_family"] = contract.get("flow_family")
            state_for_eval["mapping_contract"]["flow_family"] = contract.get("flow_family")
            state_for_eval["mapping_contract"]["allowed_provider_family_terms"] = contract.get("allowed_provider_family_terms")
            state_for_eval["mapping_contract"]["forbidden_provider_family_terms"] = contract.get("forbidden_provider_family_terms")
        audit = evaluator_audit_for_candidate(state_for_eval, selected, contract, record=state_for_eval)

        if audit.get("ok"):
            if isinstance(selected, dict) and not isinstance(rec.get("selected_candidate"), dict):
                nr = accept_with_candidate(rec, selected, None, audit)
                nr["provider_family_contract"] = contract
                nr["provider_family_contract_status"] = "compatible_selected_provider_recovered_from_mapped_candidate_id"
            else:
                nr = dict(rec)
                nr["provider_family_contract"] = contract
                nr["mapping_evaluator_audit"] = audit
                nr["provider_family_contract_audit"] = audit.get("provider_family_audit")
                nr["provider_family_contract_status"] = "compatible_selected_provider"
            out_records.append(nr)
            counts["compatible_selected_provider"] = counts.get("compatible_selected_provider", 0) + 1
            continue

        # N60_CONTRACT_CONSUMING_CATEGORY_RETRIEVAL_V1
        candidates = candidate_list(rec)

        # N63: do not use provider-family contract to undo selector non-accept.
        may_promote, promote_reason = provider_contract_may_promote_candidate(rec)
        if not may_promote:
            nr = block_record(rec, contract, audit, [])
            nr["provider_family_contract_status"] = "blocked_selector_non_accept_no_promotion"
            nr["provider_family_contract_promotion_block_reason"] = promote_reason
            out_records.append(nr)
            counts["blocked_selector_non_accept_no_promotion"] = counts.get("blocked_selector_non_accept_no_promotion", 0) + 1
            report_records.append({
                "record_id": record_id,
                "action": "blocked_selector_non_accept_no_promotion",
                "flow_family": contract.get("flow_family"),
                "reason": promote_reason,
                "previous_status": audit.get("status"),
            })
            continue

        idx, compat, audits = choose_best_evaluator_candidate(candidates, contract, record=state_for_eval)
        if compat is not None:
            compat_audit = compat.get("mapping_evaluator_audit") or evaluator_audit_for_candidate(state_for_eval, compat, contract, record=state_for_eval)
            nr = accept_with_candidate(rec, compat, idx, compat_audit)
            nr["provider_family_contract"] = contract
            nr["provider_family_contract_previous_audit"] = audit
            out_records.append(nr)
            counts["promoted_compatible_candidate"] = counts.get("promoted_compatible_candidate", 0) + 1
            report_records.append({"record_id": record_id, "action": "promoted_compatible_candidate", "flow_family": contract.get("flow_family"), "previous_status": audit.get("status"), "new_status": compat_audit.get("status")})
        else:
            # N60_CONTRACT_CONSUMING_CATEGORY_RETRIEVAL_V1
            if selected is None and not candidates:
                # N60B_PROVIDER_CONTRACT_SEMANTIC_STATE_PREFILTER_V1
                # Re-check the semantic state before assigning a retrieval
                # failure. This prevents non-required structural/biosphere rows
                # from being misreported as blocked provider records.
                state = semantic_prefilter_state(rec, b)
                if should_skip_provider_family_by_state(state):
                    nr = apply_provider_family_skip(rec, state, contract)
                    out_records.append(nr)
                    counts["skipped_structural_or_biosphere"] = counts.get("skipped_structural_or_biosphere", 0) + 1
                    report_records.append({
                        "record_id": record_id,
                        "action": "skipped_structural_or_biosphere",
                        "semantic_state_status_class": state.get("status_class"),
                        "semantic_category": state.get("semantic_category"),
                        "calculation_path": state.get("calculation_path"),
                        "reason": state.get("role_reason"),
                    })
                else:
                    nr = block_retrieval_no_candidates(rec, contract, audit)
                    out_records.append(nr)
                    counts["blocked_retrieval_no_candidates"] = counts.get("blocked_retrieval_no_candidates", 0) + 1
                    report_records.append({
                        "record_id": record_id,
                        "action": "blocked_retrieval_no_candidates",
                        "flow_family": contract.get("flow_family"),
                        "status": audit.get("status"),
                        "reasons": audit.get("reasons"),
                    })
            else:
                nr = block_record(rec, contract, audit, audits)
                out_records.append(nr)
                counts["blocked_contract_violation"] = counts.get("blocked_contract_violation", 0) + 1
                report_records.append({"record_id": record_id, "action": "blocked_contract_violation", "flow_family": contract.get("flow_family"), "status": audit.get("status"), "reasons": audit.get("reasons")})

    out = set_mapping_records(mapping, out_records)
    out["provider_family_contract_enforced"] = True
    out["provider_family_contract_version"] = "provider_family_contract_v1_full_model_n60b_semantic_prefilter"
    report = {
        "schema_version": "provider_family_contract_enforcement_report_v1_n60b_semantic_prefilter",
        "counts": counts,
        "records": report_records,
    }
    return out, report


def main() -> int:
    ap = argparse.ArgumentParser(description="Enforce provider-family compatibility contracts on selected mapping records.")
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--semantic-mapping-policy", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    mapping = load_json(args.mapping)
    policy = load_json(args.semantic_mapping_policy)
    bundle = load_json(args.bundle)
    out, report = enforce(mapping, policy, bundle)
    save_json(args.output, out)
    save_json(args.report, report)
    print("Provider-family contract enforcement complete")
    print(f"  output: {args.output}")
    print(f"  report: {args.report}")
    print(f"  counts: {report.get('counts')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

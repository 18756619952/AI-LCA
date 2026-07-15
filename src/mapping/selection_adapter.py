from __future__ import annotations

from copy import deepcopy
from typing import Any


def _safe_dict(value: Any) -> dict[str, Any]:
    return deepcopy(value) if isinstance(value, dict) else {}


def _safe_list(value: Any) -> list[Any]:
    return deepcopy(value) if isinstance(value, list) else []


def build_resolution_payload_from_request(request: dict[str, Any]) -> dict[str, Any]:
    """
    Convert a step1 mapping request entry into normalized metadata for each
    structured_lci record.

    This adapter intentionally mirrors the final closure/reviewer fields into
    stable top-level record metadata so downstream BW2 code can:
    - include only accepted mappings by default;
    - keep proxy/manual/direct labels in provider and contribution audits;
    - prevent reject/escalate/manual_review_queue records from silently entering LCIA.
    """
    metadata = _safe_dict(request.get("metadata"))
    closure_metadata = _safe_dict(request.get("closure_metadata") or metadata.get("closure_metadata"))
    review_packet = _safe_dict(
        request.get("review_packet")
        or closure_metadata.get("review_packet")
        or metadata.get("review_packet")
    )
    resolution_result = _safe_dict(metadata.get("resolution_result"))
    retrieval_metadata = _safe_dict(request.get("retrieval_metadata") or metadata.get("retrieval_metadata"))
    geography_audit = _safe_dict(request.get("geography_audit") or retrieval_metadata.get("geography_audit"))

    selected = _safe_dict(resolution_result.get("selected_candidate"))
    mapped_dataset = request.get("mapped_dataset") or selected.get("candidate_name")
    mapped_candidate_id = request.get("mapped_candidate_id") or selected.get("candidate_id")
    provider_resolution_status = (
        request.get("provider_resolution_status")
        or selected.get("provider_resolution_status")
        or resolution_result.get("provider_resolution_status")
    )

    llm_reviewer_result = _safe_dict(
        request.get("llm_reviewer_result")
        or review_packet.get("llm_reviewer_result")
        or metadata.get("llm_reviewer_result")
    )
    reviewer_final_reasons = _safe_list(
        request.get("reviewer_final_reasons")
        or review_packet.get("reviewer_final_reasons")
        or metadata.get("reviewer_final_reasons")
    )

    review_state = (
        request.get("review_state")
        or review_packet.get("review_state")
        or closure_metadata.get("review_state")
    )
    mapping_path = (
        request.get("mapping_path")
        or request.get("closure_mapping_path")
        or closure_metadata.get("mapping_path")
    )
    resolution_decision = (
        request.get("resolution_decision")
        or review_packet.get("final_decision")
        or resolution_result.get("decision")
    )

    payload = {
        "record_id": request.get("record_id"),
        "raw_flow_name": request.get("raw_flow_name"),
        "canonical_flow_name": request.get("canonical_flow_name"),
        "object_type": request.get("object_type"),
        "semantic_contract": _safe_dict(request.get("semantic_contract") or metadata.get("semantic_contract")),
        "calculation_policy": _safe_dict(request.get("calculation_policy") or metadata.get("calculation_policy")),
        "external_factor": _safe_dict(request.get("external_factor") or metadata.get("external_factor")),
        "lifecycle_governance": _safe_dict(request.get("lifecycle_governance") or metadata.get("lifecycle_governance")),
        "mapping_quality": request.get("mapping_quality") or metadata.get("mapping_quality"),
        "semantic_profile": _safe_dict(request.get("semantic_profile")),
        "strategy_name": request.get("strategy_name"),
        "strategy_hints": _safe_dict(request.get("strategy_hints")),
        "context_pack": _safe_dict(request.get("context_pack")),
        "context_prior": _safe_dict(request.get("context_prior")),
        "resolution_stage": request.get("resolution_stage"),
        "resolution_decision": resolution_decision,
        "review_state": review_state,
        "mapping_path": mapping_path,
        "mapping_mode": request.get("mapping_mode"),
        "transition_decision": _safe_dict(request.get("transition_decision")),
        "mapped_dataset": mapped_dataset,
        "mapped_candidate_id": mapped_candidate_id,
        "candidate_metadata": _safe_dict((selected or {}).get("metadata")) if isinstance(selected, dict) else {},
        "mapping_confidence": request.get("mapping_confidence"),
        "provider_resolution_status": provider_resolution_status,
        "resolution_candidates": _safe_list(request.get("resolution_candidates")),
        "retrieval_metadata": retrieval_metadata,
        "geography_audit": geography_audit,
        "requested_location": request.get("requested_location") or geography_audit.get("requested_location"),
        "selected_location": request.get("selected_location") or geography_audit.get("selected_location"),
        "location_match_type": request.get("location_match_type") or geography_audit.get("location_match_type"),
        "geography_resolution": request.get("geography_resolution") or geography_audit.get("geography_resolution"),
        "location_fallback_order": request.get("location_fallback_order") or geography_audit.get("location_fallback_order"),
        "candidate_locations_seen": request.get("candidate_locations_seen") or geography_audit.get("candidate_locations_seen"),
        "geography_warning": request.get("geography_warning") or geography_audit.get("geography_warning"),
        "review_applied": _safe_dict(request.get("review_applied")),
        "review_packet": review_packet,
        "rule_decision": request.get("rule_decision") or review_packet.get("rule_decision"),
        "rule_score": request.get("rule_score") or review_packet.get("rule_score"),
        "rule_reasons": _safe_list(request.get("rule_reasons") or review_packet.get("rule_reasons")),
        "llm_reviewer_result": llm_reviewer_result,
        "reviewer_final_reasons": reviewer_final_reasons,
        "resolution_result": resolution_result,
        "needs_attention": bool(
            request.get("needs_attention", False)
            or closure_metadata.get("needs_attention", False)
            or review_packet.get("needs_attention", False)
            or (llm_reviewer_result.get("required_human_check") and review_state == "manual_review_conservative_accept")
        ),
        "attention_reason": (
            request.get("attention_reason")
            or closure_metadata.get("attention_reason")
            or review_packet.get("attention_reason")
            or llm_reviewer_result.get("attention_reason")
            or ("manual_review_path" if review_state == "manual_review_conservative_accept" else None)
        ),
        "risk_level": (
            request.get("risk_level")
            or closure_metadata.get("risk_level")
            or review_packet.get("risk_level")
            or llm_reviewer_result.get("risk_level")
        ),
        "manual_review_reason": (
            request.get("manual_review_reason")
            or closure_metadata.get("manual_review_reason")
            or review_packet.get("manual_review_reason")
            or llm_reviewer_result.get("attention_reason")
        ),
    }

    # Keep selected candidate mirrored even if only request-level mapped fields exist.
    if not payload["resolution_result"]:
        payload["resolution_result"] = {
            "record_id": request.get("record_id"),
            "raw_flow_name": request.get("raw_flow_name"),
            "object_type": request.get("object_type"),
            "mapping_mode": request.get("mapping_mode"),
            "decision": resolution_decision,
            "review_state": review_state,
            "mapping_path": mapping_path,
            "selected_candidate": {
                "candidate_name": mapped_dataset,
                "candidate_id": mapped_candidate_id,
                "provider_resolution_status": provider_resolution_status,
            },
            "candidates": _safe_list(request.get("resolution_candidates")),
            "metadata": {
                "semantic_profile": _safe_dict(request.get("semantic_profile")),
                "strategy_name": request.get("strategy_name"),
                "strategy_hints": _safe_dict(request.get("strategy_hints")),
                "transition_decision": _safe_dict(request.get("transition_decision")),
                "retrieval_metadata": retrieval_metadata,
                "geography_audit": geography_audit,
                "review_packet": review_packet,
                "llm_reviewer_result": llm_reviewer_result,
            },
        }

    return payload

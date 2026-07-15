from __future__ import annotations
# N65B_RUN_BUNDLE_SCHEMA_COMPLETE_V1
# N65_BW2_READY_BUNDLE_SCHEMA_CANONICALIZATION_V1
# N62G_SOURCE_CREDIT_BW2_INCLUSION_CANONICALIZATION_V1
# N62F_MERGE_SOURCE_CREDIT_BEFORE_BW2_GATE_V1
# N62_GENERAL_SOURCE_CREDIT_ENGINE_V1

from src.pipeline.source_alignment_contract import apply_source_allocation_contract_to_records, infer_case_id_from_paths, source_credit_audit_from_records
from src.pipeline.source_alignment_adapter import (
    build_source_alignment_audit,
    resolve_source_alignment_config,
)

from src.pipeline.semantic_execution_contract import infer_execution_contract
from src.pipeline.semantic_contract_spine import contract_excludes_from_provider_mapping, get_contract

import argparse
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from src.mapping.selection_adapter import build_resolution_payload_from_request
from src.policies.system_boundary_policy import (
    apply_system_boundary_governance,
    load_system_boundary_policy,
    is_productivity_or_context_parameter,
)


ACCEPTED_REVIEW_STATES = {
    "direct_accept",
    "proxy_review_accept",
    "manual_review_conservative_accept",
    "provider_substitution_accept",
}

EXTERNAL_FACTOR_REVIEW_STATES = {
    "external_factor_imputed",
}


def _load_json(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _safe_json_loads(value: str) -> Any:
    try:
        return json.loads(value)
    except Exception:
        return None


def _ensure_dict(value: Any, *, raw_key: str = "raw_value") -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if value is None:
        return {}
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        parsed = _safe_json_loads(text)
        if isinstance(parsed, dict):
            return parsed
        if parsed is not None:
            return {raw_key: parsed}
        return {raw_key: value}
    return {raw_key: value}


def _ensure_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        parsed = _safe_json_loads(text)
        if isinstance(parsed, list):
            return parsed
        if parsed is not None:
            return [parsed]
        return [value]
    return [value]


def _ensure_metadata_dict(record: dict[str, Any]) -> dict[str, Any]:
    metadata = _ensure_dict(record.get("metadata"), raw_key="raw_metadata")
    record["metadata"] = metadata
    return metadata


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _safe_float(value: Any) -> float | None:
    try:
        text = str(value).strip().replace(",", "")
        if not text:
            return None
        return float(text)
    except Exception:
        return None


def _index_requests(step1_summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    requests = step1_summary.get("requests") or []
    out = {}
    for req in requests:
        if not isinstance(req, dict):
            continue
        rid = str(req.get("record_id") or "").strip()
        if rid:
            out[rid] = req
    return out


def _is_accepted_for_bw2(metadata: dict[str, Any]) -> tuple[bool, str]:
    # N56_SEMANTIC_CONTRACT_SPINE_BW2_BUILDER_V1
    # Metadata still contains the original bundle contract. If it says the row is
    # not provider-mappable, legacy accept/provider fields are not sufficient.
    contract = get_contract({"metadata": metadata})
    policy = metadata.get("calculation_policy") if isinstance(metadata.get("calculation_policy"), dict) else {}
    if contract.get("external_factor_route") or policy.get("calculation_route") in {"literature_imputed_factor", "engineering_estimate_factor", "source_alignment_external_factor"}:
        factor = metadata.get("external_factor") if isinstance(metadata.get("external_factor"), dict) else {}
        if factor.get("factor_value") is None and factor.get("value") is None:
            return False, "external_factor_route_missing_factor_value"
        return True, "accepted_external_factor_for_hybrid_lcia"

    if contract.get("biosphere_route") is not True and (
        contract.get("mapping_eligible") is False
        or contract.get("requires_provider") is False
        or contract.get("provider_allowed") is False
    ):
        return False, "semantic_contract_excludes_provider_mapping"
    if policy.get("include_in_calculation") is False and not contract.get("biosphere_route"):
        return False, "calculation_policy_excludes_record"

    decision = str(metadata.get("resolution_decision") or "").strip().lower()
    review_state = str(metadata.get("review_state") or "").strip().lower()
    mapped_candidate_id = str(metadata.get("mapped_candidate_id") or "").strip()
    provider_status = str(metadata.get("provider_resolution_status") or "").strip().lower()

    if decision != "accept":
        return False, f"resolution_decision_is_{decision or 'missing'}"
    if review_state not in ACCEPTED_REVIEW_STATES:
        return False, f"review_state_is_{review_state or 'missing'}"
    if not mapped_candidate_id:
        return False, "missing_mapped_candidate_id"
    if provider_status and provider_status != "resolved":
        return False, f"provider_resolution_status_is_{provider_status}"
    return True, "accepted_for_bw2"


def _is_external_factor_record(record: dict[str, Any]) -> bool:
    metadata = _ensure_metadata_dict(record)
    policy = metadata.get("calculation_policy") if isinstance(metadata.get("calculation_policy"), dict) else {}
    contract = get_contract(record)
    factor = metadata.get("external_factor") if isinstance(metadata.get("external_factor"), dict) else {}
    return bool(
        factor.get("factor_value") is not None
        or factor.get("value") is not None
        or contract.get("external_factor_route")
        or policy.get("calculation_route") in {"literature_imputed_factor", "engineering_estimate_factor", "source_alignment_external_factor"}
    )


def _is_external_factor_request(request: dict[str, Any] | None) -> bool:
    if not isinstance(request, dict):
        return False
    metadata = _ensure_dict(request.get("metadata"), raw_key="raw_metadata")
    policy = _ensure_dict(
        request.get("calculation_policy") or metadata.get("calculation_policy"),
        raw_key="raw_calculation_policy",
    )
    contract = _ensure_dict(
        request.get("semantic_contract") or metadata.get("semantic_contract"),
        raw_key="raw_semantic_contract",
    )
    factor = _ensure_dict(
        request.get("external_factor") or metadata.get("external_factor"),
        raw_key="raw_external_factor",
    )
    review_state = _norm(request.get("review_state") or metadata.get("review_state"))
    mapping_quality = _norm(request.get("mapping_quality") or metadata.get("mapping_quality"))
    provider_status = _norm(request.get("provider_resolution_status") or metadata.get("provider_resolution_status"))
    route = _norm(policy.get("calculation_route") or contract.get("calculation_route"))
    return bool(
        factor.get("factor_value") is not None
        or factor.get("value") is not None
        or contract.get("external_factor_route") is True
        or route in {"literature_imputed_factor", "engineering_estimate_factor", "source_alignment_external_factor"}
        or review_state == "external_factor_imputed"
        or mapping_quality in {"source_alignment_external_factor", "external_factor"}
        or provider_status == "external_factor_available"
    )


def _write_mapping_metadata(record: dict[str, Any], migration_payload: dict[str, Any]) -> None:
    metadata = _ensure_metadata_dict(record)

    for key in [
        "semantic_contract",
        "calculation_policy",
        "external_factor",
        "lifecycle_governance",
    ]:
        value = _ensure_dict(migration_payload.get(key), raw_key=f"raw_{key}")
        if value:
            metadata[key] = value
            record[key] = deepcopy(value)
    if migration_payload.get("mapping_quality") is not None:
        metadata["mapping_quality"] = migration_payload.get("mapping_quality")
        record["mapping_quality"] = migration_payload.get("mapping_quality")

    metadata["semantic_profile"] = _ensure_dict(migration_payload.get("semantic_profile"), raw_key="raw_semantic_profile")
    metadata["strategy_name"] = migration_payload.get("strategy_name")
    metadata["strategy_hints"] = _ensure_dict(migration_payload.get("strategy_hints"), raw_key="raw_strategy_hints")
    metadata["context_pack"] = _ensure_dict(migration_payload.get("context_pack"), raw_key="raw_context_pack")
    metadata["context_prior"] = _ensure_dict(migration_payload.get("context_prior"), raw_key="raw_context_prior")

    metadata["resolution_result"] = _ensure_dict(migration_payload.get("resolution_result"), raw_key="raw_resolution_result")
    metadata["resolution_candidates"] = _ensure_list(migration_payload.get("resolution_candidates"))
    metadata["retrieval_metadata"] = _ensure_dict(migration_payload.get("retrieval_metadata"), raw_key="raw_retrieval_metadata")
    metadata["geography_audit"] = _ensure_dict(migration_payload.get("geography_audit"), raw_key="raw_geography_audit")

    metadata["requested_location"] = migration_payload.get("requested_location")
    metadata["selected_location"] = migration_payload.get("selected_location")
    metadata["location_match_type"] = migration_payload.get("location_match_type")
    metadata["geography_resolution"] = migration_payload.get("geography_resolution")
    metadata["location_fallback_order"] = _ensure_list(migration_payload.get("location_fallback_order"))
    metadata["candidate_locations_seen"] = _ensure_list(migration_payload.get("candidate_locations_seen"))
    metadata["geography_warning"] = migration_payload.get("geography_warning")

    metadata["mapped_dataset"] = migration_payload.get("mapped_dataset")
    metadata["mapped_candidate_id"] = migration_payload.get("mapped_candidate_id")
    metadata["candidate_metadata"] = _ensure_dict(migration_payload.get("candidate_metadata"), raw_key="raw_candidate_metadata")
    metadata["provider_resolution_status"] = migration_payload.get("provider_resolution_status")
    metadata["mapping_mode"] = migration_payload.get("mapping_mode")
    metadata["resolution_decision"] = migration_payload.get("resolution_decision")
    metadata["resolution_stage"] = migration_payload.get("resolution_stage")
    metadata["transition_decision"] = _ensure_dict(migration_payload.get("transition_decision"), raw_key="raw_transition_decision")

    metadata["review_state"] = migration_payload.get("review_state")
    metadata["mapping_path"] = migration_payload.get("mapping_path")
    metadata["review_packet"] = _ensure_dict(migration_payload.get("review_packet"), raw_key="raw_review_packet")
    metadata["rule_decision"] = migration_payload.get("rule_decision")
    metadata["rule_score"] = migration_payload.get("rule_score")
    metadata["rule_reasons"] = _ensure_list(migration_payload.get("rule_reasons"))
    metadata["llm_reviewer_result"] = _ensure_dict(migration_payload.get("llm_reviewer_result"), raw_key="raw_llm_reviewer_result")
    metadata["reviewer_final_reasons"] = _ensure_list(migration_payload.get("reviewer_final_reasons"))
    metadata["needs_attention"] = bool(migration_payload.get("needs_attention", False))
    metadata["attention_reason"] = migration_payload.get("attention_reason")
    metadata["risk_level"] = migration_payload.get("risk_level")
    metadata["manual_review_reason"] = migration_payload.get("manual_review_reason")

    if migration_payload.get("review_applied"):
        metadata["review_applied"] = migration_payload.get("review_applied")



# --- semantic execution contract hard gate ---
def _llm_lca_contract_allows_bw2(record):
    """Return False for foreground connectors, outputs, co-product relations, etc.

    This helper must be defined before main() is called. It is intentionally
    defensive: if contract inference fails, it does not break unrelated cases.
    """
    try:
        c = infer_execution_contract(record)
        return bool(c.include_in_lcia and c.can_enter_bw2)
    except Exception:
        return True


def _llm_lca_contract_allows_technosphere(record):
    try:
        c = infer_execution_contract(record)
        return bool(
            c.include_in_lcia
            and c.can_enter_bw2
            and c.bw2_exchange_type == "technosphere"
        )
    except Exception:
        return True


def _llm_lca_contract_allows_biosphere(record):
    try:
        c = infer_execution_contract(record)
        return bool(
            c.include_in_lcia
            and c.can_enter_bw2
            and c.bw2_exchange_type == "biosphere"
        )
    except Exception:
        return True
# --- end semantic execution contract hard gate ---


def _records_with_mapping_metadata(
    original_records: list[dict[str, Any]],
    req_index: dict[str, dict[str, Any]],
    *,
    include_non_accepted: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records_after_mapping = []
    omitted_by_mapping_gate = []
    migrated_count = 0
    accepted_count = 0
    unresolved_count = 0

    for record in original_records:
        if not isinstance(record, dict):
            continue

        copied = deepcopy(record)
        _ensure_metadata_dict(copied)
        rid = str(record.get("record_id") or "").strip()
        req = req_index.get(rid)
        is_external_factor = _is_external_factor_record(copied)
        request_external_factor = _is_external_factor_request(req)

        if not is_external_factor and not request_external_factor and not _llm_lca_contract_allows_bw2(record):
            continue

        if not req and is_external_factor:
            metadata = _ensure_metadata_dict(copied)
            metadata["bw2_inclusion_status"] = "included_external_factor"
            metadata["bw2_inclusion_reason"] = "source_alignment_external_factor_rule"
            metadata["resolution_decision"] = "accept"
            metadata["review_state"] = "external_factor_imputed"
            copied["decision"] = "accept"
            copied["resolution_decision"] = "accept"
            copied["review_state"] = "external_factor_imputed"
            accepted_count += 1
            records_after_mapping.append(copied)
            continue

        if not req:
            unresolved_count += 1
            metadata = _ensure_metadata_dict(copied)
            metadata["bw2_inclusion_status"] = "included_without_step1_mapping_debug_only" if include_non_accepted else "excluded"
            metadata["bw2_inclusion_reason"] = "no_step1_mapping_request"
            metadata["resolution_decision"] = metadata.get("resolution_decision") or "unresolved"
            metadata["review_state"] = metadata.get("review_state") or "unresolved"
            omitted_by_mapping_gate.append(
                {
                    "record_id": rid,
                    "flow_name": record.get("flow_name"),
                    "reason": "no_step1_mapping_request",
                }
            )
            records_after_mapping.append(copied)
            continue

        migration_payload = build_resolution_payload_from_request(req)
        _write_mapping_metadata(copied, migration_payload)
        metadata = _ensure_metadata_dict(copied)
        migrated_count += 1

        if _is_external_factor_record(copied):
            metadata["resolution_decision"] = "accept"
            metadata["review_state"] = "external_factor_imputed"
            copied["decision"] = "accept"
            copied["resolution_decision"] = "accept"
            copied["review_state"] = "external_factor_imputed"

        accepted, reason = _is_accepted_for_bw2(metadata)
        metadata["bw2_inclusion_status"] = "included" if accepted else "excluded"
        metadata["bw2_inclusion_reason"] = reason
        if accepted and _is_external_factor_record(copied):
            metadata["bw2_inclusion_status"] = "included_external_factor"
            metadata["bw2_inclusion_reason"] = "source_alignment_external_factor_rule"

        if accepted:
            accepted_count += 1
        else:
            omitted_by_mapping_gate.append(
                {
                    "record_id": rid,
                    "flow_name": record.get("flow_name"),
                    "resolution_decision": metadata.get("resolution_decision"),
                    "review_state": metadata.get("review_state"),
                    "mapping_path": metadata.get("mapping_path"),
                    "mapped_candidate_id": metadata.get("mapped_candidate_id"),
                    "reason": reason,
                }
            )
            if include_non_accepted:
                metadata["bw2_inclusion_status"] = "included_debug_non_accepted"

        records_after_mapping.append(copied)

    audit = {
        "step": "step2a_mapping_metadata_and_accept_only_gate",
        "request_count": len(req_index),
        "records_total_original": len(original_records),
        "records_migrated": migrated_count,
        "records_accepted_by_mapping_gate": accepted_count,
        "records_omitted_by_mapping_gate": len(omitted_by_mapping_gate),
        "records_without_step1_request": unresolved_count,
        "include_non_accepted": include_non_accepted,
        "accepted_review_states": sorted(ACCEPTED_REVIEW_STATES),
        "mapping_gate_omitted_records": omitted_by_mapping_gate,
    }
    return records_after_mapping, audit


def _is_direct_emission(record: dict[str, Any]) -> bool:
    """Return True for foreground elementary/emission rows that must become BW2 biosphere exchanges.

    This is intentionally category/contract-driven rather than flow-name-specific.
    It fixes cases where source LCIs encode emissions as:
      flow_type = elementary_flow
      category  = emission_air / emission_water / emission_soil
    instead of the narrower flow_type = emission / direction = emission.
    """
    metadata = _ensure_dict(record.get("metadata"), raw_key="raw_metadata")
    semantic_profile = _ensure_dict(metadata.get("semantic_profile"), raw_key="raw_semantic_profile")
    context_pack = _ensure_dict(metadata.get("context_pack"), raw_key="raw_context_pack")
    biosphere_flag = _ensure_dict(metadata.get("biosphere_exchange_candidate"), raw_key="raw_biosphere_exchange_candidate")

    direction = _norm(record.get("direction") or metadata.get("direction"))
    flow_type = _norm(record.get("flow_type") or metadata.get("flow_type"))
    object_type = _norm(record.get("object_type") or metadata.get("object_type"))
    category = _norm(record.get("category") or metadata.get("category"))
    name = _norm(record.get("flow_name") or record.get("name"))
    semantic_class = _norm(
        record.get("semantic_class")
        or metadata.get("semantic_class")
        or semantic_profile.get("semantic_class")
        or context_pack.get("semantic_class")
    )
    review_state = _norm(metadata.get("review_state"))
    mapping_path = _norm(metadata.get("mapping_path"))

    biosphere_classes = {
        "biosphere_emission",
        "biosphere",
        "direct_emission",
        "elementary_flow",
        "environmental_emission",
    }
    emission_directions = {"emission", "output_to_environment", "air", "water", "soil"}
    emission_types = {"emission", "biosphere", "direct_emission", "elementary_flow", "environmental_emission"}

    if semantic_class in biosphere_classes:
        return True
    if direction in emission_directions:
        return True
    if flow_type in emission_types or object_type in emission_types:
        return True
    if category.startswith("emission") or category in {"emission_air", "emission_water", "emission_soil", "air", "water", "soil"}:
        return True
    if "emission" in category or "emission" in flow_type or "emission" in object_type:
        return True
    if review_state == "biosphere_exchange_candidate" or mapping_path == "biosphere_path" or biosphere_flag:
        return True
    if "emission" in name or "emissions" in name:
        return True

    return False

def _is_resource_consumption_indicator(record: dict[str, Any]) -> bool:
    metadata = _ensure_dict(record.get("metadata"), raw_key="raw_metadata")
    raw_row = _ensure_dict(metadata.get("raw_row"), raw_key="raw_raw_row")
    semantic_contract = _ensure_dict(
        record.get("semantic_contract") or metadata.get("semantic_contract"),
        raw_key="raw_semantic_contract",
    )

    direction = _norm(record.get("direction") or metadata.get("direction") or raw_row.get("direction"))
    flow_type = _norm(record.get("flow_type") or metadata.get("flow_type") or raw_row.get("flow_type"))
    category = _norm(record.get("category") or metadata.get("category") or raw_row.get("category"))
    name = _norm(record.get("flow_name") or record.get("name") or raw_row.get("flow_name"))
    semantic_class = _norm(
        record.get("semantic_class")
        or record.get("semantic_category")
        or metadata.get("semantic_class")
        or semantic_contract.get("semantic_class")
    )

    if direction == "output":
        return False
    if semantic_class in {"water_consumption_indicator", "resource_consumption_indicator"}:
        return True
    if flow_type in {
        "resource_consumption",
        "resource_use",
        "water_consumption",
        "water_use",
        "consumptive_water_use",
    }:
        return True
    if category in {
        "water_consumption",
        "water use",
        "consumptive_water_use",
        "freshwater_consumption",
        "resource_consumption",
    }:
        return True
    return "water consumption" in name or "consumptive water use" in name

def _is_product_or_coproduct_output(record: dict[str, Any]) -> bool:
    direction = _norm(record.get("direction"))
    flow_type = _norm(record.get("flow_type"))
    name = _norm(record.get("flow_name"))
    if direction == "output":
        return True
    if "co-product" in name or "co product" in name or "coproduct" in name:
        return True
    if "product" in flow_type and direction != "input":
        return True
    return False


def _is_output_or_emission(record: dict[str, Any]) -> bool:
    return _is_direct_emission(record) or _is_product_or_coproduct_output(record)


def _is_coproduct(record: dict[str, Any]) -> bool:
    direction = _norm(record.get("direction"))
    flow_type = _norm(record.get("flow_type"))
    name = _norm(record.get("flow_name"))
    return direction == "output" and ("co_product" in flow_type or "co-product" in name or "co product" in name or "coproduct" in name)


def _is_main_product(record: dict[str, Any]) -> bool:
    direction = _norm(record.get("direction"))
    flow_type = _norm(record.get("flow_type"))
    name = _norm(record.get("flow_name"))
    if direction != "output":
        return False
    if _is_coproduct(record):
        return False
    return "product" in flow_type or "main product" in name


def _energy_amount(record: dict[str, Any]) -> float:
    unit = _norm(record.get("unit"))
    if unit not in {"mj", "megajoule", "megajoules"}:
        return 0.0
    return _safe_float(record.get("amount")) or 0.0


def _load_normalization_report(path: str | Path | None) -> dict[str, Any]:
    return _load_json(path)



def _target_functional_unit_energy_mj(normalization_report: dict[str, Any]) -> tuple[float, str | None]:
    """Return FU energy when the target functional unit is already energy-based.

    This fixes stage-energy allocation for fuel LCIs where the main product output is
    represented through the foreground conversion graph instead of a retained output row.
    Example: target FU = 1 MJ jet fuel, final product output row = kg jet fuel / kg syncrude.
    """
    candidates = [
        normalization_report.get("target_functional_unit"),
        normalization_report.get("functional_unit"),
        (normalization_report.get("functional_unit_decision") or {}).get("resolved_functional_unit") if isinstance(normalization_report.get("functional_unit_decision"), dict) else None,
        (normalization_report.get("functional_unit_decision") or {}).get("functional_unit") if isinstance(normalization_report.get("functional_unit_decision"), dict) else None,
    ]
    for value in candidates:
        text = str(value or "").strip()
        m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(mj|megajoule|megajoules|kwh|kilowatt[- ]?hour|kj|kilojoule|kilojoules)\b", text, flags=re.I)
        if not m:
            continue
        amount = _safe_float(m.group(1))
        unit = _norm(m.group(2)).replace("kilowatt-hour", "kilowatt hour")
        if amount is None:
            continue
        factor = {"mj": 1.0, "megajoule": 1.0, "megajoules": 1.0, "kj": 0.001, "kilojoule": 0.001, "kilojoules": 0.001, "kwh": 3.6, "kilowatt hour": 3.6}.get(unit)
        if factor:
            return amount * factor, "target_functional_unit"
    return 0.0, None

def _basis_energy_from_report(normalization_report: dict[str, Any], stage_name: str) -> tuple[float, str | None]:
    basis = normalization_report.get("basis_amounts_per_functional_unit") or {}
    stage_l = _norm(stage_name)

    candidates = []
    for key, value in basis.items():
        display = None
        amount = None

        if isinstance(value, dict):
            display = value.get("display_node") or key
            amount = _safe_float(value.get("amount"))
        else:
            display = key
            amount = _safe_float(value)

        if amount is None or amount <= 0:
            continue

        display_l = _norm(display)
        if not display_l.startswith("mj "):
            continue

        product_token = display_l[3:].strip()
        if product_token and product_token in stage_l:
            candidates.append((amount, display))

    if candidates:
        candidates.sort(key=lambda x: len(str(x[1])), reverse=True)
        return candidates[0]

    fu_energy, fu_source = _target_functional_unit_energy_mj(normalization_report)
    if fu_energy > 0:
        return fu_energy, fu_source

    return 0.0, None


def _resolve_coproduct_method(
    requested_method: str,
    *,
    semantic_plan: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    requested = _norm(requested_method or "none_declared")
    allocation_guidance = semantic_plan.get("allocation_guidance") or semantic_plan.get("allocation_recommendation") or {}
    recommended = _norm(allocation_guidance.get("recommended_method"))

    if requested == "auto":
        method = recommended or "none_declared"
        return method, {
            "selection_source": "semantic_plan_auto",
            "requested_method": requested_method,
            "recommended_method": recommended,
            "allocation_guidance": allocation_guidance,
        }

    return requested, {
        "selection_source": "user_selected" if requested != "none_declared" else "default",
        "requested_method": requested_method,
        "recommended_method": recommended,
        "allocation_guidance": allocation_guidance,
    }


def _stage_order(records: list[dict[str, Any]]) -> list[str]:
    out = []
    seen = set()
    for r in records:
        stage = str(r.get("stage") or "unspecified_stage")
        if stage not in seen:
            seen.add(stage)
            out.append(stage)
    return out


def _compute_stage_energy_factors(
    records: list[dict[str, Any]],
    *,
    normalization_report: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    stages = _stage_order(records)
    factors: dict[str, dict[str, Any]] = {}

    for stage in stages:
        rows = [r for r in records if str(r.get("stage") or "unspecified_stage") == stage]
        coproduct_energy = sum(_energy_amount(r) for r in rows if _is_coproduct(r))

        if coproduct_energy <= 0:
            continue

        main_energy = sum(_energy_amount(r) for r in rows if _is_main_product(r))
        main_source = "explicit_main_product_output"

        if main_energy <= 0:
            main_energy, node = _basis_energy_from_report(normalization_report, stage)
            main_source = f"normalization_report_intermediate:{node}" if node else "missing_main_product_energy"

        if main_energy <= 0:
            factors[stage] = {
                "factor": 1.0,
                "status": "not_applied_missing_main_product_energy",
                "main_product_energy_MJ": main_energy,
                "co_product_energy_MJ": coproduct_energy,
                "main_energy_source": main_source,
            }
            continue

        factor = main_energy / (main_energy + coproduct_energy)
        factors[stage] = {
            "factor": factor,
            "status": "applied",
            "main_product_energy_MJ": main_energy,
            "co_product_energy_MJ": coproduct_energy,
            "main_energy_source": main_source,
        }

    if factors:
        factor_stages = [s for s in stages if s in factors and factors[s].get("status") == "applied"]
        if factor_stages:
            first_factor_stage = factor_stages[0]
            first_idx = stages.index(first_factor_stage)
            for s in stages[:first_idx]:
                if s not in factors:
                    factors[s] = {
                        **factors[first_factor_stage],
                        "status": "applied_linked_upstream",
                        "linked_allocation_stage": first_factor_stage,
                    }

    return factors


def _compute_global_energy_factor(records: list[dict[str, Any]], normalization_report: dict[str, Any] | None = None) -> dict[str, Any]:
    normalization_report = normalization_report or {}
    main = sum(_energy_amount(r) for r in records if _is_main_product(r))
    if main <= 0:
        main, _ = _target_functional_unit_energy_mj(normalization_report)
    co = sum(_energy_amount(r) for r in records if _is_coproduct(r))
    if co <= 0:
        return {
            "factor": 1.0,
            "status": "not_applied_no_coproduct_energy",
            "main_product_energy_MJ": main,
            "co_product_energy_MJ": co,
        }
    if main <= 0:
        return {
            "factor": 1.0,
            "status": "not_applied_missing_main_product_energy",
            "main_product_energy_MJ": main,
            "co_product_energy_MJ": co,
        }
    return {
        "factor": main / (main + co),
        "status": "applied",
        "main_product_energy_MJ": main,
        "co_product_energy_MJ": co,
    }


def _canonical_node(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _normalization_relation_record_ids(
    records: list[dict[str, Any]],
    normalization_report: dict[str, Any],
) -> tuple[set[str], dict[str, Any]]:
    """
    Detect records that are used as intermediate conversion relations in the normalization graph.

    Example:
      row A intermediate carrier: unit/basis -> intermediate node
      row B upstream input: intermediate node -> foreground input

    Since an intermediate node is both:
      - produced by row_9 as a relation node, and
      - consumed by upstream foreground records as a denominator basis,

    row_9 is a normalization/intermediate relation and must not enter BW2 as a
    separate market input when the corresponding upstream foreground inputs are already represented.
    """
    edges = normalization_report.get("conversion_edges") or []
    if not isinstance(edges, list):
        edges = []

    from_nodes: set[str] = set()
    to_node_by_record: dict[str, dict[str, Any]] = {}

    for edge in edges:
        if not isinstance(edge, dict):
            continue

        kind = str(edge.get("kind") or "")
        rid = str(edge.get("record_id") or "").strip()

        from_node = _canonical_node(edge.get("from_node_key") or edge.get("from_node"))
        to_node = _canonical_node(edge.get("to_node_key") or edge.get("to_node"))

        if from_node:
            from_nodes.add(from_node)

        if rid and to_node and kind in {"ratio_record_relation", "target_product_output_relation"}:
            to_node_by_record[rid] = {
                "to_node": to_node,
                "to_node_display": edge.get("to_node"),
                "from_node": from_node,
                "from_node_display": edge.get("from_node"),
                "edge_kind": kind,
                "flow_name": edge.get("flow_name"),
            }

    record_ids: set[str] = set()
    audit_records: list[dict[str, Any]] = []

    for record in records:
        rid = str(record.get("record_id") or "").strip()
        if not rid:
            continue

        if _is_output_or_emission(record):
            continue

        relation = to_node_by_record.get(rid)
        if not relation:
            continue

        to_node = relation.get("to_node")
        if not to_node or to_node not in from_nodes:
            continue

        # Transport services are not material/intermediate relations even if a node appears.
        flow_type = _norm(record.get("flow_type"))
        name = _norm(record.get("flow_name"))
        if "transport" in flow_type or "transport" in name or "freight" in name:
            continue

        record_ids.add(rid)
        audit_records.append(
            {
                "record_id": rid,
                "flow_name": record.get("flow_name"),
                "stage": record.get("stage"),
                "amount": record.get("amount"),
                "unit": record.get("unit"),
                "relation_to_node": relation.get("to_node_display"),
                "relation_from_node": relation.get("from_node_display"),
                "reason": "record_output_node_is_used_as_denominator_by_other_foreground_records",
            }
        )

    audit = {
        "policy_version": "normalization_relation_exclusion_v1",
        "records_detected": len(record_ids),
        "excluded_records": audit_records,
        "note": (
            "Records listed here are retained for conversion-graph normalization but excluded "
            "from Brightway2 technosphere calculation to avoid double counting foreground-expanded inputs."
        ),
    }
    return record_ids, audit


def _mark_normalization_relation_exclusions(
    records: list[dict[str, Any]],
    *,
    normalization_report: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    relation_ids, audit = _normalization_relation_record_ids(records, normalization_report)

    if not relation_ids:
        return records, audit

    out = []
    for record in records:
        copied = deepcopy(record)
        rid = str(copied.get("record_id") or "").strip()
        metadata = _ensure_metadata_dict(copied)

        if rid in relation_ids:
            metadata["normalization_relation_exclusion"] = {
                "status": "excluded_from_bw2",
                "reason": "normalization_intermediate_relation_not_external_technosphere_input",
            }
            metadata["bw2_inclusion_status"] = "excluded"
            metadata["bw2_inclusion_reason"] = "normalization_intermediate_relation_not_external_technosphere_input"
            metadata["resolution_decision_before_normalization_relation_exclusion"] = metadata.get("resolution_decision")
            metadata["review_state_before_normalization_relation_exclusion"] = metadata.get("review_state")
            metadata["resolution_decision"] = "reject"
            metadata["review_state"] = "normalization_relation_excluded"

        out.append(copied)

    return out, audit


def _prepare_biosphere_records_for_backend(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mark direct emissions so BrightwayBackend can turn them into biosphere exchanges."""
    out: list[dict[str, Any]] = []
    audit_records: list[dict[str, Any]] = []
    for record in records:
        copied = deepcopy(record)
        if isinstance(copied, dict) and _is_direct_emission(copied):
            metadata = _ensure_metadata_dict(copied)
            metadata["biosphere_exchange_candidate"] = {
                "status": "candidate_for_brightway_biosphere_mapping",
                "reason": "direct_emission_record",
            }
            metadata["bw2_inclusion_status"] = "included_biosphere_candidate"
            metadata["bw2_inclusion_reason"] = "direct_emission_biosphere_exchange"
            metadata["resolution_decision_before_biosphere_inclusion"] = metadata.get("resolution_decision")
            metadata["review_state_before_biosphere_inclusion"] = metadata.get("review_state")
            metadata["resolution_decision"] = "accept"
            metadata["review_state"] = "biosphere_exchange_candidate"
            audit_records.append({
                "record_id": copied.get("record_id"),
                "flow_name": copied.get("flow_name"),
                "stage": copied.get("stage"),
                "amount": copied.get("amount"),
                "unit": copied.get("unit"),
                "status": "candidate_for_brightway_biosphere_mapping",
            })
        out.append(copied)
    return out, {
        "policy_version": "biosphere_exchange_inclusion_v1",
        "records_detected": len(audit_records),
        "records": audit_records,
        "note": "Direct emissions are passed to BrightwayBackend for biosphere-flow verification and biosphere exchange creation.",
    }


def _prepare_external_factor_records_for_backend(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    out: list[dict[str, Any]] = []
    audit_records: list[dict[str, Any]] = []
    for record in records:
        copied = deepcopy(record)
        if isinstance(copied, dict) and _is_external_factor_record(copied):
            metadata = _ensure_metadata_dict(copied)
            metadata["bw2_inclusion_status"] = "included_external_factor"
            metadata["bw2_inclusion_reason"] = "source_alignment_external_factor_rule"
            metadata["system_boundary_status"] = "included_external_factor_contribution"
            metadata["system_boundary_reason"] = "source_alignment_external_factor_contribution"
            metadata["resolution_decision"] = "accept"
            metadata["review_state"] = "external_factor_imputed"
            metadata["mapping_quality"] = metadata.get("mapping_quality") or "source_alignment_external_factor"
            copied["decision"] = "accept"
            copied["resolution_decision"] = "accept"
            copied["review_state"] = "external_factor_imputed"
            copied["mapping_quality"] = "source_alignment_external_factor"
            audit_records.append({
                "record_id": copied.get("record_id"),
                "flow_name": copied.get("flow_name"),
                "stage": copied.get("stage"),
                "amount": copied.get("amount"),
                "unit": copied.get("unit"),
                "status": "candidate_for_external_factor_contribution",
            })
        out.append(copied)
    return out, {
        "policy_version": "external_factor_inclusion_v1",
        "records_detected": len(audit_records),
        "records": audit_records,
        "note": "External-factor records are passed to BrightwayBackend as non-provider imputed contributions and are added to LCIA totals with explicit review metadata.",
    }


def _mark_resource_consumption_indicator_exclusions(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Exclude resource-use indicator rows from technosphere BW2 mapping.

    These rows are source-study inventory indicators, not provider demands. In
    an IPCC GWP run, keeping them in BW2 as technosphere exchanges can produce
    arbitrary provider matches and false optimization hotspots.
    """
    out: list[dict[str, Any]] = []
    audit_records: list[dict[str, Any]] = []
    for record in records:
        copied = deepcopy(record)
        if isinstance(copied, dict) and _is_resource_consumption_indicator(copied):
            metadata = _ensure_metadata_dict(copied)
            metadata["bw2_inclusion_status"] = "excluded"
            metadata["bw2_inclusion_reason"] = "resource_consumption_indicator_not_gwp_technosphere_exchange"
            metadata["resolution_decision_before_resource_indicator_exclusion"] = (
                metadata.get("resolution_decision")
                or copied.get("resolution_decision")
                or copied.get("decision")
            )
            metadata["review_state_before_resource_indicator_exclusion"] = (
                metadata.get("review_state")
                or copied.get("review_state")
            )
            metadata["resolution_decision"] = "exclude"
            metadata["review_state"] = "resource_consumption_indicator_excluded"
            metadata["calculation_policy"] = {
                **_ensure_dict(metadata.get("calculation_policy"), raw_key="raw_calculation_policy"),
                "include_in_mapping": False,
                "include_in_calculation": False,
                "calculation_route": "semantic_contract_excluded_non_external_exchange",
                "mapping_quality": "resource_consumption_indicator_not_gwp_exchange",
                "risk_level": None,
                "required_human_check": False,
                "policy_source": "bw2_ready_resource_consumption_indicator_gate",
            }
            copied["decision"] = "exclude"
            copied["resolution_decision"] = "exclude"
            copied["review_state"] = "resource_consumption_indicator_excluded"
            copied["mapping_eligible"] = False
            copied["requires_provider"] = False
            copied["requires_calculation"] = False
            copied["record_role"] = "informational_record"
            copied["semantic_class"] = (
                "water_consumption_indicator"
                if "water" in _norm(copied.get("flow_name") or copied.get("category") or copied.get("flow_type"))
                else "resource_consumption_indicator"
            )
            copied["semantic_category"] = copied["semantic_class"]
            for key in [
                "mapped_candidate_id",
                "candidate_id",
                "provider_id",
                "selected_candidate",
                "final_selected_provider",
                "provider",
                "canonical_provider",
            ]:
                copied[key] = None if key not in {"provider"} else {}
            audit_records.append({
                "record_id": copied.get("record_id"),
                "flow_name": copied.get("flow_name"),
                "flow_type": copied.get("flow_type"),
                "category": copied.get("category"),
                "amount": copied.get("amount"),
                "unit": copied.get("unit"),
                "status": "excluded_resource_consumption_indicator",
                "reason": metadata["bw2_inclusion_reason"],
            })
        out.append(copied)
    return out, {
        "policy_version": "resource_consumption_indicator_exclusion_v1",
        "records_detected": len(audit_records),
        "records": audit_records,
        "note": "Resource-consumption indicator rows are retained in audit metadata but excluded from technosphere BW2 exchanges for the current GWP LCIA method.",
    }


def _append_biosphere_records_after_governance(
    included_records: list[dict[str, Any]],
    allocated_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    included_ids = {str(r.get("record_id") or "") for r in included_records if isinstance(r, dict)}
    out = list(included_records)
    appended: list[dict[str, Any]] = []
    for record in allocated_records:
        if not isinstance(record, dict):
            continue
        rid = str(record.get("record_id") or "")
        if not rid or rid in included_ids or not _is_direct_emission(record):
            continue
        copied = deepcopy(record)
        metadata = _ensure_metadata_dict(copied)
        if metadata.get("bw2_inclusion_status") != "included_biosphere_candidate":
            continue
        metadata["system_boundary_status"] = "included_biosphere_exchange"
        metadata["system_boundary_reason"] = "direct_emission_biosphere_exchange"
        out.append(copied)
        included_ids.add(rid)
        appended.append({
            "record_id": copied.get("record_id"),
            "flow_name": copied.get("flow_name"),
            "stage": copied.get("stage"),
            "amount": copied.get("amount"),
            "unit": copied.get("unit"),
            "status": "appended_after_technosphere_governance",
        })
    return out, {
        "policy_version": "biosphere_append_after_governance_v1",
        "records_appended": len(appended),
        "records": appended,
    }


def _append_external_factor_records_after_governance(
    included_records: list[dict[str, Any]],
    allocated_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    included_ids = {str(r.get("record_id") or "") for r in included_records if isinstance(r, dict)}
    out = list(included_records)
    appended: list[dict[str, Any]] = []
    for record in allocated_records:
        if not isinstance(record, dict):
            continue
        rid = str(record.get("record_id") or "")
        if not rid or rid in included_ids or not _is_external_factor_record(record):
            continue
        copied = deepcopy(record)
        metadata = _ensure_metadata_dict(copied)
        metadata["bw2_inclusion_status"] = "included_external_factor"
        metadata["bw2_inclusion_reason"] = "source_alignment_external_factor_rule"
        metadata["system_boundary_status"] = "included_external_factor_contribution"
        metadata["system_boundary_reason"] = "source_alignment_external_factor_contribution"
        out.append(copied)
        included_ids.add(rid)
        appended.append({
            "record_id": copied.get("record_id"),
            "flow_name": copied.get("flow_name"),
            "stage": copied.get("stage"),
            "amount": copied.get("amount"),
            "unit": copied.get("unit"),
            "status": "appended_after_technosphere_governance",
        })
    return out, {
        "policy_version": "external_factor_append_after_governance_v1",
        "records_appended": len(appended),
        "records": appended,
    }


def _apply_coproduct_allocation(
    records: list[dict[str, Any]],
    *,
    coproduct_method: str,
    apply_allocation: bool,
    semantic_plan: dict[str, Any],
    normalization_report: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    method, selection = _resolve_coproduct_method(coproduct_method, semantic_plan=semantic_plan)
    method = method or "none_declared"

    audit = {
        "policy_version": "coproduct_policy_v2",
        "requested_method": coproduct_method,
        "resolved_method": method,
        "apply_allocation": bool(apply_allocation),
        "selection": selection,
        "status": "audit_only",
        "records_scaled": 0,
        "stage_factors": {},
        "global_factor": None,
        "warnings": [],
    }

    if method in {"none_declared", "none", "cutoff", "manual_review", ""}:
        audit["status"] = "not_applied_method_" + (method or "none_declared")
        return records, audit

    if not apply_allocation:
        audit["status"] = "not_applied_requires_explicit_apply_flag"
        audit["warnings"].append(
            "Co-product method was selected/recommended, but inputs were not scaled because --apply-coproduct-allocation was not set."
        )
        return records, audit

    out = deepcopy(records)

    if method == "energy":
        gf = _compute_global_energy_factor(out, normalization_report=normalization_report)
        audit["global_factor"] = gf
        if gf.get("status") != "applied":
            audit["status"] = gf.get("status")
            return out, audit

        factor = float(gf["factor"])
        for r in out:
            if _is_product_or_coproduct_output(r):
                continue
            metadata = _ensure_metadata_dict(r)
            if metadata.get("bw2_inclusion_status") == "excluded":
                continue
            amount = _safe_float(r.get("amount"))
            if amount is None:
                continue
            r["amount"] = f"{amount * factor:.12g}"
            metadata["coproduct_allocation"] = {
                "method": "energy",
                "factor": factor,
                "status": "applied",
            }
            audit["records_scaled"] += 1

        audit["status"] = "applied"
        return out, audit

    if method == "stage_energy":
        factors = _compute_stage_energy_factors(out, normalization_report=normalization_report)
        audit["stage_factors"] = factors

        for r in out:
            if _is_product_or_coproduct_output(r):
                continue

            metadata = _ensure_metadata_dict(r)
            if metadata.get("bw2_inclusion_status") == "excluded":
                continue

            stage = str(r.get("stage") or "unspecified_stage")
            factor_info = factors.get(stage)
            if not factor_info or not str(factor_info.get("status", "")).startswith("applied"):
                continue

            factor = float(factor_info.get("factor") or 1.0)
            amount = _safe_float(r.get("amount"))
            if amount is None:
                continue

            r["amount"] = f"{amount * factor:.12g}"
            metadata["coproduct_allocation"] = {
                "method": "stage_energy",
                "factor": factor,
                "stage": stage,
                "status": factor_info.get("status"),
                "factor_info": factor_info,
            }
            audit["records_scaled"] += 1

        audit["status"] = "applied" if audit["records_scaled"] > 0 else "not_applied_no_scalable_records"
        return out, audit

    audit["status"] = "not_applied_unsupported_method"
    audit["warnings"].append(f"Unsupported coproduct method: {method}")
    return out, audit



# N62F_MERGE_SOURCE_CREDIT_BEFORE_BW2_GATE_V1

def _n62f_norm(x: Any) -> str:
    return re.sub(r"\s+", " ", str(x or "").strip().lower())


def _n62f_record_id(rec: dict[str, Any]) -> str:
    return str(rec.get("record_id") or rec.get("row_id") or "").strip()


def _n62f_is_source_credit_record(rec: Any) -> bool:
    if not isinstance(rec, dict):
        return False

    rid = _n62f_record_id(rec)
    if rid.startswith("source_credit_"):
        return True

    md = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
    if isinstance(md.get("source_alignment_credit_rule"), dict):
        return True

    parts = [
        rec.get("semantic_category"),
        rec.get("semantic_class"),
    ]
    sc = rec.get("semantic_contract") if isinstance(rec.get("semantic_contract"), dict) else {}
    parts.extend([sc.get("semantic_class"), sc.get("calculation_route")])

    cp = rec.get("calculation_policy") if isinstance(rec.get("calculation_policy"), dict) else {}
    parts.extend([cp.get("calculation_route"), cp.get("mapping_quality"), cp.get("policy_source")])

    joined = _n62f_norm(" ".join(str(x or "") for x in parts))
    return (
        "source_alignment_avoided_product_credit" in joined
        or "source_alignment_generated_credit_exchange" in joined
    )


def _n62f_top_records(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, dict):
        for k in ["records", "requests", "mapping_records"]:
            if isinstance(obj.get(k), list):
                return [x for x in obj[k] if isinstance(x, dict)]
        structured = obj.get("structured_lci")
        if isinstance(structured, dict) and isinstance(structured.get("records"), list):
            return [x for x in structured["records"] if isinstance(x, dict)]
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    return []


def _n62f_quality(rec: dict[str, Any]) -> int:
    score = 0
    if rec.get("mapped_candidate_id"):
        score += 100
    if rec.get("decision") == "accept" or rec.get("resolution_decision") == "accept":
        score += 30
    if rec.get("review_state") in ACCEPTED_REVIEW_STATES:
        score += 30
    if rec.get("semantic_category") == "source_alignment_avoided_product_credit":
        score += 20
    if rec.get("semantic_class") == "source_alignment_avoided_product_credit":
        score += 20

    md = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
    if isinstance(md.get("source_alignment_credit_rule"), dict):
        score += 20
    if isinstance(md.get("semantic_contract"), dict):
        score += 10

    if rec.get("amount") not in {None, ""}:
        score += 5
    if rec.get("unit") not in {None, ""}:
        score += 5

    return score


def _n62f_merge_nonempty_fields(dst: dict[str, Any], src: dict[str, Any]) -> None:
    preferred_keys = [
        "record_id", "row_id",
        "flow_name", "raw_flow_name",
        "amount", "unit",
        "flow_type", "direction",
        "semantic_category", "semantic_class",
        "decision", "resolution_decision", "review_state",
        "mapping_quality", "risk_level",
        "mapped_candidate_id", "provider_id", "provider_name",
        "reference_product_name", "reference_unit",
        "final_mapping_gate", "calculation_policy",
        "semantic_contract",
        "can_enter_bw2", "status_reason",
    ]

    for k in preferred_keys:
        v = src.get(k)
        if v is not None and v != "":
            dst[k] = deepcopy(v)

    smd = src.get("metadata") if isinstance(src.get("metadata"), dict) else {}
    if smd:
        dmd = dst.get("metadata") if isinstance(dst.get("metadata"), dict) else {}
        merged = dict(dmd)
        for k, v in smd.items():
            if v is not None and v != "":
                merged[k] = deepcopy(v)
        dst["metadata"] = merged


def _n62f_merge_source_credit_before_gate(
    mapped_records: list[dict[str, Any]],
    original_records: list[dict[str, Any]],
    step1_summary: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Ensure generated source-credit exchanges survive into the BW2 source gate.

    _records_with_mapping_metadata() can rebuild records from the input bundle
    and step1 mapping summary. This helper restores source_credit_* records from
    both sources before source allocation checks run.
    """
    out = mapped_records
    existing_by_id = {
        _n62f_record_id(r): r
        for r in out
        if isinstance(r, dict) and _n62f_record_id(r)
    }

    candidates: dict[str, dict[str, Any]] = {}
    candidate_sources: dict[str, str] = {}

    source_sets = [
        ("mapped_records_premerge", mapped_records),
        ("step1_summary", _n62f_top_records(step1_summary)),
        ("original_bundle_records", original_records),
    ]

    for source_name, rows in source_sets:
        for r in rows:
            if not _n62f_is_source_credit_record(r):
                continue
            rid = _n62f_record_id(r)
            if not rid:
                continue
            current = candidates.get(rid)
            if current is None or _n62f_quality(r) > _n62f_quality(current):
                candidates[rid] = deepcopy(r)
                candidate_sources[rid] = source_name

    merged_existing = 0
    appended_missing = 0

    for rid, best in candidates.items():
        if rid in existing_by_id:
            _n62f_merge_nonempty_fields(existing_by_id[rid], best)
            merged_existing += 1
        else:
            out.append(deepcopy(best))
            existing_by_id[rid] = out[-1]
            appended_missing += 1

    audit_after = source_credit_audit_from_records(out)

    return out, {
        "schema_version": "source_credit_pre_bw2_gate_merge_audit_v1",
        "candidate_count": len(candidates),
        "candidate_sources": candidate_sources,
        "merged_existing": merged_existing,
        "appended_missing": appended_missing,
        "source_credit_audit_after_merge": audit_after,
        "status": "merged_or_confirmed" if candidates else "no_source_credit_candidates_found",
    }



# N62G_SOURCE_CREDIT_BW2_INCLUSION_CANONICALIZATION_V1

def _n62g_has_value(v: Any) -> bool:
    return v is not None and v != ""


def _n62g_first_nonempty(*values: Any) -> Any:
    for v in values:
        if _n62g_has_value(v):
            return v
    return None


def _n62g_metadata(rec: dict[str, Any]) -> dict[str, Any]:
    return _ensure_metadata_dict(rec)


def _n62g_canonicalize_one_source_credit_for_bw2(rec: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Write accepted source-credit top-level fields into metadata.

    System-boundary governance uses metadata.bw2_inclusion_status, not top-level
    decision/review_state. Source-credit records appended by N62F may have valid
    top-level mapping fields but no migrated metadata, so they must be
    canonicalized before apply_system_boundary_governance().
    """
    if not isinstance(rec, dict) or not _n62f_is_source_credit_record(rec):
        return False, {}

    md = _n62g_metadata(rec)

    decision = str(_n62g_first_nonempty(
        rec.get("decision"),
        rec.get("resolution_decision"),
        md.get("resolution_decision"),
    ) or "").strip().lower()

    review_state = str(_n62g_first_nonempty(
        rec.get("review_state"),
        md.get("review_state"),
    ) or "").strip().lower()

    mapped_candidate_id = _n62g_first_nonempty(
        rec.get("mapped_candidate_id"),
        rec.get("provider_id"),
        md.get("mapped_candidate_id"),
        md.get("provider_id"),
    )

    calculation_policy = rec.get("calculation_policy") if isinstance(rec.get("calculation_policy"), dict) else None
    if calculation_policy is None and isinstance(md.get("calculation_policy"), dict):
        calculation_policy = md.get("calculation_policy")

    include_in_calculation = True
    if isinstance(calculation_policy, dict) and calculation_policy.get("include_in_calculation") is False:
        include_in_calculation = False

    accepted_like = (
        decision == "accept"
        or review_state in ACCEPTED_REVIEW_STATES
        or bool(mapped_candidate_id)
        or (isinstance(calculation_policy, dict) and calculation_policy.get("include_in_calculation") is True)
    )

    if not accepted_like or not mapped_candidate_id or not include_in_calculation:
        return False, {
            "record_id": _n62f_record_id(rec),
            "status": "not_canonicalized",
            "decision": decision,
            "review_state": review_state,
            "mapped_candidate_id": mapped_candidate_id,
            "include_in_calculation": include_in_calculation,
        }

    provider_name = _n62g_first_nonempty(
        rec.get("provider_name"),
        md.get("provider_name"),
        rec.get("mapped_dataset"),
        md.get("mapped_dataset"),
    )
    reference_product_name = _n62g_first_nonempty(
        rec.get("reference_product_name"),
        md.get("reference_product_name"),
    )

    if not isinstance(calculation_policy, dict):
        calculation_policy = {
            "include_in_calculation": True,
            "include_in_mapping": True,
            "calculation_route": "brightway2",
            "mapping_quality": "direct",
            "risk_level": "low",
            "policy_source": "n62g_source_credit_bw2_inclusion_canonicalization",
            "required_human_check": False,
        }
    else:
        calculation_policy = dict(calculation_policy)
        calculation_policy["include_in_calculation"] = True
        calculation_policy.setdefault("include_in_mapping", True)
        calculation_policy.setdefault("calculation_route", "brightway2")
        calculation_policy.setdefault("policy_source", "n62g_source_credit_bw2_inclusion_canonicalization")

    # Top-level fields.
    rec["decision"] = "accept"
    rec["review_state"] = review_state if review_state in ACCEPTED_REVIEW_STATES else "direct_accept"
    rec["mapped_candidate_id"] = mapped_candidate_id
    rec["provider_id"] = _n62g_first_nonempty(rec.get("provider_id"), mapped_candidate_id)
    rec["semantic_category"] = rec.get("semantic_category") or "source_alignment_avoided_product_credit"
    rec["semantic_class"] = rec.get("semantic_class") or "source_alignment_avoided_product_credit"
    rec["calculation_policy"] = calculation_policy
    if provider_name:
        rec["provider_name"] = provider_name
    if reference_product_name:
        rec["reference_product_name"] = reference_product_name
    if rec.get("direction") in {None, ""}:
        rec["direction"] = "input"
    if rec.get("flow_type") in {None, ""}:
        rec["flow_type"] = "technosphere_input"

    # Metadata fields required by _is_accepted_for_bw2() and system boundary.
    md["resolution_decision"] = "accept"
    md["review_state"] = rec["review_state"]
    md["mapped_candidate_id"] = mapped_candidate_id
    md["provider_id"] = rec.get("provider_id")
    md["provider_resolution_status"] = "resolved"
    md["bw2_inclusion_status"] = "included"
    md["bw2_inclusion_reason"] = "accepted_source_alignment_credit_for_bw2"
    md["calculation_policy"] = calculation_policy
    md["semantic_category"] = rec["semantic_category"]
    md["semantic_class"] = rec["semantic_class"]

    if provider_name:
        md["provider_name"] = provider_name
        md["mapped_dataset"] = provider_name
    if reference_product_name:
        md["reference_product_name"] = reference_product_name

    if isinstance(rec.get("semantic_contract"), dict) and not isinstance(md.get("semantic_contract"), dict):
        md["semantic_contract"] = deepcopy(rec.get("semantic_contract"))

    md["source_credit_bw2_inclusion_canonicalization"] = {
        "status": "canonicalized",
        "source": "n62g_source_credit_bw2_inclusion_canonicalization",
        "record_id": _n62f_record_id(rec),
        "mapped_candidate_id": mapped_candidate_id,
        "provider_name": provider_name,
        "reference_product_name": reference_product_name,
        "bw2_inclusion_status": md["bw2_inclusion_status"],
        "bw2_inclusion_reason": md["bw2_inclusion_reason"],
    }

    return True, md["source_credit_bw2_inclusion_canonicalization"]


def _n62g_canonicalize_source_credit_records_for_bw2(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    out = records
    audit_records: list[dict[str, Any]] = []
    changed = 0
    detected = 0

    for rec in out:
        if not isinstance(rec, dict) or not _n62f_is_source_credit_record(rec):
            continue
        detected += 1
        ok, item = _n62g_canonicalize_one_source_credit_for_bw2(rec)
        if ok:
            changed += 1
        if item:
            audit_records.append(item)

    return out, {
        "schema_version": "source_credit_bw2_inclusion_canonicalization_audit_v1",
        "detected_source_credit_records": detected,
        "canonicalized_records": changed,
        "records": audit_records,
        "status": "canonicalized" if changed else ("detected_but_not_canonicalized" if detected else "no_source_credit_records"),
    }



# N65_BW2_READY_BUNDLE_SCHEMA_CANONICALIZATION_V1

def _n65_first_nonempty(*values: Any) -> Any:
    for v in values:
        if v is not None and v != "":
            return v
    return None


def _n65_canonicalize_bw2_ready_record_schema(
    rec: dict[str, Any],
    *,
    default_process_name: Any = None,
    default_stage: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ensure every final BW2-ready record satisfies run_bundle.py schema.

    This is a final output contract, not a row-specific patch. The BW2 runner
    expects structured_lci.records[*].flow_name to exist. Earlier stages may
    carry raw_flow_name/canonical_flow_name/provider_name instead, especially
    for generated source-credit records. Normalize those aliases here.
    """
    if not isinstance(rec, dict):
        return rec, {"status": "not_dict"}

    md = _ensure_metadata_dict(rec)

    record_id = _n65_first_nonempty(rec.get("record_id"), rec.get("row_id"), md.get("record_id"))
    flow_name = _n65_first_nonempty(
        rec.get("flow_name"),
        rec.get("raw_flow_name"),
        rec.get("canonical_flow_name"),
        rec.get("name"),
        md.get("flow_name"),
        md.get("raw_flow_name"),
        md.get("canonical_flow_name"),
    )

    # Last-resort fallback for generated source-credit records: use provider
    # name only if no exchange name exists.
    if not flow_name and str(record_id or "").startswith("source_credit_"):
        flow_name = _n65_first_nonempty(
            rec.get("provider_name"),
            md.get("provider_name"),
            rec.get("mapped_dataset"),
            md.get("mapped_dataset"),
            record_id,
        )

    changed_fields: list[str] = []

    if record_id and not rec.get("record_id"):
        rec["record_id"] = record_id
        changed_fields.append("record_id")

    if flow_name and not rec.get("flow_name"):
        rec["flow_name"] = flow_name
        changed_fields.append("flow_name")

    if flow_name and not rec.get("raw_flow_name"):
        rec["raw_flow_name"] = flow_name
        changed_fields.append("raw_flow_name")

    if flow_name and not rec.get("canonical_flow_name"):
        rec["canonical_flow_name"] = flow_name
        changed_fields.append("canonical_flow_name")

    # N65B_RUN_BUNDLE_SCHEMA_COMPLETE_V1
    # run_bundle.py constructs LCIRecord with both stage and process_name.
    # Generated records, especially source-alignment credits, may not have
    # these aliases unless we canonicalize them here.
    process_name = _n65_first_nonempty(
        rec.get("process_name"),
        rec.get("process"),
        md.get("process_name"),
        md.get("process"),
        default_process_name,
        rec.get("stage"),
        flow_name,
    )
    if process_name and not rec.get("process_name"):
        rec["process_name"] = process_name
        changed_fields.append("process_name")

    stage = _n65_first_nonempty(
        rec.get("stage"),
        md.get("stage"),
        default_stage,
        rec.get("process_name"),
        process_name,
        "foreground",
    )
    if stage and not rec.get("stage"):
        rec["stage"] = stage
        changed_fields.append("stage")

    if rec.get("amount") is None and md.get("amount") is not None:
        rec["amount"] = md.get("amount")
        changed_fields.append("amount")

    if not rec.get("unit") and md.get("unit"):
        rec["unit"] = md.get("unit")
        changed_fields.append("unit")

    cp = rec.get("calculation_policy") if isinstance(rec.get("calculation_policy"), dict) else {}
    route = _norm(cp.get("calculation_route") or md.get("calculation_route"))

    if not rec.get("direction"):
        # In final BW2 bundle, accepted provider exchanges and biosphere inputs
        # are represented as input exchanges into the foreground process.
        rec["direction"] = "input"
        changed_fields.append("direction")

    if not rec.get("flow_type"):
        if "biosphere" in route or _norm(rec.get("review_state") or md.get("review_state")) == "biosphere_exchange_candidate":
            rec["flow_type"] = "biosphere"
        else:
            rec["flow_type"] = "technosphere_input"
        changed_fields.append("flow_type")

    # Keep metadata aliases consistent for downstream tools that read metadata.
    if rec.get("flow_name") and not md.get("flow_name"):
        md["flow_name"] = rec.get("flow_name")
    if rec.get("raw_flow_name") and not md.get("raw_flow_name"):
        md["raw_flow_name"] = rec.get("raw_flow_name")
    if rec.get("record_id") and not md.get("record_id"):
        md["record_id"] = rec.get("record_id")
    if rec.get("process_name") and not md.get("process_name"):
        md["process_name"] = rec.get("process_name")
    if rec.get("stage") and not md.get("stage"):
        md["stage"] = rec.get("stage")

    missing_required = [
        k for k in ["record_id", "stage", "flow_name", "flow_type", "direction", "amount", "unit", "process_name"]
        if rec.get(k) is None or rec.get(k) == ""
    ]

    audit = {
        "record_id": rec.get("record_id"),
        "flow_name": rec.get("flow_name"),
        "changed_fields": changed_fields,
        "missing_required_fields_after": missing_required,
        "status": "ok" if not missing_required else "missing_required_fields",
    }

    md["bw2_ready_schema_canonicalization"] = audit
    return rec, audit


def _n65_canonicalize_bw2_ready_records_schema(
    records: list[dict[str, Any]],
    *,
    default_process_name: Any = None,
    default_stage: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    out: list[dict[str, Any]] = []
    audit_records: list[dict[str, Any]] = []
    missing_after: list[dict[str, Any]] = []
    changed_count = 0

    for r in records:
        if not isinstance(r, dict):
            out.append(r)
            missing_after.append({"status": "not_dict"})
            continue

        nr, audit = _n65_canonicalize_bw2_ready_record_schema(
            r,
            default_process_name=default_process_name,
            default_stage=default_stage,
        )
        out.append(nr)
        if audit.get("changed_fields"):
            changed_count += 1
            audit_records.append(audit)
        if audit.get("missing_required_fields_after"):
            missing_after.append(audit)

    return out, {
        "schema_version": "bw2_ready_record_schema_canonicalization_v1",
        "records_total": len(records),
        "records_changed": changed_count,
        "records_missing_required_after": len(missing_after),
        "changed_records": audit_records[:200],
        "missing_required_records": missing_after[:200],
        "status": "pass" if not missing_after else "fail_missing_required_fields",
    }


def build_bw2_ready_bundle(
    original_bundle: dict[str, Any],
    step1_summary: dict[str, Any],
    *,
    include_non_accepted: bool = False,
    system_boundary_policy: dict[str, Any] | None = None,
    coproduct_method: str = "auto",
    apply_coproduct_allocation: bool = True,
    semantic_plan: dict[str, Any] | None = None,
    normalization_report: dict[str, Any] | None = None,
    conversion_resolution: dict[str, Any] | None = None,
    case_id: str | None = None,
    source_alignment_config: str | Path | None = None,
    source_alignment_strict: bool = True,
) -> dict[str, Any]:
    payload = deepcopy(original_bundle)
    structured = payload.get("structured_lci") or {}
    records = structured.get("records") or []

    for rec in records:
        if isinstance(rec, dict):
            _ensure_metadata_dict(rec)

    # Attach conversion-gap resolution records to each LCI row before mapping
    # metadata migration. This makes assumptions and invalid conversions visible
    # to governance, system-boundary audit, BW2 backend, and result validity.
    conversion_resolution = conversion_resolution or {}
    conversion_gaps_by_id: dict[str, list[dict[str, Any]]] = {}
    for gap in conversion_resolution.get("gaps") or []:
        if isinstance(gap, dict) and gap.get("record_id"):
            conversion_gaps_by_id.setdefault(str(gap.get("record_id")), []).append(gap)
    for rec in records:
        if not isinstance(rec, dict):
            continue
        rid = str(rec.get("record_id") or "")
        gaps = conversion_gaps_by_id.get(rid) or []
        if not gaps:
            continue
        meta = _ensure_metadata_dict(rec)
        meta["conversion_gap_resolution"] = {"gaps": gaps}
        if any(g.get("assumption_required") for g in gaps if isinstance(g, dict)):
            meta["conversion_assumption_required"] = True
            meta["result_grade_effect"] = "screening_with_assumption"
        if any(g.get("status") == "blocked_invalid_conversion" for g in gaps if isinstance(g, dict)):
            meta["bw2_inclusion_status"] = "excluded"
            meta["bw2_inclusion_reason"] = "blocked_invalid_conversion_gap"

    req_index = _index_requests(step1_summary)

    mapped_records, mapping_gate_audit = _records_with_mapping_metadata(
        records,
        req_index,
        include_non_accepted=include_non_accepted,
    )

    # N62F_MERGE_SOURCE_CREDIT_BEFORE_BW2_GATE_V1
    mapped_records, source_credit_pre_bw2_gate_merge_audit = _n62f_merge_source_credit_before_gate(
        mapped_records,
        records,
        step1_summary,
    )

    # N62G_SOURCE_CREDIT_BW2_INCLUSION_CANONICALIZATION_V1
    mapped_records, source_credit_bw2_inclusion_canonicalization_audit = _n62g_canonicalize_source_credit_records_for_bw2(
        mapped_records
    )

    # SOURCE_ALIGNMENT_EXECUTION_GATE_PATCH_V1
    source_allocation_audit = {"status": "not_checked"}
    source_alignment_audit = {"source_faithfulness_status": "not_checked"}
    try:
        resolved_case_id, resolved_config_path, resolved_config = resolve_source_alignment_config(
            case_id=case_id,
            config_path=source_alignment_config,
            project_root=Path.cwd(),
        )
        mapped_records, source_allocation_audit = apply_source_allocation_contract_to_records(
            mapped_records,
            case_id=resolved_case_id,
            config_path=resolved_config_path,
            project_root=Path.cwd(),
            semantic_plan=semantic_plan or {},
            dry_run=False,
        )
        # N62_GENERAL_SOURCE_CREDIT_ENGINE_V1
        payload_metadata_for_credit = _ensure_dict(payload.get("metadata"), raw_key="raw_payload_metadata")
        credit_rule_audit = payload_metadata_for_credit.get("source_alignment_credit_rule_audit")
        if isinstance(credit_rule_audit, dict):
            source_allocation_audit["source_credit_rule_audit"] = credit_rule_audit

        source_alignment_audit = build_source_alignment_audit(
            case_id=resolved_case_id,
            config_path=resolved_config_path,
            config=resolved_config,
            source_allocation_audit=source_allocation_audit,
            strict=source_alignment_strict,
        )
        print("source_allocation_contract_status:", source_allocation_audit.get("status"))
        print("source_allocation_records_scaled:", source_allocation_audit.get("records_scaled"))
        if source_allocation_audit.get("stage_factor_counts"):
            print("source_allocation_stage_factor_counts:", source_allocation_audit.get("stage_factor_counts"))
        print("source_faithfulness_status:", source_alignment_audit.get("source_faithfulness_status"))
        if source_alignment_audit.get("strict_failure"):
            raise RuntimeError(
                "Source-alignment strict failure: "
                + str(source_alignment_audit.get("source_faithfulness_status"))
                + " | "
                + str((source_alignment_audit.get("decision") or {}).get("reason"))
            )
    except RuntimeError:
        raise
    except Exception as e:
        source_allocation_audit = {"status": "error_nonfatal", "error": repr(e)}
        source_alignment_audit = {"source_faithfulness_status": "error_nonfatal", "error": repr(e)}
        print("source_alignment_execution_gate_status: error_nonfatal", repr(e))
    # END_SOURCE_ALIGNMENT_EXECUTION_GATE_PATCH_V1

    relation_filtered_records, normalization_relation_audit = _mark_normalization_relation_exclusions(
        mapped_records,
        normalization_report=normalization_report or {},
    )

    resource_filtered_records, resource_indicator_audit = _mark_resource_consumption_indicator_exclusions(
        relation_filtered_records
    )

    biosphere_prepared_records, biosphere_inclusion_audit = _prepare_biosphere_records_for_backend(
        resource_filtered_records
    )

    external_factor_prepared_records, external_factor_inclusion_audit = _prepare_external_factor_records_for_backend(
        biosphere_prepared_records
    )

    allocated_records, coproduct_audit = _apply_coproduct_allocation(
        external_factor_prepared_records,
        coproduct_method=coproduct_method,
        apply_allocation=apply_coproduct_allocation,
        semantic_plan=semantic_plan or {},
        normalization_report=normalization_report or {},
    )

    policy = system_boundary_policy or load_system_boundary_policy(None)
    included_records, system_boundary_audit = apply_system_boundary_governance(
        allocated_records,
        policy=policy,
    )

    included_records, biosphere_append_audit = _append_biosphere_records_after_governance(
        included_records,
        allocated_records,
    )

    included_records, external_factor_append_audit = _append_external_factor_records_after_governance(
        included_records,
        allocated_records,
    )

    # N65_BW2_READY_BUNDLE_SCHEMA_CANONICALIZATION_V1
    # N65B_RUN_BUNDLE_SCHEMA_COMPLETE_V1
    default_process_name_for_run_bundle = _n65_first_nonempty(
        structured.get("process_name"),
        structured.get("product_name"),
        payload.get("product_name"),
        "foreground_process",
    )
    default_stage_for_run_bundle = _n65_first_nonempty(
        structured.get("stage"),
        default_process_name_for_run_bundle,
        "foreground",
    )
    included_records, bw2_ready_schema_canonicalization_audit = _n65_canonicalize_bw2_ready_records_schema(
        included_records,
        default_process_name=default_process_name_for_run_bundle,
        default_stage=default_stage_for_run_bundle,
    )

    structured["records"] = included_records
    payload["structured_lci"] = structured

    payload_metadata = _ensure_dict(payload.get("metadata"), raw_key="raw_payload_metadata")
    payload["metadata"] = payload_metadata

    system_boundary_audit["normalization_relation_audit"] = normalization_relation_audit
    system_boundary_audit["resource_consumption_indicator_audit"] = resource_indicator_audit
    system_boundary_audit["biosphere_exchange_inclusion_audit"] = biosphere_inclusion_audit
    system_boundary_audit["biosphere_append_audit"] = biosphere_append_audit
    system_boundary_audit["external_factor_inclusion_audit"] = external_factor_inclusion_audit
    system_boundary_audit["external_factor_append_audit"] = external_factor_append_audit
    system_boundary_audit["coproduct_policy_audit"] = coproduct_audit
    # N62F_MERGE_SOURCE_CREDIT_BEFORE_BW2_GATE_V1
    system_boundary_audit["source_credit_pre_bw2_gate_merge_audit"] = source_credit_pre_bw2_gate_merge_audit
    # N62G_SOURCE_CREDIT_BW2_INCLUSION_CANONICALIZATION_V1
    system_boundary_audit["source_credit_bw2_inclusion_canonicalization_audit"] = source_credit_bw2_inclusion_canonicalization_audit
    # N65_BW2_READY_BUNDLE_SCHEMA_CANONICALIZATION_V1
    system_boundary_audit["bw2_ready_schema_canonicalization_audit"] = bw2_ready_schema_canonicalization_audit
    system_boundary_audit["conversion_gap_resolution"] = {
        "schema_version": (conversion_resolution or {}).get("schema_version"),
        "result_class_effect": (conversion_resolution or {}).get("result_class_effect"),
        "assumption_count": (conversion_resolution or {}).get("assumption_count"),
        "unresolved_conversion_gap_count": (conversion_resolution or {}).get("unresolved_conversion_gap_count"),
    }
    system_boundary_audit["allocation_audit"] = {
        **(system_boundary_audit.get("allocation_audit") or {}),
        "coproduct_policy_v2": coproduct_audit,
        "normalization_relation_exclusion_v1": normalization_relation_audit,
        "resource_consumption_indicator_exclusion_v1": resource_indicator_audit,
    }
    system_boundary_audit["source_allocation_contract_audit"] = source_allocation_audit
    system_boundary_audit["source_alignment_audit"] = source_alignment_audit
    # N62_GENERAL_SOURCE_CREDIT_ENGINE_V1
    if isinstance(payload_metadata.get("source_alignment_credit_rule_audit"), dict):
        system_boundary_audit["source_alignment_credit_rule_audit"] = payload_metadata.get("source_alignment_credit_rule_audit")
    if isinstance(payload_metadata.get("source_alignment_external_factor_rule_audit"), dict):
        system_boundary_audit["source_alignment_external_factor_rule_audit"] = payload_metadata.get("source_alignment_external_factor_rule_audit")

    payload_metadata["bw2_mapping_migration"] = {
        **mapping_gate_audit,
        "step": "step2_bundle_assembly_accept_only_hard_gate_plus_system_boundary_governance",
        "records_accepted_for_bw2_before_system_boundary": mapping_gate_audit.get("records_accepted_by_mapping_gate"),
        "records_accepted_for_bw2_after_system_boundary": len(included_records),
        "records_omitted_from_bw2": system_boundary_audit.get("excluded_records_total"),
        "system_boundary_governance_enabled": True,
        "system_boundary_policy_version": system_boundary_audit.get("policy_version"),
        "metadata_guard_enabled": True,
        "coproduct_method": coproduct_method,
        "apply_coproduct_allocation": apply_coproduct_allocation,
        "coproduct_policy_status": coproduct_audit.get("status"),
        "coproduct_records_scaled": coproduct_audit.get("records_scaled"),
        "normalization_relation_records_excluded": normalization_relation_audit.get("records_detected"),
        "resource_consumption_indicator_records_excluded": resource_indicator_audit.get("records_detected"),
        "biosphere_exchange_records_detected": biosphere_inclusion_audit.get("records_detected"),
        "biosphere_exchange_records_appended": biosphere_append_audit.get("records_appended"),
        "external_factor_records_detected": external_factor_inclusion_audit.get("records_detected"),
        "external_factor_records_appended": external_factor_append_audit.get("records_appended"),
        "conversion_assumption_count": (conversion_resolution or {}).get("assumption_count"),
        "conversion_unresolved_gap_count": (conversion_resolution or {}).get("unresolved_conversion_gap_count"),
        "conversion_result_class_effect": (conversion_resolution or {}).get("result_class_effect"),
        "source_faithfulness_status": source_alignment_audit.get("source_faithfulness_status"),
        "source_alignment_strict_failure": source_alignment_audit.get("strict_failure"),
    }

    payload_metadata["system_boundary_audit"] = system_boundary_audit
    payload_metadata["source_alignment_audit"] = source_alignment_audit
    payload_metadata["source_allocation_contract_audit"] = source_allocation_audit

    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-bundle", required=True)
    parser.add_argument("--step1-summary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--include-non-accepted", action="store_true")
    parser.add_argument("--system-boundary-config", default=None)

    parser.add_argument(
        "--coproduct-method",
        default="auto",
        choices=["none_declared", "none", "cutoff", "energy", "stage_energy", "auto", "manual_review"],
    )
    parser.add_argument(
        "--apply-coproduct-allocation",
        dest="apply_coproduct_allocation",
        action="store_true",
        default=True,
        help="Scale foreground input amounts using the selected or auto co-product method. Enabled by default.",
    )
    parser.add_argument(
        "--no-coproduct-allocation",
        dest="apply_coproduct_allocation",
        action="store_false",
        help="Disable co-product allocation scaling and keep audit-only behavior.",
    )
    parser.add_argument("--semantic-plan", default=None)
    parser.add_argument("--normalization-report", default=None)
    parser.add_argument("--conversion-resolution", default=None)
    parser.add_argument("--case-id", default=None, help="Explicit benchmark/runtime case id for source-alignment config resolution.")
    parser.add_argument("--source-alignment-config", default=None, help="Explicit YAML/JSON config path for source-alignment contract.")
    parser.add_argument("--no-source-alignment-strict", action="store_true", help="Do not fail-fast on source-alignment unsupported/pending methods.")

    args = parser.parse_args()

    original_bundle = _load_json(args.input_bundle)
    step1_summary = _load_json(args.step1_summary)
    policy = load_system_boundary_policy(args.system_boundary_config)
    semantic_plan = _load_json(args.semantic_plan)
    normalization_report = _load_normalization_report(args.normalization_report)
    conversion_resolution = _load_json(args.conversion_resolution)

    result = build_bw2_ready_bundle(
        original_bundle,
        step1_summary,
        include_non_accepted=bool(args.include_non_accepted),
        system_boundary_policy=policy,
        coproduct_method=args.coproduct_method,
        apply_coproduct_allocation=bool(args.apply_coproduct_allocation),
        semantic_plan=semantic_plan,
        normalization_report=normalization_report,
        conversion_resolution=conversion_resolution,
        case_id=args.case_id,
        source_alignment_config=args.source_alignment_config,
        source_alignment_strict=not bool(args.no_source_alignment_strict),
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    info = result.get("metadata", {}).get("bw2_mapping_migration", {})
    sb = result.get("metadata", {}).get("system_boundary_audit", {})
    cp = sb.get("coproduct_policy_audit") or {}
    nr = sb.get("normalization_relation_audit") or {}
    bi = sb.get("biosphere_exchange_inclusion_audit") or {}
    ba = sb.get("biosphere_append_audit") or {}

    print("Saved:", out)
    print("records_total_original:", info.get("records_total_original"))
    print("records_migrated:", info.get("records_migrated"))
    print("records_accepted_by_mapping_gate:", info.get("records_accepted_by_mapping_gate"))
    print("records_accepted_for_bw2_after_system_boundary:", info.get("records_accepted_for_bw2_after_system_boundary"))
    print("records_omitted_from_bw2:", info.get("records_omitted_from_bw2"))
    print("records_without_step1_request:", info.get("records_without_step1_request"))
    print("metadata_guard_enabled:", info.get("metadata_guard_enabled"))
    print("system_boundary_policy_version:", sb.get("policy_version"))
    print("cutoff_records_count:", sb.get("cutoff_records_count"))
    print("coproduct_records_count:", sb.get("coproduct_records_count"))
    print("biosphere_records_count:", sb.get("biosphere_records_count"))
    print("mapping_excluded_records_count:", sb.get("mapping_excluded_records_count"))

    print("normalization_relation_records_excluded:", nr.get("records_detected"))
    if nr.get("excluded_records"):
        print("normalization relation excluded records:")
        for item in nr.get("excluded_records") or []:
            print(f"  - {item.get('record_id')} | {item.get('flow_name')} | {item.get('reason')}")

    print("biosphere_exchange_records_detected:", bi.get("records_detected"))
    print("biosphere_exchange_records_appended:", ba.get("records_appended"))
    if bi.get("records"):
        print("biosphere exchange candidate records:")
        for item in bi.get("records") or []:
            print(f"  - {item.get('record_id')} | {item.get('flow_name')} | {item.get('status')}")

    print("coproduct_method:", cp.get("resolved_method"))
    print("coproduct_apply_allocation:", cp.get("apply_allocation"))
    print("coproduct_policy_status:", cp.get("status"))
    print("coproduct_records_scaled:", cp.get("records_scaled"))

    if cp.get("warnings"):
        print("coproduct_warnings:")
        for w in cp.get("warnings") or []:
            print("  -", w)

    alloc = sb.get("allocation_audit") or {}
    print("allocation_mode:", alloc.get("mode"))
    print("allocation_factor:", alloc.get("allocation_factor"))

    if alloc.get("warning"):
        print("allocation_warning:", alloc.get("warning"))

    excluded = (sb.get("excluded_flow_audit") or {}).get("excluded_records") or []
    if excluded:
        print("\nexcluded records:")
        for item in excluded:
            print(
                f"- {item.get('record_id')} | {item.get('flow_name')} | "
                f"decision={item.get('resolution_decision')} | "
                f"review_state={item.get('review_state')} | reason={item.get('reason')}"
            )


if __name__ == "__main__":
    main()

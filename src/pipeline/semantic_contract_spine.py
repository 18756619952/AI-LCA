from __future__ import annotations

import json
from typing import Any, Dict


CONTRACT_SCHEMA = "semantic_contract_spine_v1"

STRUCTURAL_ROLES = {
    "product_output",
    "foreground_product_output",
    "coproduct_output",
    "normalization_intermediate",
    "foreground_connector",
    "foreground_internal_connector",
    "informational_record",
    "context_or_indicator",
    "conversion_or_yield_relation",
    "coproduct_allocation_relation",
    "internal_recycle_or_onsite_supply",
    "scenario_driver_or_parameter",
}

STRUCTURAL_SEMANTIC_CLASSES = {
    "target_product_output",
    "co_product_output",
    "foreground_connector_or_normalization_relation",
    "foreground_internal_connector",
    "internal_intermediate",
    "internal_material_transfer",
    "normalization_relation",
    "conversion_chain_relation",
    "water_consumption_indicator",
    "resource_consumption_indicator",
    "solid_waste_inventory_indicator",
    "ambient_air_input",
    "informational_record",
}

COMPUTABLE_PROVIDER_PATHS = {
    "direct_database_mapping",
    "proxy_database_mapping",
    "provider_mapping_required",
    "brightway2",
}

BIOSPHERE_PATHS = {
    "biosphere_flow_mapping",
    "brightway2_biosphere_exchange",
    "lci_sg_biosphere_exchange",
}

EXTERNAL_FACTOR_PATHS = {
    "literature_imputed_factor",
    "engineering_estimate_factor",
    "source_alignment_external_factor",
}


def lower(x: Any) -> str:
    return str(x or "").strip().lower()


def as_dict(x: Any) -> Dict[str, Any]:
    if isinstance(x, dict):
        return x
    if isinstance(x, str):
        try:
            y = json.loads(x)
            return y if isinstance(y, dict) else {}
        except Exception:
            return {}
    return {}


def get_nested(d: Dict[str, Any], *paths: str) -> Any:
    for path in paths:
        cur: Any = d
        ok = True
        for part in path.split("."):
            if not isinstance(cur, dict) or part not in cur:
                ok = False
                break
            cur = cur[part]
        if ok and cur not in (None, "", [], {}):
            return cur
    return None


def record_id_of(d: Dict[str, Any]) -> str:
    return str(get_nested(d, "record_id", "id", "row_id", "source_record_id", "context_pack.record_id", "input_record.record_id") or "")


def flow_name_of(d: Dict[str, Any]) -> str:
    return str(get_nested(d, "flow_name", "raw_flow_name", "canonical_flow_name", "name", "context_pack.flow_name", "input_record.flow_name") or "")


def normalize_explicit_contract(c: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(c)
    semantic_class = lower(out.get("semantic_class") or out.get("semantic_category"))
    if semantic_class in STRUCTURAL_SEMANTIC_CLASSES and not out.get("biosphere_route") and not out.get("external_factor_route"):
        role = "foreground_connector" if "connector" in semantic_class or "internal" in semantic_class else "informational_record"
        out["record_role"] = role
        out["mapping_eligible"] = False
        out["requires_provider"] = False
        out["requires_calculation"] = False
        out["provider_allowed"] = False
        out["calculation_route"] = out.get("calculation_route") or "structural_excluded"
        out["exclusion_reason"] = out.get("exclusion_reason") or "semantic_class_is_structural_non_external_exchange"
    return out


def get_contract(record: Dict[str, Any]) -> Dict[str, Any]:
    md = as_dict(record.get("metadata"))

    for key in ("semantic_contract", "semantic_record_contract"):
        c = record.get(key)
        if isinstance(c, dict) and c:
            return normalize_explicit_contract(c)

    for key in ("semantic_contract", "semantic_record_contract"):
        c = md.get(key)
        if isinstance(c, dict) and c:
            return normalize_explicit_contract(c)

    lci_sg = as_dict(md.get("lci_sg"))
    policy = as_dict(record.get("calculation_policy") or md.get("calculation_policy"))

    record_role = lower(
        record.get("record_role")
        or record.get("record_role_contract")
        or get_nested(record, "semantic_record_contract.record_role")
        or ""
    )

    semantic_class = str(
        record.get("semantic_class")
        or record.get("semantic_category")
        or record.get("semantic_category_contract")
        or get_nested(record, "semantic_record_contract.semantic_category")
        or ""
    )

    route = str(
        policy.get("calculation_route")
        or lci_sg.get("mapping_route")
        or get_nested(record, "semantic_record_contract.calculation_path_policy")
        or ""
    )

    mapping_eligible = lci_sg.get("mapping_eligible")
    if mapping_eligible is None:
        mapping_eligible = policy.get("include_in_mapping")
    if mapping_eligible is None:
        mapping_eligible = True

    include_calc = policy.get("include_in_calculation")
    if include_calc is None:
        include_calc = bool(mapping_eligible)

    if not record_role:
        if "biosphere" in lower(route) or "emission" in lower(record.get("flow_type")) or lower(record.get("direction")) in {"emission", "air", "water", "soil"}:
            record_role = "biosphere_emission"
        elif not bool(mapping_eligible) or bool(include_calc) is False:
            record_role = "informational_record"
        else:
            record_role = "technosphere_input"

    semantic_class_is_structural = lower(semantic_class) in STRUCTURAL_SEMANTIC_CLASSES
    if semantic_class_is_structural:
        record_role = "foreground_connector" if "connector" in lower(semantic_class) or "internal" in lower(semantic_class) else "informational_record"
        mapping_eligible = False
        include_calc = False

    requires_provider = bool(record_role in {"technosphere_input", "unknown_required_input"} and mapping_eligible)
    requires_calculation = bool(include_calc and record_role not in STRUCTURAL_ROLES and not semantic_class_is_structural)
    provider_allowed = bool(requires_provider and requires_calculation)
    biosphere_route = bool(record_role == "biosphere_emission" or lower(route) in BIOSPHERE_PATHS)
    external_factor_route = bool(
        lower(route) in EXTERNAL_FACTOR_PATHS
        or isinstance(record.get("external_factor"), dict)
        or isinstance(md.get("external_factor"), dict)
    )
    if external_factor_route:
        mapping_eligible = False
        requires_provider = False
        requires_calculation = True
        provider_allowed = False

    if record_role in STRUCTURAL_ROLES or semantic_class_is_structural or (not bool(mapping_eligible) and not external_factor_route):
        exclusion_reason = str(
            policy.get("veto_reason")
            or lci_sg.get("mapping_exclusion_reason")
            or get_nested(record, "semantic_record_contract.role_reason")
            or "semantic_contract_excluded_non_external_exchange"
        )
    else:
        exclusion_reason = ""

    return {
        "schema_version": CONTRACT_SCHEMA,
        "record_id": record_id_of(record),
        "flow_name": flow_name_of(record),
        "record_role": record_role,
        "semantic_class": semantic_class or "generic_technosphere_input",
        "mapping_eligible": bool(mapping_eligible),
        "requires_provider": requires_provider,
        "requires_calculation": requires_calculation,
        "provider_allowed": provider_allowed,
        "biosphere_route": biosphere_route,
        "external_factor_route": external_factor_route,
        "calculation_route": route or ("provider_mapping_required" if requires_provider else "structural_excluded"),
        "exclusion_reason": exclusion_reason,
        "review_required": bool(policy.get("required_human_check") or record.get("needs_attention")),
        "risk_level": policy.get("risk_level") or record.get("risk_level"),
        "contract_source": "semantic_contract_spine_inferred",
    }


def contract_excludes_from_provider_mapping(record: Dict[str, Any]) -> bool:
    c = get_contract(record)
    if c.get("biosphere_route"):
        return False
    if c.get("external_factor_route"):
        return False
    return (
        c.get("mapping_eligible") is False
        or c.get("requires_provider") is False
        or c.get("provider_allowed") is False
        or c.get("record_role") in STRUCTURAL_ROLES
        or lower(c.get("semantic_class")) in STRUCTURAL_SEMANTIC_CLASSES
    )


def contract_excludes_from_calculation(record: Dict[str, Any]) -> bool:
    c = get_contract(record)
    if c.get("biosphere_route"):
        return False
    return (
        c.get("requires_calculation") is False
        or c.get("record_role") in STRUCTURAL_ROLES
        or lower(c.get("semantic_class")) in STRUCTURAL_SEMANTIC_CLASSES
    )


def apply_contract_exclusion_to_mapping_record(record: Dict[str, Any], *, source: str) -> Dict[str, Any]:
    c = get_contract(record)
    record["semantic_contract"] = c
    record["record_role"] = c.get("record_role")
    record["semantic_class"] = c.get("semantic_class")
    record["mapping_eligible"] = c.get("mapping_eligible")
    record["requires_provider"] = c.get("requires_provider")
    record["requires_calculation"] = c.get("requires_calculation")

    if contract_excludes_from_provider_mapping(record):
        record["decision"] = "exclude"
        record["resolution_decision"] = "exclude"
        record["review_state"] = "semantic_contract_excluded"
        record["mapping_quality"] = "not_applicable_semantic_contract"
        record["risk_level"] = "none"
        record["needs_attention"] = False
        record["mapped_candidate_id"] = None
        record["candidate_id"] = None
        record["provider_id"] = None
        record["provider_resolution_status"] = "not_required"
        record["selected_candidate"] = None
        record["final_selected_provider"] = None
        record["provider"] = {}
        record["resolution_candidates"] = []
        record["candidates"] = []

        policy = record.get("calculation_policy")
        if not isinstance(policy, dict):
            policy = {}
        policy.update({
            "include_in_mapping": False,
            "include_in_calculation": bool(c.get("biosphere_route")),
            "calculation_route": c.get("calculation_route") or "semantic_contract_excluded",
            "mapping_quality": "not_external_exchange_by_semantic_contract",
            "risk_level": None,
            "required_human_check": False,
            "policy_source": source,
            "veto_reason": c.get("exclusion_reason") or "semantic_contract_excluded_non_external_exchange",
        })
        record["calculation_policy"] = policy
        record["final_mapping_gate"] = {
            "source": source,
            "status": "excluded",
            "decision": "exclude",
            "reason": c.get("exclusion_reason") or "semantic_contract_excluded_non_external_exchange",
        }
    return record


def hard_block_reason(record: Dict[str, Any]) -> tuple[str, str]:
    """Return (kind, reason).

    kind:
      structural_excluded: no provider/finalization required
      blocked: required inventory but gate/policy blocks provider use
      "": no block
    """
    c = get_contract(record)
    if contract_excludes_from_provider_mapping(record):
        return "structural_excluded", c.get("exclusion_reason") or "semantic_contract_excluded_non_external_exchange"

    gate = as_dict(record.get("final_mapping_gate"))
    policy = as_dict(record.get("calculation_policy"))
    selected = as_dict(record.get("selected_candidate") or record.get("selected_provider") or record.get("provider"))

    if (
        gate.get("status") in {"accepted", "accept"}
        and gate.get("decision") in {"accept", "accepted", "proxy_accept", None}
        and policy.get("include_in_calculation") is True
        and selected
    ):
        return "", ""

    text = " ".join([
        lower(record.get("decision")),
        lower(record.get("resolution_decision")),
        lower(record.get("review_state")),
        lower(record.get("mapping_quality")),
        lower(gate.get("status")),
        lower(gate.get("decision")),
        lower(gate.get("reason")),
        lower(policy.get("veto_reason")),
        lower(policy.get("mapping_quality")),
    ])

    if (
        gate.get("status") in {"blocked", "excluded"}
        or policy.get("include_in_calculation") is False
        or any(tok in text for tok in ["manual_review_queue", "gate_reject", "provider_family_contract_violation", "reject", "invalid", "blocked"])
    ):
        return "blocked", "semantic_contract_or_gate_blocks_provider_finalization"

    return "", ""

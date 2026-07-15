from __future__ import annotations

from typing import Any, Dict

# N59B_SEMANTIC_TAXONOMY_STATE_RESOLVER_V1
from src.core.semantic_taxonomy import (
    classify_record as classify_taxonomy_record,
    is_biosphere_record as taxonomy_is_biosphere_record,
    is_internal_or_structural as taxonomy_structural_state,
    is_land_use_or_transformation as taxonomy_is_land_use_or_transformation,
)


ROLE_TECHNOSPHERE = "technosphere_input"
ROLE_BIOSPHERE = "biosphere_emission"
ROLE_PRODUCT = "product_output"
ROLE_COPRODUCT = "coproduct_output"
ROLE_NORMALIZATION = "normalization_intermediate"
ROLE_FOREGROUND_CONNECTOR = "foreground_connector"
ROLE_INFORMATIONAL = "informational_record"

PATH_DIRECT = "direct_database_mapping"
PATH_PROXY = "proxy_database_mapping"
PATH_BIOSPHERE = "biosphere_flow_mapping"
PATH_STRUCTURAL = "semantic_contract_excluded_non_external_exchange"
PATH_UNRESOLVED = "unresolved_required_inventory"
PATH_IMPUTED = "literature_imputed_factor"


def l(x: Any) -> str:
    return str(x or "").strip().lower()


def d(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) else {}


def get(record: Dict[str, Any], *paths: str) -> Any:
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


def record_id(record: Dict[str, Any]) -> str:
    return str(get(record, "record_id", "row_id", "id", "context_pack.record_id", "input_record.record_id") or "")


def flow_name(record: Dict[str, Any]) -> str:
    return str(get(record, "flow_name", "raw_flow_name", "canonical_flow_name", "name", "context_pack.flow_name", "input_record.flow_name") or "")


def metadata(record: Dict[str, Any]) -> Dict[str, Any]:
    return d(record.get("metadata"))


def calculation_policy(record: Dict[str, Any]) -> Dict[str, Any]:
    md = metadata(record)
    return d(record.get("calculation_policy") or md.get("calculation_policy"))


def semantic_contract(record: Dict[str, Any]) -> Dict[str, Any]:
    md = metadata(record)
    return d(record.get("semantic_contract") or md.get("semantic_contract"))


def has_external_factor(record: Dict[str, Any]) -> bool:
    md = metadata(record)
    factor = d(record.get("external_factor") or md.get("external_factor") or md.get("imputed_factor"))
    c = semantic_contract(record)
    policy = calculation_policy(record)
    route = l(c.get("calculation_route") or policy.get("calculation_route"))
    return bool(
        factor.get("factor_value") is not None
        or factor.get("value") is not None
        or c.get("external_factor_route")
        or route in {"literature_imputed_factor", "engineering_estimate_factor", "source_alignment_external_factor"}
    )


def external_factor_risk(record: Dict[str, Any]) -> str:
    policy = calculation_policy(record)
    c = semantic_contract(record)
    return str(policy.get("risk_level") or c.get("risk_level") or "very_high")


def final_gate(record: Dict[str, Any]) -> Dict[str, Any]:
    return d(record.get("final_mapping_gate"))


def selected_candidate(record: Dict[str, Any]) -> Dict[str, Any]:
    return d(record.get("selected_candidate") or record.get("selected_provider") or record.get("provider"))


def current_accept_gate_resolves_provider(record: Dict[str, Any]) -> bool:
    gate = final_gate(record)
    policy = calculation_policy(record)
    selector = d(record.get("llm_candidate_selector_result") or record.get("llm_selector_result") or record.get("selector_result"))
    evaluator = d(record.get("mapping_evaluator_audit"))
    if evaluator and evaluator.get("ok") is False:
        return False
    return bool(
        gate.get("status") in {"accepted", "accept"}
        and gate.get("decision") in {"accept", "accepted", "proxy_accept", None}
        and policy.get("include_in_calculation") is True
        and selected_candidate(record)
        and l(selector.get("decision")) in {"accept", "proxy_accept"}
    )


def raw_row(record: Dict[str, Any]) -> Dict[str, Any]:
    return d(metadata(record).get("raw_row"))


def flow_type(record: Dict[str, Any]) -> str:
    raw = raw_row(record)
    return l(
        get(record, "flow_type", "context_pack.flow_type", "input_record.flow_type", "original_record.flow_type")
        or raw.get("flow_type")
    )


def direction(record: Dict[str, Any]) -> str:
    raw = raw_row(record)
    return l(
        get(record, "direction", "context_pack.direction", "input_record.direction", "original_record.direction")
        or raw.get("direction")
    )


def object_type(record: Dict[str, Any]) -> str:
    return l(get(record, "object_type", "context_pack.object_type", "input_record.object_type", "original_record.object_type"))


def semantic_class(record: Dict[str, Any]) -> str:
    c = semantic_contract(record)
    return str(
        record.get("semantic_class")
        or record.get("semantic_category")
        or c.get("semantic_class")
        or get(record, "semantic_record_contract.semantic_category")
        or ""
    )


def is_source_alignment_credit(record: Dict[str, Any]) -> bool:
    md = metadata(record)
    if isinstance(md.get("source_alignment_credit_rule"), dict):
        return True
    rid = l(record_id(record))
    if rid.startswith("source_credit_"):
        return True
    c = semantic_contract(record)
    policy = calculation_policy(record)
    joined = " ".join(
        l(x)
        for x in [
            record.get("semantic_class"),
            record.get("semantic_category"),
            c.get("semantic_class"),
            c.get("calculation_route"),
            policy.get("calculation_route"),
            policy.get("policy_source"),
        ]
    )
    return (
        "source_alignment_avoided_product_credit" in joined
        or "source_alignment_generated_credit_exchange" in joined
        or "n62_source_alignment_credit_engine" in joined
    )


def is_non_materialized_infrastructure_descriptor(record: Dict[str, Any]) -> bool:
    sc = l(semantic_class(record))
    ft = flow_type(record)
    unit = l(get(record, "unit", "context_pack.unit", "input_record.unit", "original_record.unit"))
    if sc != "infrastructure_or_capital_equipment" and ft != "infrastructure_descriptor":
        return False
    return unit in {
        "descriptor",
        "capacity",
        "kg/h capacity",
        "kva",
        "m3 capacity",
        "kw",
        "mw",
    }




# N58D_LAND_TRANSFORMATION_BIOSPHERE_V1

def is_land_transformation_biosphere(record: Dict[str, Any]) -> bool:
    # N59B_SEMANTIC_TAXONOMY_STATE_RESOLVER_V1
    return bool(taxonomy_is_land_use_or_transformation(record))


def is_biosphere(record: Dict[str, Any]) -> bool:
    # N59B_SEMANTIC_TAXONOMY_STATE_RESOLVER_V1
    return bool(taxonomy_is_biosphere_record(record))


def is_structural_excluded(record: Dict[str, Any]) -> bool:
    # N59B_SEMANTIC_TAXONOMY_STATE_RESOLVER_V1
    return taxonomy_structural_state(record) is not None


def is_provider_resolved(record: Dict[str, Any]) -> bool:
    if is_biosphere(record) or is_structural_excluded(record):
        return False

    return is_provider_resolved_by_mapping(record)


def is_provider_resolved_by_mapping(record: Dict[str, Any]) -> bool:
    decision = l(record.get("decision") or record.get("resolution_decision"))
    provider_status = l(record.get("provider_resolution_status"))

    if current_accept_gate_resolves_provider(record):
        return True

    if decision == "accept" and (
        provider_status == "resolved"
        or record.get("mapped_candidate_id")
        or record.get("candidate_id")
        or record.get("provider_id")
    ):
        return True

    return False


def declares_external_technosphere_input(record: Dict[str, Any]) -> bool:
    ft = flow_type(record)
    dr = direction(record)
    c = semantic_contract(record)
    contract = d(
        record.get("provider_family_contract")
        or get(record, "mapping_contract.provider_family_contract")
        or get(record, "metadata.provider_family_contract")
    )
    route_type = l(contract.get("route_type"))
    requires_provider = c.get("requires_provider")
    if ft in {"technosphere_input", "input", "material_input", "energy_input", "service_input"}:
        return True
    if dr == "input" and route_type == "technosphere_provider":
        return True
    if dr == "input" and requires_provider is True:
        return True
    return False


def provider_mapping_path(record: Dict[str, Any]) -> str:
    q = l(record.get("mapping_quality") or calculation_policy(record).get("mapping_quality"))
    rv = l(record.get("review_state"))
    sc = l(semantic_class(record))

    if "proxy" in q or "proxy" in rv or sc == "infrastructure_or_capital_equipment":
        return PATH_PROXY

    return PATH_DIRECT


def provider_risk(record: Dict[str, Any]) -> tuple[str, bool]:
    path = provider_mapping_path(record)
    sc = l(semantic_class(record))

    if path == PATH_DIRECT:
        return "low", False

    if sc == "infrastructure_or_capital_equipment":
        return "medium", True

    return "high", True


def resolve_record_state(record: Dict[str, Any]) -> Dict[str, Any]:
    rid = record_id(record)
    name = flow_name(record)
    taxonomy_state = classify_taxonomy_record(record)
    sc = taxonomy_state.semantic_category or semantic_class(record) or "generic_technosphere_input"

    if has_external_factor(record):
        return {
            "schema_version": "semantic_state_resolver_v1",
            "record_id": rid,
            "flow_name": name,
            "status_class": "external_factor_imputed",
            "record_role": ROLE_TECHNOSPHERE,
            "semantic_category": sc,
            "mapping_eligible": False,
            "requires_provider": False,
            "requires_calculation": True,
            "calculation_path": PATH_IMPUTED,
            "can_enter_bw2": False,
            "can_enter_hybrid_calculation": True,
            "provider_status": "external_factor_available",
            "risk_level": external_factor_risk(record),
            "requires_human_check": True,
            "affects_inventory_completeness": False,
            "role_reason": "semantic_state_resolver:source_alignment_external_factor_available",
            "authoritative": True,
        }

    if is_source_alignment_credit(record):
        return {
            "schema_version": "semantic_state_resolver_v1",
            "record_id": rid,
            "flow_name": name,
            "status_class": "source_alignment_credit_required",
            "record_role": ROLE_TECHNOSPHERE,
            "semantic_category": "source_alignment_avoided_product_credit",
            "mapping_eligible": True,
            "requires_provider": True,
            "requires_calculation": True,
            "calculation_path": PATH_PROXY,
            "can_enter_bw2": is_provider_resolved(record),
            "provider_status": "resolved_proxy" if is_provider_resolved(record) else "unresolved",
            "risk_level": "high" if is_provider_resolved(record) else "critical",
            "requires_human_check": True,
            "affects_inventory_completeness": not is_provider_resolved(record),
            "role_reason": "semantic_state_resolver:source_alignment_credit_exchange_requires_avoided_provider",
            "authoritative": False,
        }

    if is_biosphere(record):
        biosphere_category = taxonomy_state.semantic_category or ("biosphere_land_transformation" if is_land_transformation_biosphere(record) else "biosphere_emission")
        biosphere_reason = taxonomy_state.role_reason or ("semantic_state_resolver:land_transformation_biosphere_flow" if is_land_transformation_biosphere(record) else "semantic_state_resolver:elementary_or_biosphere_flow")
        return {
            "schema_version": "semantic_state_resolver_v1",
            "record_id": rid,
            "flow_name": name,
            "status_class": "biosphere",
            "record_role": ROLE_BIOSPHERE,
            "semantic_category": biosphere_category,
            "mapping_eligible": False,
            "requires_provider": False,
            "requires_calculation": True,
            "calculation_path": PATH_BIOSPHERE,
            "can_enter_bw2": True,
            "provider_status": "biosphere_resolved",
            "risk_level": "low",
            "requires_human_check": False,
            "affects_inventory_completeness": True,
            "role_reason": biosphere_reason,
            "authoritative": True,
        }

    if is_non_materialized_infrastructure_descriptor(record):
        return {
            "schema_version": "semantic_state_resolver_v1",
            "record_id": rid,
            "flow_name": name,
            "status_class": "structural_excluded",
            "record_role": ROLE_INFORMATIONAL,
            "semantic_category": "infrastructure_or_capital_equipment",
            "mapping_eligible": False,
            "requires_provider": False,
            "requires_calculation": False,
            "calculation_path": PATH_STRUCTURAL,
            "can_enter_bw2": False,
            "provider_status": "not_required_non_materialized_infrastructure_descriptor",
            "risk_level": "none",
            "requires_human_check": True,
            "affects_inventory_completeness": False,
            "role_reason": "semantic_state_resolver:infrastructure_descriptor_without_fu_materialization_not_required",
            "authoritative": True,
        }

    if is_provider_resolved_by_mapping(record) and declares_external_technosphere_input(record):
        path = provider_mapping_path(record)
        risk, human = provider_risk(record)
        return {
            "schema_version": "semantic_state_resolver_v1",
            "record_id": rid,
            "flow_name": name,
            "status_class": "provider_resolved",
            "record_role": ROLE_TECHNOSPHERE,
            "semantic_category": sc,
            "mapping_eligible": True,
            "requires_provider": True,
            "requires_calculation": True,
            "calculation_path": path,
            "can_enter_bw2": True,
            "provider_status": "resolved_proxy" if path == PATH_PROXY else "resolved",
            "risk_level": risk,
            "requires_human_check": human,
            "affects_inventory_completeness": False,
            "role_reason": "semantic_state_resolver:accepted_technosphere_input_provider_mapping_overrides_broad_taxonomy",
            "authoritative": False,
        }

    if is_structural_excluded(record):
        return {
            "schema_version": "semantic_state_resolver_v1",
            "record_id": rid,
            "flow_name": name,
            "status_class": "structural_excluded",
            "record_role": ROLE_INFORMATIONAL,
            "semantic_category": sc,
            "mapping_eligible": False,
            "requires_provider": False,
            "requires_calculation": False,
            "calculation_path": PATH_STRUCTURAL,
            "can_enter_bw2": False,
            "provider_status": "not_required_structural_excluded",
            "risk_level": "none",
            "requires_human_check": False,
            "affects_inventory_completeness": False,
            "role_reason": taxonomy_state.role_reason or "semantic_state_resolver:structural_or_contract_excluded",
            "authoritative": True,
        }

    if is_provider_resolved(record):
        path = provider_mapping_path(record)
        risk, human = provider_risk(record)
        return {
            "schema_version": "semantic_state_resolver_v1",
            "record_id": rid,
            "flow_name": name,
            "status_class": "provider_resolved",
            "record_role": ROLE_TECHNOSPHERE,
            "semantic_category": sc,
            "mapping_eligible": True,
            "requires_provider": True,
            "requires_calculation": True,
            "calculation_path": path,
            "can_enter_bw2": True,
            "provider_status": "resolved_proxy" if path == PATH_PROXY else "resolved",
            "risk_level": risk,
            "requires_human_check": human,
            "affects_inventory_completeness": False,
            "role_reason": "semantic_state_resolver:accepted_provider_mapping",
            "authoritative": False,
        }

    return {
        "schema_version": "semantic_state_resolver_v1",
        "record_id": rid,
        "flow_name": name,
        "status_class": "unresolved_required",
        "record_role": ROLE_TECHNOSPHERE,
        "semantic_category": sc,
        "mapping_eligible": True,
        "requires_provider": True,
        "requires_calculation": True,
        "calculation_path": PATH_UNRESOLVED,
        "can_enter_bw2": False,
        "provider_status": "unresolved",
        "risk_level": "critical",
        "requires_human_check": True,
        "affects_inventory_completeness": True,
        "role_reason": "semantic_state_resolver:required_provider_unresolved_or_blocked",
        "authoritative": False,
    }


def apply_state_to_mapping_record(record: Dict[str, Any], state: Dict[str, Any], *, source: str = "semantic_state_resolver") -> Dict[str, Any]:
    record["semantic_state"] = dict(state)
    record["record_role"] = state["record_role"]
    record["semantic_class"] = state["semantic_category"]
    record["semantic_category"] = state["semantic_category"]
    record["mapping_eligible"] = state["mapping_eligible"]
    record["requires_provider"] = state["requires_provider"]
    record["requires_calculation"] = state["requires_calculation"]

    if state["status_class"] == "biosphere":
        record["decision"] = "accept"
        record["resolution_decision"] = "accept"
        record["review_state"] = "biosphere_exchange_candidate"
        record["mapping_quality"] = "biosphere_flow_mapping"
        record["risk_level"] = "low"
        record["provider_resolution_status"] = "biosphere_resolved"

    elif state["status_class"] == "structural_excluded":
        record["decision"] = "exclude"
        record["resolution_decision"] = "exclude"
        record["review_state"] = "semantic_state_structural_excluded"
        record["mapping_quality"] = "not_external_exchange_by_semantic_state"
        record["risk_level"] = "none"
        record["provider_resolution_status"] = "not_required"
        record["mapped_candidate_id"] = None
        record["candidate_id"] = None
        record["provider_id"] = None
        record["selected_candidate"] = None
        record["final_selected_provider"] = None
        record["provider"] = {}

    elif state["status_class"] == "external_factor_imputed":
        record["decision"] = "accept"
        record["resolution_decision"] = "accept"
        record["review_state"] = "external_factor_imputed"
        record["mapping_quality"] = "source_alignment_external_factor"
        record["risk_level"] = state.get("risk_level") or "very_high"
        record["provider_resolution_status"] = "external_factor_available"
        record["mapped_candidate_id"] = None
        record["candidate_id"] = None
        record["provider_id"] = None
        record["selected_candidate"] = None
        record["final_selected_provider"] = None
        record["provider"] = {}

    pol = calculation_policy(record)
    pol.update({
        "include_in_mapping": bool(state["mapping_eligible"]),
        "include_in_calculation": bool(state["requires_calculation"]),
        "calculation_route": state["calculation_path"],
        "mapping_quality": record.get("mapping_quality") or state["semantic_category"],
        "risk_level": None if state["risk_level"] == "none" else state["risk_level"],
        "required_human_check": bool(state["requires_human_check"]),
        "policy_source": source,
    })
    record["calculation_policy"] = pol
    return record

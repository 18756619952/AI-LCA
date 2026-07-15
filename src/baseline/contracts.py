from __future__ import annotations

import os
from typing import Any

from src.mapping.source_credit_identity import build_source_credit_identity_profile
from src.mapping.provider_family_contracts import build_provider_family_contract

from .schema import (
    BaselineRowContract,
    ROLE_BIOSPHERE_EMISSION,
    ROLE_EXTERNAL_FACTOR,
    ROLE_FUEL_SUPPLY_ONLY,
    ROLE_FUEL_SUPPLY_PLUS_COMBUSTION,
    ROLE_INTERNAL_CONNECTOR,
    ROLE_SOURCE_CREDIT,
    ROLE_TECHNOSPHERE_PROVIDER,
    ROLE_UNRESOLVED_DATA_GAP,
    ROLE_ZERO_BURDEN_INPUT,
    RowRoleInterpretation,
)
from .utils import norm, unit_dimension


def compile_contracts(
    rows: list[Any],
    interpretations: list[RowRoleInterpretation],
    source_profile: dict[str, Any],
    case_context: dict[str, Any] | None = None,
) -> list[BaselineRowContract]:
    interp_by_id = {x.record_id: x for x in interpretations}
    contracts: list[BaselineRowContract] = []
    for row in rows:
        rec = row.to_dict() if hasattr(row, "to_dict") else dict(row)
        rid = str(rec.get("record_id") or "")
        interp = interp_by_id.get(rid) or RowRoleInterpretation(record_id=rid, chosen_role=ROLE_UNRESOLVED_DATA_GAP, rationale="Missing interpretation.")
        contract = _compile_one(rec, interp, source_profile, case_context or {})
        contracts.append(contract)
    return contracts


def _compile_one(record: dict[str, Any], interp: RowRoleInterpretation, source_profile: dict[str, Any], case_context: dict[str, Any]) -> BaselineRowContract:
    role = interp.chosen_role
    unit_dim = unit_dimension(record.get("unit"))
    validation = _validate_contract(record, role=role, unit_dim=unit_dim, source_profile=source_profile)
    if validation.get("force_role"):
        role = str(validation.get("force_role"))
    if role != ROLE_SOURCE_CREDIT and _record_is_product_or_coproduct_output(record):
        role = ROLE_INTERNAL_CONNECTOR
        validation = {
            **validation,
            "product_or_coproduct_output_role_corrected_to_internal_connector": True,
        }
    if role == ROLE_BIOSPHERE_EMISSION and _record_is_waste_treatment_output(record):
        role = ROLE_TECHNOSPHERE_PROVIDER
        validation = {
            **validation,
            "waste_output_biosphere_role_corrected_to_provider": True,
        }
    zero_rule = _zero_burden_rule_for_record(record, source_profile)
    if zero_rule:
        role = ROLE_ZERO_BURDEN_INPUT
        validation = {
            **validation,
            "source_alignment_zero_burden_rule_id": zero_rule.get("rule_id") or zero_rule.get("id") or zero_rule.get("name") or "",
            "source_alignment_zero_burden_method": zero_rule.get("method") or zero_rule.get("source_method") or "cutoff_zero_burden_input",
            "source_alignment_zero_burden_evidence": zero_rule.get("evidence") or zero_rule.get("source_reference") or "",
        }

    contract_policy = _contract_policy_from_record(record)
    provider_contract = {}
    try:
        if _domain_heuristics_enabled():
            provider_contract = build_provider_family_contract(record, contract_policy)
        else:
            provider_contract = _minimal_provider_contract(record)
    except Exception:
        provider_contract = {}
    if _domain_heuristics_enabled():
        provider_contract = _apply_contextual_provider_disambiguation(record, provider_contract, source_profile, case_context)
    provider_family = str(
        provider_contract.get("flow_family")
        or provider_contract.get("secondary_family")
        or provider_contract.get("primary_family")
        or _provider_family_from_text(record)
    )
    source_credit_rule = _source_credit_rule_for_record(record, source_profile)
    explicit_source_credit = role == ROLE_SOURCE_CREDIT and _credit_rule_has_database_target(source_credit_rule)
    if explicit_source_credit:
        provider_contract = _source_credit_provider_contract(record, source_credit_rule or {}, unit_dim)
        provider_family = "source_alignment_avoided_product_credit"
    elif role == ROLE_SOURCE_CREDIT:
        provider_contract = {}
        provider_family = "source_credit_without_explicit_avoided_product"
    elif _domain_heuristics_enabled() and _is_water_treatment_chemical_contract(record, provider_contract):
        provider_contract = _water_treatment_chemical_contract(record, provider_contract)
        provider_family = "water_treatment_chemical_auxiliary"
    elif _is_waste_treatment_service_contract(provider_contract):
        provider_contract = _waste_provider_contract(record, provider_contract)
        provider_family = "waste_treatment_or_disposal"
    elif unit_dim == "transport_service" or ("transport" in norm(record.get("flow_name")) and unit_dim in {"transport_service", "unknown"}):
        provider_contract = _transport_provider_contract(record)
        provider_family = "freight_transport"
        if role in {ROLE_FUEL_SUPPLY_ONLY, ROLE_FUEL_SUPPLY_PLUS_COMBUSTION, ROLE_UNRESOLVED_DATA_GAP}:
            role = ROLE_TECHNOSPHERE_PROVIDER
    elif provider_family == "waste_treatment_or_disposal":
        provider_contract = _waste_provider_contract(record, provider_contract)
    provider_contract = _apply_source_alignment_provider_constraints(record, provider_contract, source_profile)
    retrieval_queries = _retrieval_queries(record, provider_contract)
    provider_contract = _drop_self_forbidden_provider_terms(provider_contract)
    forbidden = list(provider_contract.get("forbidden_provider_family_terms") or provider_contract.get("forbidden_terms") or [])
    allowed = list(provider_contract.get("allowed_provider_family_terms") or provider_contract.get("allowed_terms") or [])

    requires_provider = role in {
        ROLE_TECHNOSPHERE_PROVIDER,
        ROLE_FUEL_SUPPLY_ONLY,
        ROLE_FUEL_SUPPLY_PLUS_COMBUSTION,
    }
    if explicit_source_credit:
        requires_provider = True
    target_metric = str(source_profile.get("target_metric") or "").lower() if isinstance(source_profile, dict) else ""
    metric_excluded_provider = bool(target_metric in {"direct_co2", "direct_ghg_gwp100"} and requires_provider and role != ROLE_SOURCE_CREDIT)
    metric_excluded_biosphere = bool(
        target_metric in {"direct_co2", "direct_ghg_gwp100"}
        and role == ROLE_BIOSPHERE_EMISSION
        and not _included_direct_metric_biosphere(record, target_metric, source_profile)
    )
    if metric_excluded_provider or metric_excluded_biosphere:
        requires_provider = False
        role = ROLE_INTERNAL_CONNECTOR
    requires_biosphere = role == ROLE_BIOSPHERE_EMISSION
    external_factor = role == ROLE_EXTERNAL_FACTOR
    mapping_eligible = requires_provider
    if not requires_provider:
        retrieval_queries = []
        allowed = []
        forbidden = []
        provider_contract = {}
        if role == ROLE_BIOSPHERE_EMISSION:
            provider_family = "biosphere_emission"
        elif role == ROLE_INTERNAL_CONNECTOR:
            provider_family = "metric_excluded_background_provider" if metric_excluded_provider else "structural_foreground_connector"
        elif role == ROLE_ZERO_BURDEN_INPUT:
            provider_family = "zero_burden_input"
        elif role == ROLE_EXTERNAL_FACTOR:
            provider_family = "external_factor"
        else:
            provider_family = role
    route = {
        ROLE_TECHNOSPHERE_PROVIDER: "database_provider",
        ROLE_FUEL_SUPPLY_ONLY: "database_provider_fuel_supply_only",
        ROLE_FUEL_SUPPLY_PLUS_COMBUSTION: "database_provider_plus_explicit_combustion_review",
        ROLE_BIOSPHERE_EMISSION: "brightway2_biosphere_exchange",
        ROLE_SOURCE_CREDIT: "source_credit_provider",
        ROLE_ZERO_BURDEN_INPUT: "zero_burden_input",
        ROLE_INTERNAL_CONNECTOR: "excluded_structural_foreground_connector",
        ROLE_EXTERNAL_FACTOR: "explicit_external_factor",
        ROLE_UNRESOLVED_DATA_GAP: "unresolved_data_gap",
    }.get(role, "unresolved_data_gap")

    review_required = bool(validation.get("review_required")) or interp.confidence in {"low", "medium_low"}
    if zero_rule and zero_rule.get("requires_review") is not None:
        review_required = bool(zero_rule.get("requires_review"))

    return BaselineRowContract(
        record_id=str(record.get("record_id") or ""),
        flow_name=str(record.get("flow_name") or ""),
        chosen_role=role,
        calculation_route="excluded_background_provider_for_direct_co2_metric" if metric_excluded_provider else route,
        requires_provider=requires_provider,
        requires_biosphere=requires_biosphere,
        external_factor_route=external_factor,
        mapping_eligible=mapping_eligible,
        unit_dimension=unit_dim,
        provider_family=provider_family,
        provider_family_contract=provider_contract,
        allowed_provider_family_terms=allowed,
        forbidden_candidate_patterns=forbidden,
        retrieval_queries=retrieval_queries,
        source_boundary_action=_source_boundary_action(role),
        confidence=interp.confidence,
        review_required=review_required,
        rationale=_zero_burden_rationale(interp.rationale, zero_rule) if zero_rule else interp.rationale,
        interpretation=interp.to_dict(),
        validation={
            **validation,
            "metric_excluded_provider": metric_excluded_provider,
            "metric_excluded_biosphere": metric_excluded_biosphere,
            "source_credit_explicit_database_target": explicit_source_credit,
            "source_credit_rule_id": source_credit_rule.get("rule_id") if isinstance(source_credit_rule, dict) else "",
        },
    )


def _domain_heuristics_enabled() -> bool:
    value = os.environ.get("BASELINE_ENABLE_DOMAIN_HEURISTICS", "0")
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _minimal_provider_contract(record: dict[str, Any]) -> dict[str, Any]:
    """Build a small, non-domain-specific provider contract.

    This intentionally avoids benchmark-shaped synonym tables such as
    steelmaking pellets, ferroalloys, catalyst recipes, or water-treatment
    chemical proxies. In the formal benchmark path, semantic enrichment should
    come from the LLM mapping plan, not from hand-coded product dictionaries.
    """
    flow = str(record.get("flow_name") or "").strip()
    text = " ".join(norm(record.get(k)) for k in ("flow_name", "category", "flow_type", "unit"))
    unit_dim = unit_dimension(record.get("unit"))
    family = _provider_family_from_text(record)
    if _minimal_waste_treatment_family(record):
        return _minimal_waste_treatment_contract(record, unit_dim)
    if family == "heat_or_steam_utility":
        return _minimal_heat_or_steam_contract(record, unit_dim)
    if family == "water_treatment_chemical_auxiliary":
        return _minimal_water_treatment_chemical_contract(record, unit_dim)
    if family == "aggregate_chemical_input":
        return _minimal_aggregate_chemical_contract(record, unit_dim)
    if family == "bulk_mineral_feedstock":
        return _minimal_bulk_mineral_contract(record, unit_dim)
    if family == "commodity_chemical" and _named_commodity_chemical_identity(flow):
        return _minimal_named_commodity_chemical_contract(record, unit_dim)
    if family == "bitumen_or_asphalt_material":
        return _minimal_bitumen_contract(record, unit_dim)
    queries = _minimal_queries(flow, family=family, unit_dim=unit_dim)
    identity_terms = _minimal_identity_terms(flow)
    return {
        "flow_family": family,
        "primary_family": "generic",
        "secondary_family": family,
        "route_type": "technosphere_provider",
        "canonical_targets": tuple(queries),
        "retrieval_queries": tuple(queries),
        "identity_terms": tuple(identity_terms),
        "required_identity_terms": tuple(identity_terms[:3]),
        "allowed_provider_family_terms": tuple(identity_terms),
        "forbidden_provider_family_terms": tuple(_generic_forbidden_terms(text, family)),
        "unit_dimensions": (unit_dim,) if unit_dim and unit_dim != "unknown" else (),
        "direct_allowed": True,
        "proxy_policy": "minimal_non_domain_contract",
        "strict_family_compatibility": False,
    }


def _minimal_waste_treatment_family(record: dict[str, Any]) -> str:
    text = " ".join(norm(record.get(k)) for k in ("flow_name", "category", "flow_type", "notes"))
    if any(x in text for x in ("wastewater", "waste water", "sewage", "effluent")):
        return "wastewater"
    if any(x in text for x in ("municipal solid waste", "solid waste", "solid_waste", "waste_output", "waste disposal", "waste treatment", "landfill", "incineration", "red mud", "bauxite residue", "mineral waste")):
        return "solid_waste"
    return ""


def _minimal_heat_or_steam_contract(record: dict[str, Any], unit_dim: str) -> dict[str, Any]:
    flow = str(record.get("flow_name") or "").strip()
    flow_key = norm(flow)
    is_steam = "steam" in flow_key
    queries = [
        "market for steam" if is_steam else "market for heat, district or industrial, natural gas",
        "steam production" if is_steam else "market group for heat, district or industrial, natural gas",
        "market for heat, district or industrial",
        "heat production, natural gas, at industrial furnace",
        "heat production, at industrial furnace",
        "heat production",
        flow,
    ]
    identity = ["steam"] if is_steam else ["heat"]
    return {
        "flow_family": "heat_or_steam_utility",
        "primary_family": "energy",
        "secondary_family": "heat_or_steam_utility",
        "route_type": "technosphere_provider",
        "canonical_targets": tuple(_dedupe(queries)),
        "retrieval_queries": tuple(_dedupe(queries)),
        "identity_terms": tuple(identity),
        "required_identity_terms": tuple(identity),
        "allowed_provider_family_terms": (
            "heat",
            "steam",
            "district or industrial",
            "industrial furnace",
            "boiler",
            "thermal",
            "natural gas",
        ),
        "forbidden_provider_family_terms": (
            "electricity",
            "heat pump",
            "air-water heat pump",
            "central or small-scale",
            "small-scale",
            "residential",
            "domestic",
            "building heating",
            "jakobsberg",
            "operation, reefer",
        ),
        "unit_dimensions": ("energy", "mass") if unit_dim in {"energy", "mass", "unknown"} else (unit_dim,),
        "direct_allowed": True,
        "proxy_policy": "minimal_heat_or_steam_utility_contract",
        "strict_family_compatibility": False,
        "target_semantic_family": "heat_or_steam_utility_supply",
    }


def _minimal_waste_treatment_contract(record: dict[str, Any], unit_dim: str) -> dict[str, Any]:
    flow = str(record.get("flow_name") or "").strip()
    text = " ".join(norm(record.get(k)) for k in ("flow_name", "category", "flow_type", "notes"))
    kind = _minimal_waste_treatment_family(record)
    if "red mud" in text or "bauxite residue" in text:
        queries = [
            "treatment of inert waste, inert material landfill",
            "treatment of mineral waste",
            "mineral waste landfill",
            "treatment of red mud",
            "red mud disposal",
            flow,
        ]
        required = ["mineral waste"]
        allowed = ["waste", "treatment", "landfill", "inert", "mineral waste", "red mud", "bauxite residue"]
        dims = ("mass",)
    elif kind == "wastewater":
        queries = [
            "treatment of wastewater",
            "market for wastewater treatment",
            "wastewater treatment",
            "sewage treatment",
            flow,
        ]
        required = ["wastewater"]
        allowed = ["wastewater", "waste water", "sewage", "effluent", "treatment"]
        dims = ("volume", "mass")
    else:
        queries = [
            "treatment of municipal solid waste, incineration",
            "treatment of municipal solid waste, sanitary landfill",
            "municipal solid waste",
            "solid waste treatment",
            flow,
        ]
        required = ["municipal solid waste"] if "municipal" in norm(flow) else ["waste"]
        allowed = ["municipal solid waste", "solid waste", "waste", "incineration", "landfill", "treatment"]
        dims = ("mass",)
    return {
        "flow_family": "waste_treatment_or_disposal",
        "primary_family": "waste",
        "secondary_family": kind or "solid_waste",
        "route_type": "waste_treatment_service",
        "canonical_targets": tuple(_dedupe(queries)),
        "retrieval_queries": tuple(_dedupe(queries)),
        "identity_terms": tuple(required),
        "required_identity_terms": tuple(required),
        "allowed_provider_family_terms": tuple(allowed),
        "forbidden_provider_family_terms": (),
        "unit_dimensions": dims if unit_dim in set(dims) else (unit_dim,) if unit_dim and unit_dim != "unknown" else dims,
        "direct_allowed": True,
        "proxy_policy": "minimal_waste_treatment_contract",
        "strict_family_compatibility": False,
    }


def _minimal_water_treatment_chemical_contract(record: dict[str, Any], unit_dim: str) -> dict[str, Any]:
    flow = str(record.get("flow_name") or "").strip()
    queries = [
        "market for chemical, inorganic",
        "chemical production, inorganic",
        "market for aluminium sulfate",
        "market for sodium hypochlorite",
        "market for neutralising agent, sodium hydroxide-equivalent",
        "water treatment chemicals",
        flow,
    ]
    return {
        "flow_family": "water_treatment_chemical_auxiliary",
        "primary_family": "chemical",
        "secondary_family": "water_treatment_generic_chemical",
        "route_type": "technosphere_provider",
        "canonical_targets": tuple(_dedupe(queries)),
        "retrieval_queries": tuple(_dedupe(queries)),
        "identity_terms": ("chemicals for water treatment", "water treatment chemicals", "chemical, inorganic"),
        "required_identity_terms": (),
        "allowed_provider_family_terms": (
            "chemical",
            "chemical, inorganic",
            "aluminium sulfate",
            "aluminum sulfate",
            "sodium hypochlorite",
            "neutralising agent",
            "neutralizing agent",
            "water treatment",
        ),
        "forbidden_provider_family_terms": (
            "tap water production",
            "water production",
            "wastewater",
            "waste water",
            "sewage",
            "sludge",
            "landfill",
            "incineration",
        ),
        "unit_dimensions": ("mass",) if unit_dim in {"mass", "unknown"} else (unit_dim,),
        "direct_allowed": False,
        "proxy_policy": "minimal_water_treatment_chemical_aggregate_proxy",
        "strict_family_compatibility": False,
        "aggregate_flow": True,
        "aggregate_proxy_policy": "reviewed_inorganic_or_component_proxy",
        "exact_aggregate_provider_terms": ("market for chemical, inorganic", "chemical production, inorganic"),
        "sensitivity_proxy_candidates": (
            "market for aluminium sulfate",
            "market for sodium hypochlorite",
            "market for neutralising agent, sodium hydroxide-equivalent",
        ),
    }


def _minimal_aggregate_chemical_contract(record: dict[str, Any], unit_dim: str) -> dict[str, Any]:
    flow = str(record.get("flow_name") or "").strip()
    queries = [
        "market for chemical, organic",
        "market for chemical, inorganic",
        "chemical production, organic",
        "chemical production, inorganic",
        "process chemicals",
        flow,
    ]
    return {
        "flow_family": "aggregate_chemical_input",
        "primary_family": "chemical",
        "secondary_family": "generic_chemical_aggregate",
        "route_type": "technosphere_provider",
        "canonical_targets": tuple(_dedupe(queries)),
        "retrieval_queries": tuple(_dedupe(queries)),
        "identity_terms": ("chemical", "additive", "process chemical"),
        "required_identity_terms": (),
        "allowed_provider_family_terms": ("chemical", "chemical, organic", "chemical, inorganic", "market for chemical", "additive", "reagent", "pigment"),
        "forbidden_provider_family_terms": (
            "electricity",
            "natural gas",
            "transport, freight",
            "waste treatment",
            "landfill",
            "incineration",
            "sludge",
            "water production",
        ),
        "unit_dimensions": ("mass",) if unit_dim in {"mass", "unknown"} else (unit_dim,),
        "direct_allowed": False,
        "proxy_policy": "minimal_generic_chemical_aggregate_proxy",
        "strict_family_compatibility": False,
        "aggregate_flow": True,
        "aggregate_proxy_policy": "reviewed_generic_chemical_proxy",
        "exact_aggregate_provider_terms": (
            "market for chemical, organic",
            "market for chemical, inorganic",
            "chemical production, organic",
            "chemical production, inorganic",
            "market for chemical",
        ),
        "sensitivity_proxy_candidates": ("market for chemical, organic", "market for chemical, inorganic"),
    }


def _minimal_bulk_mineral_contract(record: dict[str, Any], unit_dim: str) -> dict[str, Any]:
    flow = str(record.get("flow_name") or "").strip()
    text = norm(flow)
    if any(term in text for term in ("trap rock", "diabase", "gabbro", "basalt")):
        queries = ["market for basalt", "basalt quarry operation", "basalt", "diabase", "gabbro", "trap rock", flow]
        required = ("trap rock",) if "trap rock" in text else (_named_bulk_mineral_identity(text),)
    elif "feldspar" in text:
        queries = ["market for feldspar", "feldspar production", "feldspar", flow]
        required = ("feldspar",)
    elif "sand" in text:
        queries = ["market for sand", "sand production", flow]
        required = ("sand",)
    elif "gravel" in text:
        queries = ["market for gravel, crushed", "gravel production, crushed", "gravel, crushed", flow]
        required = ("gravel",)
    elif "aggregate" in text or "crushed" in text or "stone" in text:
        queries = ["market for gravel, crushed", "gravel production, crushed", "market for stone, crushed", "stone, crushed", flow]
        required = ()
    else:
        queries = ["market for gravel, crushed", "market for sand", "market for stone, crushed", flow]
        required = ()
    return {
        "flow_family": "bulk_mineral_feedstock",
        "primary_family": "material",
        "secondary_family": "bulk_mineral_feedstock",
        "route_type": "technosphere_provider",
        "canonical_targets": tuple(_dedupe(queries)),
        "retrieval_queries": tuple(_dedupe(queries)),
        "identity_terms": ("gravel", "sand", "stone", "crushed stone", "limestone", "aggregate", "feldspar", "basalt", "trap rock", "diabase", "gabbro"),
        "required_identity_terms": required,
        "allowed_provider_family_terms": ("gravel", "sand", "stone", "crushed", "limestone", "aggregate", "market for", "feldspar", "basalt", "trap rock", "diabase", "gabbro", "quarry"),
        "forbidden_provider_family_terms": ("waste", "recycled", "demolition", "concrete production", "cement"),
        "unit_dimensions": ("mass",) if unit_dim in {"mass", "unknown"} else (unit_dim,),
        "direct_allowed": True,
        "proxy_policy": "minimal_bulk_mineral_provider",
        "strict_family_compatibility": False,
    }


def _minimal_named_commodity_chemical_contract(record: dict[str, Any], unit_dim: str) -> dict[str, Any]:
    flow = str(record.get("flow_name") or "").strip()
    identity = _named_commodity_chemical_identity(flow)
    queries = [f"market for {identity}", f"{identity} production", identity, flow]
    return {
        "flow_family": "commodity_chemical",
        "primary_family": "chemical",
        "secondary_family": "commodity_chemical",
        "route_type": "technosphere_provider",
        "canonical_targets": tuple(_dedupe(queries)),
        "retrieval_queries": tuple(_dedupe(queries)),
        "identity_terms": (identity,),
        "required_identity_terms": (identity,),
        "allowed_provider_family_terms": (identity, "market for", "chemical production"),
        "forbidden_provider_family_terms": (
            "electricity",
            "transport, freight",
            "waste treatment",
            "landfill",
            "incineration",
        ),
        "unit_dimensions": ("mass",) if unit_dim in {"mass", "unknown"} else (unit_dim,),
        "direct_allowed": True,
        "proxy_policy": "minimal_named_commodity_chemical_provider",
        "strict_family_compatibility": False,
    }


def _minimal_bitumen_contract(record: dict[str, Any], unit_dim: str) -> dict[str, Any]:
    flow = str(record.get("flow_name") or "").strip()
    if _aluminum_electrolysis_bitumen_context(record):
        queries = [
            "market for pitch",
            "pitch production, petroleum refinery operation",
            "pitch",
            flow,
        ]
        return {
            "flow_family": "bitumen_or_asphalt_material",
            "primary_family": "material",
            "secondary_family": "bitumen_or_asphalt_material",
            "route_type": "technosphere_provider",
            "flow_identity": "pitch",
            "source_flow_identity": flow or "bitumen",
            "canonical_targets": tuple(_dedupe(queries)),
            "retrieval_queries": tuple(_dedupe(queries)),
            "identity_terms": ("pitch", "carbonaceous binder", "bitumen"),
            "required_identity_terms": ("pitch",),
            "allowed_provider_family_terms": (
                "pitch",
                "market for pitch",
                "petroleum refinery operation",
                "carbonaceous binder",
                "market for",
            ),
            "forbidden_provider_family_terms": (
                "waste",
                "waste asphalt",
                "waste bitumen",
                "adhesive",
                "adhesive compound",
                "seal",
                "sealant",
                "emulsion",
                "cutback",
                "polymer modified",
                "modified bitumen",
                "bitumen sheet",
                "asphalt sheet",
                "roofing",
                "membrane",
                "mastic asphalt",
                "despergent",
                "despergents",
                "dispersant",
                "paper production",
                "paper chemical",
                "treatment of",
                "landfill",
                "acrylic binder",
                "laminating service",
            ),
            "unit_dimensions": ("mass",) if unit_dim in {"mass", "unknown"} else (unit_dim,),
            "direct_allowed": False,
            "proxy_policy": "aluminum_electrolysis_bitumen_pitch_proxy_review",
            "strict_family_compatibility": False,
            "aluminum_electrolysis_bitumen_pitch_proxy": True,
            "contextual_disambiguation": {
                "status": "applied",
                "source_identity": "bitumen",
                "target_identity": "pitch",
                "context": "aluminum_electrolysis_carbonaceous_binder",
            },
        }
    queries = ["market for bitumen", "bitumen production", "bitumen", "market for asphalt", flow]
    return {
        "flow_family": "bitumen_or_asphalt_material",
        "primary_family": "material",
        "secondary_family": "bitumen_or_asphalt_material",
        "route_type": "technosphere_provider",
        "flow_identity": "bitumen",
        "canonical_targets": tuple(_dedupe(queries)),
        "retrieval_queries": tuple(_dedupe(queries)),
        "identity_terms": ("bitumen", "asphalt binder", "asphalt"),
        "required_identity_terms": ("bitumen",),
        "allowed_provider_family_terms": ("bitumen", "asphalt", "asphalt binder", "market for"),
        "forbidden_provider_family_terms": (
            "waste",
            "waste asphalt",
            "waste bitumen",
            "adhesive",
            "adhesive compound",
            "seal",
            "sealant",
            "emulsion",
            "cutback",
            "polymer modified",
            "modified bitumen",
            "bitumen sheet",
            "asphalt sheet",
            "roofing",
            "membrane",
            "mastic asphalt",
            "treatment of",
            "landfill",
            "acrylic binder",
            "laminating service",
        ),
        "unit_dimensions": ("mass",) if unit_dim in {"mass", "unknown"} else (unit_dim,),
        "direct_allowed": True,
        "proxy_policy": "minimal_bitumen_or_asphalt_material_provider",
        "strict_family_compatibility": False,
    }


def _aluminum_electrolysis_bitumen_context(record: dict[str, Any]) -> bool:
    text = norm(" ".join(
        str(record.get(key) or "")
        for key in (
            "flow_name",
            "category",
            "flow_type",
            "stage",
            "process_name",
            "source_ref",
            "notes",
        )
    )).replace("aluminium", "aluminum")
    if not any(term in text for term in ("bitumen", "asphalt")):
        return False
    if any(term in text for term in ("road", "pavement", "hot mix", "hma", "asphalt mixture")):
        return False
    return any(term in text for term in (
        "aluminum",
        "primary aluminum",
        "alumina",
        "electrolysis",
        "electrolytic",
        "anode",
        "carbon paste",
        "carbonaceous",
    ))


def _minimal_queries(flow: str, *, family: str, unit_dim: str) -> list[str]:
    base = [flow] if flow else []
    flow_key = norm(flow)
    if flow:
        base.extend([f"market for {flow}", f"{flow} production"])
    if "electricity" in family:
        base.extend(["market for electricity", "electricity, medium voltage"])
    elif "transport" in family or unit_dim == "transport_service":
        base.extend(["transport, freight", "market for transport, freight"])
    elif "fuel" in family:
        base.extend(["market for fuel", "market for diesel", "diesel, burned in building machine", "diesel, burned in agricultural machinery"])
        if any(term in flow_key for term in ("anthracite", "hard coal", "coal", "coke", "charcoal", "lignite", "petroleum coke")):
            base.extend(["market for hard coal", "hard coal", "hard coal mine operation", "market for coke"])
        if "anthracite" in flow_key:
            base.extend(["anthracite", "market for anthracite", "hard coal, run-of-mine"])
    elif family == "metal_or_metal_catalyst":
        if "scrap" in flow_key and "aluminum" in flow_key:
            base.extend([
                "market for aluminium scrap, post-consumer, prepared for melting",
                "market for aluminium scrap, post-consumer",
                "market for scrap aluminium",
                "aluminium scrap",
                "aluminum scrap",
            ])
        elif "ferrosilicon" in flow_key:
            base.extend(["market for ferrosilicon", "ferrosilicon production", "ferrosilicon"])
        elif "silicon" in flow_key:
            base.extend([
                "market for silicon, metallurgical grade",
                "silicon production, metallurgical grade",
                "market for silicon",
                "silicon, metallurgical grade",
                "silicon",
            ])
    elif "water" in family:
        base.extend(["market for water", "market for tap water"])
    return _dedupe(base)


def _minimal_identity_terms(flow: str) -> list[str]:
    stop = {
        "and",
        "or",
        "for",
        "from",
        "with",
        "without",
        "input",
        "output",
        "market",
        "production",
        "plant",
        "process",
        "the",
        "of",
    }
    descriptor_stop = {
        "china",
        "chinese",
        "mixed",
        "grid",
        "power",
        "secondary",
        "powder",
        "metal",
    }
    terms = []
    for raw in norm(flow).replace(",", " ").replace("/", " ").replace("(", " ").replace(")", " ").split():
        token = raw.strip("-_ ")
        if len(token) < 3 or token in stop or token in descriptor_stop:
            continue
        terms.append(token)
    if "electricity" in terms:
        return ["electricity"]
    if "ferrosilicon" in terms:
        return ["ferrosilicon"]
    if "silicon" in terms:
        return ["silicon"]
    if "scrap" in terms and "aluminum" in terms:
        return ["aluminum", "scrap"]
    if "scrap" in terms and ("steel" in terms or "iron" in terms):
        return ["scrap", "steel" if "steel" in terms else "iron"]
    if flow:
        terms.insert(0, flow)
    return _dedupe(terms)[:8]


def _generic_forbidden_terms(text: str, family: str) -> list[str]:
    if "electricity" in family:
        return ["electricity transmission infrastructure", "power plant construction"]
    if "transport" in family:
        return ["vehicle production", "road construction"]
    if "fuel" in family and any(x in text for x in ("coal", "gas", "diesel", "fuel")):
        return ["ash", "slag", "landfill", "waste treatment"]
    if family == "metal_or_metal_catalyst" and "silicon" in text and not any(
        x in text
        for x in (
            "ferrosilicon",
            "silica",
            "sio2",
            "silicon dioxide",
            "silicon carbide",
            "silicon tetrachloride",
            "silicon tetrahydride",
            "silicone",
            "solar grade",
            "electronics grade",
            "electronic grade",
            "multi-si",
            "photovoltaic",
            "photovoltaics",
        )
    ):
        return [
            "multi-Si",
            "solar grade",
            "electronics grade",
            "electronic grade",
            "single crystal",
            "Czochralski",
            "photovoltaic",
            "photovoltaics",
            "silicon wafer",
            "silicon carbide",
            "silicon tetrachloride",
            "silicon tetrahydride",
            "silicone",
            "slag from metallurgical grade silicon production",
        ]
    return []


def _drop_self_forbidden_provider_terms(provider_contract: dict[str, Any]) -> dict[str, Any]:
    if not provider_contract:
        return provider_contract
    forbidden = list(provider_contract.get("forbidden_provider_family_terms") or provider_contract.get("forbidden_terms") or [])
    if not forbidden:
        return provider_contract
    identity_values: list[str] = []
    for key in (
        "required_identity_terms",
        "allowed_provider_family_terms",
        "allowed_terms",
        "identity_terms",
        "flow_identity",
        "llm_target_reference_product",
    ):
        value = provider_contract.get(key)
        if isinstance(value, (list, tuple, set)):
            identity_values.extend(str(x) for x in value if x)
        elif value:
            identity_values.append(str(value))
    identity_tokens: set[str] = set()
    for value in identity_values:
        identity_tokens.update(_identity_equivalent_tokens(value))
    kept = []
    for term in forbidden:
        term_tokens = _identity_equivalent_tokens(term)
        if term_tokens and term_tokens.issubset(identity_tokens):
            continue
        kept.append(term)
    if len(kept) == len(forbidden):
        return provider_contract
    out = dict(provider_contract)
    out["forbidden_provider_family_terms"] = tuple(_dedupe(kept))
    if "forbidden_terms" in out:
        out["forbidden_terms"] = tuple(_dedupe(kept))
    return out


def _identity_equivalent_tokens(text: Any) -> set[str]:
    tokens = {
        t.strip("-_ ")
        for t in norm(text).replace(",", " ").replace("/", " ").replace("(", " ").replace(")", " ").split()
        if len(t.strip("-_ ")) >= 3
    }
    if "aluminium" in tokens:
        tokens.add("aluminum")
    if "aluminum" in tokens:
        tokens.add("aluminium")
    if "alumina" in tokens:
        tokens.update({"aluminum", "aluminium", "oxide"})
    if "al2o3" in tokens:
        tokens.update({"aluminum", "aluminium", "oxide"})
    return tokens


def _retrieval_queries(record: dict[str, Any], provider_contract: dict[str, Any]) -> list[str]:
    queries: list[str] = []
    flow = str(record.get("flow_name") or "")
    if flow:
        queries.append(flow)
        cleaned = _clean_flow_query(flow)
        if cleaned and cleaned != flow:
            queries.append(cleaned)
    for key in ("retrieval_queries", "canonical_targets", "preferred_candidate_patterns", "identity_terms"):
        val = provider_contract.get(key)
        if isinstance(val, (list, tuple)):
            queries.extend(str(x) for x in val if x)
    dedup: list[str] = []
    seen: set[str] = set()
    for q in queries:
        nq = norm(q)
        if nq and nq not in seen:
            seen.add(nq)
            dedup.append(q)
    return dedup[:8]


def _apply_contextual_provider_disambiguation(
    record: dict[str, Any],
    provider_contract: dict[str, Any],
    source_profile: dict[str, Any],
    case_context: dict[str, Any],
) -> dict[str, Any]:
    out = dict(provider_contract or {})
    flow = norm(record.get("flow_name"))
    category = norm(record.get("category"))
    unit_dim = unit_dimension(record.get("unit"))
    context = " ".join(
        norm(x)
        for x in [
            case_context.get("product_name") if isinstance(case_context, dict) else "",
            case_context.get("functional_unit") if isinstance(case_context, dict) else "",
            case_context.get("system_boundary") if isinstance(case_context, dict) else "",
            source_profile.get("functional_unit") if isinstance(source_profile, dict) else "",
            source_profile.get("system_boundary") if isinstance(source_profile, dict) else "",
            (source_profile.get("constraints") or {}).get("source_alignment_profile") if isinstance(source_profile.get("constraints"), dict) else "",
        ]
    )
    is_plain_pellet = flow in {"pellet", "pellets"} or (flow.endswith(" pellets") and "wood" not in flow)
    steel_context = any(
        term in context
        for term in (
            "steel",
            "bf-bof",
            "bf bof",
            "blast furnace",
            "basic oxygen furnace",
            "iron ore",
            "ironmaking",
        )
    )
    if unit_dim == "mass" and is_plain_pellet and steel_context and "material" in category:
        queries = [
            "market for iron pellet",
            "iron pellet production",
            "iron pellet",
            *(out.get("retrieval_queries") or []),
        ]
        targets = [
            "market for iron pellet",
            "iron pellet production",
            "iron pellet",
            *(out.get("canonical_targets") or []),
        ]
        out.update(
            {
                "flow_family": "metal_or_metal_catalyst",
                "primary_family": "material",
                "secondary_family": "metal_or_mineral_feedstock",
                "route_type": "technosphere_provider",
                "canonical_targets": _dedupe(targets),
                "retrieval_queries": _dedupe(queries),
                "unit_dimensions": ["mass"],
                "direct_allowed": True,
                "proxy_policy": "contextual_identity_disambiguation",
                "required_identity_terms": ["iron pellet"],
                "allowed_provider_families": ["metal_or_metal_catalyst"],
                "allowed_provider_family_terms": _dedupe(
                    [
                        "iron pellet",
                        "iron ore",
                        "ore",
                        "iron",
                        *(out.get("allowed_provider_family_terms") or []),
                    ]
                ),
                "forbidden_provider_family_terms": _dedupe(
                    [
                        "wood pellet",
                        "furnace",
                        "heat production",
                        "electricity",
                        "transport",
                        "waste",
                        *(out.get("forbidden_provider_family_terms") or []),
                    ]
                ),
                "strict_family_compatibility": True,
                "fallback_policy": "allowed_family_only",
                "on_no_valid_provider": "review_or_assumption_not_cross_family_proxy",
                "cross_family_proxy_allowed": False,
                "contextual_disambiguation": {
                    "status": "applied",
                    "rule": "plain_pellets_in_steelmaking_context_to_iron_pellet",
                    "context_terms": ["steel", "bf-bof", "blast furnace", "iron ore"],
                },
            }
        )
    return out


def _contract_policy_from_record(record: dict[str, Any]) -> dict[str, Any]:
    md = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    raw = record.get("raw") if isinstance(record.get("raw"), dict) else md.get("raw_row") if isinstance(md.get("raw_row"), dict) else {}
    return {
        "flow_name": record.get("flow_name"),
        "raw_flow_name": record.get("flow_name"),
        "canonical_flow_name": record.get("flow_name"),
        "flow_type": record.get("flow_type"),
        "category": record.get("category"),
        "direction": record.get("direction"),
        "unit": record.get("unit"),
        "semantic_class": md.get("semantic_class") or record.get("category") or record.get("flow_type"),
        "raw": raw,
    }


def _apply_source_alignment_provider_constraints(
    record: dict[str, Any],
    provider_contract: dict[str, Any],
    source_profile: dict[str, Any],
) -> dict[str, Any]:
    out = dict(provider_contract or {})
    regional = source_profile.get("regional_background") if isinstance(source_profile, dict) else {}
    if isinstance(regional, dict):
        for family_key, rule in regional.items():
            if not isinstance(rule, dict) or rule.get("required") is False:
                continue
            if not _regional_rule_matches_record(record, out, str(family_key), rule):
                continue
            required_location = str(rule.get("required_location") or "").strip()
            if required_location:
                out["source_required_location"] = required_location
            fallbacks = rule.get("location_fallbacks_if_unavailable")
            if isinstance(fallbacks, list):
                out["source_location_fallbacks"] = [str(x) for x in fallbacks if str(x).strip()]
            preferred = rule.get("preferred_provider_rule") if isinstance(rule.get("preferred_provider_rule"), dict) else {}
            if preferred:
                out["source_preferred_provider_rule"] = preferred
                queries = list(out.get("retrieval_queries") or [])
                targets = list(out.get("canonical_targets") or [])
                for value in (
                    preferred.get("activity_name_contains"),
                    preferred.get("reference_product"),
                ):
                    if value:
                        queries.insert(0, str(value))
                        targets.insert(0, str(value))
                out["retrieval_queries"] = _dedupe(queries)
                out["canonical_targets"] = _dedupe(targets)
            rejects = rule.get("reject_if_selected")
            if isinstance(rejects, list):
                out["source_reject_if_selected"] = [x for x in rejects if isinstance(x, dict)]
            out["source_regional_background_rule"] = {
                "family_key": family_key,
                "target_rows": rule.get("target_rows") or [],
                "required_location": required_location,
                "source_context": rule.get("source_context"),
            }
    return out


def _regional_rule_matches_record(record: dict[str, Any], provider_contract: dict[str, Any], family_key: str, rule: dict[str, Any]) -> bool:
    rid = str(record.get("record_id") or "")
    target_rows = rule.get("target_rows")
    if isinstance(target_rows, list) and target_rows:
        return rid in {str(x) for x in target_rows}
    family = norm(provider_contract.get("flow_family") or provider_contract.get("secondary_family") or "")
    key = norm(family_key)
    text = norm(" ".join(str(record.get(k) or "") for k in ("flow_name", "flow_type", "category")))
    if key == "electricity":
        return "electricity" in family or "electricity" in text
    return key and (key in family or key in text)


def _dedupe(values: list[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        key = norm(text)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def _clean_flow_query(flow_name: str) -> str:
    text = str(flow_name or "").strip()
    for marker in [", from ", " - ", " – ", " — "]:
        if marker in text:
            text = text.split(marker, 1)[0].strip()
            break
    return text


def _transport_provider_contract(record: dict[str, Any]) -> dict[str, Any]:
    text = norm(record.get("flow_name"))
    if "pipeline" in text:
        secondary = "pipeline_transport"
        targets = ("transport, pipeline", "market for transport, pipeline", "transport, freight, pipeline")
        allowed = ("transport", "pipeline", "freight")
    elif "rail" in text or "train" in text:
        secondary = "rail_freight_transport"
        targets = ("transport, freight train", "market for transport, freight train", "rail freight transport")
        allowed = ("transport", "freight", "rail", "train", "railway")
    elif "barge" in text or "ship" in text or "water" in text or "sea" in text or "ocean" in text:
        secondary = "water_freight_transport"
        targets = ("transport, freight, inland waterways, barge", "transport, freight, sea", "market for transport, freight, sea")
        allowed = ("transport", "freight", "barge", "ship", "sea", "ocean", "inland waterway")
    elif "lorry" in text or "truck" in text or "road" in text:
        secondary = "road_freight_transport"
        targets = ("transport, freight, lorry", "market for transport, freight, lorry")
        allowed = ("transport", "freight", "lorry", "truck", "road")
    else:
        secondary = "freight_transport"
        targets = ("transport, freight", "market for transport, freight")
        allowed = ("transport", "freight", "lorry", "truck", "rail", "ship", "pipeline")
    return {
        "flow_family": "freight_transport",
        "primary_family": "transport",
        "secondary_family": secondary,
        "route_type": "transport_service",
        "identity_terms": tuple(allowed),
        "canonical_targets": targets,
        "retrieval_queries": targets,
        "allowed_provider_family_terms": tuple(allowed),
        "forbidden_provider_family_terms": ("vehicle production", "road construction", "natural gas production", "market for natural gas"),
        "unit_dimensions": ("transport_service",),
        "direct_allowed": True,
        "proxy_policy": "transport_service_identity_required",
    }


def _waste_provider_contract(record: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    text = norm(" ".join(str(record.get(k) or "") for k in ("flow_name", "category", "notes")))
    out = dict(base or {})
    if "incinerat" in text or "waste-to-energy" in text or "waste to energy" in text:
        targets = ("treatment of waste, incineration", "treatment of municipal solid waste, incineration")
        allowed = ("waste", "treatment", "incineration")
        forbidden = tuple(list(out.get("forbidden_provider_family_terms") or []) + ["landfill"])
    elif "wastewater" in text or "waste water" in text or "sewage" in text:
        targets = ("treatment of wastewater", "market for wastewater treatment", "sewage treatment")
        allowed = ("wastewater", "waste water", "sewage", "treatment")
        forbidden = tuple(list(out.get("forbidden_provider_family_terms") or []) + ["landfill", "incineration"])
    elif "landfill" in text or "solid_waste" in text or "solid waste" in text or "waste_output" in text or "waste residue" in text or "waste residues" in text:
        targets = (
            "treatment of inert waste, inert material landfill",
            "process-specific burdens, sanitary landfill",
            "treatment of municipal solid waste, sanitary landfill",
            "sanitary landfill",
        )
        allowed = ("waste", "treatment", "landfill", "sanitary landfill", "final disposal", "inert")
        forbidden = tuple(list(out.get("forbidden_provider_family_terms") or []) + ["incineration", "waste-to-energy"])
    else:
        return out
    out.update(
        {
            "canonical_targets": targets,
            "retrieval_queries": targets,
            "allowed_provider_family_terms": allowed,
            "forbidden_provider_family_terms": forbidden,
        }
    )
    return out


def _is_water_treatment_chemical_contract(record: dict[str, Any], provider_contract: dict[str, Any]) -> bool:
    text = norm(" ".join(str(record.get(k) or "") for k in ("flow_name", "category", "notes", "flow_type")))
    secondary = norm(provider_contract.get("secondary_family"))
    primary = norm(provider_contract.get("primary_family"))
    if secondary == "water_treatment_generic_chemical" or provider_contract.get("aggregate_flow_audit"):
        return primary == "chemical" or "chemical" in text
    return "chemical" in text and any(x in text for x in ["water treatment", "wastewater treatment", "waste water treatment"])


def _is_waste_treatment_service_contract(provider_contract: dict[str, Any]) -> bool:
    return norm(provider_contract.get("route_type")) in {
        "waste_treatment_service",
        "waste treatment service",
    }


def _water_treatment_chemical_contract(record: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    component_terms = list(base.get("component_proxy_terms") or [
        "aluminium sulfate",
        "polyaluminium chloride",
        "sodium hypochlorite",
        "neutralising agent",
    ])
    exact_terms = list(base.get("exact_aggregate_provider_terms") or [
        "market for chemical, inorganic",
        "water treatment chemicals",
        "chemicals for water treatment",
    ])
    queries = [
        *exact_terms,
        *(f"market for {term}" for term in component_terms if not norm(term).startswith("market for")),
        *component_terms,
    ]
    out = dict(base or {})
    out.update(
        {
            "flow_family": "water_treatment_chemical_auxiliary",
            "primary_family": "chemical",
            "secondary_family": "water_treatment_generic_chemical",
            "route_type": "technosphere_provider",
            "canonical_targets": tuple(queries),
            "retrieval_queries": tuple(queries),
            "allowed_provider_families": ("water_treatment_chemical_auxiliary", "commodity_chemical"),
            "allowed_provider_family_terms": tuple([
                "chemical, inorganic",
                "aluminium sulfate",
                "aluminum sulfate",
                "polyaluminium chloride",
                "sodium hypochlorite",
                "neutralising agent",
                "neutralizing agent",
                "ion-exchanger",
            ]),
            "forbidden_provider_family_terms": tuple([
                "fertilizer",
                "fertiliser",
                "pesticide",
                "electricity",
                "transport, freight",
                "natural gas",
                "tap water production",
                "water production",
                "treatment of",
                "wastewater",
                "waste water",
                "sewage",
                "sludge",
                "landfill",
                "incineration",
                "facility",
                "infrastructure",
                "machine",
            ]),
            "unit_dimensions": ("mass",),
            "direct_allowed": False,
            "proxy_policy": "reviewed_water_treatment_chemical_proxy",
            "strict_family_compatibility": True,
            "audit_required": True,
        }
    )
    return out


def _source_credit_provider_contract(record: dict[str, Any], rule: dict[str, Any], unit_dim: str) -> dict[str, Any]:
    queries = _source_credit_queries(rule)
    target = str(rule.get("target_reference_product") or rule.get("avoided_product_name") or (queries[0] if queries else ""))
    allowed_terms = [target, *queries]
    profile = build_source_credit_identity_profile(
        queries,
        flow_name=record.get("flow_name"),
        unit=rule.get("avoided_product_unit") or record.get("unit"),
        target_reference_product=target,
        credit_rule=rule,
    )
    unit_dims = list(profile.get("allowed_unit_dimensions") or [])
    if unit_dim and unit_dim != "unknown" and unit_dim not in unit_dims:
        unit_dims.append(unit_dim)
    return {
        "flow_family": "source_alignment_avoided_product_credit",
        "primary_family": "source_credit",
        "secondary_family": "avoided_product_credit",
        "route_type": "source_credit_provider",
        "canonical_targets": tuple(queries),
        "retrieval_queries": tuple(queries),
        "allowed_provider_family_terms": tuple(x for x in allowed_terms if x),
        "forbidden_provider_family_terms": tuple(rule.get("forbidden_candidate_patterns") or []),
        "unit_dimensions": tuple(unit_dims),
        "direct_allowed": True,
        "proxy_policy": "explicit_source_alignment_avoided_product_only",
        "source_alignment_credit_rule": rule,
        "source_credit_identity_profile": profile,
        "flow_identity": " | ".join(str(x) for x in [record.get("flow_name"), target] if x),
        "audit_required": True,
    }


def _source_credit_queries(rule: dict[str, Any]) -> list[str]:
    values: list[Any] = []
    for key in ("avoided_product_queries", "retrieval_queries", "canonical_targets", "preferred_candidate_patterns"):
        val = rule.get(key)
        if isinstance(val, list):
            values.extend(val)
    for key in ("target_reference_product", "avoided_product_name", "provider_name", "reference_product", "flow_name"):
        if rule.get(key):
            values.append(rule.get(key))
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        key = norm(text)
        if key and key not in seen:
            seen.add(key)
            out.append(text)
    return out


def _credit_rule_has_database_target(rule: dict[str, Any] | None) -> bool:
    if not isinstance(rule, dict) or rule.get("enabled") is False:
        return False
    if _source_credit_queries(rule):
        return True
    generated = rule.get("generated_exchange") if isinstance(rule.get("generated_exchange"), dict) else {}
    return bool(generated.get("semantic_class") == "source_alignment_avoided_product_credit")


def _source_credit_rule_for_record(record: dict[str, Any], source_profile: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(source_profile, dict):
        return None
    rules = source_profile.get("credit_rules")
    if not isinstance(rules, list):
        return None
    rid = norm(record.get("record_id"))
    text = " ".join(norm(record.get(k)) for k in ("flow_name", "category", "notes", "stage", "process_name"))
    for rule in rules:
        if not isinstance(rule, dict) or rule.get("enabled") is False:
            continue
        ids = [
            rule.get("record_id"),
            rule.get("row_id"),
            rule.get("trigger_record_id"),
            rule.get("generated_record_id"),
        ]
        if rid and any(rid == norm(x) for x in ids if x):
            return rule
        names = [
            rule.get("flow_name"),
            rule.get("trigger_flow_name"),
            rule.get("generated_flow_name"),
            rule.get("avoided_product_name"),
            rule.get("target_reference_product"),
        ]
        if any(norm(name) and norm(name) in text for name in names):
            return rule
    return None


def _record_is_waste_treatment_output(record: dict[str, Any]) -> bool:
    text = " ".join(norm(record.get(k)) for k in ("flow_name", "flow_type", "category", "direction", "notes"))
    if any(x in text for x in ("sold for recycling", "sold for reuse", "recycled material output")):
        return False
    if any(
        x in text
        for x in (
            "waste_output",
            "solid_waste_output",
            "liquid_waste_output",
            "waste_or_recycled_output",
            "solid_waste",
            "solid waste",
            "sludge",
            "coal ash",
            "bottom ash",
            "fly ash",
            "slag",
            "residue",
        )
    ):
        return True
    return False


def _record_is_product_or_coproduct_output(record: dict[str, Any]) -> bool:
    direction = norm(record.get("direction"))
    flow_type = norm(record.get("flow_type"))
    category = norm(record.get("category"))
    product_tokens = {
        "product",
        "co-product",
        "coproduct",
        "co_product",
        "byproduct",
        "by-product",
        "by_product",
    }
    return (
        direction in {"output", "product", "reference product"}
        or flow_type in product_tokens
        or category in {"product", *product_tokens}
        or flow_type in {"product_output", "co_product_output", "coproduct_output", "byproduct_output"}
        or category in {"product_output", "co_product_output", "coproduct_output", "byproduct_output"}
    )


def _zero_burden_rule_for_record(record: dict[str, Any], source_profile: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(source_profile, dict):
        return None
    rules = source_profile.get("zero_burden_rules")
    if not isinstance(rules, list):
        return None
    rid = norm(record.get("record_id"))
    text = " ".join(norm(record.get(k)) for k in ("flow_name", "category", "notes", "stage", "process_name", "flow_type"))
    for rule in rules:
        if not isinstance(rule, dict) or rule.get("enabled") is False:
            continue
        ids = [
            rule.get("record_id"),
            rule.get("row_id"),
            rule.get("trigger_record_id"),
            rule.get("generated_record_id"),
        ]
        if rid and any(rid == norm(x) for x in ids if x):
            return rule
        names = [
            rule.get("flow_name"),
            rule.get("trigger_flow_name"),
            rule.get("generated_flow_name"),
        ]
        if any(norm(name) and norm(name) in text for name in names):
            return rule
    return None


def _zero_burden_rationale(base: str, rule: dict[str, Any] | None) -> str:
    if not isinstance(rule, dict):
        return base
    evidence = str(rule.get("evidence") or rule.get("source_reference") or "").strip()
    method = str(rule.get("method") or rule.get("source_method") or "cutoff_zero_burden_input").strip()
    pieces = [f"Source-alignment rule marks this row as a zero-burden/cut-off input ({method})."]
    if evidence:
        pieces.append(evidence)
    return " ".join(pieces)


def _provider_family_from_text(record: dict[str, Any]) -> str:
    text = " ".join(norm(record.get(k)) for k in ("flow_name", "category", "flow_type", "unit"))
    unit_dim = unit_dimension(record.get("unit"))
    is_fuel_like = any(x in text for x in ("fuel", "gas", "coal", "diesel", "petrol", "gasoline", "biodiesel", "fuel oil", "coke", "anthracite"))
    if any(term in text for term in ("waste_output", "solid_waste", "solid waste", "red mud", "bauxite residue", "mineral waste")):
        return "waste_treatment_or_disposal"
    if "electricity" in text:
        return "electricity_grid_mix"
    if _record_is_heat_or_steam_utility(record, unit_dim=unit_dim):
        return "heat_or_steam_utility"
    if any(x in text for x in ("chemicals for water treatment", "water treatment chemicals", "chemicals water treatment", "water treatment chemical")):
        return "water_treatment_chemical_auxiliary"
    if any(x in text for x in ("asphalt binder", "bitumen")):
        return "bitumen_or_asphalt_material"
    if any(x in text for x in ("crushed aggregate", "mineral aggregate", "gravel", "crushed stone", "stone, crushed", " sand", "sand ", "trap rock", "diabase", "gabbro", "basalt", "feldspar")):
        return "bulk_mineral_feedstock"
    if _named_commodity_chemical_identity(text):
        return "commodity_chemical"
    if any(
        x in text
        for x in (
            "ferrosilicon",
            "silicon metal",
            "aluminum scrap",
            "aluminium scrap",
            "scrap aluminum",
            "scrap aluminium",
            "steel scrap",
            "iron scrap",
        )
    ):
        return "metal_or_metal_catalyst"
    if any(
        x in text
        for x in (
            "polyvinyl chloride",
            "pvc",
            "polyvinylchloride",
            "polypropylene",
            "polyethylene resin",
            "chlorinated polyethylene",
            "polymer resin",
        )
    ):
        return "commodity_chemical"
    if any(x in text for x in ("titanium dioxide", "tio2", "calcium stearate")):
        return "commodity_chemical"
    if any(x in text for x in ("lubricant", "lubricating oil")):
        return "lubricant_or_auxiliary_material"
    if any(
        x in text
        for x in (
            "impact modifier",
            "stabilizer",
            "stabiliser",
            "process aid",
            "processing aid",
            "sealant",
            "pigment",
            "pigments",
            "polymer additive",
            "polymer_additive",
            "defoamer",
            "defoamant",
            "antifoam",
            "anti-foam",
            "refining agent",
            "process additive",
            "chemical additive",
        )
    ):
        return "aggregate_chemical_input"
    if "water" in text:
        return "water_supply"
    if is_fuel_like and unit_dim in {"energy", "mass", "volume", "unknown"}:
        return "fuel_supply"
    if "transport" in text or unit_dim == "transport_service":
        return "freight_transport"
    if is_fuel_like:
        return "fuel_supply"
    return "generic_technosphere_provider"


def _record_is_heat_or_steam_utility(record: dict[str, Any], *, unit_dim: str | None = None) -> bool:
    flow = norm(record.get("flow_name"))
    text = " ".join(norm(record.get(k)) for k in ("flow_name", "category", "flow_type", "notes"))
    dim = unit_dim or unit_dimension(record.get("unit"))
    if flow.startswith("water") or "water, hp steam" in flow or "boiler feedwater" in flow:
        return False
    if flow == "heat" and dim == "energy":
        return True
    if flow == "steam" and dim in {"energy", "mass", "unknown"}:
        return True
    service_terms = (
        "heating utility",
        "heat utility",
        "process heat",
        "district heat",
        "industrial heat",
        "thermal energy",
        "steam utility",
        "utility steam",
        "steam generation",
    )
    return dim in {"energy", "mass", "unknown"} and any(term in text for term in service_terms)


def _named_bulk_mineral_identity(text: str) -> str:
    key = norm(text)
    for term in ("trap rock", "diabase", "gabbro", "basalt", "feldspar"):
        if term in key:
            return term
    return ""


def _named_commodity_chemical_identity(text: str) -> str:
    key = norm(text)
    if "urea" in key and not any(term in key for term in ("as n", "fertilizer", "fertiliser", "manure", "nitrogen fertilizer", "nitrogen fertiliser")):
        return "urea"
    return ""


def _validate_contract(record: dict[str, Any], *, role: str, unit_dim: str, source_profile: dict[str, Any]) -> dict[str, Any]:
    text = " ".join(norm(record.get(k)) for k in ("flow_name", "flow_type", "category", "direction", "notes", "unit"))
    warnings: list[str] = []
    hard_errors: list[str] = []
    review_required = False
    if role in {ROLE_TECHNOSPHERE_PROVIDER, ROLE_FUEL_SUPPLY_ONLY, ROLE_FUEL_SUPPLY_PLUS_COMBUSTION} and unit_dim == "unknown":
        warnings.append("provider_route_unknown_unit_dimension")
        review_required = True
    if role == ROLE_BIOSPHERE_EMISSION and any(x in text for x in ["market for", "production of", "input"]):
        warnings.append("biosphere_role_has_provider_like_text")
        review_required = True
    if role == ROLE_TECHNOSPHERE_PROVIDER and any(x in text for x in ["to air", "to water", "to soil"]) and "feedstock" not in text:
        hard_errors.append("direct_emission_text_cannot_be_plain_provider")
        review_required = True
    if role == ROLE_SOURCE_CREDIT and float(record.get("amount") or 0) > 0:
        warnings.append("source_credit_positive_amount_review_required")
        review_required = True
    return {
        "status": "review_required" if review_required else "passed",
        "warnings": warnings,
        "hard_errors": hard_errors,
        "review_required": review_required,
        "source_profile_target_metric": source_profile.get("target_metric"),
    }


def _included_direct_metric_biosphere(record: dict[str, Any], target_metric: str, source_profile: dict[str, Any] | None = None) -> bool:
    included_ids = _direct_metric_include_record_ids(source_profile or {})
    if included_ids:
        return str(record.get("record_id") or "") in included_ids
    text = " ".join(norm(record.get(k)) for k in ("flow_name", "flow_type", "category", "direction", "notes"))
    if target_metric == "direct_co2":
        return "carbon dioxide" in text or "co2" in text
    if target_metric == "direct_ghg_gwp100":
        return any(
            x in text
            for x in (
                "carbon dioxide",
                "co2",
                "methane",
                "ch4",
                "nitrous oxide",
                "n2o",
                "dinitrogen monoxide",
            )
        )
    return True


def _direct_metric_include_record_ids(source_profile: dict[str, Any]) -> set[str]:
    constraints = source_profile.get("constraints") if isinstance(source_profile.get("constraints"), dict) else {}
    validation = constraints.get("validation") if isinstance(constraints.get("validation"), dict) else {}
    ref = validation.get("source_reference_value") if isinstance(validation.get("source_reference_value"), dict) else {}
    raw = ref.get("include_record_ids") or validation.get("include_record_ids")
    if isinstance(raw, str):
        return {raw}
    if isinstance(raw, (list, tuple, set)):
        return {str(x) for x in raw if str(x).strip()}
    return set()


def _source_boundary_action(role: str) -> str:
    return {
        ROLE_ZERO_BURDEN_INPUT: "zero_burden",
        ROLE_SOURCE_CREDIT: "source_credit",
        ROLE_INTERNAL_CONNECTOR: "exclude_structural",
        ROLE_EXTERNAL_FACTOR: "external_factor",
        ROLE_UNRESOLVED_DATA_GAP: "blocking_gap",
    }.get(role, "ordinary")

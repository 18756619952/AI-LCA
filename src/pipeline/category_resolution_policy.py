from __future__ import annotations

from typing import Any, Dict, Tuple


def lower(x: Any) -> str:
    return str(x or "").strip().lower()


def to_float(x: Any) -> float | None:
    if x in (None, ""):
        return None
    try:
        return float(x)
    except Exception:
        return None


GENERIC_CATEGORIES = {"", "generic_technosphere_input", "unknown", "unspecified", "technosphere_input"}
PROCESS_AID_OR_ADDITIVE_ALIASES = {
    "defoamer", "defoamers", "defoamant", "defoamants",
    "anti-foam", "anti foam", "antifoam", "antifoaming agent",
    "washing agent", "washing agents", "cleaning agent", "cleaning agents",
    "alkaline cleaner", "alkaline cleaners", "alkaline cleaning agent", "alkaline cleaning agents",
    "alkaline detergent", "alkaline detergents",
    "detergent", "detergents", "surfactant", "surfactants",
    "wetting agent", "wetting agents", "surface active agent", "surface-active agent",
    "refining agent", "process additive", "chemical additive",
    "citrus extract", "citrus oil", "citrus solvent", "citrus terpenes",
    "d-limonene", "limonene", "terpene solvent",
}
MINERAL_RAW_MATERIAL_ALIASES = {
    "sandstone", "limestone", "clay", "shale", "gypsum", "sand", "gravel", "aggregate",
    "stone", "quarry", "silica", "silica sand", "kaolin", "bauxite", "iron ore", "ore",
    "dolomite", "marl", "chalk", "basalt", "granite", "laterite", "pozzolan", "pozzolana",
}
METAL_OR_METALLOID_FEEDSTOCK_ALIASES = {
    "silicon metal", "ferrosilicon", "aluminium", "aluminum", "steel", "copper", "antimony",
}
SECONDARY_MINERAL_RESIDUE_ALIASES = {
    "tailings", "ferrous tailings", "iron tailings", "slag", "blast furnace slag", "steel slag",
    "fly ash", "bottom ash", "red mud", "waste rock", "mine waste", "industrial residue",
    "industrial byproduct", "industrial by-product", "residue",
}
WATER_INPUT_ALIASES = {
    "fresh water", "freshwater", "process water", "tap water", "water", "groundwater", "surface water",
    "river water", "well water", "cooling water", "industrial water",
}
FUEL_INPUT_ALIASES = {
    "natural gas", "diesel", "gasoline", "petrol", "fuel oil", "waste oil", "used oil",
    "heavy fuel oil", "light fuel oil", "residual oil", "coal", "coke", "petroleum coke",
    "anthracite", "charcoal", "biogas", "biomethane",
}
WASTEWATER_TREATMENT_ALIASES = {
    "wastewater treatment", "waste water treatment", "wastewater service", "waste water service",
    "sewage treatment", "effluent treatment", "sewage disposal", "effluent disposal",
    "liquid waste", "liquid wastes",
}
CATEGORY_SEARCH_ALIASES = {
    "fuel_or_energy_carrier_input": [
        "market for natural gas", "market for diesel", "market for fuel oil",
        "market for waste mineral oil", "waste mineral oil",
    ],
    "mineral_raw_material": [
        "market for gravel, crushed", "gravel production, crushed", "market for sand", "sand production",
        "market for limestone, crushed", "limestone production, crushed", "market for stone, crushed",
    ],
    "secondary_mineral_residue": [
        "market for industrial residue", "treatment of mineral waste", "market for inert waste",
        "market for blast furnace slag", "market for fly ash", "burden-free secondary material input",
    ],
    "water_input": [
        "market for tap water", "tap water production", "market for water, decarbonised",
        "market for water, completely softened", "water production, well", "water supply network",
    ],
    "wastewater_treatment": [
        "treatment of wastewater", "market for wastewater treatment", "sewage treatment",
        "waste water treatment", "effluent treatment",
    ],
}
CATEGORY_FALLBACK_POLICIES = {
    "aggregate_chemical_input": {
        "policy_id": "small_unspecified_process_chemical_screening_fallback_v1",
        "max_amount_by_unit": {"kg": 2.0},
        "risk_level": "high",
        "attention_level": "soft",
        "reason": "small unspecified functional process chemical/additive; nonblocking screening fallback with audit when no reviewed proxy provider is available",
        "preferred_resolution_next": "supply formulation, exact additive identity, reviewed aggregate chemical provider, or literature factor during expert review",
    },
    "mineral_raw_material": {
        "policy_id": "mineral_raw_material_small_quantity_screening_fallback_v1",
        "max_amount_by_unit": {"kg": 0.05},
        "risk_level": "high",
        "attention_level": "soft",
        "reason": "small unresolved mineral raw material; nonblocking screening fallback with audit, not a verified provider mapping",
        "preferred_resolution_next": "map to quarry/mineral aggregate provider or literature factor during expert review",
    },
    "secondary_mineral_residue": {
        "policy_id": "secondary_mineral_residue_small_quantity_burden_free_screening_fallback_v1",
        "max_amount_by_unit": {"kg": 0.1},
        "risk_level": "high",
        "attention_level": "soft",
        "reason": "small unresolved secondary mineral residue/byproduct; nonblocking burden-free screening fallback with audit",
        "preferred_resolution_next": "confirm allocation/burden-free assumption or map to residue/waste treatment provider during expert review",
    },
    "water_input": {
        "policy_id": "water_input_small_quantity_screening_fallback_v1",
        "max_amount_by_unit": {"m3": 0.01, "m^3": 0.01, "kg": 10.0, "l": 10.0, "liter": 10.0, "litre": 10.0},
        "risk_level": "medium",
        "attention_level": "soft",
        "reason": "small unresolved water input; nonblocking screening fallback with audit, not a verified water-supply mapping",
        "preferred_resolution_next": "map to tap/process/well water provider or literature water-supply factor during expert review",
    },
}


def _contains_alias(name: str, aliases: set[str]) -> bool:
    n = lower(name)
    return any(a in n for a in aliases)


def infer_category(flow_name: Any, unit: Any, existing_category: Any = None) -> Tuple[str, str]:
    current = lower(existing_category)
    name = lower(flow_name)
    u = lower(unit)
    if _contains_alias(name, PROCESS_AID_OR_ADDITIVE_ALIASES):
        return "aggregate_chemical_input", "category_from_unspecified_process_chemical_alias"
    if current and current not in GENERIC_CATEGORIES:
        return current, "kept_existing_non_generic_semantic_category"
    if _contains_alias(name, SECONDARY_MINERAL_RESIDUE_ALIASES):
        return "secondary_mineral_residue", "category_from_secondary_mineral_residue_alias"
    if _contains_alias(name, WASTEWATER_TREATMENT_ALIASES):
        return "wastewater_treatment", "category_from_wastewater_treatment_alias"
    if _contains_alias(name, WATER_INPUT_ALIASES) and "wastewater" not in name and "waste water" not in name:
        return "water_input", "category_from_water_input_alias"
    if _contains_alias(name, FUEL_INPUT_ALIASES):
        return "fuel_or_energy_carrier_input", "category_from_fuel_input_alias"
    if "iron corrective" in name or ("iron" in name and "corrective" in name):
        return "metal_or_metal_catalyst", "category_from_iron_corrective_alias"
    if _contains_alias(name, METAL_OR_METALLOID_FEEDSTOCK_ALIASES) or ("silicon" in name and "dioxide" not in name):
        return "metal_or_metal_catalyst", "category_from_metal_or_metalloid_feedstock_alias"
    if _contains_alias(name, MINERAL_RAW_MATERIAL_ALIASES):
        return "mineral_raw_material", "category_from_mineral_raw_material_alias"
    if u in {"m3", "m^3", "l", "liter", "litre"} and "water" in name:
        return "water_input", "category_from_water_unit_and_name"
    return current or "generic_technosphere_input", "kept_generic_semantic_category"


def enrich_contract_record(record: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(record)
    old_category = out.get("semantic_category")
    category, source = infer_category(out.get("flow_name"), out.get("unit"), old_category)
    out["semantic_category_original"] = old_category
    out["semantic_category"] = category
    out["semantic_category_resolution_source"] = source
    out["category_search_aliases"] = CATEGORY_SEARCH_ALIASES.get(category, [])
    policy = CATEGORY_FALLBACK_POLICIES.get(category)
    if policy:
        out["category_fallback_policy"] = policy
    return out


def _amount_within_policy(amount: Any, unit: Any, policy: Dict[str, Any]) -> bool:
    value = to_float(amount)
    if value is None:
        return False
    u = lower(unit)
    thresholds = policy.get("max_amount_by_unit") or {}
    if u not in thresholds:
        return False
    try:
        return abs(value) <= float(thresholds[u])
    except Exception:
        return False


def apply_category_fallback_to_governance_row(row: Dict[str, Any], contract: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    policy = contract.get("category_fallback_policy") or {}
    category = contract.get("semantic_category") or row.get("semantic_category")
    if not policy:
        return row, False
    if row.get("record_role") != "technosphere_input" or row.get("can_enter_bw2"):
        return row, False
    if row.get("provider_status") not in {"unresolved", None, ""}:
        return row, False
    if not _amount_within_policy(row.get("amount"), row.get("unit"), policy):
        out = dict(row)
        out["category_resolution_policy"] = policy.get("policy_id")
        out["category_resolution_status"] = "blocking_quantity_exceeds_category_screening_threshold"
        out["semantic_category"] = category
        return out, False
    out = dict(row)
    out.update({
        "semantic_category": category,
        "calculation_path": "category_screening_fallback_nonblocking",
        "risk_level": policy.get("risk_level", "high"),
        "bw2_action": "exclude_unmapped_small_input_with_screening_fallback_audit",
        "affects_inventory_completeness": False,
        "can_enter_bw2": False,
        "can_enter_hybrid_calculation": True,
        "needs_attention": True,
        "attention_level": policy.get("attention_level", "soft"),
        "status_reason": "category_screening_fallback_nonblocking: " + str(policy.get("reason") or policy.get("policy_id")),
        "provider_status": "category_fallback_nonblocking_unmapped",
        "category_fallback_applied": True,
        "category_resolution_policy": policy.get("policy_id"),
        "category_resolution_status": "nonblocking_screening_fallback_applied",
        "category_search_aliases": contract.get("category_search_aliases") or [],
        "preferred_resolution_next": policy.get("preferred_resolution_next"),
        "result_grade_effect": "screening_with_assumption",
    })
    return out, True

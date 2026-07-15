#!/usr/bin/env python3
"""
Build a flow-level semantic mapping policy from the LCI semantic plan.

This script is intentionally category-level rather than record-specific.  It does
not select Brightway/ecoinvent providers.  Instead it translates information
already available in the semantic plan, normalization report, and structured LCI
bundle into auditable policy hints used later by candidate retrieval and ranking.

Main purpose
------------
Close the semantic gap between early LLM-assisted LCI interpretation and later
candidate selection:

    semantic_plan -> semantic_mapping_policy -> query expansion -> candidate ranking

The policy is advisory but deterministic.  LLM selector can still override it,
but the override must be visible in selection_trace / rationale.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from src.core.semantic_taxonomy import classify_record as classify_taxonomy_record
    from src.mapping.category_policies import (
        agrochemical_proxy_policy,
        fertilizer_proxy_policy,
        looks_like_energy_carrier,
        looks_like_agrochemical_or_pesticide,
        looks_like_fertilizer_or_nutrient,
        looks_like_transport_service,
    )
    from src.mapping.family_policies import explicit_electricity_generation_route
    from src.mapping.provider_family_contracts import build_contract_aligned_hint_profile
except Exception:  # pragma: no cover
    classify_taxonomy_record = None
    agrochemical_proxy_policy = None
    fertilizer_proxy_policy = None
    looks_like_energy_carrier = None
    looks_like_agrochemical_or_pesticide = None
    looks_like_fertilizer_or_nutrient = None
    looks_like_transport_service = None
    explicit_electricity_generation_route = None
    build_contract_aligned_hint_profile = None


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


def n(x: Any) -> str:
    return str(x or "").strip().lower()


def toks(x: Any) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", n(x)) if len(t) > 1]


def records_from_bundle(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    slci = bundle.get("structured_lci") if isinstance(bundle.get("structured_lci"), dict) else {}
    recs = slci.get("records") if isinstance(slci.get("records"), list) else []
    return [r for r in recs if isinstance(r, dict)]


def record_id(r: dict[str, Any]) -> str:
    return str(r.get("record_id") or r.get("id") or "").strip()


def flow_name(r: dict[str, Any]) -> str:
    return str(r.get("raw_flow_name") or r.get("canonical_flow_name") or r.get("flow_name") or r.get("name") or "").strip()


def stage_name(r: dict[str, Any]) -> str:
    return str(r.get("stage") or "").strip()


def unit_name(r: dict[str, Any]) -> str:
    return str(r.get("unit") or r.get("source_unit") or r.get("amount_unit") or "").strip()


def _metadata(r: dict[str, Any]) -> dict[str, Any]:
    return r.get("metadata") if isinstance(r.get("metadata"), dict) else {}


def _semantic_contract(r: dict[str, Any]) -> dict[str, Any]:
    md = _metadata(r)
    return r.get("semantic_contract") if isinstance(r.get("semantic_contract"), dict) else (
        md.get("semantic_contract") if isinstance(md.get("semantic_contract"), dict) else {}
    )


def _is_source_component_recipe_record(r: dict[str, Any]) -> bool:
    md = _metadata(r)
    if isinstance(md.get("source_alignment_component_recipe_generated"), dict):
        return True
    rid = record_id(r)
    return rid.startswith("source_component_") and str(r.get("object_type") or "") == "source_alignment_component_recipe_exchange"


def _source_component_explicit_semantic_class(r: dict[str, Any]) -> str:
    if not _is_source_component_recipe_record(r):
        return ""
    contract = _semantic_contract(r)
    cls = str(contract.get("semantic_class") or r.get("semantic_class") or "").strip()
    if cls and cls not in {"source_alignment_component_recipe_input", "generic_technosphere_input", "unknown", "none"}:
        return cls
    return ""


def _contract_excludes_provider_mapping(r: dict[str, Any]) -> bool:
    contract = _semantic_contract(r)
    return bool(
        contract
        and contract.get("biosphere_route") is not True
        and contract.get("mapping_eligible") is False
        and contract.get("requires_provider") is False
    )


def _source_alignment_retrieval_hints(r: dict[str, Any]) -> dict[str, Any]:
    md = _metadata(r)
    hints = md.get("source_alignment_retrieval_hints") if isinstance(md.get("source_alignment_retrieval_hints"), dict) else {}
    return hints


def _dedupe(items: list[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = str(item or "").strip()
        k = n(s)
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(s)
    return out


def _flow_identity_is_fuel(flow_identity: Any) -> bool:
    f = n(flow_identity)
    if (
        f.startswith("water")
        or "water withdrawal" in f
        or "water use" in f
        or f.startswith("air ")
        or "air used for" in f
        or f.startswith("carbon dioxide")
        or f.startswith("co2")
    ):
        return False
    return any(x in f for x in [
        "natural gas", "diesel", "hydrogen", "fuel", "coal", "anthracite",
        "coke", "coke breeze", "coke oven gas", "charcoal", "petroleum coke",
        "biogas", "biomethane", "waste oil", "used oil",
    ])


# N55B_INTERNAL_SUBSYSTEM_POLICY_V1

def _n55b_record_text(r: dict[str, Any]) -> str:
    try:
        md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
    except Exception:
        md = {}
    parts = [
        flow_name(r),
        stage_name(r),
        r.get("flow_type"),
        r.get("direction"),
        r.get("process_name"),
        r.get("notes"),
        r.get("semantic_class"),
        r.get("role_hint"),
        r.get("object_type"),
        md.get("raw_row") if isinstance(md.get("raw_row"), str) else "",
    ]
    try:
        import json
        parts.append(json.dumps(md, ensure_ascii=False))
    except Exception:
        pass
    return " ".join(n(x) for x in parts if x not in (None, ""))


def _n55b_is_internal_subsystem_connector(r: dict[str, Any]) -> bool:
    text = _n55b_record_text(r)
    flow_type = n(r.get("flow_type"))
    review_state = n(r.get("review_state"))
    object_type = n(r.get("object_type"))

    if "lci_sg_internal_subsystem_connector_excluded" in text:
        return True

    if "foreground_internal_subsystem_connector" in text:
        return True

    internal_type = (
        flow_type in {
            "internal_intermediate_input",
            "internal_intermediate",
            "internal_feedstock",
            "foreground_connector",
            "foreground_internal_connector",
            "normalization_relation",
        }
        or ("internal" in flow_type and "input" in flow_type)
    )

    explicit_do_not_map = (
        "do not map" in text
        or "do not also map" in text
        or "not map this row as external input" in text
        or "not mapped as external input" in text
        or "not an external input" in text
        or ("do not" in text and "map" in text and "external input" in text)
    )

    expanded_subsystem_hint = (
        "internal link" in text
        or "expanded agricultural subsystem" in text
        or "expanded below" in text
        or "inputs are expanded" in text
        or ("expanded" in text and "rows" in text)
        or ("expanded" in text and "below" in text)
        or ("subsystem" in text and "expanded" in text)
        or ("subsystem" in text and "below" in text)
        or "foreground subsystem" in text
        or "process node" in text
        or "stage node" in text
    )

    if "lci_sg_internal_or_structural_excluded" in review_state:
        return True

    if "lci_sg_excluded_non_external_exchange" in object_type:
        return True

    return bool(internal_type and (explicit_do_not_map or expanded_subsystem_hint))



def semantic_sets(semantic_plan: dict[str, Any]) -> dict[str, set[str]]:
    sb = semantic_plan.get("system_boundary_guidance") if isinstance(semantic_plan.get("system_boundary_guidance"), dict) else {}
    return {
        "inputs": set(map(str, sb.get("input_records") or [])),
        "products": set(map(str, sb.get("product_output_records") or [])),
        "coproducts": set(map(str, sb.get("co_product_records") or [])),
        "emissions": set(map(str, sb.get("direct_emission_records") or [])),
        "transport": set(map(str, sb.get("transport_records") or [])),
    }


def mapping_categories(semantic_plan: dict[str, Any]) -> dict[str, str]:
    mg = semantic_plan.get("mapping_guidance") if isinstance(semantic_plan.get("mapping_guidance"), dict) else {}
    cats = mg.get("high_risk_record_categories") if isinstance(mg.get("high_risk_record_categories"), dict) else {}
    return {str(k): str(v) for k, v in cats.items()}


def base_policy(r: dict[str, Any], rid: str, semantic_class: str) -> dict[str, Any]:
    return {
        "record_id": rid,
        "flow_name": flow_name(r),
        "stage": stage_name(r),
        "semantic_class": semantic_class,
        "expected_provider_type": ["market", "market group"],
        "preferred_query_terms": [],
        "preferred_activity_terms": [],
        "preferred_reference_terms": [],
        "penalized_activity_terms": [],
        "penalized_reference_terms": [],
        "forbidden_terms": [],
        "unsupported_specificity_terms": [],
        "location_priority": ["target_location", "RoW", "GLO", "RER"],
        "default_assumption": None,
        "proxy_allowed": False,
        "proxy_risk": "medium",
        "notes": [],
    }


def infer_semantic_class(r: dict[str, Any], rid: str, sets: dict[str, set[str]], cats: dict[str, str]) -> str:
    f = n(flow_name(r))
    st = n(stage_name(r))
    cat = n(cats.get(rid))

    if _contract_excludes_provider_mapping(r):
        contract = _semantic_contract(r)
        return str(contract.get("semantic_class") or "informational_record")

    explicit_component_class = _source_component_explicit_semantic_class(r)
    if explicit_component_class:
        return explicit_component_class

    if classify_taxonomy_record is not None:
        try:
            taxonomy_state = classify_taxonomy_record(r)
            if taxonomy_state.status_class == "biosphere":
                return "biosphere_emission"
            if taxonomy_state.status_class == "structural_excluded" and taxonomy_state.semantic_category in {
                "foreground_connector_or_normalization_relation",
                "foreground_internal_connector",
                "internal_intermediate",
                "internal_material_transfer",
                "target_product_output",
                "co_product_output",
                "water_consumption_indicator",
                "resource_consumption_indicator",
                "solid_waste_inventory_indicator",
                "ambient_air_input",
                "informational_record",
            }:
                return taxonomy_state.semantic_category
        except Exception:
            pass

    # N55B_INTERNAL_SUBSYSTEM_POLICY_V1
    if _n55b_is_internal_subsystem_connector(r):
        return "foreground_connector_or_normalization_relation"
    if rid in sets["emissions"] or "emission" in f or f in {"n2o", "co2", "ch4"}:
        return "biosphere_emission"
    flow_identity = " ".join(str(x or "") for x in [flow_name(r), r.get("canonical_flow_name"), r.get("raw_flow_name")])
    transport_service_like = (
        looks_like_transport_service(flow_identity, unit=unit_name(r), flow_type=r.get("flow_type"))
        if looks_like_transport_service
        else ("ton km" in f or "ton-km" in f)
    )
    if (
        f == "air"
        or (f.startswith("air ") and any(x in f for x in [" burning", " combustion", " burner", " furnace", " boiler"]))
        or any(x in f for x in [
            "ambient air", "atmospheric air", "combustion air", "air for combustion",
            "air used for combustion", "air used for burning", "burning air", "intake air",
        ])
    ) and not any(x in f for x in [
        "compressed air", "liquid air", "industrial air", "instrument air",
        "air separation", "oxygen-enriched air", "oxygen enriched air",
    ]):
        return "ambient_air_input"
    if any(x in f for x in [
        "wastewater treatment", "waste water treatment", "wastewater service",
        "waste water service", "sewage treatment", "effluent treatment",
        "sewage disposal", "effluent disposal", "liquid waste",
        "liquid wastes",
        "to landfill", "sanitary landfill", "inert material landfill",
        "to incineration", "waste incineration", "waste-to-energy",
        "waste to energy", "final disposal", "waste treatment",
        "waste disposal", "solid waste treatment",
    ]):
        return "waste_treatment_or_disposal"
    if any(x in f for x in [
        "fresh water", "tap water", "process water", "cooling water", "deionized water", "deionised water",
        "water withdrawal", "water use", "water loss",
    ]) or f == "water" or f.startswith("water,"):
        return "water_supply"
    if "electricity" in f or "power" in f:
        return "electricity"
    if "waste oil" in f or "used oil" in f:
        return "fuel_or_energy_carrier_input"
    fuel_like = (
        (
            looks_like_energy_carrier
            and looks_like_energy_carrier(flow_identity)
            and not any(x in f for x in ("electricity", "power"))
            and _flow_identity_is_fuel(flow_identity)
        )
        or _flow_identity_is_fuel(flow_identity)
    )
    if fuel_like:
        return "fuel_or_energy_carrier_input"
    if rid in sets["transport"] or transport_service_like or "freight" in f:
        return "freight_transport"
    if any(x in f for x in ["lubricant", "lubricants", "lubricating oil"]):
        return "lubricant_or_auxiliary_material"
    if any(x in f for x in [
        "defoamer", "defoamers", "defoamant", "defoamants",
        "anti-foam", "anti foam", "antifoam", "antifoaming agent",
        "washing agent", "washing agents", "cleaning agent", "cleaning agents",
        "alkaline cleaner", "alkaline cleaners", "alkaline cleaning agent", "alkaline cleaning agents",
        "alkaline detergent", "alkaline detergents",
        "detergent", "detergents", "surfactant", "surfactants",
        "wetting agent", "wetting agents", "surface active agent", "surface-active agent",
        "refining agent", "process additive", "chemical additive", "additive",
        "citrus extract", "citrus oil", "citrus solvent", "citrus terpenes",
        "d-limonene", "limonene", "terpene solvent",
    ]):
        return "aggregate_chemical_input"
    if "calcium oxide" in f or "quicklime" in f:
        return "quicklime_or_calcium_oxide"
    if "iron corrective" in f or ("iron" in f and "corrective" in f):
        return "metal_or_metal_catalyst"
    if any(x in f for x in ["slag", "fly ash", "pozzolan", "pozzolana", "supplementary cementitious", "scm", "mineral admixture", "calcined clay"]):
        return "cementitious_material"
    if any(x in f for x in ["sandstone", "limestone", "dolomite", "gypsum", "kaolinitic clay", "clay", "sand", "gravel", "crushed stone", "stone", "shale", "marl", "chalk", "basalt", "granite", "aggregate"]):
        if any(x in f for x in ["soil ph", "liming agent", "agricultural lime"]) or "ph regulator" in cat:
            return "agricultural_liming_or_caco3"
        return "bulk_mineral_feedstock"
    if "calcium carbonate" in f or "caco3" in f or "ph regulator" in cat:
        return "agricultural_liming_or_caco3"
    if "amylase" in f or "enzyme" in f or "bio_process" in cat or "biocatalyst" in cat:
        return "industrial_enzyme"
    if "yeast" in f:
        return "biological_process_input"
    if any(x in f for x in [
        "silica gel", "activated silica", "silica fume", "silica support",
        "silica adsorbent", "silicon dioxide", "sio2",
    ]):
        return "commodity_chemical"
    if any(x in f for x in [
        "synthesis catalyst", "process catalyst", "reaction catalyst", "catalyst",
        "process reagent", "reaction reagent", "reagent", "methoxide", "methylate",
    ]):
        return "catalyst_or_process_reagent"
    context = " ".join(str(x or "") for x in [flow_name(r), stage_name(r), r.get("process_name"), r.get("notes"), cat])

    # Provider-family contract v1:
    # classify fertilizer/nutrient identity from the FLOW IDENTITY itself, not
    # from broad stage/context text.  Terms such as "nutrient recovery" in a
    # process/stage must not convert Hexane or Natural gas into fertilizer
    # records.  Context can support the classification later, but it cannot be
    # the sole trigger for this high-impact provider-family contract.
    nutrient_context = n(" ".join(str(x or "") for x in [stage_name(r), r.get("process_name"), r.get("notes"), cat]))
    fertilizer_context = any(x in nutrient_context for x in [
        "fertilizer", "fertiliser", "nutrient", "cultivation", "agriculture", "agricultural",
        "farming", "field application", "as n", "as p2o5", "as k2o",
    ])
    if f in {"ammonia", "anhydrous ammonia"} and not fertilizer_context:
        return "commodity_chemical"

    nutrient_like = (
        (looks_like_fertilizer_or_nutrient and looks_like_fertilizer_or_nutrient(flow_identity, context=None))
        or any(x in f for x in [
            "nitrogen", "phosphorus", "potassium", "urea", "fertiliser", "fertilizer",
            "phosphate", "ammonium", "nitrate", "potash", "dap",
            "diammonium phosphate", "monoammonium phosphate", "p2o5", "k2o",
        ])
        or ("ammonia" in f and fertilizer_context)
    )
    # Fertilizer/nutrient identity has priority over generic agricultural chemical
    # context. This prevents DAP/ammonium phosphate and other nutrient compounds
    # from falling into pesticide/agrochemical proxy fallback.
    if nutrient_like:
        return "fertilizer_or_nutrient"
    if (looks_like_agrochemical_or_pesticide and looks_like_agrochemical_or_pesticide(flow_identity, stage=stage_name(r), context=context)) or "agrochemical" in cat or "pesticide" in cat or "crop protection" in cat:
        return "agrochemical_or_pesticide"
    if any(x in f for x in ["sodium hydroxide", "sulfuric acid", "acid", "hydroxide"]):
        return "commodity_chemical"
    if _flow_identity_is_fuel(flow_identity):
        return "fuel_or_energy_carrier_input"
    if rid in sets["products"]:
        return "target_product_output"
    if rid in sets["coproducts"]:
        return "co_product_output"
    if any(x in f for x in [
        "corn grain", "maize grain", "grain corn", "soybean", "soy bean", "sugarcane",
        "stover", "straw", "crop biomass", "biomass feedstock",
    ]):
        return "biomass_residue_feedstock"
    return "generic_technosphere_input"


def build_policy_for_record(r: dict[str, Any], rid: str, semantic_class: str, product_context: dict[str, Any]) -> dict[str, Any]:
    p = base_policy(r, rid, semantic_class)
    f = n(flow_name(r))
    stage = n(stage_name(r))

    if semantic_class == "electricity":
        explicit_route = ""
        if explicit_electricity_generation_route:
            explicit_route = explicit_electricity_generation_route(flow_name(r), r.get("canonical_flow_name"))
        # Category-level default: unspecified industrial/process electricity is medium voltage.
        # This is deliberately not row-specific.  It only applies when the LCI does not state voltage.
        if explicit_route:
            p.update({
                "expected_provider_type": ["production", "market group", "market"],
                "preferred_query_terms": [
                    f"electricity production, {explicit_route}",
                    f"{explicit_route} electricity",
                    "electricity, low voltage",
                ],
                "preferred_activity_terms": [f"electricity production, {explicit_route}", "electricity production"],
                "preferred_reference_terms": ["electricity", "low voltage", explicit_route],
                "penalized_reference_terms": ["medium voltage", "high voltage"],
                "forbidden_terms": [
                    "coal mining", "aluminium industry", "cobalt industry",
                    "laptop", "computer", "electric bicycle", "transmission network", "internal use",
                    "treatment of", "waste treatment", "wastewater", "sewage", "sludge", "landfill", "incineration",
                ],
                "unsupported_specificity_terms": [
                    "coal mining", "aluminium industry", "cobalt industry",
                    "transmission network", "for internal use",
                ],
                "default_assumption": "electricity with an explicit generation route should preserve that route in provider search instead of defaulting to a generic grid market",
                "proxy_allowed": True,
                "proxy_risk": "medium",
                "require_market_dataset": False,
                "allow_generation_dataset": True,
                "electricity_generation_route": explicit_route,
                "target_semantic_family": "electricity_generation_route_supply",
            })
        else:
            p.update({
                "expected_provider_type": ["market group", "market"],
                "preferred_query_terms": [
                    "market group for electricity, medium voltage",
                    "market for electricity, medium voltage",
                    "electricity, medium voltage",
                ],
                "preferred_activity_terms": ["market group for electricity", "market for electricity"],
                "preferred_reference_terms": ["electricity", "medium voltage"],
                "penalized_reference_terms": ["high voltage", "low voltage"],
                "forbidden_terms": [
                    "coal mining", "aluminium industry", "cobalt industry", "renewable energy products",
                    "laptop", "computer", "electric bicycle", "transmission network", "internal use",
                ],
                "unsupported_specificity_terms": [
                    "high voltage", "low voltage", "coal mining", "aluminium industry", "cobalt industry",
                    "transmission network", "for internal use",
                ],
                "default_assumption": "unspecified process electricity defaults to medium-voltage grid market/group unless the LCI explicitly states voltage or end-use context",
                "proxy_allowed": True,
                "proxy_risk": "medium",
            })

    elif semantic_class == "freight_transport":
        p.update({
            "expected_provider_type": ["market", "market group"],
            "preferred_query_terms": [
                "market for transport, freight, lorry, unspecified",
                "market group for transport, freight, lorry, unspecified",
                "transport, freight, lorry, unspecified",
            ],
            "preferred_activity_terms": ["market for transport, freight, lorry, unspecified", "market group for transport, freight, lorry, unspecified"],
            "preferred_reference_terms": ["transport, freight, lorry, unspecified"],
            "penalized_activity_terms": ["refrigeration", "refrigerated", "freezing", "cooling", "reefer"],
            "penalized_reference_terms": ["refrigeration", "freezing", "cooling", "reefer"],
            "forbidden_terms": ["passenger", "aircraft", "ship", "barge", "rail"],
            "unsupported_specificity_terms": [
                "refrigeration", "refrigerated", "reefer", "freezing", "cooling",
                "euro3", "euro4", "euro5", "euro6", "3.5-7.5", "7.5-16", "16-32", "28 metric ton",
                "fatty acid methyl ester", "liquefied petroleum gas", "electric",
            ],
            "default_assumption": "generic freight transport without vehicle size, emission standard, fuel, or refrigeration should prefer unspecified lorry market/group",
            "proxy_allowed": True,
            "proxy_risk": "medium",
        })

    elif semantic_class == "quicklime_or_calcium_oxide":
        p.update({
            "expected_provider_type": ["market"],
            "preferred_query_terms": ["market for quicklime, milled, loose", "quicklime, milled, loose", "market for quicklime"],
            "preferred_activity_terms": ["market for quicklime"],
            "preferred_reference_terms": ["quicklime", "milled", "loose"],
            "penalized_activity_terms": ["packed", "in pieces", "production"],
            "penalized_reference_terms": ["packed", "in pieces"],
            "forbidden_terms": ["zinc mine", "rare earth", "cement", "limestone"],
            "unsupported_specificity_terms": ["packed", "in pieces"],
            "default_assumption": "calcium oxide is quicklime; if physical form is unspecified, prefer loose market and avoid packed/specific form unless supported",
            "proxy_allowed": False,
            "proxy_risk": "low",
        })

    elif semantic_class == "agricultural_liming_or_caco3":
        p.update({
            "expected_provider_type": ["market", "market group"],
            "preferred_query_terms": ["soil pH raising agent as CaCO3", "market for soil pH raising agent, as CaCO3", "agricultural lime"],
            "preferred_activity_terms": ["soil pH raising agent", "market for soil pH raising agent"],
            "preferred_reference_terms": ["soil pH raising agent", "as CaCO3", "calcium carbonate"],
            "forbidden_terms": ["precipitated", "calcium nitrate", "rare earth", "cobalt", "copper"],
            "unsupported_specificity_terms": ["precipitated"],
            "default_assumption": "agricultural calcium carbonate should map to liming/soil pH raising function rather than industrial precipitated CaCO3",
            "proxy_allowed": True,
            "proxy_risk": "high",
        })

    elif semantic_class == "industrial_enzyme":
        p.update({
            "expected_provider_type": ["market", "production"],
            "preferred_query_terms": ["market for enzymes", "enzymes", "enzyme production", "industrial enzyme"],
            "preferred_activity_terms": ["enzyme", "enzymes"],
            "preferred_reference_terms": ["enzyme", "enzymes"],
            "forbidden_terms": ["electricity", "transport", "land tenure", "wastewater", "sludge", "metal", "ore"],
            "default_assumption": "specific enzyme inputs can use generic enzymes only as functional proxy with high-risk audit",
            "proxy_allowed": True,
            "proxy_risk": "high",
        })

    elif semantic_class == "biological_process_input":
        p.update({
            "expected_provider_type": ["market", "production"],
            "preferred_query_terms": ["market for fodder yeast", "fodder yeast", "yeast production", "fermentation yeast"],
            "preferred_activity_terms": ["yeast", "fodder yeast"],
            "preferred_reference_terms": ["yeast", "fodder yeast"],
            "forbidden_terms": ["electricity", "transport", "land tenure", "protein feed", "wastewater"],
            "default_assumption": "yeast/biological fermentation input may require functional proxy and audit when no exact dataset exists",
            "proxy_allowed": True,
            "proxy_risk": "high",
        })

    elif semantic_class == "agrochemical_or_pesticide":
        proxy_policy = agrochemical_proxy_policy(flow_name(r), stage=stage_name(r), context=" ".join(str(x or "") for x in [flow_name(r), stage_name(r), r.get("process_name"), r.get("notes")])) if agrochemical_proxy_policy else {}
        p.update({
            "expected_provider_type": ["market", "market group", "production"],
            "preferred_query_terms": list(proxy_policy.get("preferred_query_terms") or [
                "market for pesticide, unspecified",
                "pesticide, unspecified",
                "market for plant protection product",
                "agrochemical",
                "herbicide",
                "pesticide",
                "fungicide",
                "insecticide",
            ]),
            "preferred_activity_terms": ["market for pesticide", "pesticide", "plant protection", "agrochemical"],
            "preferred_reference_terms": ["pesticide", "plant protection product", "agrochemical"],
            "forbidden_terms": ["waste treatment", "transport", "equipment", "infrastructure", "emission"],
            "default_assumption": "Crop-protection/agrochemical inputs may use a generic pesticide/plant-protection proxy when no exact active ingredient dataset is available; this remains auditable and reviewable.",
            "proxy_allowed": True,
            "proxy_family": "agrochemical_or_pesticide",
            "proxy_strategy": "generic_pesticide_unspecified_proxy",
            "chemical_use_role": "crop_protection",
            "fallback_provider_strategy": "market_for_pesticide_unspecified",
            "proxy_risk": "high",
            "requires_user_review_later": True,
            "classification_source": "llm_or_taxonomy_function_role",
        })

    elif semantic_class == "fertilizer_or_nutrient":
        fert_policy = fertilizer_proxy_policy(flow_name(r), stage=stage_name(r), context=" ".join(str(x or "") for x in [flow_name(r), stage_name(r), r.get("process_name"), r.get("notes")])) if fertilizer_proxy_policy else {}
        p.update({
            "expected_provider_type": ["market", "market group", "production"],
            "preferred_query_terms": list(fert_policy.get("preferred_query_terms") or [
                "inorganic fertiliser",
                "inorganic fertilizer",
                "market for inorganic fertiliser",
                "phosphorus fertiliser",
                "nitrogen fertiliser",
                "potassium fertiliser",
            ]),
            "preferred_activity_terms": ["market for inorganic", "market for urea", "fertiliser", "fertilizer", "ammonium phosphate", "phosphate"],
            "preferred_reference_terms": ["fertiliser", "fertilizer", "urea", "ammonium", "phosphate", "as n", "as p2o5", "as k2o"],
            "penalized_activity_terms": ["pesticide", "herbicide", "fungicide", "insecticide", "agrochemical", "plant protection"],
            "penalized_reference_terms": ["pesticide", "herbicide", "fungicide", "insecticide", "agrochemical", "plant protection"],
            "forbidden_terms": [
                "manure", "compost", "slurry", "wastewater",
                "pesticide", "herbicide", "fungicide", "insecticide", "agrochemical",
                "plant protection", "crop protection", "weed control", "pest control",
            ],
            "default_assumption": "nutrient inputs should remain inside fertilizer/nutrient provider family; pesticide/agrochemical proxies are forbidden cross-family substitutes",
            "proxy_allowed": True,
            "proxy_family": "fertilizer_or_nutrient",
            "proxy_strategy": "fertilizer_nutrient_family_proxy",
            "fallback_provider_strategy": "fertilizer_or_nutrient_family_only",
            "category_contract": "fertilizer_identity_preserving_proxy_guard",
            "allowed_provider_family_terms": list(fert_policy.get("allowed_provider_family_terms") or []),
            "forbidden_provider_family_terms": list(fert_policy.get("forbidden_provider_family_terms") or []),
            "nutrient_basis_review_required": True,
            "requires_user_review_later": True,
            "proxy_risk": "medium",
        })

    elif semantic_class == "commodity_chemical":
        p.update({
            "expected_provider_type": ["market", "production"],
            "preferred_activity_terms": ["market for"],
            "default_assumption": "commodity chemicals prefer market datasets over production datasets when both are available for the same reference product",
            "proxy_allowed": True,
            "proxy_risk": "medium",
        })

    elif semantic_class == "bulk_mineral_feedstock":
        p.update({
            "expected_provider_type": ["market", "production", "operation"],
            "preferred_query_terms": ["market for limestone, crushed", "limestone quarry operation", "clay pit operation", "market for gypsum", "market for stone, crushed"],
            "preferred_activity_terms": ["market for", "quarry operation", "pit operation", "production"],
            "preferred_reference_terms": ["limestone", "clay", "gypsum", "stone", "sand", "gravel", "dolomite"],
            "forbidden_terms": ["clinker production", "market for cement", "cement production", "waste treatment", "transport, freight"],
            "default_assumption": "bulk mineral raw materials preserve their material identity even when the flow label names a downstream use such as clinker raw meal or cement addition",
            "proxy_allowed": True,
            "proxy_risk": "medium",
        })

    elif semantic_class == "metal_or_metal_catalyst":
        p.update({
            "expected_provider_type": ["market", "production"],
            "preferred_query_terms": ["market for iron ore, crude ore, 63% Fe", "market for iron ore concentrate", "iron ore, crude ore"],
            "preferred_activity_terms": ["market for iron ore", "iron ore"],
            "preferred_reference_terms": ["iron", "ore"],
            "forbidden_terms": ["clinker production", "market for cement", "cement production", "waste treatment", "transport, freight"],
            "default_assumption": "iron corrective material in mineral/cement raw meal should remain an iron-bearing mineral feedstock unless the source specifies another corrective compound",
            "proxy_allowed": True,
            "proxy_risk": "medium",
        })

    elif semantic_class == "aggregate_chemical_input":
        p.update({
            "expected_provider_type": ["market", "production"],
            "preferred_query_terms": [
                "market for chemical, organic",
                "market for chemical, inorganic",
                "chemical production",
                "process chemical",
                "chemical additive",
            ],
            "preferred_activity_terms": ["market for chemical", "chemical production", "additive"],
            "preferred_reference_terms": ["chemical", "additive", "reagent"],
            "forbidden_terms": ["electricity", "natural gas", "transport, freight", "waste treatment", "landfill", "incineration"],
            "default_assumption": "unspecified functional process chemicals/additives require an aggregate or reviewed component proxy; exact chemical identity is not available from the source inventory",
            "proxy_allowed": True,
            "proxy_family": "aggregate_chemical_input",
            "proxy_strategy": "reviewed_process_chemical_component_proxy",
            "proxy_risk": "high",
            "requires_user_review_later": True,
        })

    elif semantic_class == "biosphere_emission":
        p.update({
            "expected_provider_type": ["biosphere_flow"],
            "default_assumption": "direct emissions should use biosphere flow mapping, not technosphere providers",
            "proxy_allowed": False,
            "proxy_risk": "low",
        })

    elif semantic_class in {
        "target_product_output",
        "co_product_output",
        "foreground_connector_or_normalization_relation",
        "water_consumption_indicator",
        "resource_consumption_indicator",
    }:
        p.update({
            "expected_provider_type": ["structural_non_input"],
            "default_assumption": "structural outputs, foreground connectors, and resource-consumption indicators are not external technosphere inputs for the current LCIA method",
            "proxy_allowed": False,
            "proxy_risk": "none",
            "mapping_eligible": False,
            "requires_provider": False,
        })

    p["notes"].append("Generated from semantic_plan + normalization/bundle context; advisory category-level policy, not a hardcoded provider choice.")
    if product_context:
        p["product_context"] = {
            "product_family": product_context.get("product_family"),
            "functional_unit_type": product_context.get("functional_unit_type"),
            "system_boundary": product_context.get("system_boundary"),
            }

    if _is_source_component_recipe_record(r):
        hints = _source_alignment_retrieval_hints(r)
        contract = _semantic_contract(r)
        query_terms = _dedupe(list(hints.get("query_names") or []) + [hints.get("preferred_query")])
        target_reference = (
            hints.get("target_reference_product")
            or contract.get("target_reference_product")
            or (_metadata(r).get("source_alignment_component_recipe_generated") or {}).get("target_reference_product")
        )
        if query_terms:
            p["preferred_query_terms"] = _dedupe(query_terms + list(p.get("preferred_query_terms") or []))
            p["preferred_activity_terms"] = _dedupe(query_terms + list(p.get("preferred_activity_terms") or []))
        if target_reference:
            p["target_reference_product"] = str(target_reference).strip()
            p["preferred_reference_terms"] = _dedupe([target_reference] + list(p.get("preferred_reference_terms") or []))
        p["source_alignment_component_recipe_policy"] = {
            "status": "explicit_component_identity_preserved",
            "semantic_class_source": "source_alignment_component_recipe_semantic_contract",
            "retrieval_hints_source": "source_alignment_retrieval_hints",
        }
        p["notes"].append("Source-alignment component recipe records preserve their explicit component identity and retrieval hints.")

    if _contract_excludes_provider_mapping(r):
        contract = _semantic_contract(r)
        p.update({
            "expected_provider_type": ["structural_non_input"],
            "mapping_eligible": False,
            "requires_provider": False,
            "proxy_allowed": False,
            "proxy_risk": "none",
            "default_assumption": contract.get("exclusion_reason") or "semantic contract excludes provider mapping",
            "semantic_contract": contract,
        })
        p["notes"].append("Semantic contract excludes this record from provider mapping.")

    structural_non_provider_policy = (
        p.get("mapping_eligible") is False
        or semantic_class in {
            "target_product_output",
            "co_product_output",
            "foreground_connector_or_normalization_relation",
            "foreground_internal_connector",
            "internal_intermediate",
            "internal_material_transfer",
            "water_consumption_indicator",
            "resource_consumption_indicator",
            "solid_waste_inventory_indicator",
            "ambient_air_input",
            "informational_record",
        }
    )
    if build_contract_aligned_hint_profile is not None and not structural_non_provider_policy:
        alignment = build_contract_aligned_hint_profile(r, p)
        contract = alignment.get("provider_family_contract") if isinstance(alignment, dict) else {}
        provider_family = contract.get("flow_family") if isinstance(contract, dict) else None
        if provider_family:
            p["provider_family_contract"] = contract
            p["provider_family"] = provider_family
            p["target_semantic_family"] = alignment.get("target_semantic_family")
            p["contract_alignment_status"] = alignment.get("contract_alignment_status")
            p["contract_alignment_reason"] = alignment.get("contract_alignment_reason")
            p["contract_aligned_policy_source"] = "provider_family_contracts.build_contract_aligned_hint_profile"
            p["contract_alignment_original_policy"] = {
                "semantic_class": semantic_class,
                "preferred_query_terms": list(p.get("preferred_query_terms") or []),
                "preferred_reference_terms": list(p.get("preferred_reference_terms") or []),
                "forbidden_terms": list(p.get("forbidden_terms") or []),
                "proxy_family": p.get("proxy_family"),
            }
            for key in [
                "expected_provider_type",
                "preferred_query_terms",
                "preferred_reference_terms",
                "forbidden_terms",
                "proxy_allowed",
                "proxy_family",
                "fallback_provider_strategy",
                "category_contract",
                "required_identity_terms",
                "forbidden_identity_terms",
                "proxy_risk",
                "requires_user_review_later",
                "primary_family",
                "secondary_family",
                "route_type",
                "canonical_targets",
                "direct_allowed",
                "proxy_policy",
                "unknown_fallback",
                "aggregate_flow",
                "aggregate_proxy_policy",
                "exact_aggregate_provider_terms",
                "component_proxy_terms",
                "central_proxy_strategy",
                "sensitivity_proxy_candidates",
                "aggregate_flow_audit",
                "family_gap_audit",
                "require_market_dataset",
                "allow_generation_dataset",
                "electricity_generation_route",
            ]:
                if key in alignment:
                    p[key] = alignment.get(key)
            p["notes"].extend(alignment.get("alignment_notes") or [])
    elif structural_non_provider_policy:
        p["contract_alignment_status"] = "skipped_structural_non_provider_policy"
        p["contract_alignment_reason"] = "structural/internal semantic class is not eligible for provider-family hint alignment"
    return p


def build_policy(semantic_plan: dict[str, Any], normalization_report: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    sets = semantic_sets(semantic_plan)
    cats = mapping_categories(semantic_plan)
    product_context = semantic_plan.get("product_context") if isinstance(semantic_plan.get("product_context"), dict) else {}
    records = records_from_bundle(bundle)
    policies: dict[str, Any] = {}
    family_gap_records: list[dict[str, Any]] = []
    aggregate_flow_records: list[dict[str, Any]] = []
    for r in records:
        rid = record_id(r)
        if not rid:
            continue
        cls = infer_semantic_class(r, rid, sets, cats)
        policies[rid] = build_policy_for_record(r, rid, cls, product_context)
        gap = policies[rid].get("family_gap_audit")
        if isinstance(gap, dict):
            family_gap_records.append({
                "record_id": rid,
                "flow_name": flow_name(r),
                "typed_fallback": gap.get("secondary_family"),
                "route_type": gap.get("route_type"),
                "proxy_policy": gap.get("proxy_policy"),
                "direct_allowed": gap.get("direct_allowed"),
                "recommended_action": gap.get("recommended_action"),
            })
        aggregate = policies[rid].get("aggregate_flow_audit")
        if isinstance(aggregate, dict):
            aggregate_flow_records.append({
                "record_id": rid,
                "flow_name": flow_name(r),
                "secondary_family": aggregate.get("secondary_family"),
                "aggregate_proxy_policy": aggregate.get("aggregate_proxy_policy"),
                "exact_aggregate_provider_terms": list(aggregate.get("exact_aggregate_provider_terms") or []),
                "sensitivity_proxy_candidates": list(aggregate.get("sensitivity_proxy_candidates") or []),
                "recommended_action": aggregate.get("recommended_action"),
            })
    return {
        "schema_version": "semantic_mapping_policy_v1",
        "purpose": "transfer semantic_plan guidance into retrieval, candidate ranking, and LLM selector constraints",
        "source_semantic_plan_schema": semantic_plan.get("schema_version"),
        "records_total": len(records),
        "policies": policies,
        "family_gap_report": {
            "schema_version": "family_gap_report_v1",
            "unknown_row_count": len(family_gap_records),
            "records": family_gap_records,
            "registry_mutation_policy": "llm_or_pipeline_may_propose_family_additions_but_must_not_auto_mutate_registry",
        },
        "aggregate_flow_report": {
            "schema_version": "aggregate_flow_report_v1",
            "aggregate_row_count": len(aggregate_flow_records),
            "records": aggregate_flow_records,
            "policy": "aggregate LCI rows require exact aggregate provider or reviewed component proxy with sensitivity candidates; they cannot be direct low-risk single-product mappings.",
        },
        "global_defaults": {
            "stable_tie_break": ["combined_score", "policy_score", "retrieval_score", "activity_name", "reference_product", "location", "candidate_id"],
            "llm_override_rule": "LLM may choose a non-default candidate only with explicit evidence from LCI context; unsupported specificity should be penalized.",
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build flow-level semantic mapping policy from semantic plan and bundle.")
    ap.add_argument("--semantic-plan", required=True)
    ap.add_argument("--normalization-report", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    semantic_plan = load_json(args.semantic_plan)
    normalization_report = load_json(args.normalization_report)
    bundle = load_json(args.bundle)
    policy = build_policy(semantic_plan, normalization_report, bundle)
    save_json(args.output, policy)
    print("Semantic mapping policy built")
    print(f"  output: {args.output}")
    print(f"  records_total: {policy.get('records_total')}")
    classes: dict[str, int] = {}
    for p in policy.get("policies", {}).values():
        cls = p.get("semantic_class")
        classes[cls] = classes.get(cls, 0) + 1
    print(f"  semantic_class_counts: {classes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

"""Unified candidate evaluation for LCI database mapping.

The evaluator is intentionally stricter than retrieval. Retrieval may use broad
queries to find candidates; acceptance must prove identity, unit, and provider
family compatibility.  Downstream stages should share this module instead of
re-implementing their own direct/proxy/compatible checks.
"""

import re
from typing import Any

from src.mapping.provider_family_contracts import (
    build_provider_family_contract,
    check_provider_family_compatibility,
    norm,
)
from src.mapping.source_credit_identity import (
    source_credit_candidate_audit,
    source_credit_profile_from_hints,
)
from src.mapping.lci_ontology_registry import ROUTE_BIOSPHERE_FLOW, ROUTE_UNKNOWN_REVIEW


IDENTITY_IGNORE_TOKENS = {
    "market", "group", "for", "production", "input", "output", "product", "co", "the", "and", "with", "from",
    "kg", "mj", "kwh", "g", "unit", "unspecified", "regional", "global", "row", "glo", "cutoff",
    "transport", "freight", "service", "process", "material", "stage",
    "farming", "farm", "agriculture", "agricultural", "crop", "soy", "soybean", "oil", "recovery",
    "biodiesel", "transesterification", "extraction", "plant", "facility",
    "100", "35", "50", "15", "solution", "state", "without", "water",
}

BENIGN_IDENTITY_DESCRIPTORS = {
    "gas", "gaseous", "liquid", "compressed", "cryogenic", "industrial", "high", "low", "pressure", "anhydrous",
    "solution", "solid", "powder", "flakes", "granulate", "granules", "amorphous", "without", "water", "state",
    "milled", "loose", "packed", "pieces",
}

SPECIALTY_SILICON_PROVIDER_TERMS = (
    "multi-si",
    "solar grade",
    "electronics grade",
    "electronic grade",
    "single crystal",
    "czochralski",
    "photovoltaic",
    "photovoltaics",
    "wafer",
    "silicon carbide",
    "silicon tetrachloride",
    "silicon tetrahydride",
    "silicone",
)

ORDINARY_SILICON_SOURCE_EXCLUSION_TERMS = (
    "multi-si",
    "solar grade",
    "electronics grade",
    "electronic grade",
    "single crystal",
    "czochralski",
    "photovoltaic",
    "photovoltaics",
    "wafer",
    "silicon carbide",
    "silicon tetrachloride",
    "silicon tetrahydride",
    "silicone",
    "ferrosilicon",
    "silica",
    "sio2",
    "silicon dioxide",
)

PHYSICAL_FORM_IDENTITY_TERMS = {
    "powder",
    "solid",
    "liquid",
    "solution",
    "granulate",
    "granulates",
    "granule",
    "granules",
    "flakes",
    "pellet",
    "pellets",
    "milled",
    "loose",
    "packed",
    "pieces",
}

METAL_CLASS_CONTEXT_TERMS = {
    "metal",
    "metals",
    "metallic",
    "alloy",
    "alloys",
}

ELEMENTAL_METAL_IDENTITY_TERMS = {
    "aluminium",
    "aluminum",
    "silicon",
    "iron",
    "copper",
    "zinc",
    "nickel",
    "manganese",
    "magnesium",
    "chromium",
    "titanium",
    "platinum",
    "palladium",
    "iridium",
    "rhodium",
    "ruthenium",
    "lead",
    "tin",
    "cobalt",
    "lithium",
    "sodium",
    "potassium",
    "calcium",
}

INDUSTRIAL_GAS_IDENTITIES = {
    "hydrogen",
    "nitrogen",
    "oxygen",
    "argon",
    "air",
    "compressed air",
}

INDUSTRIAL_GAS_STATE_TERMS = {
    "gas",
    "gaseous",
    "liquid",
    "compressed",
    "cryogenic",
    "industrial",
    "high",
    "low",
    "pressure",
}

PRODUCT_FORM_TOKENS = {
    "resin", "polymer", "polyester", "polyethylene", "polypropylene", "polystyrene", "polyvinyl",
    "plastic", "compound", "blend", "composite",
}

BITUMEN_SPECIALTY_PRODUCT_TERMS = (
    "adhesive",
    "adhesive compound",
    "seal",
    "sealant",
    "sealing",
    "emulsion",
    "cutback",
    "polymer modified",
    "modified bitumen",
    "bitumen sheet",
    "asphalt sheet",
    "roofing",
    "membrane",
    "mastic",
)

STRICT_IDENTITY_FAMILIES = {
    "commodity_chemical",
    "industrial_gas",
    "freight_transport",
    "solvent_or_organic_chemical",
}

CONTRACT_REQUIRED_IDENTITY_AUTHORITATIVE_FAMILIES = {
    "electricity",
    "fuel_or_energy_carrier_input",
    "heat_or_steam_utility",
    "fertilizer_or_nutrient",
    "industrial_gas",
    "freight_transport",
    "waste_treatment_or_disposal",
    "water_supply",
    "circulating_cooling_water",
    "carbon_dioxide_feedstock",
    "bulk_mineral_feedstock",
    "metal_or_metal_catalyst",
    "commodity_chemical",
    "solvent_or_organic_chemical",
    "carbon_graphite_electrode",
    "bitumen_or_asphalt_material",
    "lubricant_or_auxiliary_material",
    "catalyst_or_process_reagent",
    "biomass_residue_feedstock",
}

IDENTITY_TERM_EQUIVALENTS = {
    "aluminum": ["aluminium"],
    "aluminium": ["aluminum"],
    "aluminum oxide": ["aluminium oxide", "alumina"],
    "aluminium oxide": ["aluminum oxide", "alumina"],
    "alumina": ["aluminium oxide", "aluminum oxide"],
    "copper oxide": ["cupric oxide", "cuo"],
    "cupric oxide": ["copper oxide", "cuo"],
    "calcium oxide": ["quicklime", "cao"],
    "quicklime": ["calcium oxide", "cao"],
    "cao": ["calcium oxide", "quicklime"],
    "calcium carbonate": ["caco3"],
    "caco3": ["calcium carbonate"],
    "sodium carbonate": ["soda ash", "soda ash, dense", "soda ash, light"],
    "soda ash": ["sodium carbonate"],
    "soda ash, dense": ["sodium carbonate", "soda ash"],
    "soda ash, light": ["sodium carbonate", "soda ash"],
    "sodium hydroxide": ["naoh", "neutralising agent, sodium hydroxide-equivalent"],
    "naoh": ["sodium hydroxide", "neutralising agent, sodium hydroxide-equivalent"],
    "polyvinyl chloride": ["polyvinylchloride", "pvc"],
    "polyvinylchloride": ["polyvinyl chloride", "pvc"],
    "pvc": ["polyvinyl chloride", "polyvinylchloride"],
    "chlorinated polyethylene": ["cpe"],
    "cpe": ["chlorinated polyethylene"],
    "corn": ["maize"],
    "maize": ["corn"],
    "iron catalyst": ["magnetite"],
    "fe catalyst": ["magnetite"],
    "magnetite": ["iron catalyst", "fe catalyst"],
    "iridium": ["platinum", "platinum group metal"],
}

CANONICAL_REQUIRED_IDENTITY_TERMS = {
    "aluminium": "aluminum",
    "corn": "maize",
}


def tokens(value: Any) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", norm(value)) if t]


def identity_tokens(value: Any) -> set[str]:
    return {t for t in tokens(value) if len(t) >= 3 and t not in IDENTITY_IGNORE_TOKENS}


def token_sequence_present(needle: Any, haystack: Any) -> bool:
    nt = tokens(needle)
    ht = tokens(haystack)
    if not nt:
        return False
    if len(nt) == 1:
        return nt[0] in set(ht)
    if len(nt) > len(ht):
        return False
    for i in range(0, len(ht) - len(nt) + 1):
        if ht[i:i + len(nt)] == nt:
            return True
    return False


def _reference_product_should_anchor_identity(family: str, hints: dict[str, Any]) -> bool:
    contract = hints.get("provider_family_contract") if isinstance(hints.get("provider_family_contract"), dict) else {}
    profile = hints.get("provider_family_hint_profile") if isinstance(hints.get("provider_family_hint_profile"), dict) else {}
    if _required_identity_requires_reference_product_anchor(hints, contract):
        return True
    family_text = norm(" ".join(str(x or "") for x in [
        family,
        hints.get("provider_family"),
        contract.get("primary_family"),
        contract.get("secondary_family"),
        profile.get("primary_family"),
        profile.get("secondary_family"),
    ]))
    if any(x in family_text for x in ["fuel", "energy", "transport", "freight", "waste"]):
        return False
    return any(x in family_text for x in ["material", "chemical", "mineral", "metal", "catalyst", "reagent"])


def _required_identity_requires_reference_product_anchor(
    hints: dict[str, Any],
    contract: dict[str, Any],
) -> bool:
    required_values: list[Any] = []
    for source in (
        hints.get("required_identity_terms"),
        contract.get("required_identity_terms"),
        hints.get("preferred_reference_terms"),
        contract.get("identity_terms"),
    ):
        if isinstance(source, list):
            required_values.extend(source)
        elif isinstance(source, tuple):
            required_values.extend(source)
        elif source:
            required_values.append(source)
    text = norm(" ".join(str(x or "") for x in required_values))
    if not text:
        return False
    strong_phrases = (
        "sodium hydroxide",
        "caustic soda",
        "potassium hydroxide",
        "sulfuric acid",
        "sulphuric acid",
        "hydrochloric acid",
        "nitric acid",
        "phosphoric acid",
        "aluminium fluoride",
        "aluminum fluoride",
        "sodium fluoride",
        "cryolite",
        "soda ash",
        "sodium carbonate",
        "calcium oxide",
        "quicklime",
    )
    if any(phrase in text for phrase in strong_phrases):
        return True
    tokens = set(text.replace(",", " ").split())
    if "naoh" in tokens or {"sodium", "hydroxide"}.issubset(tokens):
        return True
    if {"potassium", "hydroxide"}.issubset(tokens):
        return True
    return False


def transport_mode(identity: Any) -> str | None:
    ident = norm(identity)
    if any(x in ident for x in ["pipeline", "pipe line"]):
        return "pipeline"
    if any(x in ident for x in ["rail", "train", "railway"]):
        return "rail"
    if any(x in ident for x in ["barge", "inland waterway", "waterway", "ship", "vessel"]):
        return "barge"
    if any(x in ident for x in ["truck", "lorry", "road"]):
        return "lorry"
    return None


def transport_mode_terms(mode: str | None) -> list[str]:
    if mode == "pipeline":
        return ["pipeline"]
    if mode == "rail":
        return ["rail", "train", "railway"]
    if mode == "barge":
        return ["barge", "inland waterways", "inland waterway", "ship", "vessel"]
    if mode == "lorry":
        return ["lorry", "truck", "road"]
    return []


def transport_payload_family(identity: Any) -> str | None:
    ident = norm(identity)
    if any(x in ident for x in [
        "refinery product",
        "refinery products",
        "petroleum product",
        "petroleum products",
        "petroleum",
        "crude oil",
        "fuel oil",
        "oil pipeline",
    ]):
        return "petroleum"
    if any(x in ident for x in [
        "natural gas",
        "gas pipeline",
        "pipeline gas",
    ]):
        return "natural_gas"
    return None


def transport_payload_terms(payload_family: str | None) -> list[str]:
    if payload_family == "petroleum":
        return ["petroleum", "crude oil", "fuel oil", "refinery product", "refinery products"]
    if payload_family == "natural_gas":
        return ["natural gas"]
    return []


def looks_like_wastewater_service_identity(text: Any) -> bool:
    t = norm(text)
    return any(x in t for x in [
        "wastewater",
        "waste water",
        "wastewater treatment",
        "waste water treatment",
        "wastewater service",
        "waste water service",
        "sewage treatment",
        "effluent treatment",
        "sewage disposal",
        "effluent disposal",
        "liquid waste",
        "liquid wastes",
    ])


def looks_like_hydrocarbon_or_solvent_waste_identity(text: Any) -> bool:
    t = norm(text)
    return any(x in t for x in [
        "naphtha",
        "alkylate",
        "alkalide",
        "hydrocarbon",
        "petroleum",
        "refinery",
        "fuel oil",
        "mineral oil",
        "waste oil",
        "solvent",
        "organic liquid",
        "distillation residue",
    ])


def looks_like_ash_or_mineral_waste_identity(text: Any) -> bool:
    return any(token_sequence_present(x, text) for x in [
        "ash",
        "wood ash",
        "bottom ash",
        "fly ash",
        "mineral waste",
        "mineral residue",
        "mineral residues",
        "red mud",
        "bauxite residue",
        "bauxite residues",
    ])


def candidate_text(candidate: dict[str, Any] | None) -> str:
    if not isinstance(candidate, dict):
        return ""
    return norm(" ".join(str(candidate.get(k) or "") for k in [
        "candidate_name",
        "activity_name",
        "name",
        "provider_name",
        "canonical_provider_name",
        "reference_product_name",
        "reference_product",
        "provider_reference_product",
        "reference_unit",
        "unit",
        "provider_unit",
        "location",
        "provider_location",
    ]))


def selector_strategy_hints(record: dict[str, Any]) -> dict[str, Any]:
    mapping_contract = record.get("mapping_contract") if isinstance(record.get("mapping_contract"), dict) else {}
    strategy_hints = record.get("strategy_hints") if isinstance(record.get("strategy_hints"), dict) else {}
    if not mapping_contract and not strategy_hints:
        return {}

    merged = dict(mapping_contract)
    contract = merged.get("provider_family_contract") if isinstance(merged.get("provider_family_contract"), dict) else {}
    authoritative_family = norm(contract.get("flow_family") or merged.get("provider_family"))
    required_identity_authoritative = (
        bool(merged.get("required_identity_terms"))
        and authoritative_family in CONTRACT_REQUIRED_IDENTITY_AUTHORITATIVE_FAMILIES
    )
    preferred_terms = _contract_preferred_terms(merged, contract)
    require_market_dataset = bool(merged.get("require_market_dataset") or strategy_hints.get("require_market_dataset"))
    for key, value in strategy_hints.items():
        if value in (None, "", [], {}):
            continue
        if key == "provider_family_contract" and isinstance(merged.get("provider_family_contract"), dict):
            continue
        if key == "required_identity_terms" and required_identity_authoritative:
            merged["superseded_strategy_required_identity_terms"] = list(value if isinstance(value, list) else [value])
            continue
        if key in {
            "forbidden_candidate_patterns",
            "hard_forbidden_patterns",
            "preferred_candidate_patterns",
            "required_identity_terms",
            "forbidden_identity_terms",
            "search_queries",
            "fallback_queries",
        }:
            existing = merged.get(key)
            existing_list = existing if isinstance(existing, list) else []
            incoming = list(value if isinstance(value, list) else [value])
            if (
                key in {"forbidden_candidate_patterns", "hard_forbidden_patterns", "forbidden_identity_terms"}
                and authoritative_family in CONTRACT_REQUIRED_IDENTITY_AUTHORITATIVE_FAMILIES
                and (not require_market_dataset or authoritative_family == "water_supply")
            ):
                kept = []
                superseded = []
                for term in incoming:
                    if _term_conflicts_with_contract_preferred(term, preferred_terms):
                        superseded.append(term)
                    else:
                        kept.append(term)
                if superseded:
                    merged.setdefault("superseded_strategy_forbidden_terms", {})
                    if isinstance(merged["superseded_strategy_forbidden_terms"], dict):
                        merged["superseded_strategy_forbidden_terms"].setdefault(key, [])
                        merged["superseded_strategy_forbidden_terms"][key].extend(str(x) for x in superseded)
                incoming = kept
            merged[key] = list(dict.fromkeys([*existing_list, *incoming]))
            continue
        merged[key] = value
    return merged


def _contract_preferred_terms(hints: dict[str, Any], contract: dict[str, Any]) -> list[str]:
    terms: list[str] = []
    for key in ("preferred_candidate_patterns", "preferred_reference_terms", "required_identity_terms"):
        value = hints.get(key)
        if isinstance(value, list):
            terms.extend(str(x) for x in value if str(x).strip())
    for key in ("canonical_targets", "retrieval_queries", "allowed_provider_family_terms"):
        value = contract.get(key)
        if isinstance(value, list):
            terms.extend(str(x) for x in value if str(x).strip())
    profile = hint_profile(hints)
    for key in ("preferred_query_terms", "preferred_reference_terms", "required_identity_terms"):
        value = profile.get(key)
        if isinstance(value, list):
            terms.extend(str(x) for x in value if str(x).strip())
    return list(dict.fromkeys(terms))


def _term_conflicts_with_contract_preferred(term: Any, preferred_terms: list[str]) -> bool:
    term_l = norm(term)
    if not term_l:
        return False
    term_tokens = identity_tokens(term_l)
    for preferred in preferred_terms:
        pref_l = norm(preferred)
        if not pref_l:
            continue
        if term_l == pref_l:
            return True
        pref_tokens = identity_tokens(pref_l)
        if term_tokens and term_tokens.issubset(pref_tokens):
            return True
    return False


def hint_profile(hints: dict[str, Any]) -> dict[str, Any]:
    profile = hints.get("provider_family_hint_profile")
    return profile if isinstance(profile, dict) else {}


def provider_family_from_hints(hints: dict[str, Any]) -> str:
    contract = hints.get("provider_family_contract")
    if isinstance(contract, dict) and contract.get("flow_family"):
        return norm(contract.get("flow_family"))
    return norm(hints.get("provider_family"))


def _record_identity_text(record: dict[str, Any], contract: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in [
        "flow_name",
        "raw_flow_name",
        "canonical_flow_name",
        "name",
        "stage",
        "process_name",
        "notes",
        "semantic_class",
    ]:
        value = record.get(key)
        if value not in (None, "", [], {}):
            parts.append(str(value))
    raw = record.get("raw")
    if isinstance(raw, dict):
        for key in ["flow_name", "stage", "process_name", "notes"]:
            value = raw.get(key)
            if value not in (None, "", [], {}):
                parts.append(str(value))
    for key in ["flow_identity", "llm_target_reference_product", "target_reference_product"]:
        value = contract.get(key)
        if value not in (None, "", [], {}):
            parts.append(str(value))
    return norm(" | ".join(parts))


def _contains_any_token_sequence(text: Any, terms: tuple[str, ...] | list[str] | set[str]) -> bool:
    return any(token_sequence_present(term, text) for term in terms if norm(term))


def _term_hits(text: Any, terms: tuple[str, ...] | list[str] | set[str]) -> list[str]:
    return [term for term in dict.fromkeys(terms) if token_sequence_present(term, text)]


def _candidate_specialized_terms_not_requested(
    *,
    candidate_identity_text: str,
    source_identity_text: str,
    terms: tuple[str, ...],
) -> list[str]:
    hits = _term_hits(candidate_identity_text, terms)
    if not hits:
        return []
    allowed = [term for term in hits if token_sequence_present(term, source_identity_text)]
    return [term for term in hits if term not in allowed]


def _ordinary_silicon_metal_requested(
    record: dict[str, Any],
    contract: dict[str, Any],
    required_terms: list[str],
) -> bool:
    source_text = _record_identity_text(record, contract)
    if not token_sequence_present("silicon", source_text):
        return False
    if any(token_sequence_present(term, source_text) for term in ORDINARY_SILICON_SOURCE_EXCLUSION_TERMS):
        return False
    if token_sequence_present("silicon metal", source_text):
        return True
    return any(norm(term) == "silicon" for term in required_terms)


def _ordinary_silicon_specialty_hits(candidate_identity_text: str) -> list[str]:
    return _term_hits(candidate_identity_text, SPECIALTY_SILICON_PROVIDER_TERMS)


def _ordinary_silicon_metallurgical_grade_match(ref: str, text: str) -> bool:
    return (
        token_sequence_present("silicon, metallurgical grade", ref)
        or token_sequence_present("silicon, metallurgical grade", text)
        or token_sequence_present("metallurgical grade silicon", text)
    )


def _forbidden_hit_is_benign_waste_origin_context(
    pattern: str,
    *,
    candidate_identity_text: str,
    source_identity_text: str,
    family: str,
) -> bool:
    pat = norm(pattern)
    if pat not in {"production", "process"}:
        return False
    if family != "waste_treatment_or_disposal":
        return False
    candidate_text_norm = norm(candidate_identity_text)
    source_text_norm = norm(source_identity_text)
    if "sludge" not in candidate_text_norm or "sludge" not in source_text_norm:
        return False
    return any(
        phrase in candidate_text_norm
        for phrase in (
            "sludge from pulp and paper production",
            "sludge from paper production",
            "sludge from wastewater treatment",
            "sludge from water treatment",
        )
    )


def _contract_without_benign_waste_origin_forbidden_terms(
    record: dict[str, Any],
    candidate: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    family = norm(contract.get("flow_family") or contract.get("provider_family"))
    source_text = _record_identity_text(record, contract)
    candidate_identity = candidate_text(candidate)
    forbidden_terms = contract.get("forbidden_provider_family_terms")
    if not isinstance(forbidden_terms, list):
        return contract
    filtered = [
        term
        for term in forbidden_terms
        if not _forbidden_hit_is_benign_waste_origin_context(
            str(term),
            candidate_identity_text=candidate_identity,
            source_identity_text=source_text,
            family=family,
        )
    ]
    if len(filtered) == len(forbidden_terms):
        return contract
    copied = dict(contract)
    copied["forbidden_provider_family_terms"] = filtered
    return copied


def _wastewater_candidate_has_unrequested_source_specific_origin(
    *,
    candidate_identity_text: str,
    source_identity_text: str,
) -> bool:
    candidate_norm = norm(candidate_identity_text)
    source_norm = norm(source_identity_text)
    if "wastewater from " not in candidate_norm and "waste water from " not in candidate_norm:
        return False
    if "wastewater, average" in candidate_norm or "waste water, average" in candidate_norm:
        return False
    if " from " not in source_norm:
        return True
    candidate_origin = candidate_norm.split("wastewater from ", 1)[-1].split(",")[0].strip()
    if not candidate_origin or candidate_origin == candidate_norm:
        candidate_origin = candidate_norm.split("waste water from ", 1)[-1].split(",")[0].strip()
    return bool(candidate_origin and candidate_origin not in source_norm)


def _candidate_constraint_audit(
    record: dict[str, Any],
    candidate: dict[str, Any],
    hints: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    text = candidate_text(candidate)
    activity = norm(candidate.get("activity_name") or candidate.get("name") or candidate.get("candidate_name"))
    ref = norm(candidate.get("reference_product_name") or candidate.get("reference_product"))

    forbidden: list[str] = []
    for key in ("forbidden_candidate_patterns", "hard_forbidden_patterns"):
        value = hints.get(key)
        if isinstance(value, list):
            forbidden.extend(str(x) for x in value if str(x).strip())
    require_market = bool(hints.get("require_market_dataset"))
    allow_generation_dataset = bool(hints.get("allow_generation_dataset"))
    family = provider_family_from_hints(hints)
    source_text = _record_identity_text(record, contract)
    if (
        token_sequence_present("refrigerant", source_text)
        and any(token_sequence_present(term, text) for term in ("used refrigerant", "waste refrigerant", "recovered refrigerant"))
    ):
        return {
            "ok": False,
            "status": "refrigerant_input_rejects_used_or_waste_refrigerant_provider",
        }
    if _circulating_cooling_water_source_rejects_plain_water_provider(source_text, text):
        return {
            "ok": False,
            "status": "circulating_cooling_water_rejects_plain_water_provider",
        }
    if (
        family == "waste_treatment_or_disposal"
        and looks_like_wastewater_service_identity(source_text)
        and _wastewater_candidate_has_unrequested_source_specific_origin(
            candidate_identity_text=text,
            source_identity_text=source_text,
        )
    ):
        return {
            "ok": False,
            "status": "source_specific_wastewater_provider_requires_matching_source_origin",
        }
    hits = [
        pat for pat in dict.fromkeys(forbidden)
        if pat
        and token_sequence_present(pat, text)
        and not _forbidden_hit_is_benign_waste_origin_context(
            pat,
            candidate_identity_text=text,
            source_identity_text=source_text,
            family=family,
        )
    ]
    if hits:
        return {
            "ok": False,
            "status": "candidate_matches_forbidden_pattern",
            "forbidden_pattern_hits": hits,
        }

    electricity_route = norm(hints.get("electricity_generation_route") or contract.get("electricity_generation_route"))
    target_semantic_family = norm(hints.get("target_semantic_family"))
    market_like = activity.startswith("market for ") or activity.startswith("market group for ")
    production_technology_terms = (
        "heat production",
        "steam production",
        "electricity production",
        "co-generation",
        "cogeneration",
        "power plant",
        "burned in",
    )
    production_technology_hit = [term for term in production_technology_terms if term in activity or term in text]
    electricity_families = {"electricity", "electricity_grid_mix"}
    if family in electricity_families:
        certificate_or_attribute_terms = (
            "attribute mix",
            "residual mix",
            "certificate",
            "certified electricity",
            "guarantee of origin",
            "renewable energy products",
        )
        hits = _candidate_specialized_terms_not_requested(
            candidate_identity_text=text,
            source_identity_text=source_text,
            terms=certificate_or_attribute_terms,
        )
        if hits:
            return {
                "ok": False,
                "status": "electricity_attribute_or_certificate_mix_not_ordinary_grid_supply",
                "specialized_scope_terms": hits,
            }
    if family in electricity_families and electricity_route:
        route_terms = [electricity_route]
        if electricity_route == "geothermal":
            route_terms.append("deep geothermal")
        if electricity_route == "photovoltaic":
            route_terms.extend(["photovoltaic", "solar"])
        if electricity_route == "hydro":
            route_terms.extend(["hydro", "hydropower"])
        if not any(token_sequence_present(term, text) for term in dict.fromkeys(route_terms)):
            return {
                "ok": False,
                "status": "electricity_generation_route_required",
                "required_route": electricity_route,
                "route_terms": list(dict.fromkeys(route_terms)),
            }
    treatment_service_terms = (
        "treatment of ",
        "underground deposit",
        "landfill",
        "incineration",
        "waste treatment",
        "spent ",
    )
    treatment_service_hit = [term for term in treatment_service_terms if term in activity or term in ref]
    if family not in {"waste_treatment_or_disposal", "source_alignment_avoided_product_credit"} and treatment_service_hit:
        return {
            "ok": False,
            "status": "non_waste_provider_must_not_use_treatment_service_dataset",
            "treatment_service_terms": treatment_service_hit,
        }

    if family in {"fuel_supply", "fuel_or_energy_carrier_input"} and any(
        term in activity or term in ref
        for term in (
            "burned in",
            "heat production",
            "steam production",
            "industrial furnace",
            "building machine",
        )
    ):
        return {
            "ok": False,
            "status": "fuel_supply_requires_fuel_market_not_combustion_service",
            "reference_product": ref,
        }

    if family == "freight_transport":
        explicit_mode = transport_mode(source_text or contract.get("flow_identity"))
        temperature_control_terms = (
            "refrigeration",
            "refrigerated",
            "freezing",
            "frozen",
            "cooling machine",
            "refrigeration machine",
            "reefer",
            "cooling",
            "temperature controlled",
            "temperature-controlled",
        )
        temperature_hits = _candidate_specialized_terms_not_requested(
            candidate_identity_text=text,
            source_identity_text=source_text,
            terms=temperature_control_terms,
        )
        if temperature_hits:
            return {
                "ok": False,
                "status": "freight_temperature_controlled_service_requires_explicit_source_request",
                "specialized_service_terms": temperature_hits,
            }
        if explicit_mode == "pipeline" and not (
            _contains_any_token_sequence(text, ("pipeline", "pipe line"))
            and _contains_any_token_sequence(text, ("transport", "freight"))
        ):
            return {
                "ok": False,
                "status": "pipeline_transport_requires_pipeline_transport_service_provider",
                "required_transport_mode": "pipeline",
            }
        if "transport" not in text and "freight" not in text:
            return {
                "ok": False,
                "status": "freight_transport_requires_transport_service_provider",
            }

    if family == "waste_treatment_or_disposal":
        industry_specific_waste_terms = (
            "liquid crystal display",
            "liquid crystal",
            "backlight",
            "semiconductor",
            "photovoltaic",
            "ceramic production",
            "vegetable oil refinery",
            "grass refinery",
            "pulp production",
            "ammonium paratungstate",
            "paratungstate",
            "tungstate",
            "tungsten",
            "printed wiring board",
            "printed circuit board",
            "electronics",
            "electronic scrap",
            "cathode ray tube",
            "hospital",
            "clinical",
            "radioactive",
        )
        industry_hits = _candidate_specialized_terms_not_requested(
            candidate_identity_text=text,
            source_identity_text=source_text,
            terms=industry_specific_waste_terms,
        )
        if industry_hits:
            return {
                "ok": False,
                "status": "industry_specific_waste_provider_requires_matching_source_identity",
                "specialized_waste_terms": industry_hits,
            }
        material_specific_waste_terms = (
            "polyvinylchloride",
            "polyvinyl chloride",
            "polyvinylfluoride",
            "polyvinyl fluoride",
            "pvc",
            "polyethylene",
            "polypropylene",
            "polyethylene terephthalate",
            "pet",
            "plastic",
            "glass",
            "graphical paper",
            "waste graphical paper",
            "paper waste",
            "bamboo",
            "steel rolling",
            "mineral wool",
            "wood ash",
            "bottom ash",
            "fly ash",
            "bauxite residue",
            "red mud",
        )
        material_hits = _candidate_specialized_terms_not_requested(
            candidate_identity_text=text,
            source_identity_text=source_text,
            terms=material_specific_waste_terms,
        )
        if material_hits and any(x in source_text for x in ["sludge", "wastewater", "waste water", "liquid waste"]):
            return {
                "ok": False,
                "status": "specific_waste_material_provider_requires_matching_source_identity",
                "specialized_waste_material_terms": material_hits,
            }

    if require_market and family in electricity_families and not allow_generation_dataset:
        if not market_like:
            return {
                "ok": False,
                "status": "market_supply_required_for_electricity",
                "required": "market for electricity or market group for electricity",
            }
        if "electricity" not in ref:
            return {
                "ok": False,
                "status": "electricity_market_reference_product_mismatch",
                "reference_product": ref,
            }
        if any(
            token_sequence_present(term, ref) or token_sequence_present(term, activity)
            for term in (
                "aluminium industry",
                "aluminum industry",
                "cobalt industry",
                "coal mining",
                "internal use",
                "renewable energy products",
            )
        ):
            return {
                "ok": False,
                "status": "electricity_market_scope_mismatch",
                "reference_product": ref,
            }

    if require_market and production_technology_hit and not market_like and not allow_generation_dataset:
        return {
            "ok": False,
            "status": "market_supply_required_but_production_technology_candidate",
            "production_technology_terms": production_technology_hit,
        }

    if target_semantic_family == "market_utility_supply" and production_technology_hit and not market_like and not allow_generation_dataset:
        return {
            "ok": False,
            "status": "market_utility_supply_required_but_transformation_process_selected",
            "production_technology_terms": production_technology_hit,
        }

    if contract.get("route_type") == ROUTE_BIOSPHERE_FLOW and market_like:
        return {
            "ok": False,
            "status": "biosphere_route_must_not_use_market_provider",
        }

    return {"ok": True, "status": "candidate_constraints_pass"}


def _circulating_cooling_water_source_rejects_plain_water_provider(source_text: str, candidate_text_value: str) -> bool:
    if not any(
        token_sequence_present(term, source_text)
        for term in ("circulating cooling water", "recirculating cooling water", "recycled cooling water")
    ):
        return False
    if any(
        token_sequence_present(term, candidate_text_value)
        for term in ("circulating cooling water", "recirculating cooling water", "recycled cooling water")
    ):
        return False
    if token_sequence_present("cooling water", candidate_text_value):
        return False
    return any(
        token_sequence_present(term, candidate_text_value)
        for term in (
            "tap water",
            "fresh water",
            "groundwater",
            "surface water",
            "process water",
            "water, completely softened",
            "water, decarbonised",
            "water, decarbonized",
            "ultrapure water",
            "deionized water",
            "deionised water",
            "demineralized water",
            "demineralised water",
            "market for water",
        )
    )


def required_identity_terms_from_hints(hints: dict[str, Any]) -> list[str]:
    terms = [str(x).strip() for x in (hints.get("required_identity_terms") or []) if str(x).strip()]
    if terms:
        return terms
    profile = hint_profile(hints)
    return [str(x).strip() for x in (profile.get("required_identity_terms") or []) if str(x).strip()]


def normalize_required_identity_terms(
    required_terms: list[str],
    *,
    family: str,
) -> list[str]:
    """Normalize planner/reviewer identity terms before hard gating.

    LLM front-end hints can express a single chemical identity as separate
    tokens (for example ``calcium`` + ``oxide`` for quicklime/CaO), or add a
    generic context word (``electrode``) on top of the ontology contract
    (``graphite electrode``).  The executable gate should preserve the chemical
    identity while avoiding generic words that would block documented
    family-level proxies.
    """
    out: list[str] = []
    seen: set[str] = set()
    raw_normed = [norm(term) for term in required_terms if norm(term)]
    if family == "water_supply" and any(term in raw_normed for term in {"water", "fresh", "tap", "tap water", "fresh water", "deionized water", "deionised water", "cooling water", "process water"}):
        return ["water"]
    if family == "electricity" and any(
        term == "electricity" or term == "power" or token_sequence_present("electricity", term)
        for term in raw_normed
    ):
        return ["electricity"]
    if family in {"fuel_supply", "fuel_or_energy_carrier_input"}:
        fuel_identity = _fuel_identity_from_terms(raw_normed)
        if fuel_identity:
            return [fuel_identity]
    if any(term == "steam" or token_sequence_present("steam", term) for term in raw_normed):
        return ["steam"]
    normed = [term for term in raw_normed if identity_tokens(term)]
    normed = [
        term for term in normed
        if not _non_product_context_identity_term(term)
    ]

    if "calcium" in normed and "oxide" in normed:
        normed = [term for term in normed if term not in {"calcium", "oxide"}]
        normed.insert(0, "calcium oxide")

    if family == "carbon_graphite_electrode" and any(term == "graphite electrode" for term in normed):
        normed = [term for term in normed if term != "electrode"]

    if family == "water_supply":
        if any(term in normed for term in {"water", "tap water", "fresh water", "deionized water", "deionised water", "cooling water", "process water"}):
            normed = ["water"]

    if "fluoride" in normed and "salt" in normed:
        # Source LCIs often use the class label "fluoride salt"; ecoinvent
        # usually materializes specific salts such as sodium fluoride,
        # aluminium fluoride, or lithium fluoride. The hard identity gate should
        # require the fluoride chemistry, not the generic class word "salt".
        normed = [term for term in normed if term != "salt"]

    if "lime" in normed and "quicklime" in normed:
        # Ecoinvent reference products often use "lime" for the quicklime CaO
        # provider. Treat quicklime as a refining hint, not an additional hard
        # token that must coexist with "lime" in the reference product.
        normed = [term for term in normed if term != "quicklime"]

    if any(term in PHYSICAL_FORM_IDENTITY_TERMS for term in normed) and any(
        term not in PHYSICAL_FORM_IDENTITY_TERMS for term in normed
    ):
        # Physical forms are useful retrieval context, but database reference
        # products often omit them (for example "ferrosilicon" for a powder
        # input). Keep the material identity as the hard gate.
        normed = [term for term in normed if term not in PHYSICAL_FORM_IDENTITY_TERMS]

    if any(term in METAL_CLASS_CONTEXT_TERMS for term in normed) and any(
        term in ELEMENTAL_METAL_IDENTITY_TERMS for term in normed
    ):
        # Names like "silicon metal" describe an elemental metal grade. The
        # element is the product identity; "metal" is class context and should
        # not reject reference products such as "silicon, metallurgical grade".
        normed = [term for term in normed if term not in METAL_CLASS_CONTEXT_TERMS]

    if "steam" in normed:
        # Fuel source words such as "natural gas" can describe a preferred
        # production route, but they are not the reference-product identity of
        # a steam provider.
        normed = [
            term for term in normed
            if term not in {"natural gas", "gas", "fossil gas", "chemical industry", "industrial"}
        ]
        if "steam" not in normed:
            normed.insert(0, "steam")

    if "calcium" in normed and "carbonate" in normed:
        normed = [term for term in normed if term not in {"calcium", "carbonate"}]
        normed.insert(0, "calcium carbonate")

    if "sodium" in normed and "carbonate" in normed:
        normed = [term for term in normed if term not in {"sodium", "carbonate"}]
        normed.insert(0, "sodium carbonate")

    if "polyvinyl" in normed and "chloride" in normed:
        normed = [term for term in normed if term not in {"polyvinyl", "chloride"}]
        normed.insert(0, "polyvinyl chloride")

    if family == "lubricant_or_auxiliary_material":
        if any(term in normed for term in {"oil", "lubricant", "lubricants", "lubricating oil"}):
            normed = ["lubricating oil"]

    if family == "heat_or_steam_utility":
        if "steam" in normed:
            normed = ["steam"]
        elif any(term in normed for term in {"heat", "thermal", "thermal energy", "process heat", "energy"}):
            normed = ["heat"]

    if family == "industrial_gas":
        identities: list[str] = []
        for term in normed:
            if term == "compressed air" or token_sequence_present("compressed air", term):
                identities.append("compressed air")
                continue
            for gas_identity in INDUSTRIAL_GAS_IDENTITIES - {"compressed air"}:
                if term == gas_identity or token_sequence_present(gas_identity, term):
                    identities.append(gas_identity)
                    break
        if identities:
            normed = identities
        else:
            normed = [term for term in normed if term not in INDUSTRIAL_GAS_STATE_TERMS]

    chemical_aliases = {
        "koh": "potassium hydroxide",
        "naoh": "sodium hydroxide",
        "cao": "calcium oxide",
        "caco3": "calcium carbonate",
        "na2co3": "sodium carbonate",
        "pta": "terephthalic acid",
        "meg": "ethylene glycol",
        "px": "paraxylene",
        "pvc": "polyvinyl chloride",
        "cpe": "chlorinated polyethylene",
        "mea": "monoethanolamine",
        "zno": "zinc oxide",
        "al2o3": "aluminium oxide",
        "cuo": "copper oxide",
    }
    normed = [chemical_aliases.get(term, term) for term in normed]
    normalized_chemical_phrases: list[str] = []
    for term in normed:
        if "sodium hydroxide" in term or "naoh" in term:
            normalized_chemical_phrases.append("sodium hydroxide")
        elif "sodium carbonate" in term or "na2co3" in term:
            normalized_chemical_phrases.append("sodium carbonate")
        elif "soda ash" in term:
            normalized_chemical_phrases.append("soda ash")
        else:
            normalized_chemical_phrases.append(term)
    normed = normalized_chemical_phrases

    alias_redundant_pairs = {
        ("sodium hydroxide", "sodium"),
        ("sodium hydroxide", "hydroxide"),
        ("sodium carbonate", "sodium"),
        ("sodium carbonate", "carbonate"),
        ("sodium carbonate", "na2co3"),
        ("soda ash", "sodium carbonate"),
        ("monoethanolamine", "ethanolamine"),
        ("zinc oxide", "zno"),
        ("aluminium oxide", "al2o3"),
        ("aluminum oxide", "al2o3"),
        ("copper oxide", "cuo"),
        ("calcium carbonate", "caco3"),
        ("polyvinyl chloride", "pvc"),
        ("polyvinyl chloride", "polyvinylchloride"),
        ("chlorinated polyethylene", "cpe"),
    }
    for preferred, alias in alias_redundant_pairs:
        if preferred in normed and alias in normed:
            normed = [term for term in normed if term != alias]

    polymer_identity_terms = {
        "polyvinyl chloride",
        "polyvinylchloride",
        "polypropylene",
        "polyethylene",
        "polyethylene terephthalate",
        "polystyrene",
        "hdpe",
        "ldpe",
        "pet",
        "chlorinated polyethylene",
    }
    if any(term in polymer_identity_terms for term in normed):
        # For commodity polymers, resin/granulate/pellet describe traded form,
        # not a separate chemical identity. Ecoinvent commonly names polymer
        # resin inputs as "<polymer>, granulate".
        normed = [
            term
            for term in normed
            if term not in {"resin", "granulate", "granulates", "granule", "granules", "pellet", "pellets"}
        ]

    if family == "catalyst_or_process_reagent":
        catalyst_material_terms = {
            "activated carbon",
            "methoxide",
            "methylate",
            "sodium methoxide",
            "potassium methoxide",
            "rhodium",
            "platinum",
            "palladium",
            "nickel",
            "iron",
        }
        specific_terms = [term for term in normed if term in catalyst_material_terms]
        if specific_terms:
            normed = specific_terms
        else:
            # Process labels such as "ammonia synthesis catalyst" name the
            # foreground use, not a database material identity. The family gate
            # still restricts candidates to catalyst/reagent providers.
            process_context_terms = {
                "ammonia",
                "synthesis",
                "catalyst",
                "process",
                "production",
                "reactor",
            }
            if normed and all(term in process_context_terms for term in normed):
                normed = ["catalyst"]

    if family == "biomass_residue_feedstock":
        has_forest = "forest" in normed
        has_residue = "residue" in normed or "residues" in normed
        if has_forest and has_residue:
            normed = [
                term for term in normed
                if term not in {"forest", "residue", "residues"}
            ]
            normed.insert(0, "forest residue")
        has_wood = "wood" in normed
        has_chips = "chip" in normed or "chips" in normed
        if has_wood and has_chips:
            normed = [
                term for term in normed
                if term not in {"wood", "chip", "chips"}
            ]
            normed.insert(0, "wood chips")

    for term in normed:
        term = CANONICAL_REQUIRED_IDENTITY_TERMS.get(term, term)
        if term in seen:
            continue
        seen.add(term)
        out.append(term)
    return out


def _fuel_identity_from_terms(normed_terms: list[str]) -> str:
    text = " ".join(normed_terms)
    if not text:
        return ""
    token_text = f" {text.replace('/', ' ').replace('-', ' ')} "
    if "light fuel oil" in text:
        return "light fuel oil"
    if "heavy fuel oil" in text:
        return "heavy fuel oil"
    if "fuel oil" in text:
        return "fuel oil"
    if "natural gas" in text:
        return "natural gas"
    if "diesel" in text:
        return "diesel"
    if "gasoline" in text:
        return "gasoline"
    if "liquefied petroleum gas" in text or "lpg" in text:
        return "liquefied petroleum gas"
    if "propane" in text:
        return "propane"
    if " petrol " in token_text:
        return "petrol"
    if "hard coal" in text:
        return "hard coal"
    if "anthracite" in text:
        return "anthracite"
    if "coke oven gas" in text:
        return "coke oven gas"
    if "coke breeze" in text:
        return "coke breeze"
    if "petroleum coke" in text:
        return "petroleum coke"
    if "charcoal" in text:
        return "charcoal"
    if "coal" in text:
        return "coal"
    if "rapeseed methyl ester" in text or "biodiesel from rapeseed oil" in text or "biodiesel, from rapeseed oil" in text:
        return "rapeseed methyl ester"
    if "fatty acid methyl ester" in text:
        return "fatty acid methyl ester"
    if "biodiesel" in text:
        return "biodiesel"
    return ""


def _non_product_context_identity_term(term: str) -> bool:
    """Filter LCI context words that should not gate reference-product identity.

    Candidate locations, process locations, and foreground-use labels are useful
    retrieval hints, but they are not product identity. Requiring them in the
    reference product wrongly rejects valid database markets such as
    ``electricity, medium voltage`` at location MY or ``sulfuric acid`` at RER.
    """
    value = norm(term)
    if not value:
        return True
    context_terms = {
        "malaysia",
        "malaysian",
        "colombia",
        "colombian",
        "bogota",
        "spain",
        "spanish",
        "india",
        "indian",
        "canada",
        "canadian",
        "poland",
        "polish",
        "south africa",
        "south african",
        "china",
        "chinese",
        "united states",
        "usa",
        "us",
        "u.s.",
        "europe",
        "european",
        "row",
        "glo",
        "rer",
        "my",
        "co",
        "es",
        "za",
        "in",
        "pl",
        "ca",
        "cn",
        "mixed",
        "grid",
        "power",
        "pretreatment",
        "transesterification",
        "biodiesel",
        "methanol reformer",
        "reformer",
        "kiln",
        "as fired",
        "input",
        "output",
        "boiler",
        "steam",
        "district",
        "industrial",
        "production",
    }
    if value in context_terms:
        return True
    tokens = identity_tokens(value)
    if tokens and all(token in context_terms for token in tokens):
        return True
    return False


CHEMICAL_ABBREVIATION_EQUIVALENTS = {
    "pta": ["purified terephthalic acid", "terephthalic acid"],
    "meg": ["monoethylene glycol", "ethylene glycol"],
    "px": ["paraxylene", "p-xylene"],
    "pvc": ["polyvinyl chloride", "polyvinylchloride"],
    "cpe": ["chlorinated polyethylene"],
    "naoh": ["sodium hydroxide"],
    "koh": ["potassium hydroxide"],
    "mea": ["monoethanolamine", "ethanolamine"],
    "zno": ["zinc oxide"],
    "caco3": ["calcium carbonate"],
    "na2co3": ["sodium carbonate", "soda ash"],
    "sodium carbonate": ["soda ash"],
    "soda ash": ["sodium carbonate"],
    "al2o3": ["aluminium oxide", "aluminum oxide", "alumina"],
    "cuo": ["copper oxide", "cupric oxide"],
    "sodium methylate": ["sodium methoxide"],
    "methylate": ["methoxide"],
    "gasoline": ["petrol"],
    "liquefied petroleum gas": ["lpg", "propane"],
    "lpg": ["liquefied petroleum gas", "propane"],
    "biodiesel": ["fatty acid methyl ester"],
    "rapeseed methyl ester": ["fatty acid methyl ester", "rape oil"],
    "biodiesel from rapeseed oil": ["fatty acid methyl ester", "rape oil"],
    "biodiesel, from rapeseed oil": ["fatty acid methyl ester", "rape oil"],
    "rapeseed": ["rape oil"],
    "fertilizer": ["fertiliser"],
    "phosphate fertilizer": ["phosphorus fertiliser"],
    "potassium fertilizer": ["potassium fertiliser"],
}

FUNCTIONAL_PROXY_EQUIVALENTS = {
    "fresh water": ["tap water", "water"],
    "deionized water": ["tap water", "water"],
    "deionised water": ["tap water", "water"],
    "lubricating oil": ["lubricating oil", "lubricant", "oil, mineral"],
    "heat": ["heat", "steam"],
    "steam": ["steam", "heat"],
    "forest residue": ["wood chips", "wood residue", "biomass"],
    "forest residues": ["wood chips", "wood residue", "biomass"],
    "preprocessed forest residues": ["wood chips", "wood residue", "biomass"],
    "trap rock": ["basalt", "diabase", "gabbro"],
    "catalyst": [
        "metal catalyst",
        "magnetite",
        "activated carbon",
        "sodium methoxide",
        "potassium methoxide",
        "methoxide",
        "methylate",
    ],
    "iron catalyst": ["magnetite"],
    "fe catalyst": ["magnetite"],
    "iridium": ["platinum", "platinum group metal"],
    "landfill gas": ["biogas", "biomethane", "methane from waste"],
    "landfill methane": ["biogas", "biomethane", "methane from waste"],
    "graphite electrode": ["graphite", "petroleum coke", "carbon black"],
    "carbon electrode": ["graphite", "petroleum coke", "carbon black"],
    "electric arc furnace electrode": ["graphite", "petroleum coke", "carbon black"],
    "eaf electrode": ["graphite", "petroleum coke", "carbon black"],
    "ferroalloy": [
        "ferromanganese",
        "ferrosilicon",
        "ferrochromium",
        "ferronickel",
        "ferroniobium",
        "iron-nickel-chromium alloy",
    ],
    "ferroalloys": [
        "ferromanganese",
        "ferrosilicon",
        "ferrochromium",
        "ferronickel",
        "ferroniobium",
        "iron-nickel-chromium alloy",
    ],
    "fluoride salt": ["cryolite", "aluminium fluoride", "aluminum fluoride", "sodium fluoride"],
    "refrigerant": ["refrigerant R134a", "refrigerant R-134a", "R134a", "R-134a"],
    "isophthalic acid": ["purified terephthalic acid", "terephthalic acid"],
    "mazut": ["heavy fuel oil", "residual fuel oil", "fuel oil"],
    "residual oil": ["heavy fuel oil", "fuel oil"],
    "residual fuel oil": ["heavy fuel oil", "fuel oil"],
    "waste oil": ["waste mineral oil", "used mineral oil", "heavy fuel oil", "fuel oil"],
    "used oil": ["waste mineral oil", "used mineral oil", "heavy fuel oil", "fuel oil"],
    "anthracite": ["hard coal", "hard coal, run-of-mine"],
    "deinking pulp": ["deinked pulp", "deinked pulp, wet lap"],
    "coke breeze": ["coke"],
    "phosphogypsum": ["gypsum", "gypsum, mineral"],
    "slag and fly ash admixture": [
        "supplementary cementitious materials",
        "supplementary cementitious material",
        "SCM",
    ],
    "slag fly ash blend": [
        "supplementary cementitious materials",
        "supplementary cementitious material",
        "SCM",
    ],
    "mineral admixture": [
        "supplementary cementitious materials",
        "supplementary cementitious material",
        "SCM",
    ],
    "herbicide": ["pesticide, unspecified", "pesticide"],
    "herbicides": ["pesticide, unspecified", "pesticide"],
    "insecticide": ["pesticide, unspecified", "pesticide"],
    "insecticides": ["pesticide, unspecified", "pesticide"],
    "agrochemical": ["pesticide, unspecified", "pesticide"],
}


def _term_satisfied(term: str, ref: str, text: str) -> bool:
    t = norm(term)
    if token_sequence_present(t, ref) or token_sequence_present(t, text):
        return True
    for equivalent in IDENTITY_TERM_EQUIVALENTS.get(t, []):
        if token_sequence_present(equivalent, ref) or token_sequence_present(equivalent, text):
            return True
    for expanded in CHEMICAL_ABBREVIATION_EQUIVALENTS.get(t, []):
        if token_sequence_present(expanded, ref) or token_sequence_present(expanded, text):
            return True
    for proxy in FUNCTIONAL_PROXY_EQUIVALENTS.get(t, []):
        if token_sequence_present(proxy, ref) or token_sequence_present(proxy, text):
            return True
    return False


def _target_identity_exact_match_allowed(contract: dict[str, Any], ref: str, text: str) -> tuple[bool, str]:
    target_terms: list[str] = []
    for key in ("llm_target_reference_product", "target_reference_product"):
        value = contract.get(key)
        if isinstance(value, str) and norm(value):
            target_terms.append(value)
    for term in dict.fromkeys(target_terms):
        if token_sequence_present(term, ref) or token_sequence_present(term, text):
            return True, term
    return False, ""


def _term_satisfied_by_functional_proxy(term: str, ref: str, text: str) -> bool:
    t = norm(term)
    # Deinking/deinked pulp is a spelling/process-name normalization already
    # treated as an identity match in the paper-feedstock family, not a broader
    # cross-material proxy.
    if t == "deinking pulp":
        return False
    return any(
        token_sequence_present(proxy, ref) or token_sequence_present(proxy, text)
        for proxy in FUNCTIONAL_PROXY_EQUIVALENTS.get(t, [])
    )


def _aggregate_proxy_identity_allowed(contract: dict[str, Any], candidate_identity_text: str) -> tuple[bool, list[str]]:
    if not isinstance(contract, dict) or not contract.get("aggregate_flow"):
        return False, []
    terms: list[str] = []
    for key in [
        "exact_aggregate_provider_terms",
        "canonical_targets",
        "sensitivity_proxy_candidates",
    ]:
        value = contract.get(key)
        if isinstance(value, list):
            terms.extend(str(x) for x in value if str(x).strip())
    if not terms:
        return False, []
    hits = [term for term in dict.fromkeys(terms) if token_sequence_present(term, candidate_identity_text)]
    return bool(hits), hits


def _equivalent_identity_tokens(required_terms: list[str], ref: str, text: str) -> set[str]:
    covered: set[str] = set()
    for term in required_terms:
        t = norm(term)
        if _term_satisfied_by_functional_proxy(t, ref, text):
            covered |= identity_tokens(t)
            for proxy in FUNCTIONAL_PROXY_EQUIVALENTS.get(t, []):
                if token_sequence_present(proxy, ref) or token_sequence_present(proxy, text):
                    covered |= identity_tokens(proxy)
        expansions = CHEMICAL_ABBREVIATION_EQUIVALENTS.get(t, [])
        if any(token_sequence_present(expanded, ref) or token_sequence_present(expanded, text) for expanded in expansions):
            covered |= identity_tokens(t)
            for expanded in expansions:
                covered |= identity_tokens(expanded)
        for equivalent in IDENTITY_TERM_EQUIVALENTS.get(t, []):
            if token_sequence_present(equivalent, ref) or token_sequence_present(equivalent, text):
                covered |= identity_tokens(t)
                covered |= identity_tokens(equivalent)
    return covered


def required_transport_mode_terms_from_hints(hints: dict[str, Any]) -> list[str]:
    terms = [str(x).strip() for x in (hints.get("required_transport_mode_terms") or []) if str(x).strip()]
    if terms:
        return terms
    profile = hint_profile(hints)
    return [str(x).strip() for x in (profile.get("required_transport_mode_terms") or []) if str(x).strip()]


def identity_gate_audit(record: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    hints = selector_strategy_hints(record)
    family = provider_family_from_hints(hints)
    raw_required = [str(term) for term in required_identity_terms_from_hints(hints)]
    required = normalize_required_identity_terms(raw_required, family=family)
    ref = norm(candidate.get("reference_product_name") or candidate.get("reference_product"))
    text = candidate_text(candidate)
    ref_tokens = identity_tokens(ref)
    identity_text = ref if (ref_tokens and _reference_product_should_anchor_identity(family, hints)) else text

    record_text = norm(" ".join(str(record.get(k) or "") for k in [
        "semantic_class",
        "flow_type",
        "direction",
        "review_state",
        "mapping_path",
    ]))
    contract = hints.get("provider_family_contract") if isinstance(hints.get("provider_family_contract"), dict) else {}
    route_type = norm(contract.get("route_type"))
    if route_type == ROUTE_BIOSPHERE_FLOW or family == "biosphere_emission" or any(x in record_text for x in ["biosphere", "emission"]):
        technosphere_cues = [
            "market for",
            "market group for",
            "production",
            "transport, freight",
            "electricity",
            "brightway",
        ]
        if any(cue in text for cue in technosphere_cues):
            return {
                "ok": False,
                "status": "biosphere_record_with_technosphere_provider_candidate",
                "family": family,
                "route_type": route_type,
                "required_identity_terms": required,
                "reference_product_tokens": sorted(ref_tokens),
            }

    if family == "freight_transport":
        mode_terms = required_transport_mode_terms_from_hints(hints)
        contract = hints.get("provider_family_contract")
        if not mode_terms and isinstance(contract, dict):
            mode_terms = transport_mode_terms(transport_mode(contract.get("flow_identity")))
        mode_ok = (not mode_terms) or any(token_sequence_present(term, text) for term in mode_terms)
        payload_identity = " ".join(str(x or "") for x in [
            record.get("flow_name"),
            record.get("raw_flow_name"),
            record.get("canonical_flow_name"),
            contract.get("flow_identity") if isinstance(contract, dict) else "",
        ])
        payload_family = transport_payload_family(payload_identity)
        payload_terms = transport_payload_terms(payload_family)
        payload_ok = (not payload_terms) or any(token_sequence_present(term, text) for term in payload_terms)
        if mode_ok and not payload_ok:
            status = "transport_payload_mismatch"
        elif mode_ok:
            status = "transport_mode_and_payload_match" if payload_terms else "transport_mode_match"
        else:
            status = "transport_mode_mismatch"
        return {
            "ok": bool(mode_ok and payload_ok),
            "status": status,
            "family": family,
            "required_identity_terms": required,
            "required_transport_mode_terms": mode_terms,
            "required_transport_payload_family": payload_family,
            "required_transport_payload_terms": payload_terms,
            "reference_product_tokens": sorted(ref_tokens),
        }

    if family == "waste_treatment_or_disposal":
        record_flow = norm(" ".join(str(record.get(k) or "") for k in ["flow_name", "raw_flow_name", "canonical_flow_name"]))
        service_text = text
        waste_type_ok = True
        required_waste_type: list[str] = []
        if looks_like_wastewater_service_identity(record_flow):
            required_waste_type = ["wastewater"]
            waste_type_ok = any(x in service_text for x in ["wastewater", "waste water", "sewage", "effluent"])
            if _wastewater_candidate_has_unrequested_source_specific_origin(
                candidate_identity_text=service_text,
                source_identity_text=record_flow,
            ):
                waste_type_ok = False
        elif (
            "waste-to-energy" in record_flow
            or "waste to energy" in record_flow
            or "wte" in record_flow
            or "incineration" in record_flow
            or "incinerat" in record_flow
        ):
            required_waste_type = ["waste_for_incineration_or_energy_recovery"]
            waste_type_ok = "waste" in ref_tokens or "waste" in service_text
        elif looks_like_hydrocarbon_or_solvent_waste_identity(record_flow):
            required_waste_type = ["hydrocarbon_or_solvent_waste"]
            generic_landfill_service_proxy = (
                ("sanitary landfill" in record_flow or "landfill" in record_flow)
                and any(x in service_text for x in ["process-specific burdens", "sanitary landfill", "landfill"])
                and not any(x in ref for x in ["municipal solid waste", "inert waste", "wood ash", "ash"])
            )
            waste_type_ok = generic_landfill_service_proxy or (
                any(x in service_text for x in [
                    "refinery sludge", "waste mineral oil", "spent solvent", "hazardous waste",
                    "oil", "hydrocarbon", "petroleum", "refinery", "solvent",
                ])
                and not any(x in ref for x in ["municipal solid waste", "inert waste", "wood ash", "ash"])
            )
        elif looks_like_ash_or_mineral_waste_identity(record_flow):
            required_waste_type = ["ash_or_mineral_waste"]
            waste_type_ok = (
                any(x in service_text for x in ["ash", "inert", "mineral waste", "bottom ash", "fly ash", "bauxite residue", "red mud"])
                and not any(x in service_text for x in ["incinerat", "waste-to-energy", "waste to energy", "energy recovery"])
            )
        elif "inert" in record_flow:
            required_waste_type = ["inert"]
            waste_type_ok = "inert" in ref_tokens or "inert" in service_text
        elif "municipal" in record_flow or "solid waste" in record_flow:
            required_waste_type = ["solid", "waste"]
            waste_type_ok = "waste" in ref_tokens and ("solid" in ref_tokens or "municipal" in ref_tokens)

        service_ok = True
        required_service: list[str] = []
        if looks_like_wastewater_service_identity(record_flow):
            required_service = ["wastewater", "treatment"]
            service_ok = any(x in service_text for x in ["wastewater", "waste water", "sewage", "effluent"]) and "treatment" in service_text
        elif "sanitary landfill" in record_flow:
            required_service = ["sanitary", "landfill"]
            service_ok = token_sequence_present("sanitary landfill", service_text)
        elif "inert material landfill" in record_flow:
            required_service = ["inert", "material", "landfill"]
            service_ok = token_sequence_present("inert material landfill", service_text)
        elif "landfill" in record_flow:
            required_service = ["landfill"]
            service_ok = token_sequence_present("landfill", service_text)
        elif (
            "incineration" in record_flow
            or "incinerat" in record_flow
            or "waste-to-energy" in record_flow
            or "waste to energy" in record_flow
            or "wte" in record_flow
        ):
            required_service = ["incineration_or_waste_to_energy"]
            service_ok = any(x in service_text for x in ["incinerat", "waste-to-energy", "waste to energy", "energy recovery"])

        ok = bool(waste_type_ok and service_ok)
        status = "waste_treatment_service_match" if ok else "waste_treatment_service_mismatch"
        return {
            "ok": ok,
            "status": status,
            "family": family,
            "required_identity_terms": raw_required,
            "required_waste_type_terms": required_waste_type,
            "required_service_terms": required_service,
            "reference_product_tokens": sorted(ref_tokens),
            "proxy_reason": (
                "generic_landfill_service_proxy_for_hydrocarbon_or_solvent_waste"
                if required_waste_type == ["hydrocarbon_or_solvent_waste"]
                and waste_type_ok
                and any(x in service_text for x in ["process-specific burdens", "sanitary landfill", "landfill"])
                and not any(x in ref for x in ["municipal solid waste", "inert waste", "wood ash", "ash"])
                else None
            ),
        }

    if family == "source_alignment_avoided_product_credit":
        profile = source_credit_profile_from_hints(hints, record=record)
        audit = source_credit_candidate_audit(
            profile,
            candidate_name=candidate.get("activity_name") or candidate.get("name") or candidate.get("candidate_name") or "",
            reference_product=candidate.get("reference_product_name") or candidate.get("reference_product") or "",
            unit=candidate.get("reference_unit") or candidate.get("unit") or candidate.get("provider_unit") or "",
        )
        return {
            "ok": bool(audit.get("ok")),
            "status": str(audit.get("status") or "source_credit_identity_unknown"),
            "family": family,
            "required_identity_terms": list(profile.get("required_identity_terms") or []),
            "identity_alternatives": list(profile.get("identity_alternatives") or []),
            "source_credit_identity_profile": profile,
            "source_credit_identity_audit": audit,
            "reference_product_tokens": sorted(ref_tokens),
        }

    if not required:
        proxy_identity_match = any(
            source in norm(" ".join(str(record.get(k) or "") for k in ["flow_name", "raw_flow_name", "canonical_flow_name"]))
            and any(token_sequence_present(proxy, ref) or token_sequence_present(proxy, text) for proxy in proxies)
            for source, proxies in FUNCTIONAL_PROXY_EQUIVALENTS.items()
        )
        if proxy_identity_match:
            return {
                "ok": True,
                "status": "proxy_identity_match",
                "family": family,
                "required_identity_terms": raw_required,
                "reference_product_tokens": sorted(ref_tokens),
                "proxy_reason": "functional_proxy_equivalence",
            }
        return {
            "ok": True,
            "status": "no_required_identity_terms",
            "family": family,
            "required_identity_terms": [],
            "reference_product_tokens": sorted(ref_tokens),
        }

    if family == "metal_or_metal_catalyst" and _ordinary_silicon_metal_requested(record, contract, required):
        specialty_hits = _ordinary_silicon_specialty_hits(identity_text)
        if specialty_hits:
            return {
                "ok": False,
                "status": "silicon_metal_specialty_grade_mismatch",
                "family": family,
                "required_identity_terms": required,
                "specialty_silicon_terms": specialty_hits,
                "reference_product_tokens": sorted(ref_tokens),
            }
        if not _ordinary_silicon_metallurgical_grade_match(ref, text):
            return {
                "ok": False,
                "status": "silicon_metal_requires_metallurgical_grade_provider",
                "family": family,
                "required_identity_terms": required,
                "reference_product_tokens": sorted(ref_tokens),
            }

    if family == "bitumen_or_asphalt_material":
        specialty_hits = [term for term in BITUMEN_SPECIALTY_PRODUCT_TERMS if token_sequence_present(term, identity_text)]
        if specialty_hits:
            return {
                "ok": False,
                "status": "bitumen_specialty_product_form_mismatch",
                "family": family,
                "required_identity_terms": required,
                "specialty_bitumen_terms": specialty_hits,
                "reference_product_tokens": sorted(ref_tokens),
            }

    aggregate_proxy_ok, aggregate_proxy_hits = _aggregate_proxy_identity_allowed(contract, text)
    if aggregate_proxy_ok:
        return {
            "ok": True,
            "status": "aggregate_proxy_identity_allowed_by_ontology_policy",
            "family": family,
            "required_identity_terms": required,
            "aggregate_proxy_policy": contract.get("aggregate_proxy_policy"),
            "aggregate_proxy_term_hits": aggregate_proxy_hits,
            "reference_product_tokens": sorted(ref_tokens),
            "proxy_reason": "ontology_declared_aggregate_flow_review_proxy",
        }

    proxy_matched_terms = {
        norm(term)
        for term in required
        if _term_satisfied_by_functional_proxy(term, identity_text, identity_text)
    }
    missing = [term for term in required if not _term_satisfied(term, identity_text, identity_text)]
    if family == "bitumen_or_asphalt_material" and any(
        token_sequence_present(term, identity_text)
        for term in ("bitumen", "asphalt", "asphalt binder")
    ):
        missing = [
            term for term in missing
            if norm(term) not in {"bitumen", "asphalt", "asphalt binder"}
        ]
    target_exact_match, target_exact_term = _target_identity_exact_match_allowed(contract, identity_text, identity_text)
    if missing and target_exact_match:
        missing = []
    proxy_identity_match = bool(proxy_matched_terms)
    if family == "commodity_chemical" and any(norm(term) == "silica gel" for term in required):
        proxy_identity_match = token_sequence_present("activated silica", identity_text)
        missing = [
            term for term in missing
            if not (norm(term) == "silica gel" and proxy_identity_match)
        ]
    if "fluoride" in [norm(term) for term in required] and any(
        token_sequence_present(term, identity_text)
        for term in ("sodium fluoride", "aluminium fluoride", "aluminum fluoride", "lithium fluoride", "hydrogen fluoride")
    ):
        missing = [term for term in missing if norm(term) not in {"fluoride", "salt"}]
        proxy_identity_match = True
    if missing:
        record_identity_text = norm(" ".join(str(record.get(k) or "") for k in ["flow_name", "raw_flow_name", "canonical_flow_name"]))
        if (
            any(norm(term) == "iron" for term in missing)
            and ("iron catalyst" in record_identity_text or "fe catalyst" in record_identity_text)
            and token_sequence_present("magnetite", identity_text)
        ):
            proxy_identity_match = True
            proxy_matched_terms.add("iron")
            missing = [term for term in missing if norm(term) != "iron"]
    if missing:
        if proxy_matched_terms:
            proxy_identity_match = True
            missing = [term for term in missing if norm(term) not in proxy_matched_terms]
    if missing:
        if family == "bio_process_input_or_biocatalyst":
            requested = norm(" ".join(required))
            generic_bio_proxy = False
            proxy_reason = ""
            if "amylase" in requested and any(token_sequence_present(term, identity_text) for term in ("enzyme", "enzymes")):
                generic_bio_proxy = True
                proxy_reason = "generic_enzyme_dataset_for_specific_amylase"
            elif "yeast" in requested and token_sequence_present("fodder yeast", identity_text):
                generic_bio_proxy = True
                proxy_reason = "fodder_yeast_dataset_for_yeast_input"
            elif any(term in requested for term in ("microorganism", "culture")) and any(
                token_sequence_present(term, identity_text) for term in ("microorganism", "culture")
            ):
                generic_bio_proxy = True
                proxy_reason = "generic_biological_culture_dataset"
            if generic_bio_proxy:
                return {
                    "ok": True,
                    "status": "proxy_identity_match",
                    "family": family,
                    "required_identity_terms": required,
                    "missing_required_identity_terms": missing,
                    "reference_product_tokens": sorted(ref_tokens),
                    "proxy_reason": proxy_reason,
                }
        return {
            "ok": False,
            "status": "missing_required_identity_in_reference_product",
            "family": family,
            "required_identity_terms": required,
            "missing_required_identity_terms": missing,
            "reference_product_tokens": sorted(ref_tokens),
        }

    proxy_identity_match = proxy_identity_match or any(
        norm(term) == "refrigerant"
        and any(token_sequence_present(proxy, identity_text) for proxy in FUNCTIONAL_PROXY_EQUIVALENTS.get(norm(term), []))
        for term in required
    )
    required_tokens: set[str] = set()
    for term in required:
        required_tokens |= identity_tokens(term)
    required_tokens |= _equivalent_identity_tokens(required, identity_text, identity_text)

    extra_tokens = ref_tokens - required_tokens - BENIGN_IDENTITY_DESCRIPTORS
    if proxy_identity_match:
        extra_tokens = set()
    if family == "commodity_chemical" and any(norm(term) == "silica gel" for term in required) and proxy_identity_match:
        extra_tokens = set()
    target_looks_like_chemical_feedstock = any(
        token_sequence_present(term, norm(" ".join(required)))
        for term in (
            "acid",
            "glycol",
            "monomer",
            "catalyst",
            "solvent",
            "chemical",
            "pta",
            "meg",
            "px",
        )
    )
    if (
        family in {
            "commodity_chemical",
            "solvent_or_organic_chemical",
            "generic_technosphere_provider",
            "generic_technosphere_input",
        }
        and target_looks_like_chemical_feedstock
        and (extra_tokens & PRODUCT_FORM_TOKENS)
    ):
        return {
            "ok": False,
            "status": "extra_product_form_tokens_for_chemical_feedstock",
            "family": family,
            "required_identity_terms": required,
            "required_tokens": sorted(required_tokens),
            "extra_reference_product_tokens": sorted(extra_tokens),
            "reference_product_tokens": sorted(ref_tokens),
        }
    if family in STRICT_IDENTITY_FAMILIES and len(required_tokens) == 1 and extra_tokens:
        return {
            "ok": False,
            "status": "extra_reference_product_identity_tokens_for_simple_flow",
            "family": family,
            "required_identity_terms": required,
            "required_tokens": sorted(required_tokens),
            "extra_reference_product_tokens": sorted(extra_tokens),
            "reference_product_tokens": sorted(ref_tokens),
        }

    if proxy_identity_match:
        return {
            "ok": True,
            "status": "proxy_identity_match",
            "family": family,
            "required_identity_terms": required,
            "required_tokens": sorted(required_tokens),
            "reference_product_tokens": sorted(ref_tokens),
            "proxy_reason": "functional_proxy_equivalence",
        }

    return {
        "ok": True,
        "status": "required_identity_match",
        "family": family,
        "required_identity_terms": required,
        "required_tokens": sorted(required_tokens),
        "reference_product_tokens": sorted(ref_tokens),
    }


def evaluate_candidate(record: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    hints = selector_strategy_hints(record)
    contract = hints.get("provider_family_contract")
    if not isinstance(contract, dict):
        contract = build_provider_family_contract(record, None)

    identity = identity_gate_audit(record, candidate)
    contract = _contract_without_benign_waste_origin_forbidden_terms(record, candidate, contract)
    provider = check_provider_family_compatibility(candidate, contract, record=record)
    constraints = _candidate_constraint_audit(record, candidate, hints, contract)

    ok = bool(identity.get("ok")) and bool(provider.get("compatible")) and bool(constraints.get("ok"))
    provider_reasons = [str(x) for x in (provider.get("reasons") or [])]
    provider_proxy_equivalence = any(reason.startswith("functional_proxy_equivalence:") for reason in provider_reasons)
    direct_allowed = bool(contract.get("direct_allowed", True))
    route_type = norm(contract.get("route_type"))
    unknown_fallback = bool(contract.get("unknown_fallback"))
    aggregate_flow = bool(contract.get("aggregate_flow"))
    if ok:
        if aggregate_flow:
            status = "accepted_aggregate_proxy_required_by_ontology"
            match_type = "functional_proxy"
            risk_level = "high"
        elif not direct_allowed or route_type == ROUTE_UNKNOWN_REVIEW or unknown_fallback:
            status = "accepted_review_required_by_ontology"
            match_type = "functional_proxy"
            risk_level = "high" if route_type == ROUTE_UNKNOWN_REVIEW or unknown_fallback else "medium"
        elif identity.get("status") == "proxy_identity_match" or provider_proxy_equivalence:
            status = "accepted_proxy_identity_provider"
            match_type = "functional_proxy"
            risk_level = "medium"
        elif (
            provider_family_from_hints(hints) == "waste_treatment_or_disposal"
            and set(identity.get("required_waste_type_terms") or []) & {
                "hydrocarbon_or_solvent_waste",
                "ash_or_mineral_waste",
            }
        ):
            status = "accepted_waste_treatment_material_family_proxy"
            match_type = "functional_proxy"
            risk_level = "high"
        elif provider_family_from_hints(hints) == "waste_treatment_or_disposal" and identity.get("required_waste_type_terms") == []:
            status = "accepted_waste_treatment_service_proxy"
            match_type = "functional_proxy"
            risk_level = "medium"
        else:
            status = "accepted_direct_identity_provider"
            match_type = "direct"
            risk_level = "low"
    elif not identity.get("ok"):
        status = "rejected_identity_gate"
        match_type = "invalid"
        risk_level = "high"
    elif not provider.get("compatible"):
        status = "rejected_provider_family_contract"
        match_type = "invalid"
        risk_level = "high"
    else:
        status = "rejected_candidate_constraints"
        match_type = "invalid"
        risk_level = "high"

    return {
        "ok": ok,
        "status": status,
        "match_type": match_type,
        "risk_level": risk_level,
        "identity_gate": identity,
        "provider_family_audit": provider,
        "candidate_constraint_audit": constraints,
        "ontology_policy": {
            "route_type": route_type or None,
            "primary_family": contract.get("primary_family"),
            "secondary_family": contract.get("secondary_family"),
            "direct_allowed": direct_allowed,
            "proxy_policy": contract.get("proxy_policy"),
            "unknown_fallback": unknown_fallback,
            "aggregate_flow": aggregate_flow,
            "aggregate_proxy_policy": contract.get("aggregate_proxy_policy"),
            "aggregate_flow_audit": contract.get("aggregate_flow_audit"),
            "family_gap_audit": contract.get("family_gap_audit"),
        },
        "reasons": [
            "identity_gate:" + str(identity.get("status")),
            "provider_family:" + str(provider.get("status")),
            "candidate_constraints:" + str(constraints.get("status")),
        ],
    }

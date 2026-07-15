from __future__ import annotations

"""Provider-family contracts for LCI-to-database mapping.

This module turns early semantic classification into an auditable contract that
all downstream mapping stages can enforce.  It is intentionally category-level:
there are no record-id branches and no single-flow patches.  The contract pattern
is:

    flow_family -> allowed provider families -> forbidden provider families
                -> fallback policy -> action when no compatible provider exists

The goal is not to make every provider choice perfect.  The goal is to prevent
silent cross-family proxy acceptance, e.g. fertilizer inputs being mapped to
pesticide datasets, solvents being mapped to fertilizers, or fuels being mapped
to unrelated chemicals simply because a runnable provider exists.
"""

import re
from typing import Any

from src.mapping.lci_ontology_registry import (
    ROUTE_BIOSPHERE_FLOW,
    ROUTE_SOURCE_CREDIT,
    ROUTE_STRUCTURAL_OUTPUT,
    ROUTE_TECHNOSPHERE_PROVIDER,
    ROUTE_UNKNOWN_REVIEW,
    aggregate_flow_audit,
    classify_lci_exchange,
    unknown_gap_audit,
)
from src.mapping.source_credit_identity import (
    source_credit_candidate_audit,
    source_credit_profile_from_record_policy,
)
from src.mapping.family_policies import explicit_electricity_generation_route


def norm(value: Any) -> str:
    text = str(value or "").strip().lower()
    # Normalize common US/UK spelling variants before token gates. This keeps
    # aluminium/aluminum records from failing identity checks solely on spelling.
    text = text.replace("aluminium", "aluminum")
    return re.sub(r"\s+", " ", text)


def tokens(value: Any) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", norm(value)) if t}


def _is_source_alignment_credit_record(
    record: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
) -> bool:
    """Generated source credits are negative technosphere inputs, not outputs."""
    record = record if isinstance(record, dict) else {}
    policy = policy if isinstance(policy, dict) else {}
    md = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    if isinstance(md.get("source_alignment_credit_rule"), dict):
        return True
    rid = norm(record.get("record_id") or record.get("row_id") or record.get("id"))
    if rid.startswith("source_credit_"):
        return True
    contract = record.get("semantic_contract")
    if not isinstance(contract, dict):
        contract = md.get("semantic_contract") if isinstance(md.get("semantic_contract"), dict) else {}
    calc = record.get("calculation_policy")
    if not isinstance(calc, dict):
        calc = md.get("calculation_policy") if isinstance(md.get("calculation_policy"), dict) else {}
    joined = " ".join(
        norm(x)
        for x in [
            record.get("semantic_class"),
            record.get("semantic_category"),
            policy.get("semantic_class"),
            policy.get("flow_family"),
            policy.get("target_semantic_family"),
            contract.get("semantic_class"),
            contract.get("calculation_route"),
            calc.get("calculation_route"),
            calc.get("policy_source"),
        ]
    )
    return (
        "source_alignment_avoided_product_credit" in joined
        or "source_alignment_generated_credit_exchange" in joined
        or "n62_source_alignment_credit_engine" in joined
    )


IDENTITY_IGNORE_TOKENS = {
    "market", "group", "for", "production", "input", "output", "product", "co", "the", "and", "with", "from",
    "kg", "mj", "kwh", "g", "unit", "unspecified", "regional", "global", "row", "glo", "cutoff",
    "transport", "freight", "service", "process", "material", "stage",
    "catalyst", "grid", "cogeneration", "consumption", "consumed", "use", "used",
    "farming", "farm", "agriculture", "agricultural", "crop", "soy", "soybean", "oil", "recovery",
    "biodiesel", "transesterification", "extraction", "plant", "facility",
    "100", "35", "50", "15", "solution", "state", "without", "water",
}

BENIGN_STATE_TOKENS = {
    "gas", "gaseous", "liquid", "compressed", "cryogenic", "industrial", "high", "low", "pressure",
    "solution", "solid", "powder", "flakes", "granulate", "granules", "amorphous", "without", "water", "state",
    "anhydrous", "milled", "loose", "packed", "pieces",
}
BENIGN_MINERAL_FORM_TOKENS = {
    "crude", "concentrate", "unprocessed", "crushed", "washed", "mill", "milled", "pieces", "loose", "packed",
    "grade", "mineral",
}

ELEMENTAL_INDUSTRIAL_GASES = {"hydrogen", "nitrogen", "oxygen", "argon"}
CARBON_DIOXIDE_FEEDSTOCK_TERMS = {"carbon", "dioxide"}
TREATED_WATER_PROVIDER_TERMS = (
    "water, completely softened",
    "completely softened",
    "deionised",
    "deionized",
    "demineralised",
    "demineralized",
    "demineralised",
    "demineralized",
    "distilled",
    "ultrapure",
    "ultra pure",
    "decarbonised",
    "decarbonized",
)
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
CHEMICAL_ABBREVIATION_EQUIVALENTS = {
    "pta": ("purified terephthalic acid",),
    "pvc": ("polyvinyl chloride", "polyvinylchloride"),
    "polyvinyl chloride": ("polyvinylchloride",),
    "naoh": ("sodium hydroxide",),
    "koh": ("potassium hydroxide",),
    "na2co3": ("sodium carbonate", "soda ash"),
    "sodium carbonate": ("soda ash",),
    "soda ash": ("sodium carbonate",),
    "sodium methylate": ("sodium methoxide",),
    "methylate": ("methoxide",),
    "gasoline": ("petrol",),
    "lpg": ("liquefied petroleum gas", "propane"),
}

FUNCTIONAL_PROXY_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "fresh water": ("tap water", "water"),
    "deionized water": ("tap water", "water"),
    "deionised water": ("tap water", "water"),
    "demineralized water": ("tap water", "water"),
    "demineralised water": ("tap water", "water"),
    "coke breeze": ("coke",),
    "forest residue": ("wood chips", "wood residue", "biomass"),
    "forest residues": ("wood chips", "wood residue", "biomass"),
    "preprocessed forest residues": ("wood chips", "wood residue", "biomass"),
    "trap rock": ("basalt", "diabase", "gabbro"),
    "graphite electrode": ("graphite", "petroleum coke", "carbon black"),
    "carbon electrode": ("graphite", "petroleum coke", "carbon black"),
    "electric arc furnace electrode": ("graphite", "petroleum coke", "carbon black"),
    "eaf electrode": ("graphite", "petroleum coke", "carbon black"),
    "ferroalloy": (
        "ferromanganese",
        "ferrosilicon",
        "ferrochromium",
        "ferronickel",
        "ferroniobium",
        "iron-nickel-chromium alloy",
    ),
    "ferroalloys": (
        "ferromanganese",
        "ferrosilicon",
        "ferrochromium",
        "ferronickel",
        "ferroniobium",
        "iron-nickel-chromium alloy",
    ),
    "fluoride salt": ("cryolite", "aluminium fluoride", "aluminum fluoride", "sodium fluoride"),
    "refrigerant": ("refrigerant r134a", "refrigerant r-134a", "r134a", "r-134a"),
    "iron catalyst": ("magnetite",),
    "fe catalyst": ("magnetite",),
    "iridium": ("platinum", "platinum group metal"),
    "isophthalic acid": ("purified terephthalic acid", "terephthalic acid"),
    "mazut": ("heavy fuel oil", "residual fuel oil", "fuel oil"),
    "residual oil": ("heavy fuel oil", "fuel oil"),
    "residual fuel oil": ("heavy fuel oil", "fuel oil"),
    "waste oil": ("waste mineral oil", "used mineral oil", "heavy fuel oil", "fuel oil"),
    "used oil": ("waste mineral oil", "used mineral oil", "heavy fuel oil", "fuel oil"),
    "anthracite": ("hard coal", "hard coal, run-of-mine"),
    "deinking pulp": ("deinked pulp", "deinked pulp, wet lap"),
    "silica gel": ("activated silica",),
    "sio2": ("activated silica", "silica sand"),
    "silicon dioxide": ("activated silica", "silica sand"),
    "silica support": ("activated silica",),
    "silica adsorbent": ("activated silica",),
    "slag and fly ash admixture": (
        "supplementary cementitious materials",
        "supplementary cementitious material",
        "scm",
    ),
    "slag fly ash blend": (
        "supplementary cementitious materials",
        "supplementary cementitious material",
        "scm",
    ),
    "mineral admixture": (
        "supplementary cementitious materials",
        "supplementary cementitious material",
        "scm",
    ),
    "herbicide": ("pesticide, unspecified", "pesticide"),
    "herbicides": ("pesticide, unspecified", "pesticide"),
    "insecticide": ("pesticide, unspecified", "pesticide"),
    "insecticides": ("pesticide, unspecified", "pesticide"),
    "agrochemical": ("pesticide, unspecified", "pesticide"),
}


SECONDARY_TO_LEGACY_FAMILY: dict[str, str] = {
    "structural_product_output": "structural_non_input",
    "avoided_product_credit": "structural_non_input",
    "source_alignment_avoided_product_credit": "source_alignment_avoided_product_credit",
    "ambient_air_input": "structural_non_input",
    "biosphere_greenhouse_gas": "biosphere_emission",
    "biosphere_fluorinated_greenhouse_gas": "biosphere_emission",
    "biosphere_acidifying_air_emission": "biosphere_emission",
    "biosphere_halogen_acid_air_emission": "biosphere_emission",
    "biosphere_particulate_emission": "biosphere_emission",
    "biosphere_voc_or_organic_air_emission": "biosphere_emission",
    "biosphere_specific_organic_air_emission": "biosphere_emission",
    "biosphere_specific_organic_water_emission": "biosphere_emission",
    "biosphere_oil_or_hydrocarbon_water_emission": "biosphere_emission",
    "biosphere_water_quality_indicator": "biosphere_emission",
    "biosphere_nutrient_water_emission": "biosphere_emission",
    "biosphere_inorganic_ion_water_emission": "biosphere_emission",
    "biosphere_metal_emission": "biosphere_emission",
    "biosphere_pesticide_or_organic_soil_water_emission": "biosphere_emission",
    "resource_water_consumption": "biosphere_emission",
    "land_occupation_or_transformation": "biosphere_emission",
    "electricity_grid_mix": "electricity",
    "heat_or_steam_utility": "heat_or_steam_utility",
    "solid_fuel": "fuel_or_energy_carrier_input",
    "liquid_fuel": "fuel_or_energy_carrier_input",
    "gaseous_fuel": "fuel_or_energy_carrier_input",
    "industrial_gas_input": "industrial_gas",
    "carbon_dioxide_feedstock": "carbon_dioxide_feedstock",
    "refrigerant_input": "commodity_chemical",
    "road_freight_transport": "freight_transport",
    "rail_freight_transport": "freight_transport",
    "water_freight_transport": "freight_transport",
    "pipeline_transport": "freight_transport",
    "air_freight_transport": "freight_transport",
    "water_supply": "water_supply",
    "circulating_cooling_water": "circulating_cooling_water",
    "wastewater_treatment_service": "waste_treatment_or_disposal",
    "solid_waste_treatment": "waste_treatment_or_disposal",
    "sludge_waste_treatment": "waste_treatment_or_disposal",
    "commodity_inorganic_chemical": "commodity_chemical",
    "silica_or_silicate_chemical": "commodity_chemical",
    "commodity_organic_chemical": "solvent_or_organic_chemical",
    "industrial_solvent": "solvent_or_organic_chemical",
    "lubricant_input": "lubricant_or_auxiliary_material",
    "process_reagent_or_catalyst": "catalyst_or_process_reagent",
    "generic_chemical_aggregate": "aggregate_chemical_input",
    "water_treatment_coagulant": "water_treatment_chemical_auxiliary",
    "water_treatment_neutralizing_agent": "water_treatment_chemical_auxiliary",
    "water_treatment_disinfectant": "water_treatment_chemical_auxiliary",
    "water_treatment_generic_chemical": "water_treatment_chemical_auxiliary",
    "paper_chemical_generic_aggregate": "paper_chemical_auxiliary",
    "paper_retention_aid": "paper_chemical_auxiliary",
    "paper_sizing_agent": "paper_chemical_auxiliary",
    "pulp_or_paper_feedstock": "pulp_or_paper_feedstock",
    "polymer_resin": "commodity_chemical",
    "petrochemical_monomer_or_intermediate": "commodity_chemical",
    "bulk_mineral_feedstock": "bulk_mineral_feedstock",
    "metal_or_mineral_feedstock": "metal_or_metal_catalyst",
    "cementitious_or_glass_material": "cementitious_material",
    "petroleum_bitumen_material": "bitumen_or_asphalt_material",
    "carbon_graphite_electrode": "carbon_graphite_electrode",
    "steelmaking_ferroalloy_input": "metal_or_metal_catalyst",
    "generic_material_aggregate": "aggregate_material_input",
    "auxiliary_material_aggregate": "aggregate_material_input",
    "packaging_material_aggregate": "aggregate_packaging_material_input",
    "construction_material_aggregate": "aggregate_construction_material_input",
    "fertilizer_nutrient_input": "fertilizer_or_nutrient",
    "agrochemical_generic_aggregate": "aggregate_agrochemical_input",
    "agrochemical_pesticide_input": "agrochemical_or_pesticide",
    "seed_or_biomass_feedstock": "biomass_residue_feedstock",
    "converting_packaging_auxiliary": "converting_packaging_auxiliary",
    "recovered_or_recycled_material_output": "structural_non_input",
    "unknown_chemical_input": "generic_technosphere_input",
    "unknown_material_input": "generic_technosphere_input",
    "unknown_energy_or_utility": "generic_technosphere_input",
    "unknown_service_input": "generic_technosphere_input",
    "unknown_waste_or_output": "generic_technosphere_input",
    "unknown_biosphere_flow": "biosphere_emission",
}


def _ontology_family(record: dict[str, Any] | None = None, policy: dict[str, Any] | None = None):
    try:
        return classify_lci_exchange(record if isinstance(record, dict) else {}, policy if isinstance(policy, dict) else {})
    except Exception:
        return None


def _legacy_family_from_ontology(record: dict[str, Any] | None = None, policy: dict[str, Any] | None = None) -> str:
    family = _ontology_family(record, policy)
    if family is None:
        return ""
    return SECONDARY_TO_LEGACY_FAMILY.get(family.secondary_family, "generic_technosphere_input")


def significant_tokens(value: Any) -> set[str]:
    return {t for t in tokens(value) if len(t) >= 3 and t not in IDENTITY_IGNORE_TOKENS}


def _first_matching_identity(identity: str, choices: set[str]) -> str | None:
    ident = norm(identity)
    for choice in sorted(choices, key=len, reverse=True):
        if _contains_term(ident, choice):
            return choice
    return None


def _heat_or_steam_fuel_constraint(identity: Any) -> str:
    ident = norm(identity)
    if not ident:
        return ""
    if any(_contains_term(ident, term) for term in ("hard coal", "anthracite", "coal")):
        return "hard coal"
    if _contains_term(ident, "natural gas"):
        return "natural gas"
    if _contains_term(ident, "diesel"):
        return "diesel"
    if any(_contains_term(ident, term) for term in ("heavy fuel oil", "light fuel oil", "fuel oil", "residual oil", "residual fuel oil")):
        return "fuel oil"
    if any(_contains_term(ident, term) for term in ("biomass", "wood chips", "wood chip", "waste wood")):
        return "biomass"
    return ""


def _heat_provider_satisfies_fuel_constraint(provider_text: Any, fuel: str) -> bool:
    provider_l = norm(provider_text)
    fuel_l = norm(fuel)
    if not fuel_l:
        return True
    if fuel_l == "hard coal":
        return any(_contains_term(provider_l, term) for term in ("hard coal", "coal", "anthracite"))
    if fuel_l == "natural gas":
        return _contains_term(provider_l, "natural gas")
    if fuel_l == "diesel":
        return _contains_term(provider_l, "diesel")
    if fuel_l == "fuel oil":
        return any(_contains_term(provider_l, term) for term in ("fuel oil", "heavy fuel oil", "light fuel oil", "residual oil"))
    if fuel_l == "biomass":
        return any(_contains_term(provider_l, term) for term in ("biomass", "wood", "wood chips", "waste wood"))
    return True


def _fuel_phrase_identity(identity: Any) -> str:
    ident = norm(identity)
    if not ident:
        return ""
    ordered = [
        ("landfill gas", ("landfill gas", "landfill methane")),
        ("rapeseed methyl ester", ("rapeseed methyl ester", "biodiesel from rapeseed oil", "biodiesel, from rapeseed oil", "rme biodiesel")),
        ("fatty acid methyl ester", ("fatty acid methyl ester", "fame biodiesel")),
        ("liquefied petroleum gas", ("liquefied petroleum gas", "lpg")),
        ("coke oven gas", ("coke oven gas",)),
        ("coke breeze", ("coke breeze",)),
        ("petroleum coke", ("petroleum coke",)),
        ("light fuel oil", ("light fuel oil",)),
        ("heavy fuel oil", ("heavy fuel oil", "residual fuel oil", "residual oil", "mazut")),
        ("waste oil", ("waste oil", "used oil")),
        ("natural gas", ("natural gas",)),
        ("charcoal", ("charcoal",)),
        ("hard coal", ("hard coal", "anthracite")),
        ("diesel", ("diesel",)),
        ("gasoline", ("gasoline", "petrol")),
        ("propane", ("propane",)),
        ("coal", ("coal",)),
        ("coke", ("coke",)),
        ("biodiesel", ("biodiesel",)),
        ("steam", ("steam",)),
        ("heat", ("heat",)),
        ("hydrogen", ("hydrogen",)),
    ]
    for canonical, aliases in ordered:
        if any(_contains_term(ident, alias) for alias in aliases):
            return canonical
    return ""


def _transport_mode(identity: Any) -> str | None:
    ident = norm(identity)
    if any(x in ident for x in ["pipeline", "pipe line"]):
        return "pipeline"
    if any(x in ident for x in ["rail", "train", "railway"]):
        return "rail"
    if any(x in ident for x in ["ship", "sea", "ocean", "marine", "vessel"]):
        return "ship"
    if any(x in ident for x in ["barge", "inland waterway", "waterway"]):
        return "barge"
    if any(x in ident for x in ["truck", "lorry", "road"]):
        return "lorry"
    return None


def _transport_secondary_family(mode: str | None) -> str | None:
    if mode == "pipeline":
        return "pipeline_transport"
    if mode == "rail":
        return "rail_freight_transport"
    if mode in {"ship", "barge"}:
        return "water_freight_transport"
    if mode == "lorry":
        return "road_freight_transport"
    return None


def _ontology_for_contract(record: dict[str, Any] | None = None, policy: dict[str, Any] | None = None):
    """Return ontology refined by explicit transport mode in the flow identity."""
    ontology = _ontology_family(record, policy)
    if ontology is None:
        return None
    mode_family = _transport_secondary_family(_transport_mode(flow_identity(record, policy)))
    if (
        mode_family
        and ontology.secondary_family
        in {
            "road_freight_transport",
            "rail_freight_transport",
            "water_freight_transport",
            "pipeline_transport",
            "air_freight_transport",
        }
        and mode_family != ontology.secondary_family
    ):
        try:
            from src.mapping.lci_ontology_registry import FAMILY_BY_SECONDARY

            return FAMILY_BY_SECONDARY.get(mode_family) or ontology
        except Exception:
            return ontology
    return ontology


def _transport_mode_terms(mode: str | None) -> list[str]:
    if mode == "pipeline":
        return ["pipeline"]
    if mode == "rail":
        return ["rail", "train", "railway"]
    if mode == "barge":
        return ["barge", "inland waterways", "inland waterway", "waterway", "waterways"]
    if mode == "ship":
        return ["ship", "sea", "ocean", "marine", "vessel"]
    if mode == "lorry":
        return ["lorry", "truck", "road"]
    return []


def _looks_like_wastewater_service_identity(text: Any) -> bool:
    t = norm(text)
    return contains_any(t, (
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
    ))


def _fuel_identity_allowed(text: Any) -> bool:
    t = norm(text)
    if not t:
        return False
    return not contains_any(t, (
        "wastewater",
        "waste water",
        "sewage",
        "effluent",
        "infrastructure",
        "capacity",
        "storage tank",
        "collection tank",
        "biodiesel tank",
        "biodiesel tanks",
        "internal_intermediate",
        "internal intermediate",
        "internal fuel recycled",
        "recycled in the process",
    ))


def _looks_like_hydrocarbon_or_solvent_waste_identity(text: Any) -> bool:
    t = norm(text)
    return contains_any(t, (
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
    ))


def _looks_like_ash_or_mineral_waste_identity(text: Any) -> bool:
    t = norm(text)
    return contains_any(t, (
        "ash",
        "wood ash",
        "bottom ash",
        "fly ash",
        "mineral waste",
    ))


def _chemical_feedstock_candidate_has_downstream_product_form(
    *,
    family: str,
    target_identity: Any,
    provider_text: Any,
    reference_product: Any,
) -> bool:
    family_l = norm(family)
    if family_l not in {
        "commodity_chemical",
        "solvent_or_organic_chemical",
        "generic_technosphere_provider",
        "generic_technosphere_input",
    }:
        return False
    target_l = norm(target_identity)
    if not contains_any(
        target_l,
        (
            "acid",
            "glycol",
            "monomer",
            "catalyst",
            "solvent",
            "chemical",
            "pta",
            "meg",
            "px",
        ),
    ):
        return False
    candidate_l = norm(" | ".join([str(reference_product or ""), str(provider_text or "")]))
    return contains_any(
        candidate_l,
        (
            "unsaturated polyester",
            "polyester resin",
            "polyethylene terephthalate",
            "polymer",
            "resin",
            "granulate",
            "pellet",
        ),
    )


def contains_any(text: Any, terms: list[str] | tuple[str, ...] | set[str]) -> bool:
    t = norm(text)
    return any(term and norm(term) in t for term in terms)


def _water_identity_requests_treated_water(identity: Any) -> bool:
    identity_l = norm(identity)
    return contains_any(identity_l, TREATED_WATER_PROVIDER_TERMS)


def _water_contract_requests_treated_water(
    contract: dict[str, Any] | None,
    *,
    target_identity: Any = "",
) -> bool:
    """Return true when the active mapping contract explicitly asks for treated water.

    Plain process-water rows should still prefer ordinary/tap-water providers.  But
    once the LLM mapping contract names softened/deionised water, the family gate
    must evaluate that refined target instead of only the raw foreground row label.
    """
    if _water_identity_requests_treated_water(target_identity):
        return True
    if not isinstance(contract, dict):
        return False
    values: list[Any] = [
        contract.get("flow_identity"),
        contract.get("llm_target_reference_product"),
        contract.get("target_reference_product"),
    ]
    for key in (
        "required_identity_terms",
        "identity_terms",
        "canonical_targets",
        "retrieval_queries",
        "allowed_provider_family_terms",
    ):
        value = contract.get(key)
        if isinstance(value, (list, tuple, set)):
            values.extend(value)
        elif value not in (None, "", [], {}):
            values.append(value)
    return _water_identity_requests_treated_water(" | ".join(str(v) for v in values if v not in (None, "", [], {})))


def _contains_term(text: Any, term: Any) -> bool:
    t = norm(text)
    term_l = norm(term)
    if not term_l:
        return False
    equivalent_terms = [term_l]
    equivalent_terms.extend(CHEMICAL_ABBREVIATION_EQUIVALENTS.get(term_l, ()))
    for equivalent in equivalent_terms:
        eq_l = norm(equivalent)
        if not eq_l:
            continue
        eq_tokens = tokens(eq_l)
        if not eq_tokens:
            continue
        if len(eq_tokens) == 1:
            if next(iter(eq_tokens)) in tokens(t):
                return True
            continue
        if re.search(r"(?<![a-z0-9])" + re.escape(eq_l) + r"(?![a-z0-9])", t):
            return True
    return False


def _terms_in_text(terms: list[Any] | tuple[Any, ...], text: Any) -> list[str]:
    hits: list[str] = []
    for term in terms:
        term_s = str(term or "").strip()
        if term_s and _contains_term(text, term_s):
            hits.append(term_s)
    return _dedupe_preserve_order(hits)


def record_text(record: dict[str, Any] | None) -> str:
    if not isinstance(record, dict):
        return ""
    parts = []
    for key in [
        "flow_name", "raw_flow_name", "canonical_flow_name", "name", "stage",
        "process_name", "notes", "direction", "flow_type", "semantic_class",
    ]:
        v = record.get(key)
        if v is not None:
            parts.append(str(v))
    raw = record.get("raw")
    if isinstance(raw, dict):
        for key in ["flow_name", "stage", "process_name", "notes", "direction"]:
            if raw.get(key) is not None:
                parts.append(str(raw.get(key)))
    semantic = record.get("semantic")
    if isinstance(semantic, dict):
        for key in ["flow_family", "flow_role", "semantic_class"]:
            if semantic.get(key) is not None:
                parts.append(str(semantic.get(key)))
    return " | ".join(parts)


def flow_identity(record: dict[str, Any] | None, policy: dict[str, Any] | None = None) -> str:
    explicit = source_alignment_explicit_target_identity(record, policy)
    if explicit:
        return explicit
    parts: list[str] = []
    for obj in [record, policy]:
        if isinstance(obj, dict):
            for key in ["flow_name", "raw_flow_name", "canonical_flow_name", "name"]:
                if obj.get(key) is not None:
                    parts.append(str(obj.get(key)))
            raw = obj.get("raw")
            if isinstance(raw, dict) and raw.get("flow_name") is not None:
                    parts.append(str(raw.get("flow_name")))
    return " | ".join(parts)


def _unit_text(record: dict[str, Any] | None = None, policy: dict[str, Any] | None = None) -> str:
    for obj in (record, policy):
        if isinstance(obj, dict):
            for key in ("unit", "source_unit", "amount_unit", "input_unit"):
                if obj.get(key) not in (None, "", [], {}):
                    return str(obj.get(key))
            cp = obj.get("context_pack")
            if isinstance(cp, dict):
                for key in ("unit", "source_unit", "amount_unit"):
                    if cp.get(key) not in (None, "", [], {}):
                        return str(cp.get(key))
    return ""


def _unit_dimension(unit: Any) -> str:
    u = norm(unit).replace("kilometre", "kilometer").replace("tonne", "ton")
    if not u:
        return "unknown"
    if (
        u in {"tkm", "t km", "t*km", "t-km", "ton km", "ton kilometer", "ton-kilometer", "ton*kilometer", "metric ton kilometer", "kg kilometer", "kg-kilometer", "kg km", "kg*km"}
        or "ton kilometer" in u
        or "ton-kilometer" in u
        or re.search(r"\bt\s*[\-* ]\s*km\b", u)
    ):
        return "transport_service"
    if u in {"j", "kj", "mj", "gj", "wh", "kwh", "mwh"}:
        return "energy"
    if u in {"kg", "kilogram", "kilograms", "g", "gram", "grams", "mg", "milligram", "milligrams", "t", "ton", "tons", "metric ton", "metric tons"}:
        return "mass"
    if u in {"l", "liter", "liters", "litre", "litres", "ml", "milliliter", "milliliters", "m3", "m^3", "cubic meter", "cubic meters"}:
        return "volume"
    return "unknown"


def _strong_flow_identity_family(record: dict[str, Any], policy: dict[str, Any], identity: str) -> str:
    ident_l = norm(identity)
    unit_dim = _unit_dimension(_unit_text(record, policy))
    if contains_any(ident_l, ("electricity", "grid electricity")):
        return "electricity"
    if unit_dim == "energy" and any(_contains_term(ident_l, x) for x in ("power", "grid")):
        return "electricity"
    if unit_dim == "transport_service" or contains_any(ident_l, ("ton-km", "ton kilometer", "kg kilometer", "kg-kilometer")):
        return "freight_transport"
    return ""


def _explicit_heat_or_steam_utility_identity(identity: Any) -> bool:
    ident_l = norm(identity)
    if not ident_l:
        return False
    if any(
        term in ident_l
        for term in (
            "heating utility",
            "heat utility",
            "process heat",
            "district heat",
            "thermal energy",
            "steam utility",
            "utility steam",
            "steam generation",
            "industrial heat",
            "boiler heat",
        )
    ):
        return True
    return bool(
        any(_contains_term(ident_l, term) for term in ("steam", "heat"))
        and any(term in ident_l for term in ("utility", "process", "industrial", "boiler", "thermal"))
    )


def _specific_identity_overrides_unknown_ontology(family: str, identity: Any) -> bool:
    """Allow concrete named materials to use identity-gated provider contracts.

    Unknown-review ontology is appropriate for vague rows such as "process
    materials"; it is too conservative for a row that directly names a single
    substance such as cobalt, titanium, kaolin, or quicklime. These rows should
    still be audited, but they should not be blocked solely because the broad
    ontology fallback was unknown.
    """
    family_l = norm(family)
    if family_l in {
        "generic_technosphere_input",
        "structural_non_input",
        "biosphere_emission",
        "source_alignment_avoided_product_credit",
        "aggregate_chemical_input",
        "aggregate_material_input",
        "aggregate_packaging_material_input",
        "aggregate_construction_material_input",
        "aggregate_agrochemical_input",
        "paper_chemical_auxiliary",
        "water_treatment_chemical_auxiliary",
        "converting_packaging_auxiliary",
    }:
        return False
    return bool(_required_identity_terms_for_family(family_l, identity))


def _explicit_fertilizer_identity(identity: Any) -> bool:
    ident_l = norm(identity)
    if not ident_l:
        return False
    return bool(
        contains_any(ident_l, ("fertilizer", "fertiliser", "potash", "npk", "diammonium phosphate", "di-ammonium phosphate", "monoammonium phosphate", "ammonium nitrate", "phosphate fertilizer", "phosphate fertiliser", "potassium chloride", "muriate of potash"))
        or any(_contains_term(ident_l, marker) for marker in ("dap", "map", "urea", "as n", "as p2o5", "as k2o", "p2o5", "k2o"))
    )


def _biosphere_pollutant_identity(identity: Any) -> bool:
    ident_l = norm(identity)
    if not ident_l:
        return False
    return contains_any(ident_l, (
        "nitrogen oxides",
        "nitrogen oxide",
        "nitrogen dioxide",
        "nox",
        "sulfur dioxide",
        "sulphur dioxide",
        "so2",
        "dinitrogen monoxide",
        "nitrous oxide",
        "particulate matter",
        "particulates",
        "pm2.5",
        "pm10",
    ))


def _source_alignment_hints_from_obj(obj: dict[str, Any] | None) -> dict[str, Any]:
    obj = obj if isinstance(obj, dict) else {}
    md = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
    hints = md.get("source_alignment_retrieval_hints") if isinstance(md.get("source_alignment_retrieval_hints"), dict) else {}
    return hints


def _source_alignment_generated_component(obj: dict[str, Any] | None) -> dict[str, Any]:
    obj = obj if isinstance(obj, dict) else {}
    md = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
    generated = md.get("source_alignment_component_recipe_generated")
    return generated if isinstance(generated, dict) else {}


def _is_source_alignment_component_record(
    record: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
) -> bool:
    for obj in (record, policy):
        obj = obj if isinstance(obj, dict) else {}
        if _source_alignment_generated_component(obj):
            return True
        if norm(obj.get("object_type")) == "source_alignment_component_recipe_exchange":
            return True
        rid = norm(obj.get("record_id") or obj.get("row_id") or obj.get("id"))
        if rid.startswith("source_component_"):
            return True
    return False


def _ontology_refined_legacy_family(record: dict[str, Any], policy: dict[str, Any], ontology: Any) -> str:
    if ontology is None:
        return ""
    secondary = norm(getattr(ontology, "secondary_family", ""))
    if not secondary:
        return ""
    legacy = SECONDARY_TO_LEGACY_FAMILY.get(secondary, "")
    if not legacy:
        return ""
    return legacy


def source_alignment_explicit_target_identity(
    record: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
) -> str:
    if _is_source_alignment_component_record(record, policy):
        query_identity = _source_alignment_component_query_identity(record, policy)
        if query_identity:
            return query_identity
    for obj in (policy, record):
        obj = obj if isinstance(obj, dict) else {}
        hints = _source_alignment_hints_from_obj(obj)
        generated = _source_alignment_generated_component(obj)
        semantic_contract = obj.get("semantic_contract")
        if not isinstance(semantic_contract, dict):
            md = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
            semantic_contract = md.get("semantic_contract") if isinstance(md.get("semantic_contract"), dict) else {}
        for value in [
            obj.get("target_reference_product"),
            hints.get("target_reference_product"),
            semantic_contract.get("target_reference_product"),
            generated.get("target_reference_product"),
        ]:
            s = str(value or "").strip()
            if s:
                return s
    return ""


def _source_alignment_component_query_identity(
    record: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
) -> str:
    for query in source_alignment_query_terms(record, policy):
        target = _strip_query_prefix(query)
        target = re.sub(r"\bproduction\b.*$", "", target, flags=re.I).strip(" ,;-")
        if target:
            return target
    return ""


def source_alignment_query_terms(
    record: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
) -> list[str]:
    out: list[Any] = []
    for obj in (policy, record):
        obj = obj if isinstance(obj, dict) else {}
        hints = _source_alignment_hints_from_obj(obj)
        generated = _source_alignment_generated_component(obj)
        component = generated.get("component") if isinstance(generated.get("component"), dict) else {}
        for key in ("query_names", "queries", "preferred_query", "provider_queries", "search_queries"):
            v = hints.get(key)
            if isinstance(v, list):
                out.extend(v)
            elif isinstance(v, str):
                out.append(v)
            cv = component.get(key)
            if isinstance(cv, list):
                out.extend(cv)
            elif isinstance(cv, str):
                out.append(cv)
        for key in ("preferred_query_terms", "preferred_reference_terms"):
            v = obj.get(key)
            if isinstance(v, list):
                out.extend(v)
            elif isinstance(v, str):
                out.append(v)
    return _dedupe_preserve_order([str(x) for x in out if str(x or "").strip()])


def candidate_text(candidate: dict[str, Any] | None) -> str:
    if not isinstance(candidate, dict):
        return ""
    parts = []
    for key in [
        "candidate_name", "activity_name", "name", "provider_name", "canonical_provider_name",
        "reference_product_name", "reference_product", "provider_reference_product",
        "reference_unit", "unit", "provider_unit", "location", "provider_location",
        "mapping_quality", "proxy_family", "semantic_class",
    ]:
        v = candidate.get(key)
        if v is not None:
            parts.append(str(v))
    fp = candidate.get("final_selected_provider")
    if isinstance(fp, dict):
        parts.append(candidate_text(fp))
    sc = candidate.get("selected_candidate")
    if isinstance(sc, dict):
        parts.append(candidate_text(sc))
    cp = candidate.get("canonical_provider")
    if isinstance(cp, dict):
        parts.append(candidate_text(cp))
    return " | ".join(parts)


def _candidate_unit_dimension(candidate: dict[str, Any] | None) -> tuple[str, str]:
    if not isinstance(candidate, dict):
        return "", "unknown"
    for key in (
        "reference_unit",
        "unit",
        "provider_unit",
        "canonical_provider_unit",
    ):
        value = candidate.get(key)
        if value not in (None, "", [], {}):
            unit = str(value)
            return unit, _unit_dimension(unit)
    return "", "unknown"


def _provider_unit_bridge_allowed(
    *,
    family: str,
    contract: dict[str, Any],
    candidate_unit_dimension: str,
    allowed_unit_dimensions: set[str],
    candidate: dict[str, Any],
) -> str:
    family_l = norm(family)
    if not candidate_unit_dimension or candidate_unit_dimension == "unknown":
        return ""
    if candidate_unit_dimension in allowed_unit_dimensions:
        return ""
    reference = norm(candidate.get("reference_product_name") or candidate.get("reference_product") or "")
    activity = norm(candidate.get("activity_name") or candidate.get("name") or candidate.get("candidate_name") or "")
    text = f"{activity} {reference}"
    if family_l == "water_supply":
        if allowed_unit_dimensions & {"volume", "mass"} and candidate_unit_dimension in {"volume", "mass"}:
            if "water" in text:
                return "provider_unit_bridge:water_mass_volume_density_assumption"
    if family_l in {"fuel_supply", "fuel_or_energy_carrier_input", "industrial_gas"}:
        if allowed_unit_dimensions & {"mass", "energy", "volume"} and candidate_unit_dimension in {"mass", "energy", "volume"}:
            if any(term in text for term in ("natural gas", "diesel", "fuel oil", "gas", "methane", "propane", "lpg")):
                return "provider_unit_bridge:fuel_mass_volume_energy_review_required"
    return ""


FAMILY_TERMS: dict[str, dict[str, tuple[str, ...]]] = {
    "fertilizer_or_nutrient": {
        "identity": (
            "fertilizer", "fertiliser", "nutrient", "nitrogen", "phosphorus", "potassium",
            "ammonia", "ammonium", "nitrate", "phosphate", "diammonium phosphate",
            "di-ammonium phosphate", "monoammonium phosphate", "ammonium phosphate",
            "dap", "map", "urea", "potash", "p2o5", "k2o", "as n", "as p2o5", "as k2o",
            "np fertilizer", "np fertiliser", "n-p fertilizer", "n-p fertiliser", "npk",
            "potassium chloride", "kcl", "muriate of potash", "potassium sulphate", "potassium sulfate",
        ),
        "provider": (
            "fertilizer", "fertiliser", "inorganic fertiliser", "inorganic fertilizer",
            "nitrogen fertiliser", "nitrogen fertilizer", "phosphorus fertiliser", "phosphorus fertilizer",
            "potassium fertiliser", "potassium fertilizer", "ammonia", "ammonium", "nitrate",
            "phosphate", "urea", "potash", "p2o5", "k2o", "as n", "as p2o5", "as k2o",
        ),
        "forbidden": (
            "pesticide", "herbicide", "fungicide", "insecticide", "agrochemical",
            "plant protection", "crop protection", "weed control", "pest control",
            "transport", "electricity", "natural gas", "diesel", "hydrogen", "solvent", "hexane",
        ),
    },
    "agrochemical_or_pesticide": {
        "identity": (
            "herbicide", "pesticide", "insecticide", "fungicide", "agrochemical",
            "plant protection", "crop protection", "weed control", "weed killer", "pest control",
            "disease control", "foliar spray", "field application chemical",
        ),
        "provider": (
            "pesticide", "herbicide", "fungicide", "insecticide", "agrochemical",
            "plant protection", "crop protection",
        ),
        "forbidden": (
            "fertilizer", "fertiliser", "nitrogen fertiliser", "phosphorus fertiliser",
            "potassium fertiliser", "urea", "ammonium phosphate", "diammonium phosphate",
            "dap", "p2o5", "k2o", "transport", "electricity", "natural gas",
        ),
    },
    "electricity": {
        "identity": ("electricity", "power"),
        "provider": ("electricity", "market group for electricity", "market for electricity"),
        "forbidden": (
            "fertilizer", "fertiliser", "pesticide", "transport, freight", "natural gas", "diesel",
            "treatment of", "waste treatment", "wastewater", "waste water", "sewage", "sludge",
            "landfill", "incineration",
        ),
    },
    "fuel_or_energy_carrier_input": {
        "identity": (
            "natural gas", "diesel", "gasoline", "hydrogen", "propane", "lpg",
            "coal", "hard coal", "anthracite", "coke", "coke breeze", "coke oven gas",
            "charcoal", "petroleum coke", "residual oil", "residual fuel oil",
            "heavy fuel oil", "light fuel oil", "fuel oil", "steam", "heat", "fuel",
        ),
        "provider": (
            "natural gas", "diesel", "gasoline", "hydrogen", "propane",
            "coal", "hard coal", "anthracite", "coke", "coke breeze", "coke oven gas",
            "charcoal", "petroleum coke", "residual oil", "heavy fuel oil",
            "light fuel oil", "fuel oil", "waste oil", "used oil", "fuel", "steam", "heat", "biomass", "wood chips",
        ),
        "forbidden": (
            "fertilizer", "fertiliser", "pesticide", "herbicide", "fungicide", "insecticide",
            "transport, freight", "passenger car", "vehicle production",
        ),
    },
    "heat_or_steam_utility": {
        "identity": ("heat", "steam", "thermal energy", "process heat", "district heat"),
        "provider": ("heat", "steam", "heat production", "steam production", "market for heat", "market for steam"),
        "forbidden": (
            "fertilizer", "fertiliser", "pesticide", "herbicide", "fungicide", "insecticide",
            "transport, freight", "passenger car", "vehicle production", "electricity",
        ),
    },
    "industrial_gas": {
        "identity": ("hydrogen", "nitrogen", "oxygen", "argon", "air", "industrial gas"),
        "provider": ("hydrogen", "nitrogen", "oxygen", "argon", "air", "industrial gas"),
        "forbidden": ("fertilizer", "fertiliser", "pesticide", "transport, freight", "waste treatment", "landfill"),
    },
    "carbon_dioxide_feedstock": {
        "identity": ("carbon dioxide", "co2"),
        "provider": ("carbon dioxide", "co2", "market for carbon dioxide", "carbon dioxide production"),
        "forbidden": (
            "emission", "emissions", "biosphere", "to air", "to water", "to soil",
            "sequestration", "storage", "transport, freight", "pipeline transport",
        ),
    },
    "bulk_mineral_feedstock": {
        "identity": (
            "sandstone", "sand", "gravel", "stone", "crushed stone", "limestone",
            "dolomite", "gypsum", "clay", "shale", "marl", "chalk", "basalt",
            "trap rock", "diabase", "gabbro", "granite", "kaolin", "aggregate",
        ),
        "provider": (
            "sandstone", "sand", "gravel", "stone", "crushed stone", "limestone",
            "dolomite", "gypsum", "clay", "kaolin", "basalt", "trap rock", "diabase",
            "gabbro", "quarry", "pit operation", "aggregate",
        ),
        "forbidden": (
            "fertilizer", "fertiliser", "pesticide", "transport, freight",
            "electricity", "waste", "slag", "residue", "treatment of", "ash",
            "bottom ash", "fly ash", "refractory", "steel", "aluminium",
            "aluminum", "copper", "antimony",
        ),
    },
    "process_reagent_or_catalyst": {
        "identity": (
            "catalyst", "reagent", "enzyme", "enzymes", "amylase",
            "alpha-amylase", "alpha amylase", "glucoamylase", "gluco amylase",
            "methoxide", "methylate", "activated carbon",
        ),
        "provider": (
            "catalyst", "reagent", "enzyme", "amylase", "alpha-amylase",
            "glucoamylase", "methoxide", "methylate", "activated carbon",
        ),
        "forbidden": ("fertilizer", "fertiliser", "pesticide", "transport, freight"),
    },
    "metal_or_metal_catalyst": {
        "identity": (
            "iron ore", "iron ores", "iron ore concentrate", "iron pellet", "bauxite",
            "alumina", "limestone", "dolomite", "gypsum", "clay", "sand", "gravel",
            "cobalt", "titanium", "chromium", "nickel", "platinum", "palladium",
            "antimony", "silicon", "silicon metal", "ferrosilicon", "ferroalloy",
            "ferromanganese", "ferrochromium", "ferronickel", "ferroniobium", "alloy", "alloys", "metal",
            "mineral", "ore", "catalyst",
        ),
        "provider": (
            "iron ore", "iron ore concentrate", "iron pellet", "bauxite", "alumina",
            "limestone", "dolomite", "gypsum", "clay", "sand", "gravel",
            "cobalt", "titanium", "chromium", "nickel", "platinum", "palladium",
            "antimony", "silicon", "ferrosilicon", "ferromanganese", "ferrochromium",
            "ferronickel", "ferroniobium", "ferroalloy", "alloy", "metal", "mineral", "ore",
            "catalyst",
        ),
        "forbidden": ("fertilizer", "fertiliser", "pesticide", "transport, freight", "electricity", "waste", "slag", "residue", "treatment of", "ash", "bottom ash", "fly ash", "refractory"),
    },
    "carbon_graphite_electrode": {
        "identity": ("graphite electrode", "carbon electrode", "electric arc furnace electrode", "eaf electrode", "electrode"),
        "provider": ("graphite", "carbon electrode", "graphite electrode", "petroleum coke", "carbon black"),
        "forbidden": (
            "battery", "lithium", "lithium-ion", "lithium ion", "lic6",
            "negative electrode", "positive electrode", "fertilizer", "fertiliser",
        ),
    },
    "infrastructure_or_capital_equipment": {
        "identity": ("tank", "drum", "boiler", "furnace", "transformer", "generator", "storage tank", "equipment", "infrastructure"),
        "provider": ("tank", "drum", "boiler", "furnace", "transformer", "generator", "storage tank", "equipment", "infrastructure", "steel"),
        "forbidden": ("fertilizer", "fertiliser", "pesticide", "transport, freight", "electricity"),
    },
    "water_supply": {
        "identity": ("water", "cooling water", "process water", "boiler feedwater", "natural origin"),
        "provider": ("water", "tap water", "groundwater", "surface water", "process water", "market for water"),
        "forbidden": (
            "fertilizer", "fertiliser", "pesticide", "electricity", "transport, freight", "natural gas", "diesel",
            "acid", "hydroxide", "sludge", "wwt", "wastewater", "waste water", "sewage", "ammonium", "phosphate",
        ),
    },
    "circulating_cooling_water": {
        "identity": ("circulating cooling water", "recirculating cooling water", "recycled cooling water"),
        "provider": ("circulating cooling water", "recirculating cooling water", "recycled cooling water"),
        "forbidden": (
            "tap water", "fresh water", "groundwater", "surface water", "wastewater",
            "waste water", "sewage",
        ),
    },
    "waste_treatment_or_disposal": {
        "identity": ("waste", "landfill", "incineration", "sanitary landfill", "waste treatment", "residue"),
        "provider": ("waste", "treatment", "landfill", "incineration", "sanitary landfill", "market for waste"),
        "forbidden": ("fertilizer", "fertiliser", "pesticide", "electricity", "transport, freight", "natural gas"),
    },
    "biomass_residue_feedstock": {
        "identity": ("forest residue", "forest residues", "wood residue", "wood residues", "biomass", "wood chips", "used cooking oil", "uco", "grain", "corn", "maize", "soybean", "sugarcane", "stover", "straw"),
        "provider": ("forest residue", "wood chips", "biomass", "wood residue", "used cooking oil", "grain", "corn", "maize", "soybean", "sugarcane"),
        "forbidden": ("facility", "preservation facility", "construction", "infrastructure", "electricity", "transport, freight"),
    },
    "catalyst_or_process_reagent": {
        "identity": ("methoxide", "methylate", "catalyst", "reagent"),
        "provider": ("methoxide", "methylate", "catalyst", "chemical"),
        "forbidden": ("fertilizer", "fertiliser", "pesticide", "electricity", "transport, freight"),
    },
    "lubricant_or_auxiliary_material": {
        "identity": ("lubricant", "lubricants", "lubricating oil", "auxiliary oil"),
        "provider": ("lubricant", "lubricants", "lubricating oil", "oil, mineral", "market for lubricating oil"),
        "forbidden": ("fertilizer", "fertiliser", "pesticide", "electricity", "transport, freight"),
    },
    "freight_transport": {
        "identity": ("transport", "freight", "lorry", "truck", "ton-km", "ton kilometer", "kg mile"),
        "provider": ("transport", "freight", "lorry", "truck", "ton-km", "ton kilometer"),
        "forbidden": ("fertilizer", "fertiliser", "pesticide", "electricity", "hydrogen"),
    },
    "solvent_or_organic_chemical": {
        "identity": ("hexane", "solvent", "ethanol", "methanol", "acetone", "toluene", "chemical", "diethanolamine", "ethanolamine", "alkanolamine", "monoethanolamine", "triethanolamine"),
        "provider": ("hexane", "solvent", "ethanol", "methanol", "acetone", "toluene", "diethanolamine", "ethanolamine", "alkanolamine", "monoethanolamine", "triethanolamine", "chemical", "market for"),
        "forbidden": ("fertilizer", "fertiliser", "pesticide", "herbicide", "fungicide", "insecticide", "transport, freight"),
    },
    "commodity_chemical": {
        "identity": ("acid", "hydroxide", "oxide", "carbonate", "chloride", "sulfate", "sulphate", "chemical", "fluoride salt", "cryolite", "aluminium fluoride", "aluminum fluoride", "sodium fluoride", "quicklime", "calcium oxide", "cao", "terephthalic acid", "isophthalic acid", "potassium hydroxide", "sodium hydroxide", "koh", "naoh", "ammonia"),
        "provider": ("acid", "hydroxide", "oxide", "carbonate", "chloride", "sulfate", "sulphate", "chemical", "cryolite", "aluminium fluoride", "aluminum fluoride", "sodium fluoride", "quicklime", "calcium oxide", "cao", "potassium hydroxide", "sodium hydroxide", "koh", "naoh", "ammonia", "market for"),
        "forbidden": ("pesticide", "herbicide", "transport, freight"),
    },
    "cementitious_material": {
        "identity": (
            "cement", "clinker", "slag", "fly ash", "pozzolan", "pozzolana",
            "limestone", "calcined clay", "refractory", "refractory material", "supplementary cementitious material",
            "supplementary cementitious materials", "scm", "mineral admixture",
        ),
        "provider": (
            "cement", "clinker", "slag", "fly ash", "pozzolan", "pozzolana",
            "limestone", "calcined clay", "refractory", "refractory material", "supplementary cementitious material",
            "supplementary cementitious materials", "scm", "market for",
        ),
        "forbidden": (
            "building construction", "road construction", "concrete mixing plant construction",
            "transport, freight", "glass cullet", "packaging glass", "waste treatment",
            "landfill", "incineration",
        ),
    },
    "bitumen_or_asphalt_material": {
        "identity": ("bitumen", "asphalt", "asphalt binder"),
        "provider": ("bitumen", "asphalt", "market for bitumen", "bitumen production"),
        "forbidden": (
            "transport, freight",
            "road construction",
            "treatment of",
            "waste",
            "emission",
            *BITUMEN_SPECIALTY_PRODUCT_TERMS,
        ),
    },
    "aggregate_chemical_input": {
        "identity": ("chemicals", "process chemicals", "auxiliary chemicals", "chemical inputs", "additives", "reagents", "catalysts", "consumables"),
        "provider": ("chemical", "chemical, organic", "chemical, inorganic", "market for chemical", "production", "additive", "reagent", "catalyst"),
        "forbidden": ("electricity", "natural gas", "transport, freight", "waste treatment", "landfill", "incineration", "sludge"),
    },
    "aggregate_material_input": {
        "identity": ("materials", "raw materials", "process materials", "auxiliary materials", "material inputs", "consumables"),
        "provider": ("material", "market for", "production", "chemical", "polymer", "metal", "mineral", "paper", "glass", "cement"),
        "forbidden": ("electricity", "natural gas", "transport, freight", "waste treatment", "landfill", "incineration", "emission"),
    },
    "aggregate_packaging_material_input": {
        "identity": ("packaging materials", "packaging inputs", "materials for converting", "converting materials"),
        "provider": ("packaging", "printing ink", "packaging film", "adhesive", "pallet", "plastic wrap", "strapping", "market for"),
        "forbidden": ("electricity", "natural gas", "transport, freight", "waste treatment", "waste plastic"),
    },
    "aggregate_construction_material_input": {
        "identity": ("construction materials", "building materials", "mineral aggregates"),
        "provider": ("construction material", "building material", "cement", "steel", "gravel", "sand", "concrete", "aggregate", "market for"),
        "forbidden": ("electricity", "natural gas", "transport, freight", "waste treatment", "landfill", "incineration"),
    },
    "pulp_or_paper_feedstock": {
        "identity": ("pulp", "kraft pulp", "sulfate pulp", "sulphate pulp", "mechanical pulp", "deinking pulp", "paper pulp"),
        "provider": ("pulp", "sulfate pulp", "sulphate pulp", "chemi-thermomechanical pulp", "thermo-mechanical pulp", "paper"),
        "forbidden": ("electricity", "natural gas", "hard coal", "fertiliser", "fertilizer", "land tenure", "land use change", "transport, freight"),
    },
    "paper_chemical_auxiliary": {
        "identity": ("paper production", "paper chemicals", "sizing agent", "retention aid", "rosin size", "deinking emulsion", "optical brighteners"),
        "provider": ("paper production", "sizing agent", "retention aid", "rosin size", "deinking emulsion", "optical brighteners", "pitch despergents"),
        "forbidden": ("electricity", "natural gas", "hard coal", "fertiliser", "fertilizer", "land tenure", "land use change", "transport, freight"),
    },
    "water_treatment_chemical_auxiliary": {
        "identity": ("water treatment", "wastewater treatment", "ion-exchanger", "aluminium sulfate", "polyaluminium chloride", "sodium hypochlorite", "neutralising agent", "chemical, inorganic"),
        "provider": ("water treatment", "ion-exchanger", "aluminium sulfate", "polyaluminium chloride", "sodium hypochlorite", "neutralising agent", "chemical, inorganic"),
        "forbidden": (
            "tap water production", "water production", "residue from mechanical treatment", "mechanical treatment",
            "surface treatment", "sludge", "sewage", "wastewater", "waste water", "landfill", "incineration",
            "electricity", "natural gas", "hard coal", "fertiliser", "fertilizer", "land tenure", "transport, freight"),
    },
    "converting_packaging_auxiliary": {
        "identity": ("ink", "plastic wrap", "strapping", "glue", "pallet", "packaging film", "printing ink", "adhesive"),
        "provider": ("printing ink", "packaging film", "adhesive", "polyurethane adhesive", "pallet", "extrusion, plastic film"),
        "forbidden": ("electricity", "natural gas", "hard coal", "fertiliser", "fertilizer", "land tenure", "land use change", "waste plastic"),
    },
    "agricultural_liming_or_caco3": {
        "identity": ("lime", "limestone", "calcium carbonate", "caco3", "soil ph", "liming"),
        "provider": ("soil ph raising", "calcium carbonate", "lime", "limestone", "caco3"),
        "forbidden": ("pesticide", "fertiliser", "fertilizer", "electricity", "transport"),
    },
    "aggregate_agrochemical_input": {
        "identity": ("pesticides", "agrochemicals", "plant protection products", "crop protection chemicals"),
        "provider": ("pesticide", "herbicide", "fungicide", "insecticide", "plant protection", "crop protection", "agrochemical"),
        "forbidden": ("fertilizer", "fertiliser", "urea", "ammonium phosphate", "electricity", "transport, freight"),
    },
    "bio_process_input_or_biocatalyst": {
        "identity": ("enzyme", "amylase", "biocatalyst", "yeast", "microorganism", "culture"),
        "provider": ("enzyme", "enzymes", "enzyme production", "market for enzymes", "yeast", "fodder yeast", "microorganism", "biocatalyst", "culture"),
        "forbidden": ("electricity", "transport", "pesticide", "fertilizer", "fertiliser"),
    },
    "biosphere_emission": {
        "identity": ("emission", "n2o", "co2", "ch4", "carbon dioxide", "nitrous oxide", "methane"),
        "provider": ("biosphere", "emission", "air", "soil", "water", "carbon dioxide", "nitrous oxide", "methane"),
        "forbidden": ("market for", "production", "fertilizer", "pesticide"),
    },
    "structural_non_input": {
        "identity": ("product", "co-product", "coproduct", "output", "foreground connector"),
        "provider": (),
        "forbidden": (),
    },
    "source_alignment_avoided_product_credit": {
        "identity": ("source alignment credit", "avoided product credit", "generated credit exchange"),
        "provider": ("market for", "market group for", "production"),
        "forbidden": (),
    },
    "generic_technosphere_input": {
        "identity": (),
        "provider": ("market for", "market group for", "production"),
        "forbidden": (),
    },
}


SEMANTIC_CLASS_TO_FAMILY = {
    "fertilizer_or_nutrient": "fertilizer_or_nutrient",
    "agrochemical_or_pesticide": "agrochemical_or_pesticide",
    "electricity": "electricity",
    "energy_carrier": "fuel_or_energy_carrier_input",
    "fuel_or_energy_carrier_input": "fuel_or_energy_carrier_input",
    "transport_fuel_inventory": "fuel_or_energy_carrier_input",
    "transport_context_material_or_fuel_inventory": "fuel_or_energy_carrier_input",
    "industrial_gas": "industrial_gas",
    "carbon_dioxide_feedstock": "carbon_dioxide_feedstock",
    "metal_or_metal_catalyst": "metal_or_metal_catalyst",
    "bulk_mineral_feedstock": "bulk_mineral_feedstock",
    "infrastructure_or_capital_equipment": "infrastructure_or_capital_equipment",
    "freight_transport": "freight_transport",
    "freight_transport_service": "freight_transport",
    "process_water_or_cooling_water": "water_supply",
    "water_supply": "water_supply",
    "circulating_cooling_water": "circulating_cooling_water",
    "waste_treatment_or_disposal": "waste_treatment_or_disposal",
    "biomass_residue_feedstock": "biomass_residue_feedstock",
    "catalyst_or_process_reagent": "catalyst_or_process_reagent",
    "lubricant_or_auxiliary_material": "lubricant_or_auxiliary_material",
    "quicklime_or_calcium_oxide": "commodity_chemical",
    "agricultural_liming_or_caco3": "agricultural_liming_or_caco3",
    "commodity_chemical": "commodity_chemical",
    "solvent_or_organic_chemical": "solvent_or_organic_chemical",
    "energy_input": "fuel_or_energy_carrier_input",
    "heat_or_steam_utility": "heat_or_steam_utility",
    "cementitious_material": "cementitious_material",
    "bitumen_or_asphalt_material": "bitumen_or_asphalt_material",
    "carbon_graphite_electrode": "carbon_graphite_electrode",
    "steelmaking_ferroalloy_input": "metal_or_metal_catalyst",
    "aggregate_chemical_input": "aggregate_chemical_input",
    "aggregate_material_input": "aggregate_material_input",
    "aggregate_packaging_material_input": "aggregate_packaging_material_input",
    "aggregate_construction_material_input": "aggregate_construction_material_input",
    "aggregate_agrochemical_input": "aggregate_agrochemical_input",
    "pulp_or_paper_feedstock": "pulp_or_paper_feedstock",
    "paper_chemical_auxiliary": "paper_chemical_auxiliary",
    "water_treatment_chemical_auxiliary": "water_treatment_chemical_auxiliary",
    "converting_packaging_auxiliary": "converting_packaging_auxiliary",
    "industrial_enzyme": "bio_process_input_or_biocatalyst",
    "biological_process_input": "bio_process_input_or_biocatalyst",
    "biosphere_emission": "biosphere_emission",
    "target_product_output": "structural_non_input",
    "co_product_output": "structural_non_input",
    "foreground_connector_or_normalization_relation": "structural_non_input",
    "water_consumption_indicator": "structural_non_input",
    "resource_consumption_indicator": "structural_non_input",
}


def infer_flow_family(record: dict[str, Any] | None = None, policy: dict[str, Any] | None = None) -> str:
    """Infer a provider-family contract family without using record IDs.

    Full-model v2 principle: *flow identity wins over inherited semantic_class*.
    Semantic policy is useful, but it can be polluted by broad stage/context terms
    such as "nutrient recovery".  Therefore high-confidence identities such as
    Hexane, Natural gas, DAP, electricity, freight, etc. are recognized from the
    flow name first.  Only when flow identity is ambiguous do we fall back to the
    upstream semantic class.
    """
    policy = policy if isinstance(policy, dict) else {}
    record = record if isinstance(record, dict) else {}

    if _is_source_alignment_component_record(record, policy):
        explicit_cls = norm(policy.get("semantic_class") or record.get("semantic_class") or "")
        if explicit_cls in SEMANTIC_CLASS_TO_FAMILY:
            return SEMANTIC_CLASS_TO_FAMILY[explicit_cls]

    # Use flow identity, not broad process context, for high-impact category identity.
    ident = flow_identity(record, policy)
    ident_l = norm(ident)
    if _is_source_alignment_credit_record(record, policy):
        return "source_alignment_avoided_product_credit"
    strong_family = _strong_flow_identity_family(record, policy, ident)
    if strong_family:
        return strong_family

    # Strong non-fertilizer identities are checked before inherited semantic_class,
    # so a wrongly broad fertilizer semantic class cannot capture solvents/fuels.
    if _biosphere_pollutant_identity(ident_l):
        return "biosphere_emission"
    if _explicit_fertilizer_identity(ident_l):
        return "fertilizer_or_nutrient"
    if contains_any(ident_l, FAMILY_TERMS["agrochemical_or_pesticide"]["identity"]):
        return "agrochemical_or_pesticide"
    if _looks_like_wastewater_service_identity(ident_l):
        return "waste_treatment_or_disposal"
    if contains_any(ident_l, ("landfill gas", "landfill methane")):
        return "fuel_or_energy_carrier_input"
    if contains_any(ident_l, ("electricity", "power")):
        return "electricity"
    if (
        ident_l in {"water", "water | water", "water | kg", "water | kilogram"}
        or contains_any(ident_l, ("fresh water", "freshwater", "tap water", "deionized water", "deionised water", "demineralized water", "demineralised water", "cooling water", "process water", "washing water", "wash water", "boiler feedwater", "water withdrawal", "water use", "water loss", "water, cooling", "water, hp steam", "water, natural origin"))
    ) and not _looks_like_wastewater_service_identity(ident_l):
        return "water_supply"
    if _explicit_heat_or_steam_utility_identity(ident_l):
        return "heat_or_steam_utility"
    if _fuel_identity_allowed(ident_l) and _fuel_phrase_identity(ident_l):
        return "fuel_or_energy_carrier_input"
    if contains_any(ident_l, ("collection tank", "storage tank", "collection drum", "oil boiler", "industrial furnace", "transformer", "generator")):
        return "infrastructure_or_capital_equipment"
    if contains_any(ident_l, ("landfill", "incineration", "waste treatment", "sanitary landfill", "distillation residue", "solid waste")):
        return "waste_treatment_or_disposal"
    if (
        contains_any(ident_l, ("forest residue", "forest residues", "wood residue", "wood residues", "wood chips", "used cooking oil"))
        or any(_contains_term(ident_l, term) for term in ("uco", "grain", "corn", "maize", "soybean", "sugarcane", "stover", "straw"))
    ):
        return "biomass_residue_feedstock"
    if contains_any(ident_l, ("quicklime", "calcium oxide", "cao")):
        return "commodity_chemical"
    if contains_any(ident_l, ("calcium carbonate", "caco3")) and not contains_any(
        ident_l,
        ("soil", "liming", "ph raising", "agricultur", "farm", "fertilizer", "fertiliser"),
    ):
        return "commodity_chemical"
    if contains_any(ident_l, ("aluminum oxide", "aluminium oxide", "alumina")):
        return "metal_or_metal_catalyst"
    if contains_any(ident_l, ("kaolin", "sandstone", "sand", "gravel", "crushed stone", "stone", "limestone", "dolomite", "gypsum", "clay", "shale", "marl", "chalk", "basalt", "trap rock", "diabase", "gabbro", "granite", "aggregate")):
        return "bulk_mineral_feedstock"
    if contains_any(ident_l, ("cobalt", "titanium", "chromium", "nickel", "platinum", "palladium", "iridium", "rhodium", "ruthenium", "antimony", "silicon metal", "ferrosilicon")) or ("silicon" in tokens(ident_l) and "dioxide" not in tokens(ident_l)):
        return "metal_or_metal_catalyst"
    if contains_any(ident_l, ("silica gel", "sio2", "silicon dioxide")):
        return "commodity_chemical"
    if contains_any(ident_l, ("potassium hydroxide", "sodium hydroxide", "koh", "naoh")):
        return "commodity_chemical"
    if contains_any(ident_l, ("fluoride salt", "fluoride salts", "cryolite")):
        return "commodity_chemical"
    if contains_any(ident_l, ("pulp", "kraft pulp", "nbkp", "lbkp", "bctmp", "deinking pulp", "chemi-thermomechanical pulp", "thermomechanical pulp")):
        return "pulp_or_paper_feedstock"
    if contains_any(ident_l, ("chemicals, paper production", "chemicals paper production", "paper chemicals")):
        return "paper_chemical_auxiliary"
    if contains_any(ident_l, ("chemicals for water treatment", "water treatment chemicals", "chemicals water treatment")):
        return "water_treatment_chemical_auxiliary"
    if contains_any(ident_l, (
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
    )):
        return "aggregate_chemical_input"
    if contains_any(ident_l, ("materials for converting", "plastic wrap", "strapping", "glue", "pallet", "printing ink", "packaging film")):
        return "converting_packaging_auxiliary"
    if contains_any(ident_l, ("diethanolamine", "ethanolamine", "alkanolamine", "monoethanolamine", "triethanolamine")):
        return "solvent_or_organic_chemical"
    if contains_any(ident_l, ("methoxide", "methylate", "catalyst", "reagent")):
        return "catalyst_or_process_reagent"
    if contains_any(ident_l, ("hexane", "solvent", "ethanol", "methanol", "acetone", "toluene")):
        return "solvent_or_organic_chemical"
    if contains_any(ident_l, ("lubricant", "lubricants", "lubricating oil")):
        return "lubricant_or_auxiliary_material"
    if _fuel_identity_allowed(ident_l) and _fuel_phrase_identity(ident_l):
        return "fuel_or_energy_carrier_input"
    if contains_any(ident_l, ("transport", "freight", "lorry", "truck", "kg mile", "ton-km")):
        return "freight_transport"
    if contains_any(ident_l, ("hydrogen", "nitrogen", "oxygen", "argon", "industrial gas")):
        return "industrial_gas"
    if contains_any(ident_l, ("carbon dioxide", "co2")) and not contains_any(
        ident_l,
        ("emission", "emissions", "biosphere", "to air", "to water", "to soil"),
    ):
        return "carbon_dioxide_feedstock"
    if contains_any(ident_l, ("lime", "limestone", "calcium carbonate", "caco3", "soil ph")):
        return "agricultural_liming_or_caco3"
    if contains_any(ident_l, (
        "slag and fly ash",
        "slag fly ash",
        "supplementary cementitious material",
        "supplementary cementitious materials",
        "mineral admixture",
        "low clinker cement",
        "calcined clay cement",
    )):
        return "cementitious_material"
    if contains_any(ident_l, ("enzyme", "amylase", "biocatalyst", "yeast", "microorganism", "culture")):
        return "bio_process_input_or_biocatalyst"
    if contains_any(ident_l, ("emission", "n2o", "co2", "ch4", "carbon dioxide", "nitrous oxide", "methane")):
        return "biosphere_emission"

    # Nutrient identities are still protected, but only when the flow identity
    # itself contains nutrient/fertilizer chemistry.
    if contains_any(ident_l, ("terephthalic acid", "purified terephthalic acid", "isophthalic acid", "ethylene glycol", "monoethylene glycol", "paraxylene", "propylene", "ethylene")) or ident_l in {"pta", "meg", "px"}:
        return "commodity_chemical"
    if contains_any(ident_l, ("acid", "hydroxide", "oxide", "carbonate", "chloride", "sulfate", "sulphate")):
        return "commodity_chemical"

    ontology_legacy_family = _legacy_family_from_ontology(record, policy)
    if ontology_legacy_family:
        return ontology_legacy_family

    explicit = norm(policy.get("flow_family") or policy.get("proxy_family") or record.get("flow_family") or "")
    if explicit in FAMILY_TERMS:
        return explicit
    cls = norm(policy.get("semantic_class") or record.get("semantic_class") or "")
    if cls in SEMANTIC_CLASS_TO_FAMILY:
        return SEMANTIC_CLASS_TO_FAMILY[cls]
    return "generic_technosphere_input"


def build_provider_family_contract(record: dict[str, Any] | None = None, policy: dict[str, Any] | None = None) -> dict[str, Any]:
    family = infer_flow_family(record, policy)
    ontology = _ontology_for_contract(record, policy)
    refined_family = _ontology_refined_legacy_family(
        record if isinstance(record, dict) else {},
        policy if isinstance(policy, dict) else {},
        ontology,
    )
    if family in {"bio_process_input_or_biocatalyst", "heat_or_steam_utility"}:
        refined_family = ""
    if refined_family and refined_family not in {
        "generic_technosphere_input",
        "structural_non_input",
        "source_alignment_avoided_product_credit",
        "biosphere_emission",
    }:
        family = refined_family
    terms = FAMILY_TERMS.get(family, FAMILY_TERMS["generic_technosphere_input"])
    ontology_allowed = list(getattr(ontology, "allowed_terms", ()) or ())
    ontology_forbidden = list(getattr(ontology, "forbidden_terms", ()) or ())
    aggregate_flow = bool(getattr(ontology, "aggregate_flow", False)) if ontology is not None else False
    family_overrides_unknown_ontology = (
        ontology is not None
        and ontology.route_type == ROUTE_UNKNOWN_REVIEW
        and (
            family == "bio_process_input_or_biocatalyst"
            or _specific_identity_overrides_unknown_ontology(family, flow_identity(record, policy))
        )
    )
    route_type = (
        ROUTE_TECHNOSPHERE_PROVIDER
        if family_overrides_unknown_ontology
        else ontology.route_type if ontology is not None else None
    )
    primary_family = (
        "biological_process_input"
        if family == "bio_process_input_or_biocatalyst"
        else "material"
        if family_overrides_unknown_ontology
        else ontology.primary_family
        if ontology is not None
        else None
    )
    secondary_family = (
        family
        if family_overrides_unknown_ontology
        else ontology.secondary_family if ontology is not None else None
    )
    direct_allowed = (
        True
        if family_overrides_unknown_ontology or ontology is None
        else bool(ontology.direct_allowed) and not aggregate_flow
    )
    is_source_credit = family == "source_alignment_avoided_product_credit"
    strict = family not in {"generic_technosphere_input", "structural_non_input"} or (
        route_type == ROUTE_UNKNOWN_REVIEW
    )
    allowed_terms = _dedupe_preserve_order(list(terms.get("provider") or ()) + ontology_allowed)
    forbidden_terms = _dedupe_preserve_order(list(terms.get("forbidden") or ()) + ontology_forbidden)
    gap = unknown_gap_audit(record if isinstance(record, dict) else {}, policy if isinstance(policy, dict) else {})
    aggregate_gap = aggregate_flow_audit(record if isinstance(record, dict) else {}, policy if isinstance(policy, dict) else {})
    contract = {
        "contract_version": "provider_family_contract_v2_full_model",
        "flow_family": family,
        "primary_family": primary_family,
        "secondary_family": secondary_family,
        "route_type": route_type,
        "canonical_targets": [] if family_overrides_unknown_ontology else list(ontology.canonical_targets) if ontology is not None else [],
        "retrieval_queries": [] if family_overrides_unknown_ontology else list(ontology.retrieval_queries) if ontology is not None else [],
        "unit_dimensions": list(ontology.unit_dimensions) if ontology is not None else [],
        "direct_allowed": direct_allowed,
        "proxy_policy": "proxy_review" if family_overrides_unknown_ontology else ontology.proxy_policy if ontology is not None else None,
        "unknown_fallback": False if family_overrides_unknown_ontology else bool(getattr(ontology, "unknown_fallback", False)) if ontology is not None else False,
        "aggregate_flow": aggregate_flow,
        "aggregate_proxy_policy": getattr(ontology, "aggregate_proxy_policy", "") if ontology is not None else "",
        "exact_aggregate_provider_terms": list(getattr(ontology, "exact_aggregate_provider_terms", ()) or ()) if ontology is not None else [],
        "component_proxy_terms": list(getattr(ontology, "component_proxy_terms", ()) or ()) if ontology is not None else [],
        "central_proxy_strategy": getattr(ontology, "central_proxy_strategy", "") if ontology is not None else "",
        "sensitivity_proxy_candidates": list(getattr(ontology, "sensitivity_proxy_candidates", ()) or ()) if ontology is not None else [],
        "semantic_class": (policy or {}).get("semantic_class") if isinstance(policy, dict) else None,
        "flow_identity": flow_identity(record, policy),
        "required_identity_terms": _required_identity_terms_for_family(family, flow_identity(record, policy)),
        "allowed_provider_families": [family] if family not in {"generic_technosphere_input", "structural_non_input"} else [],
        "allowed_provider_family_terms": allowed_terms,
        "forbidden_provider_family_terms": forbidden_terms,
        "strict_family_compatibility": strict,
        "fallback_policy": (
            "non_direct_review_only"
            if not direct_allowed or route_type == ROUTE_UNKNOWN_REVIEW
            else "allowed_family_only"
            if strict
            else "generic_provider_allowed_with_identity_review"
        ),
        "on_no_valid_provider": (
            "unresolved_review_or_proxy_review"
            if not direct_allowed or route_type == ROUTE_UNKNOWN_REVIEW
            else "review_or_assumption_not_cross_family_proxy"
            if strict
            else "review_if_no_provider"
        ),
        "cross_family_proxy_allowed": False,
        "audit_required": True,
    }
    if is_source_credit:
        source_credit_profile = source_credit_profile_from_record_policy(record, policy)
        source_credit_dims = [
            str(x).strip()
            for x in (source_credit_profile.get("allowed_unit_dimensions") or [])
            if str(x).strip()
        ]
        contract.update({
            "route_type": ROUTE_SOURCE_CREDIT,
            "primary_family": "source_alignment",
            "secondary_family": "source_alignment_avoided_product_credit",
            "unit_dimensions": source_credit_dims or contract.get("unit_dimensions") or [],
            "direct_allowed": True,
            "proxy_policy": "source_alignment_generated_credit_provider_required",
            "strict_family_compatibility": False,
            "fallback_policy": "source_alignment_credit_provider_review",
            "on_no_valid_provider": "unresolved_review_no_credit_provider",
            "cross_family_proxy_allowed": False,
            "credit_exchange": True,
            "source_credit_identity_profile": source_credit_profile,
        })
    if gap is not None:
        contract["family_gap_audit"] = gap
        contract["required_human_check"] = True
    if aggregate_gap is not None:
        contract["aggregate_flow_audit"] = aggregate_gap
        contract["required_human_check"] = True
    identity_targets = _identity_specific_provider_targets(
        family,
        contract.get("flow_identity"),
        secondary_family,
    )
    if identity_targets:
        contract["canonical_targets"] = identity_targets
        contract["retrieval_queries"] = identity_targets
        contract["identity_specific_targets_applied"] = True
    explicit_source_queries = source_alignment_query_terms(record, policy)
    if explicit_source_queries and _is_source_alignment_component_record(record, policy):
        contract["canonical_targets"] = _dedupe_preserve_order(explicit_source_queries + list(contract.get("canonical_targets") or []))
        contract["retrieval_queries"] = _dedupe_preserve_order(explicit_source_queries + list(contract.get("retrieval_queries") or []))
        contract["source_alignment_component_queries_applied"] = True
    if family_overrides_unknown_ontology:
        contract["ontology_unknown_overridden_by_strong_identity_family"] = True
    if family == "electricity":
        route = explicit_electricity_generation_route(contract.get("flow_identity"), contract.get("flow_identity"))
        if route:
            route_queries = _electricity_generation_route_queries(route)
            contract["canonical_targets"] = route_queries
            contract["retrieval_queries"] = route_queries
            contract["electricity_generation_route"] = route
            contract["allow_generation_dataset"] = True
            contract["require_market_dataset"] = False
            contract["target_semantic_family"] = "electricity_generation_route_supply"
            contract["generation_route_specific_targets_applied"] = True
    if family == "water_supply" and not _water_identity_requests_treated_water(contract.get("flow_identity")):
        contract["forbidden_provider_family_terms"] = _dedupe_preserve_order(
            list(contract.get("forbidden_provider_family_terms") or [])
            + list(TREATED_WATER_PROVIDER_TERMS)
        )
    if family == "heat_or_steam_utility":
        contract["target_semantic_family"] = "heat_or_steam_utility_supply"
        heat_fuel = _heat_or_steam_fuel_constraint(contract.get("flow_identity"))
        if heat_fuel:
            contract["heat_or_steam_fuel_constraint"] = heat_fuel
            if heat_fuel == "hard coal":
                hard_coal_heat_targets = _dedupe_preserve_order([
                    "heat production, at hard coal industrial furnace",
                    "hard coal industrial furnace",
                    "heat production, hard coal",
                    "market for heat, district or industrial, other than natural gas",
                    "market for heat",
                    "heat production",
                ])
                contract["canonical_targets"] = hard_coal_heat_targets
                contract["retrieval_queries"] = hard_coal_heat_targets
                contract["forbidden_provider_family_terms"] = _dedupe_preserve_order(
                    list(contract.get("forbidden_provider_family_terms") or [])
                    + ["biomass", "wood chips", "waste wood", "electricity"]
                )
    return contract


def _dedupe_preserve_order(items: list[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = str(item or "").strip()
        if not s:
            continue
        key = norm(s)
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def _bio_process_query_targets(identity: Any) -> list[str]:
    ident = norm(identity)
    terms: list[str] = []
    if "glucoamylase" in ident or "gluco amylase" in ident:
        terms.extend(["glucoamylase", "gluco amylase", "amylase enzyme"])
    elif "alpha amylase" in ident or "alpha-amylase" in ident:
        terms.extend(["alpha amylase", "alpha-amylase", "amylase enzyme"])
    elif "amylase" in ident:
        terms.extend(["amylase enzyme", "amylase"])
    if "yeast" in ident:
        terms.extend(["market for fodder yeast", "fodder yeast", "yeast production", "yeast"])
    if any(token in ident for token in ("enzyme", "amylase", "biocatalyst")):
        terms.extend(["market for enzymes", "enzymes production", "enzyme production", "enzymes", "industrial enzyme"])
    if any(token in ident for token in ("microorganism", "culture", "fermentation")):
        terms.extend(["microorganism production", "fermentation culture", "culture"])
    if not terms:
        terms.extend(["market for enzymes", "enzymes production", "enzymes", "biocatalyst", "microorganism"])
    return _dedupe_preserve_order(terms)


def _identity_specific_provider_targets(
    family: str,
    identity: Any,
    secondary_family: Any = None,
) -> list[str]:
    """Narrow broad fuel-family retrieval targets when a flow has a concrete identity."""

    family_l = norm(family)
    secondary_l = norm(secondary_family)
    identity_l = norm(identity)
    if family_l == "bio_process_input_or_biocatalyst":
        return _bio_process_query_targets(identity_l)
    if family_l == "commodity_chemical" and (
        contains_any(identity_l, ("quicklime", "calcium oxide")) or "cao" in tokens(identity_l)
    ):
        return _dedupe_preserve_order([
            "market for quicklime, milled, loose",
            "market for quicklime, milled, packed",
            "market for quicklime",
            "quicklime production",
            "quicklime",
            "calcium oxide",
        ])
    if family_l == "commodity_chemical" and contains_any(identity_l, ("calcium carbonate", "caco3")):
        return _dedupe_preserve_order([
            "market for calcium carbonate, precipitated",
            "calcium carbonate production, precipitated",
            "calcium carbonate, precipitated",
            "calcium carbonate",
            "caco3",
        ])
    if family_l == "commodity_chemical" and contains_any(identity_l, ("sodium carbonate", "soda ash", "na2co3")):
        return _dedupe_preserve_order([
            "market for soda ash, dense",
            "market for soda ash, light",
            "market for soda ash",
            "soda production, solvay process",
            "modified Solvay process",
            "soda ash, dense",
            "soda ash",
            "sodium carbonate",
        ])
    if family_l == "water_supply":
        if _water_identity_requests_treated_water(identity_l):
            return _dedupe_preserve_order([
                "market for water, completely softened",
                "water, completely softened",
                "market for tap water",
                "tap water production",
                "tap water",
            ])
        return _dedupe_preserve_order([
            "market for tap water",
            "tap water production",
            "tap water",
            "market for water",
            "groundwater",
            "surface water",
            "process water",
        ])
    if family_l == "heat_or_steam_utility":
        if "natural gas" in identity_l:
            return _dedupe_preserve_order([
                "heat production, natural gas, at industrial furnace >100kW",
                "market for heat, district or industrial, natural gas",
                "heat, district or industrial, natural gas",
                "heat production, natural gas",
                "market for heat",
            ])
        if "steam" in identity_l:
            return _dedupe_preserve_order([
                "market for steam",
                "steam production",
                "heat production, natural gas, at industrial furnace",
                "market for heat",
            ])
        return _dedupe_preserve_order([
            "market for heat",
            "heat production, natural gas, at industrial furnace",
            "heat production",
            "market for steam",
            "steam production",
        ])
    if family_l == "bulk_mineral_feedstock":
        if "trap rock" in identity_l or "diabase" in identity_l or "gabbro" in identity_l:
            return _dedupe_preserve_order([
                "market for basalt",
                "basalt quarry operation",
                "basalt",
                "diabase",
                "gabbro",
                "trap rock",
            ])
        if "basalt" in identity_l:
            return _dedupe_preserve_order(["market for basalt", "basalt quarry operation", "basalt"])
        if "kaolin" in identity_l:
            return _dedupe_preserve_order(["market for kaolin", "kaolin production", "kaolin"])
        if "gypsum" in identity_l:
            return _dedupe_preserve_order(["market for gypsum", "gypsum quarry operation", "gypsum"])
        if "limestone" in identity_l:
            return _dedupe_preserve_order(["market for limestone, crushed", "limestone quarry operation", "market for limestone", "limestone"])
        if "dolomite" in identity_l:
            return _dedupe_preserve_order(["market for dolomite", "dolomite production", "dolomite"])
        if "clay" in identity_l or "shale" in identity_l:
            return _dedupe_preserve_order(["clay pit operation", "market for clay", "clay"])
        if "sandstone" in identity_l:
            return _dedupe_preserve_order(["market for sand", "sand production", "market for gravel, crushed", "stone, crushed"])
        if "gravel" in identity_l:
            return _dedupe_preserve_order(["market for gravel, crushed", "gravel production, crushed", "gravel, crushed"])
        if "sand" in identity_l and "silica" not in identity_l:
            return _dedupe_preserve_order(["market for sand", "sand production", "sand"])
        if "stone" in identity_l:
            return _dedupe_preserve_order(["market for stone, crushed", "stone, crushed", "gravel production, crushed"])
    if family_l == "metal_or_metal_catalyst":
        if "scrap" in identity_l and "aluminum" in tokens(identity_l):
            return _dedupe_preserve_order([
                "market for aluminium scrap, post-consumer, prepared for melting",
                "market for aluminium scrap, post-consumer",
                "market for scrap aluminium",
                "aluminium scrap, post-consumer, prepared for melting",
                "aluminium scrap",
                "aluminum scrap",
            ])
        if "scrap" in identity_l and ("steel" in tokens(identity_l) or "iron" in tokens(identity_l)):
            return _dedupe_preserve_order([
                "market for steel scrap",
                "market for iron scrap",
                "steel scrap",
                "iron scrap",
            ])
        if "iron corrective" in identity_l or ("iron" in identity_l and "corrective" in identity_l):
            return _dedupe_preserve_order([
                "market for iron ore, crude ore, 63% Fe",
                "market for iron ore concentrate",
                "iron ore, crude ore",
                "iron ore concentrate",
            ])
        if "iron ore" in identity_l or "iron ores" in identity_l:
            return _dedupe_preserve_order([
                "market for iron ore, crude ore, 63% Fe",
                "market for iron ore, crude ore, 46% Fe",
                "market for iron ore concentrate",
                "iron ore, crude ore",
                "iron ore concentrate",
            ])
        if "bauxite" in identity_l:
            return _dedupe_preserve_order(["market for bauxite", "bauxite mine operation", "bauxite"])
        if "alumina" in identity_l:
            return _dedupe_preserve_order(["market for alumina", "alumina production", "alumina"])
        if "ferrosilicon" in identity_l:
            return _dedupe_preserve_order(["market for ferrosilicon", "ferrosilicon", "ferrosilicon production"])
        if "iron catalyst" in identity_l or "fe catalyst" in identity_l:
            return _dedupe_preserve_order(["market for magnetite", "magnetite production", "magnetite"])
        if "iridium" in identity_l:
            return _dedupe_preserve_order(["market for iridium", "iridium production", "market for platinum", "platinum production", "market for palladium"])
        if "silicon metal" in identity_l or ("silicon" in tokens(identity_l) and "dioxide" not in tokens(identity_l)):
            return _dedupe_preserve_order([
                "market for silicon, metallurgical grade",
                "silicon production, metallurgical grade",
                "market for silicon",
                "silicon, metallurgical grade",
                "silicon",
            ])
        for metal in ["antimony", "cobalt", "titanium", "chromium", "nickel", "platinum", "palladium", "iridium", "rhodium", "ruthenium"]:
            if metal in identity_l:
                return _dedupe_preserve_order([f"market for {metal}", f"{metal} production", metal])
    if family_l != "fuel_or_energy_carrier_input":
        return []
    fuel_identity = _fuel_phrase_identity(identity_l)
    if fuel_identity == "landfill gas":
        return _dedupe_preserve_order([
            "market for biogas",
            "market for biomethane",
            "biogas",
            "biomethane",
            "landfill gas",
            "landfill methane",
            "methane from waste",
        ])
    if fuel_identity == "liquefied petroleum gas":
        return _dedupe_preserve_order([
            "market group for liquefied petroleum gas",
            "market for liquefied petroleum gas",
            "liquefied petroleum gas",
            "lpg",
            "market for propane",
            "propane",
        ])
    if fuel_identity == "coke oven gas":
        return _dedupe_preserve_order(["coke oven gas", "market for coke oven gas"])
    if fuel_identity == "coke breeze":
        return _dedupe_preserve_order(["coke breeze", "market for coke", "coke"])
    if fuel_identity == "rapeseed methyl ester":
        return _dedupe_preserve_order([
            "market for fatty acid methyl ester",
            "esterification of rape oil",
            "fatty acid methyl ester",
            "rapeseed methyl ester",
        ])
    if fuel_identity == "fatty acid methyl ester":
        return _dedupe_preserve_order([
            "market for fatty acid methyl ester",
            "fatty acid methyl ester",
            "esterification of rape oil",
        ])
    if fuel_identity == "biodiesel":
        return _dedupe_preserve_order([
            "market for fatty acid methyl ester",
            "fatty acid methyl ester",
            "esterification of vegetable oils and animal fats",
            "biodiesel",
        ])
    if fuel_identity == "waste oil":
        return _dedupe_preserve_order([
            "market for waste mineral oil",
            "waste mineral oil",
            "market for used mineral oil",
            "used mineral oil",
            "market for fuel oil",
            "heavy fuel oil",
        ])
    if fuel_identity == "gasoline":
        return _dedupe_preserve_order([
            "market for gasoline",
            "market for petrol, unleaded",
            "market for petrol, low-sulfur",
            "market for petrol",
            "petrol, unleaded",
            "petrol, low-sulfur",
            "gasoline",
        ])
    if fuel_identity == "heavy fuel oil":
        return _dedupe_preserve_order([
            "market for heavy fuel oil",
            "market for heavy fuel oil, low-sulfur",
            "heavy fuel oil production",
            "heavy fuel oil",
            "residual fuel oil",
            "residual oil",
        ])
    if fuel_identity == "light fuel oil":
        return _dedupe_preserve_order([
            "market for light fuel oil",
            "market group for light fuel oil",
            "light fuel oil production",
            "light fuel oil",
        ])
    if contains_any(identity_l, ("biomass energy", "bioenergy", "biomass heat")) or secondary_l == "heat_or_steam_utility":
        return _dedupe_preserve_order([
            "heat production, wood chips",
            "heat production, hardwood chips",
            "heat production, softwood chips",
            "heat production, biomass",
            "market for heat, from wood chips",
            "heat, from wood chips",
            "wood chips, burned in furnace",
            "biomass heat",
        ])
    if fuel_identity == "charcoal":
        return _dedupe_preserve_order(["market for charcoal", "charcoal production", "charcoal"])
    if fuel_identity == "natural gas":
        return _dedupe_preserve_order([
            "market for natural gas, high pressure",
            "market for natural gas, low pressure",
            "market for natural gas",
            "natural gas",
        ])
    return []


def _strip_query_prefix(term: str) -> str:
    t = norm(term)
    for prefix in ("market group for ", "market for ", "market ", "group for "):
        if t.startswith(prefix):
            return t[len(prefix):].strip()
    return t


def _significant_identity_terms(text: Any) -> list[str]:
    return [t for t in tokens(text) if len(t) >= 3 and t not in IDENTITY_IGNORE_TOKENS]


def _electricity_generation_route_queries(route: str) -> list[str]:
    route = norm(route)
    if not route:
        return []
    queries = [
        f"electricity production, {route}",
        f"{route} electricity",
        "electricity, low voltage",
    ]
    if route == "geothermal":
        queries.insert(0, "electricity production, deep geothermal")
    if route == "hydro":
        queries.insert(0, "electricity production, hydro")
    return _dedupe_preserve_order(queries)


def _required_identity_terms_for_family(family: str, identity: Any) -> list[str]:
    family = norm(family)
    ident = norm(identity)
    if family == "electricity":
        route = explicit_electricity_generation_route(ident, ident)
        if route:
            return ["electricity", route]
        return ["electricity"] if "electricity" in ident or "power" in ident else []
    if family == "water_supply":
        return ["water"] if "water" in ident else []
    if family == "circulating_cooling_water":
        return ["circulating", "cooling", "water"]
    if family == "lubricant_or_auxiliary_material":
        return ["lubricating oil"]
    if family == "fuel_or_energy_carrier_input":
        fuel_identity = _fuel_phrase_identity(ident)
        if fuel_identity == "landfill gas":
            return ["landfill gas"]
        if "biomass energy" in ident or "bioenergy" in ident or "biomass heat" in ident:
            return ["heat"]
        if fuel_identity:
            return [fuel_identity]
    if family == "heat_or_steam_utility":
        fuel = _heat_or_steam_fuel_constraint(ident)
        if "steam" in ident:
            return ["steam", fuel] if fuel else ["steam"]
        return ["heat", fuel] if fuel else ["heat"]
    if family == "bulk_mineral_feedstock":
        for term in ["sandstone", "crushed stone", "limestone", "dolomite", "gypsum", "kaolin", "clay", "gravel", "sand", "trap rock", "diabase", "gabbro", "stone", "shale", "marl", "chalk", "basalt", "granite", "aggregate"]:
            if term in ident:
                if term == "sandstone":
                    return ["sand"]
                if term == "crushed stone":
                    return ["stone"]
                return [term]
    if family == "metal_or_metal_catalyst":
        ident_tokens = tokens(ident)
        if "scrap" in ident_tokens and "aluminum" in ident_tokens:
            return ["aluminum", "scrap"]
        if "scrap" in ident_tokens and ("steel" in ident_tokens or "iron" in ident_tokens):
            return ["scrap", "steel" if "steel" in ident_tokens else "iron"]
        if ident_tokens & {"alloy", "alloys"} or "ferroalloy" in ident or "ferroalloys" in ident:
            return ["ferroalloy"]
        if "ferromanganese" in ident:
            return ["ferromanganese"]
        if "ferrosilicon" in ident:
            return ["ferrosilicon"]
        if "ferrochromium" in ident:
            return ["ferrochromium"]
        if "ferronickel" in ident:
            return ["ferronickel"]
        if "ferroniobium" in ident:
            return ["ferroniobium"]
        if "iron corrective" in ident or ("iron" in ident and "corrective" in ident):
            return ["iron"]
        if "iron ore" in ident or "iron ores" in ident:
            return ["iron", "ore"]
        if "iron pellet" in ident or ("pellet" in ident and "iron" in ident):
            return ["iron", "pellet"]
        if "iron catalyst" in ident or "fe catalyst" in ident:
            return ["iron catalyst"]
        for term in ["bauxite", "alumina", "limestone", "dolomite", "gypsum"]:
            if term in ident:
                return [term]
        for term in ["ferrosilicon", "silicon metal", "silicon", "titanium", "chromium", "cobalt", "nickel", "platinum", "palladium", "iridium", "rhodium", "ruthenium", "antimony"]:
            if term in ident:
                if term == "silicon metal":
                    return ["silicon"]
                return [term]
    if family == "commodity_chemical":
        if "ammonia" in ident:
            return ["ammonia"]
        if "na2co3" in ident or "sodium carbonate" in ident or "soda ash" in ident:
            return ["sodium carbonate"]
        if "quicklime" in ident or "calcium oxide" in ident or "cao" in tokens(ident):
            return ["quicklime"]
        if "koh" in ident or "potassium hydroxide" in ident:
            return ["koh"]
        if "naoh" in ident or "sodium hydroxide" in ident:
            return ["naoh"]
        if "isophthalic acid" in ident:
            return ["isophthalic acid"]
        if "pta" in ident or "terephthalic acid" in ident:
            return ["pta"]
        if "meg" in ident or "monoethylene glycol" in ident or "ethylene glycol" in ident:
            return ["ethylene", "glycol"]
        if "px" in ident or "paraxylene" in ident:
            return ["paraxylene"]
        if "fluoride salt" in ident:
            return ["fluoride salt"]
        if "silica gel" in ident:
            return ["silica gel"]
        if "sio2" in ident:
            return ["sio2"]
        if "silicon dioxide" in ident:
            return ["silicon", "dioxide"]
    if family == "solvent_or_organic_chemical":
        if "diethanolamine" in ident:
            return ["diethanolamine"]
        if "monoethanolamine" in ident:
            return ["monoethanolamine", "ethanolamine"]
        if "triethanolamine" in ident:
            return ["triethanolamine", "ethanolamine"]
        if "alkanolamine" in ident:
            return ["alkanolamine"]
        if "methanol" in ident:
            return ["methanol"]
        if "ethanol" in ident:
            return ["ethanol"]
        if "cyclohexane" in ident:
            return ["cyclohexane"]
        if "hexane" in tokens(ident):
            return ["hexane"]
        if "acetone" in ident:
            return ["acetone"]
        if "isopropanol" in ident or "isopropyl alcohol" in ident:
            return ["isopropanol"]
        if "toluene" in ident:
            return ["toluene"]
    if family == "catalyst_or_process_reagent":
        if "potassium methoxide" in ident or "potassium methylate" in ident:
            return ["potassium methoxide", "potassium methylate", "methoxide"]
        if "sodium methoxide" in ident or "sodium methylate" in ident:
            return ["sodium methoxide", "sodium methylate", "methoxide"]
        if "activated carbon" in ident:
            return ["activated carbon"]
        if "methoxide" in ident or "methylate" in ident:
            return ["methoxide"]
    if family == "carbon_dioxide_feedstock":
        return ["carbon", "dioxide"]
    if family == "bitumen_or_asphalt_material":
        return ["bitumen"] if "bitumen" in ident else ["asphalt"]
    if family == "carbon_graphite_electrode":
        return ["graphite electrode"]
    if family == "cementitious_material":
        if (
            "slag and fly ash" in ident
            or "slag fly ash" in ident
            or "mineral admixture" in ident
            or "supplementary cementitious" in ident
            or "scm" in ident
        ):
            return ["supplementary cementitious materials"]
        if "calcined clay" in ident:
            return ["calcined clay"]
        if "fly ash" in ident:
            return ["fly ash"]
        if "slag" in ident:
            return ["slag"]
        if "clinker" in ident:
            return ["clinker"]
        if "cement" in ident:
            return ["cement"]
    if family == "pulp_or_paper_feedstock":
        if "deinking" in ident:
            return ["deinking pulp"]
        if "chemi" in ident or "bctmp" in ident:
            return ["chemi", "thermomechanical", "pulp"]
        if "hardwood" in ident or "lbkp" in ident:
            return ["pulp"]
        if "softwood" in ident or "nbkp" in ident:
            return ["pulp"]
        return ["pulp"]
    if family == "paper_chemical_auxiliary":
        return ["paper", "production"]
    if family == "water_treatment_chemical_auxiliary":
        # Generic "chemicals for water treatment" is an aggregate literature
        # row. Exact identity is unavailable, so provider-family + forbidden
        # terms decide whether a candidate can be a reviewed proxy.
        if "chemicals for water treatment" in ident or "water treatment chemicals" in ident:
            return []
        return ["water", "treatment"]
    if family == "waste_treatment_or_disposal":
        # Waste-treatment datasets encode the disposal service in the activity
        # name and the waste class in the reference product. Do not require
        # source-row descriptors such as "solid" or specific proxy-material
        # labels to appear in the reference product.
        if _looks_like_wastewater_service_identity(ident):
            return ["wastewater treatment"]
        if _looks_like_hydrocarbon_or_solvent_waste_identity(ident):
            if "sanitary landfill" in ident:
                return ["sanitary landfill"]
            if "landfill" in ident:
                return ["landfill"]
            return ["hydrocarbon waste"]
        if _looks_like_ash_or_mineral_waste_identity(ident):
            return ["mineral waste"]
        if "inert" in ident and "landfill" in ident:
            return ["inert waste"]
        if "sanitary landfill" in ident:
            return ["sanitary landfill"]
        if "incineration" in ident or "incinerat" in ident:
            return ["incineration"]
        if "landfill" in ident:
            return ["landfill"]
        return ["waste"]
    if family == "biomass_residue_feedstock":
        if "used cooking oil" in ident or "uco" in ident:
            return ["used cooking oil"]
        if "forest residue" in ident or "forest residues" in ident:
            return ["forest residue"]
        if "wood chip" in ident or "wood chips" in ident:
            return ["wood chips"]
        for term in ["stover", "straw", "soybean", "sugarcane", "maize", "corn"]:
            if term in ident:
                if term == "corn":
                    return ["maize"]
                return [term]
        if "biomass" in ident:
            return ["biomass"]
    if family in {
        "aggregate_chemical_input",
        "aggregate_material_input",
        "aggregate_packaging_material_input",
        "aggregate_construction_material_input",
        "aggregate_agrochemical_input",
    }:
        return []
    if family == "fertilizer_or_nutrient":
        if "p2o5" in ident or "phosphate" in ident or "phosphorus" in ident:
            return ["phosphorus fertiliser", "p2o5"]
        if "k2o" in ident or "potassium" in ident or "potash" in ident:
            return ["potassium fertiliser", "k2o"]
        if " as n" in ident or "nitrogen" in ident or "urea" in ident or "ammonium" in ident or "nitrate" in ident:
            return ["nitrogen fertiliser"]
        return ["fertiliser"]
    if family == "agrochemical_or_pesticide":
        if "herbicide" in ident:
            return ["herbicides"]
        if "insecticide" in ident:
            return ["insecticides"]
        if "fungicide" in ident:
            return ["fungicides"]
        return ["pesticide"]
    if family == "converting_packaging_auxiliary":
        return ["ink"] if "ink" in ident else ["packaging"]
    return _significant_identity_terms(identity)[:8]


def _family_query_terms(
    family: str,
    *,
    record: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
) -> list[str]:
    record = record if isinstance(record, dict) else {}
    policy = policy if isinstance(policy, dict) else {}
    identity = flow_identity(record, policy)
    identity_l = norm(identity)
    ontology = _ontology_family(record, policy)
    if family == "bio_process_input_or_biocatalyst":
        return _bio_process_query_targets(identity_l)
    if family == "commodity_chemical" and (
        contains_any(identity_l, ("quicklime", "calcium oxide")) or "cao" in tokens(identity_l)
    ):
        return _identity_specific_provider_targets(family, identity_l, "commodity_inorganic_chemical")
    if family == "commodity_chemical" and contains_any(identity_l, ("calcium carbonate", "caco3")):
        return _identity_specific_provider_targets(family, identity_l, "commodity_inorganic_chemical")
    identity_specific_targets = _identity_specific_provider_targets(
        family,
        identity_l,
        ontology.secondary_family if ontology is not None else None,
    )
    if identity_specific_targets:
        return identity_specific_targets
    if ontology is not None and ontology.route_type not in {ROUTE_STRUCTURAL_OUTPUT, ROUTE_BIOSPHERE_FLOW}:
        if ontology.secondary_family == "water_supply":
            water_terms = _identity_specific_provider_targets("water_supply", identity_l, ontology.secondary_family)
            if water_terms:
                return water_terms
        if ontology.secondary_family == "electricity_grid_mix":
            route = explicit_electricity_generation_route(identity_l, identity_l)
            if route:
                return _electricity_generation_route_queries(route)
            if "high voltage" in identity_l:
                return _dedupe_preserve_order(["market for electricity, high voltage", "market group for electricity, high voltage", "electricity, high voltage"])
            if "low voltage" in identity_l:
                return _dedupe_preserve_order(["market for electricity, low voltage", "market group for electricity, low voltage", "electricity, low voltage"])
            return _dedupe_preserve_order(["market for electricity, medium voltage", "market group for electricity, medium voltage", "electricity, medium voltage"])
        if ontology.secondary_family == "heat_or_steam_utility" and (
            "biomass energy" in identity_l
            or "bioenergy" in identity_l
            or "biomass heat" in identity_l
        ):
            return _dedupe_preserve_order([
                "heat production, wood chips",
                "heat production, hardwood chips",
                "heat production, softwood chips",
                "heat production, biomass",
                "market for heat, from wood chips",
                "heat, from wood chips",
                "wood chips, burned in furnace",
                "biomass heat",
            ])
        if ontology.secondary_family == "gaseous_fuel" and ("landfill gas" in identity_l or "landfill methane" in identity_l):
            return _dedupe_preserve_order([
                "market for biogas",
                "market for biomethane",
                "biogas",
                "biomethane",
                "landfill gas",
                "landfill methane",
                "methane from waste",
            ])
        if ontology.secondary_family == "gaseous_fuel" and ("lpg" in identity_l or "liquefied petroleum gas" in identity_l):
            return _dedupe_preserve_order([
                "market group for liquefied petroleum gas",
                "market for liquefied petroleum gas",
                "liquefied petroleum gas",
                "lpg",
                "market for propane",
                "propane",
            ])
        if ontology.secondary_family == "liquid_fuel" and ("gasoline" in identity_l or "petrol" in identity_l):
            return _dedupe_preserve_order([
                "market for petrol, unleaded",
                "market for petrol, low-sulfur",
                "market for petrol",
                "petrol, unleaded",
                "petrol, low-sulfur",
                "gasoline",
            ])
        if ontology.secondary_family == "liquid_fuel" and ("waste oil" in identity_l or "used oil" in identity_l):
            return _dedupe_preserve_order([
                "market for waste mineral oil",
                "waste mineral oil",
                "market for used mineral oil",
                "used mineral oil",
                "market for fuel oil",
                "heavy fuel oil",
            ])
        if ontology.secondary_family == "solid_fuel" and "coke breeze" in identity_l:
            return _dedupe_preserve_order(["coke breeze", "market for coke", "coke"])
        if ontology.secondary_family == "gaseous_fuel" and "coke oven gas" in identity_l:
            return _dedupe_preserve_order(["coke oven gas", "market for coke oven gas"])
        if ontology.secondary_family == "commodity_inorganic_chemical":
            if "koh" in identity_l or "potassium hydroxide" in identity_l:
                return _dedupe_preserve_order(["market for potassium hydroxide", "potassium hydroxide", "koh"])
            if "naoh" in identity_l or "sodium hydroxide" in identity_l:
                return _dedupe_preserve_order(["market for sodium hydroxide", "sodium hydroxide", "naoh"])
        if ontology.secondary_family == "industrial_solvent":
            if "diethanolamine" in identity_l:
                return _dedupe_preserve_order(["market for diethanolamine", "diethanolamine", "DEA", "2,2'-iminodiethanol"])
            if "monoethanolamine" in identity_l:
                return _dedupe_preserve_order(["market for monoethanolamine", "monoethanolamine", "ethanolamine"])
            if "triethanolamine" in identity_l:
                return _dedupe_preserve_order(["market for triethanolamine", "triethanolamine", "ethanolamine"])
            if "alkanolamine" in identity_l:
                return _dedupe_preserve_order(["alkanolamine", "ethanolamine", "market for ethanolamine"])
        if ontology.secondary_family == "solid_waste_treatment":
            service_terms: list[str] = []
            if "waste-to-energy" in identity_l or "waste to energy" in identity_l or "incineration" in identity_l or "incinerat" in identity_l:
                service_terms.extend([
                    "treatment of municipal solid waste, incineration",
                    "treatment of municipal solid waste, municipal incineration",
                    "treatment of waste, municipal incineration",
                    "municipal solid waste incineration",
                    "municipal waste incineration",
                    "waste incineration",
                ])
            elif "sanitary landfill" in identity_l:
                service_terms.extend([
                    "process-specific burdens, sanitary landfill",
                    "market for process-specific burdens, sanitary landfill",
                    "treatment of municipal solid waste, sanitary landfill",
                    "sanitary landfill",
                ])
            elif "inert material landfill" in identity_l:
                service_terms.extend([
                    "treatment of inert waste, inert material landfill",
                    "process-specific burdens, inert material landfill",
                    "market for process-specific burdens, inert material landfill",
                    "inert material landfill",
                ])
            elif "landfill" in identity_l:
                service_terms.extend([
                    "process-specific burdens, sanitary landfill",
                    "market for process-specific burdens, sanitary landfill",
                    "landfill",
                ])
            if _looks_like_hydrocarbon_or_solvent_waste_identity(identity_l):
                service_terms.extend([
                    "treatment of refinery sludge",
                    "treatment of waste mineral oil",
                    "treatment of spent solvent mixture",
                    "hazardous waste incineration",
                ])
            if _looks_like_ash_or_mineral_waste_identity(identity_l):
                service_terms.extend([
                    "treatment of wood ash mixture",
                    "treatment of ash",
                    "treatment of inert waste, inert material landfill",
                ])
            ontology_terms = _dedupe_preserve_order(
                service_terms
                + list(ontology.retrieval_queries)
                + list(ontology.canonical_targets)
                + list(ontology.identity_terms)
            )
            if ontology_terms:
                return ontology_terms
        if ontology.secondary_family not in {"metal_or_mineral_feedstock", "bulk_mineral_feedstock"}:
            ontology_terms = _dedupe_preserve_order(
                list(ontology.retrieval_queries)
                + list(ontology.canonical_targets)
                + list(ontology.identity_terms)
            )
            if ontology_terms:
                return ontology_terms
    stage = record.get("stage") or policy.get("stage")
    context = " ".join(
        str(x or "")
        for x in [
            record.get("process_name"),
            record.get("notes"),
            policy.get("default_assumption"),
            policy.get("category_contract"),
        ]
    )

    if family in {"structural_non_input", "biosphere_emission"}:
        return []

    if family == "fertilizer_or_nutrient":
        if "p2o5" in ident or "phosphate" in ident or "phosphorus" in ident:
            return ["phosphorus fertiliser", "p2o5"]
        if "k2o" in ident or "potassium" in ident or "potash" in ident:
            return ["potassium fertiliser", "k2o"]
        if " as n" in ident or "nitrogen" in ident or "urea" in ident or "ammonium" in ident or "nitrate" in ident:
            return ["nitrogen fertiliser"]
        try:
            from src.mapping.category_policies import fertilizer_proxy_policy
        except Exception:  # pragma: no cover
            fertilizer_proxy_policy = None
        if fertilizer_proxy_policy is not None:
            fert_policy = fertilizer_proxy_policy(identity or record.get("flow_name"), stage=stage, context=context)
            return _dedupe_preserve_order(list(fert_policy.get("preferred_query_terms") or []))
        return _dedupe_preserve_order([
            "inorganic fertiliser",
            "inorganic fertilizer",
            "market for inorganic fertiliser",
            "phosphorus fertiliser",
            "nitrogen fertiliser",
            "potassium fertiliser",
        ])

    if family == "agrochemical_or_pesticide":
        try:
            from src.mapping.category_policies import agrochemical_proxy_policy
        except Exception:  # pragma: no cover
            agrochemical_proxy_policy = None
        if agrochemical_proxy_policy is not None:
            agro_policy = agrochemical_proxy_policy(identity or record.get("flow_name"), stage=stage, context=context)
            return _dedupe_preserve_order(list(agro_policy.get("preferred_query_terms") or []))
        return _dedupe_preserve_order([
            "market for pesticide, unspecified",
            "pesticide, unspecified",
            "market for plant protection product",
            "agrochemical",
            "herbicide",
            "pesticide",
            "fungicide",
            "insecticide",
        ])

    if family == "cementitious_material":
        identity_l = norm(flow_identity(record, policy))
        if "refractory material" in identity_l or "refractory" in tokens(identity_l):
            return _dedupe_preserve_order([
                "market for refractory material, acid",
                "refractory material, acid",
                "refractory material",
            ])
        if (
            "slag and fly ash" in identity_l
            or "slag fly ash" in identity_l
            or "mineral admixture" in identity_l
            or "supplementary cementitious" in identity_l
            or "scm" in identity_l
        ):
            return _dedupe_preserve_order([
                "market for supplementary cementitious materials",
                "supplementary cementitious materials",
                "supplementary cementitious material",
                "ground granulated blast furnace slag",
                "fly ash",
                "market for fly ash",
                "market for slag",
            ])
        if "calcined clay" in identity_l:
            return _dedupe_preserve_order([
                "calcined clay",
                "market for supplementary cementitious materials",
                "supplementary cementitious materials",
            ])
        if "fly ash" in identity_l:
            return _dedupe_preserve_order([
                "market for fly ash",
                "fly ash",
                "market for supplementary cementitious materials",
            ])
        if "slag" in identity_l:
            return _dedupe_preserve_order([
                "market for slag",
                "ground granulated blast furnace slag",
                "slag",
                "market for supplementary cementitious materials",
            ])
        return _dedupe_preserve_order([
            "market for supplementary cementitious materials",
            "supplementary cementitious materials",
            "market for cement",
            "cement production",
        ])

    if family == "bulk_mineral_feedstock":
        identity_l = norm(flow_identity(record, policy))
        if "kaolin" in identity_l:
            return _dedupe_preserve_order(["market for kaolin", "kaolin production", "kaolin"])
        if "sandstone" in identity_l:
            return _dedupe_preserve_order([
                "market for sand",
                "sand production",
                "market for gravel, crushed",
                "gravel production, crushed",
                "market for stone, crushed",
                "stone, crushed",
            ])
        if "sand" in identity_l and "silica" not in identity_l:
            return _dedupe_preserve_order(["market for sand", "sand production", "sand"])
        if "gravel" in identity_l:
            return _dedupe_preserve_order(["market for gravel, crushed", "gravel production, crushed", "gravel, crushed"])
        if "limestone" in identity_l:
            return _dedupe_preserve_order(["market for limestone, crushed", "limestone quarry operation", "market for limestone", "limestone"])
        if "dolomite" in identity_l:
            return _dedupe_preserve_order(["market for dolomite", "dolomite production", "dolomite"])
        if "gypsum" in identity_l:
            return _dedupe_preserve_order(["market for gypsum", "gypsum quarry operation", "gypsum"])
        if "clay" in identity_l or "shale" in identity_l:
            return _dedupe_preserve_order(["clay pit operation", "market for clay", "clay"])
        if "stone" in identity_l:
            return _dedupe_preserve_order(["market for stone, crushed", "stone, crushed", "gravel production, crushed"])
        return _dedupe_preserve_order(["market for gravel, crushed", "market for sand", "market for stone, crushed", "mineral aggregate"])

    if family == "heat_or_steam_utility":
        identity_l = norm(flow_identity(record, policy))
        if "steam" in identity_l:
            if _heat_or_steam_fuel_constraint(identity_l) == "hard coal":
                return _dedupe_preserve_order([
                    "steam production, hard coal",
                    "heat production, at hard coal industrial furnace",
                    "market for heat, district or industrial, other than natural gas",
                    "hard coal industrial furnace",
                    "market for steam",
                    "steam production",
                ])
            return _dedupe_preserve_order(["market for steam", "steam production", "market for heat", "heat production"])
        if _heat_or_steam_fuel_constraint(identity_l) == "hard coal":
            return _dedupe_preserve_order([
                "heat production, at hard coal industrial furnace",
                "hard coal industrial furnace",
                "market for heat, district or industrial, other than natural gas",
                "heat production, hard coal",
                "market for heat",
            ])
        if "natural gas" in identity_l:
            return _dedupe_preserve_order([
                "heat production, natural gas, at industrial furnace >100kW",
                "market for heat, district or industrial, natural gas",
                "heat, district or industrial, natural gas",
                "heat production, natural gas",
                "market for heat",
            ])
        if "diesel" in identity_l:
            return _dedupe_preserve_order([
                "heat production, diesel",
                "market for heat, district or industrial, other than natural gas",
                "heat production",
                "market for heat",
            ])
        if "fuel oil" in identity_l or "residual oil" in identity_l or "heavy oil" in identity_l:
            return _dedupe_preserve_order([
                "heat production, heavy fuel oil",
                "heat production, light fuel oil",
                "market for heat, district or industrial, other than natural gas",
                "heat production",
                "market for heat",
            ])
        return _dedupe_preserve_order(["market for heat", "heat production", "market for steam", "steam production"])

    if family in {"electricity", "fuel_or_energy_carrier_input"}:
        if family == "fuel_or_energy_carrier_input":
            identity_l = norm(flow_identity(record, policy))
            if "landfill gas" in identity_l or "landfill methane" in identity_l:
                return _dedupe_preserve_order([
                    "market for biogas",
                    "market for biomethane",
                    "biogas",
                    "biomethane",
                    "landfill gas",
                    "landfill methane",
                    "methane from waste",
                ])
            if "waste oil" in identity_l or "used oil" in identity_l:
                return _dedupe_preserve_order([
                    "market for waste mineral oil",
                    "waste mineral oil",
                    "market for used mineral oil",
                    "used mineral oil",
                    "market for fuel oil",
                    "heavy fuel oil",
                ])
            if "biomass energy" in identity_l or "bioenergy" in identity_l or "biomass heat" in identity_l:
                return _dedupe_preserve_order([
                    "heat production, wood chips",
                    "heat production, hardwood chips",
                    "heat production, softwood chips",
                    "heat production, biomass",
                    "market for heat, from wood chips",
                    "heat, from wood chips",
                    "wood chips, burned in furnace",
                    "biomass heat",
                ])
            if "lpg" in identity_l or "liquefied petroleum gas" in identity_l:
                return _dedupe_preserve_order([
                    "market group for liquefied petroleum gas",
                    "market for liquefied petroleum gas",
                    "liquefied petroleum gas",
                    "lpg",
                    "market for propane",
                    "propane",
                ])
            if "gasoline" in identity_l or "petrol" in identity_l:
                return _dedupe_preserve_order([
                    "market for gasoline",
                    "market for petrol, unleaded",
                    "market for petrol, low-sulfur",
                    "market for petrol",
                    "petrol, unleaded",
                    "petrol, low-sulfur",
                    "gasoline",
                ])
            if "light fuel oil" in identity_l:
                return _dedupe_preserve_order(["market for light fuel oil", "light fuel oil", "market for fuel oil", "fuel oil"])
            if "mazut" in identity_l or "residual oil" in identity_l or "residual fuel oil" in identity_l or "heavy fuel oil" in identity_l:
                return _dedupe_preserve_order(["market for heavy fuel oil", "heavy fuel oil", "market for fuel oil", "fuel oil"])
        try:
            from src.mapping.family_policies import get_carrier_family_policy
        except Exception:  # pragma: no cover
            get_carrier_family_policy = None
        if get_carrier_family_policy is not None:
            carrier_policy = get_carrier_family_policy(str(record.get("flow_name") or identity), str(policy.get("canonical_flow_name") or record.get("canonical_flow_name") or identity))
            preferred = list(carrier_policy.get("preferred_candidate_patterns") or [])
            if preferred:
                return _dedupe_preserve_order(preferred)
    if family == "industrial_gas":
        preferred: list[str] = []
        if "hydrogen" in identity_l:
            preferred += [
                "market for hydrogen",
                "market group for hydrogen",
                "hydrogen, gaseous",
                "hydrogen",
            ]
        elif "nitrogen" in identity_l:
            preferred += [
                "market for nitrogen",
                "market group for nitrogen",
                "nitrogen",
                "industrial gas",
            ]
        elif "oxygen" in identity_l:
            preferred += [
                "market for oxygen",
                "market group for oxygen",
                "oxygen",
                "industrial gas",
            ]
        elif "argon" in identity_l:
            preferred += [
                "market for argon",
                "market group for argon",
                "argon",
                "industrial gas",
            ]
        else:
            preferred += [
                "market for industrial gas",
                "industrial gas",
                "market for nitrogen",
                "market for oxygen",
                "market for hydrogen",
            ]
        return _dedupe_preserve_order(preferred)

    if family == "carbon_dioxide_feedstock":
        return _dedupe_preserve_order([
            "market for carbon dioxide, liquid",
            "market for carbon dioxide",
            "carbon dioxide, liquid",
            "carbon dioxide production",
        ])

    if family == "freight_transport":
        mode = _transport_mode(identity)
        if mode == "pipeline":
            return _dedupe_preserve_order([
                "transport, pipeline",
                "market for transport, pipeline",
                "market group for transport, pipeline",
                "transport, freight, pipeline",
                "market for transport, freight, pipeline",
                "market group for transport, freight, pipeline",
                "pipeline transport",
            ])
        if mode == "rail":
            return _dedupe_preserve_order([
                "market for transport, freight train",
                "market group for transport, freight train",
                "transport, freight train",
                "transport, freight, rail",
            ])
        if mode == "barge":
            return _dedupe_preserve_order([
                "market for transport, freight, inland waterways, barge",
                "market group for transport, freight, inland waterways, barge",
                "transport, freight, inland waterways, barge",
                "transport, freight, barge",
            ])
        if mode == "ship":
            return _dedupe_preserve_order([
                "market for transport, freight, sea",
                "market group for transport, freight, sea",
                "transport, freight, sea",
                "transport, freight, ocean",
                "ship freight transport",
            ])
        return _dedupe_preserve_order([
            "market group for transport, freight, lorry, unspecified",
            "market for transport, freight, lorry",
            "transport, freight, lorry",
            "road freight transport",
            "truck freight transport",
        ])

    if family == "water_supply":
        identity_l = norm(flow_identity(record, policy))
        if "deionized" in identity_l or "deionised" in identity_l:
            return _dedupe_preserve_order(["market for tap water", "tap water production", "tap water", "water, completely softened"])
        return _dedupe_preserve_order(["market for tap water", "tap water production", "tap water", "market for water", "groundwater", "surface water", "process water"])
    if family == "circulating_cooling_water":
        return _dedupe_preserve_order(["circulating cooling water", "recirculating cooling water"])
    if family == "pulp_or_paper_feedstock":
        identity_l = norm(flow_identity(record, policy))
        if "deinking" in identity_l:
            return _dedupe_preserve_order(["market for deinked pulp, wet lap", "deinked pulp, wet lap", "treatment of waste paper to pulp", "deinking pulp", "recycled paper pulp", "paper pulp"])
        if "chemi" in identity_l or "bctmp" in identity_l:
            return _dedupe_preserve_order(["market for chemi-thermomechanical pulp", "chemi-thermomechanical pulp production", "chemi-thermomechanical pulp"])
        if "hardwood" in identity_l or "lbkp" in identity_l:
            return _dedupe_preserve_order(["sulfate pulp production, from hardwood, bleached", "sulfate pulp, bleached", "bleached hardwood sulfate pulp", "hardwood pulp bleached"])
        if "softwood" in identity_l or "nbkp" in identity_l:
            return _dedupe_preserve_order(["sulfate pulp production, from softwood, bleached", "sulfate pulp, bleached", "bleached softwood sulfate pulp", "softwood pulp bleached"])
        return _dedupe_preserve_order(["market for sulfate pulp", "sulfate pulp production", "paper pulp"])
    if family == "paper_chemical_auxiliary":
        return _dedupe_preserve_order(["market for retention aid, for paper production", "market for rosin size, for paper production", "market for alkylketene dimer sizing agent, for paper production", "market for optical brighteners, for paper production", "paper production chemicals"])
    if family == "water_treatment_chemical_auxiliary":
        return _dedupe_preserve_order([
            "market for aluminium sulfate",
            "market for polyaluminium chloride",
            "market for neutralising agent, sodium hydroxide-equivalent",
            "market for sodium hypochlorite",
            "market for chemical, inorganic",
            "water treatment chemicals",
        ])
    if family == "converting_packaging_auxiliary":
        return _dedupe_preserve_order(["market for printing ink", "market for packaging film, low density polyethylene", "market for polyurethane adhesive", "market for EUR-flat pallet", "converting packaging materials"])
    if family == "waste_treatment_or_disposal":
        identity_l = norm(flow_identity(record, policy))
        if _looks_like_wastewater_service_identity(identity_l):
            return _dedupe_preserve_order([
                "treatment of wastewater",
                "market for wastewater treatment",
                "waste water treatment",
                "sewage treatment",
                "effluent treatment",
            ])
        if "waste-to-energy" in identity_l or "waste to energy" in identity_l or "incineration" in identity_l or "incinerat" in identity_l:
            return _dedupe_preserve_order([
                "treatment of municipal solid waste, incineration",
                "treatment of municipal solid waste, municipal incineration",
                "treatment of waste, municipal incineration",
                "municipal solid waste incineration",
                "municipal waste incineration",
                "waste incineration",
            ])
        if "inert" in identity_l:
            return _dedupe_preserve_order([
                "treatment of inert waste, inert material landfill",
                "inert material landfill",
                "inert waste",
                "mineral waste landfill",
            ])
        if _looks_like_hydrocarbon_or_solvent_waste_identity(identity_l):
            service_terms = []
            if "sanitary landfill" in identity_l:
                service_terms.extend([
                    "process-specific burdens, sanitary landfill",
                    "market for process-specific burdens, sanitary landfill",
                    "treatment of municipal solid waste, sanitary landfill",
                    "sanitary landfill",
                ])
            elif "landfill" in identity_l:
                service_terms.extend([
                    "process-specific burdens, sanitary landfill",
                    "market for process-specific burdens, sanitary landfill",
                    "landfill",
                ])
            return _dedupe_preserve_order(service_terms + [
                "treatment of refinery sludge",
                "treatment of waste mineral oil",
                "treatment of spent solvent mixture",
                "hazardous waste incineration",
                "hazardous waste landfill",
            ])
        if _looks_like_ash_or_mineral_waste_identity(identity_l):
            return _dedupe_preserve_order([
                "treatment of wood ash mixture",
                "treatment of ash",
                "treatment of bottom ash",
                "treatment of inert waste, inert material landfill",
                "mineral waste landfill",
            ])
        return _dedupe_preserve_order(["waste treatment", "market for waste", "landfill", "incineration", "sanitary landfill"])
    if family == "biomass_residue_feedstock":
        identity_l = norm(flow_identity(record, policy))
        if any(_contains_term(identity_l, term) for term in ("corn", "maize")) or "corn grain" in identity_l or "maize grain" in identity_l:
            return _dedupe_preserve_order(["market for maize grain", "maize grain", "corn grain", "maize"])
        if any(_contains_term(identity_l, term) for term in ("soybean", "soy bean")):
            return _dedupe_preserve_order(["market for soybean", "soybean"])
        if "sugarcane" in identity_l or "sugar cane" in identity_l:
            return _dedupe_preserve_order(["market for sugarcane", "sugarcane"])
        return _dedupe_preserve_order(["forest residues", "wood chips", "wood residue", "biomass"])
    if family == "solvent_or_organic_chemical":
        if "diethanolamine" in identity_l:
            return _dedupe_preserve_order(["market for diethanolamine", "diethanolamine", "DEA", "2,2'-iminodiethanol"])
        if "monoethanolamine" in identity_l:
            return _dedupe_preserve_order(["market for monoethanolamine", "monoethanolamine", "ethanolamine"])
        if "triethanolamine" in identity_l:
            return _dedupe_preserve_order(["market for triethanolamine", "triethanolamine", "ethanolamine"])
        if "alkanolamine" in identity_l:
            return _dedupe_preserve_order(["alkanolamine", "ethanolamine", "market for ethanolamine"])
    if family == "catalyst_or_process_reagent":
        if "potassium methoxide" in identity_l or "potassium methylate" in identity_l:
            return _dedupe_preserve_order(["potassium methoxide", "potassium methylate", "methoxide"])
        if "sodium methoxide" in identity_l or "sodium methylate" in identity_l:
            return _dedupe_preserve_order(["sodium methoxide", "sodium methylate", "methoxide"])
        return _dedupe_preserve_order(["potassium methoxide", "sodium methoxide", "methoxide", "chemical production"])
    if family == "lubricant_or_auxiliary_material":
        return _dedupe_preserve_order(["lubricating oil", "market for lubricating oil", "lubricant"])
    if family == "carbon_graphite_electrode":
        return _dedupe_preserve_order([
            "graphite electrode",
            "carbon electrode",
            "electric arc furnace electrode",
            "eaf electrode",
            "market for graphite",
            "graphite production",
            "market for petroleum coke",
            "market for carbon black",
        ])
    if family == "metal_or_metal_catalyst":
        identity_l = norm(flow_identity(record, policy))
        identity_tokens = tokens(identity_l)
        if identity_tokens & {"alloy", "alloys"} or "ferroalloy" in identity_l or "ferroalloys" in identity_l:
            return _dedupe_preserve_order([
                "market for ferromanganese",
                "market for ferrosilicon",
                "market for ferrochromium",
                "market for ferronickel",
                "market for ferroniobium",
                "market for iron-nickel-chromium alloy",
                "ferroalloy",
                "steelmaking alloy",
            ])
        if "iron corrective" in identity_l or ("iron" in identity_l and "corrective" in identity_l):
            return _dedupe_preserve_order([
                "market for iron ore, crude ore, 63% Fe",
                "market for iron ore, crude ore, 46% Fe",
                "market for iron ore concentrate",
                "iron ore, crude ore",
                "iron ore concentrate",
                "iron ore mine operation",
            ])
        if "iron ore" in identity_l or "iron ores" in identity_l:
            return _dedupe_preserve_order([
                "market for iron ore, crude ore, 63% Fe",
                "market for iron ore, crude ore, 46% Fe",
                "market for iron ore concentrate",
                "iron ore, crude ore",
                "iron ore concentrate",
                "iron ore mine operation",
            ])
        if "iron pellet" in identity_l or ("pellet" in identity_l and "iron" in identity_l):
            return _dedupe_preserve_order(["market for iron pellet", "iron pellet production", "iron pellet"])
        if "bauxite" in identity_l:
            return _dedupe_preserve_order(["market for bauxite", "bauxite mine operation", "bauxite"])
        if "alumina" in identity_l:
            return _dedupe_preserve_order(["market for alumina", "alumina production", "alumina"])
        if "limestone" in identity_l:
            return _dedupe_preserve_order(["market for limestone", "limestone quarry operation", "limestone"])
        if "dolomite" in identity_l:
            return _dedupe_preserve_order(["market for dolomite", "dolomite production", "dolomite"])
        if "gypsum" in identity_l:
            return _dedupe_preserve_order(["market for gypsum", "gypsum quarry operation", "gypsum"])
        if "ferrosilicon" in identity_l:
            return _dedupe_preserve_order(["market for ferrosilicon", "ferrosilicon", "ferrosilicon production"])
        if "silicon metal" in identity_l or ("silicon" in tokens(identity_l) and "dioxide" not in tokens(identity_l)):
            return _dedupe_preserve_order(["market for silicon, metallurgical grade", "silicon production, metallurgical grade", "market for silicon", "silicon, metallurgical grade", "silicon"])
        for metal in ["antimony", "cobalt", "titanium", "chromium", "nickel", "platinum", "palladium"]:
            if metal in identity_l:
                return _dedupe_preserve_order([f"market for {metal}", metal, f"{metal} production"])
        return _dedupe_preserve_order(["market for cobalt", "market for titanium", "market for chromium", "metal catalyst"])
    if family == "infrastructure_or_capital_equipment":
        return _dedupe_preserve_order(["industrial machine", "storage tank", "steel product manufacturing", "infrastructure"])
    if family == "commodity_chemical":
        identity_l = norm(flow_identity(record, policy))
        if "ammonia" in identity_l:
            return _dedupe_preserve_order(["market for ammonia", "ammonia production", "ammonia"])
        if "isophthalic acid" in identity_l:
            return _dedupe_preserve_order([
                "market for isophthalic acid",
                "isophthalic acid",
                "market for purified terephthalic acid",
                "purified terephthalic acid",
                "terephthalic acid",
            ])
        if "pta" in identity_l or "terephthalic acid" in identity_l:
            return _dedupe_preserve_order(["market for purified terephthalic acid", "purified terephthalic acid", "terephthalic acid", "pta"])
        if "meg" in identity_l or "ethylene glycol" in identity_l or "monoethylene glycol" in identity_l:
            return _dedupe_preserve_order(["market for ethylene glycol", "ethylene glycol", "monoethylene glycol", "meg"])
        if "px" in identity_l or "paraxylene" in identity_l:
            return _dedupe_preserve_order(["market for paraxylene", "paraxylene", "p-xylene", "px"])
        if "fluoride salt" in identity_l:
            return _dedupe_preserve_order(["market for cryolite", "cryolite production", "cryolite", "fluoride salt"])
        ident_terms = _significant_identity_terms(identity)
        if identity_l and ident_terms:
            return _dedupe_preserve_order([
                f"market for {identity_l}",
                f"{identity_l} production",
                f"production of {identity_l}",
                identity_l,
            ])
        return _dedupe_preserve_order(["chemical production", "market for chemical"])
    if family == "bitumen_or_asphalt_material":
        identity_l = norm(flow_identity(record, policy))
        if "asphalt" in identity_l and "bitumen" not in identity_l:
            return _dedupe_preserve_order(["market for asphalt", "asphalt production", "market for bitumen", "bitumen production"])
        return _dedupe_preserve_order(["market for bitumen", "bitumen production", "bitumen", "market for asphalt"])
    if family == "bio_process_input_or_biocatalyst":
        return _bio_process_query_targets(identity_l)

    if identity_l:
        return _dedupe_preserve_order([f"market for {identity_l}", identity_l])
    return _dedupe_preserve_order(["market for", "production of"])


def build_contract_aligned_hint_profile(
    record: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record = record if isinstance(record, dict) else {}
    policy = policy if isinstance(policy, dict) else {}
    contract = build_provider_family_contract(record, policy)
    family = norm(contract.get("flow_family"))
    identity = contract.get("flow_identity") or flow_identity(record, policy)
    query_terms = _family_query_terms(family, record=record, policy=policy)
    if family == "heat_or_steam_utility" and contract.get("heat_or_steam_fuel_constraint") == "hard coal":
        query_terms = _dedupe_preserve_order(list(contract.get("retrieval_queries") or []) + query_terms)
    explicit_source_queries = source_alignment_query_terms(record, policy)
    if explicit_source_queries and _is_source_alignment_component_record(record, policy):
        query_terms = _dedupe_preserve_order(explicit_source_queries + query_terms)
    source_credit_forbidden_terms: list[str] = []
    if family == "source_alignment_avoided_product_credit":
        hints = []
        for obj in (record, policy):
            if not isinstance(obj, dict):
                continue
            md = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
            retrieval = md.get("source_alignment_retrieval_hints") if isinstance(md.get("source_alignment_retrieval_hints"), dict) else {}
            hints.extend(retrieval.get("query_names") or [])
            source_credit_forbidden_terms.extend(retrieval.get("forbidden_candidate_patterns") or [])
            credit_rule = md.get("source_alignment_credit_rule") if isinstance(md.get("source_alignment_credit_rule"), dict) else {}
            hints.extend(credit_rule.get("generated_queries") or [])
            source_credit_forbidden_terms.extend(credit_rule.get("forbidden_candidate_patterns") or [])
        query_terms = _dedupe_preserve_order([str(x) for x in hints if str(x or "").strip()] + query_terms)
        source_credit_profile = source_credit_profile_from_record_policy(record, policy)
    else:
        source_credit_profile = {}
    reference_terms = [_strip_query_prefix(term) for term in query_terms if _strip_query_prefix(term)]
    if not reference_terms:
        reference_terms = _significant_identity_terms(identity)
    forbidden_terms = _dedupe_preserve_order(
        list(contract.get("forbidden_provider_family_terms") or [])
        + list((policy or {}).get("forbidden_terms") or [])
        + [str(x) for x in source_credit_forbidden_terms if str(x or "").strip()]
    )
    identity_l = norm(identity)
    if "isophthalic acid" in identity_l or "terephthalic acid" in identity_l or "pta" in identity_l:
        forbidden_terms = _dedupe_preserve_order(
            forbidden_terms
            + [
                "polyester resin",
                "unsaturated polyester",
                "polyethylene terephthalate",
                "polymer",
                "granulate",
            ]
        )
    if any(term in identity_l for term in ["antimony", "silicon", "silicon metal", "ferrosilicon"]):
        forbidden_terms = _dedupe_preserve_order(
            forbidden_terms
            + [
                "antimony slag",
                "bottom ash",
                "fly ash",
                "refractory material",
                "slag",
                "ash",
                "waste",
                "residue",
                "treatment of",
            ]
        )

    target_semantic_family = {
        "source_alignment_avoided_product_credit": "source_alignment_avoided_product_credit",
        "fertilizer_or_nutrient": "inorganic_fertilizer_supply",
        "agrochemical_or_pesticide": "agrochemical_or_pesticide_supply",
        "electricity": "market_utility_supply",
        "fuel_or_energy_carrier_input": "fuel_or_energy_carrier_supply",
        "heat_or_steam_utility": "heat_or_steam_utility_supply",
        "industrial_gas": "industrial_gas_supply",
        "carbon_dioxide_feedstock": "carbon_dioxide_feedstock_supply",
        "bulk_mineral_feedstock": "bulk_mineral_feedstock_supply",
        "freight_transport": "freight_transport_service",
        "water_supply": "water_supply",
        "circulating_cooling_water": "circulating_cooling_water_source_alignment_review",
        "waste_treatment_or_disposal": "waste_treatment_or_disposal",
        "biomass_residue_feedstock": "biomass_residue_feedstock",
        "catalyst_or_process_reagent": "catalyst_or_process_reagent_supply",
        "lubricant_or_auxiliary_material": "lubricant_or_auxiliary_material_supply",
        "metal_or_metal_catalyst": "metal_or_metal_catalyst_supply",
        "infrastructure_or_capital_equipment": "infrastructure_or_capital_equipment_supply",
        "commodity_chemical": "commodity_chemical_supply",
        "cementitious_material": "cementitious_material_supply",
        "bitumen_or_asphalt_material": "bitumen_or_asphalt_material_supply",
        "aggregate_chemical_input": "aggregate_chemical_proxy_supply",
        "aggregate_material_input": "aggregate_material_proxy_supply",
        "aggregate_packaging_material_input": "aggregate_packaging_material_proxy_supply",
        "aggregate_construction_material_input": "aggregate_construction_material_proxy_supply",
        "aggregate_agrochemical_input": "aggregate_agrochemical_proxy_supply",
        "pulp_or_paper_feedstock": "pulp_or_paper_feedstock",
        "paper_chemical_auxiliary": "paper_chemical_auxiliary",
        "water_treatment_chemical_auxiliary": "water_treatment_chemical_auxiliary",
        "converting_packaging_auxiliary": "converting_packaging_auxiliary",
        "bio_process_input_or_biocatalyst": "bio_input_or_proxy",
        "biosphere_emission": "biosphere_flow_mapping",
        "structural_non_input": "not_external_provider",
    }.get(family, "generic_material_supply")

    expected_provider_type = {
        "source_alignment_avoided_product_credit": ["market", "market group", "production"],
        "fertilizer_or_nutrient": ["market", "market group", "production"],
        "agrochemical_or_pesticide": ["market", "market group", "production"],
        "electricity": ["market", "market group"],
        "fuel_or_energy_carrier_input": ["market", "market group"],
        "heat_or_steam_utility": ["market", "market group", "production"],
        "industrial_gas": ["market", "market group"],
        "carbon_dioxide_feedstock": ["market", "production"],
        "bulk_mineral_feedstock": ["market", "production", "operation"],
        "freight_transport": ["market", "market group"],
        "water_supply": ["market", "market group"],
        "waste_treatment_or_disposal": ["market", "treatment"],
        "biomass_residue_feedstock": ["market", "production"],
        "catalyst_or_process_reagent": ["market", "production"],
        "lubricant_or_auxiliary_material": ["market", "production"],
        "metal_or_metal_catalyst": ["market", "production"],
        "infrastructure_or_capital_equipment": ["market", "production"],
        "commodity_chemical": ["market", "production"],
        "cementitious_material": ["market", "production"],
        "bitumen_or_asphalt_material": ["market", "production"],
        "aggregate_chemical_input": ["market", "production"],
        "aggregate_material_input": ["market", "production"],
        "aggregate_packaging_material_input": ["market", "production"],
        "aggregate_construction_material_input": ["market", "production"],
        "aggregate_agrochemical_input": ["market", "production"],
        "pulp_or_paper_feedstock": ["market", "production"],
        "paper_chemical_auxiliary": ["market", "production"],
        "water_treatment_chemical_auxiliary": ["market", "production"],
        "converting_packaging_auxiliary": ["market", "production"],
        "bio_process_input_or_biocatalyst": ["market", "production"],
        "biosphere_emission": ["biosphere_flow"],
        "structural_non_input": ["structural_non_input"],
    }.get(family, ["market", "production"])

    electricity_generation_route = ""
    if family == "electricity":
        electricity_generation_route = explicit_electricity_generation_route(identity, identity)
        if electricity_generation_route:
            target_semantic_family = "electricity_generation_route_supply"
            expected_provider_type = ["production", "market", "market group"]
            query_terms = _electricity_generation_route_queries(electricity_generation_route)

    proxy_allowed = family not in {"generic_technosphere_input", "structural_non_input", "biosphere_emission"}
    if not bool(contract.get("direct_allowed", True)) or contract.get("route_type") == ROUTE_UNKNOWN_REVIEW:
        proxy_allowed = True
    profile = {
        "provider_family_contract": contract,
        "provider_family": family,
        "target_reference_product": source_alignment_explicit_target_identity(record, policy) or None,
        "primary_family": contract.get("primary_family"),
        "secondary_family": contract.get("secondary_family"),
        "route_type": contract.get("route_type"),
        "canonical_targets": list(contract.get("canonical_targets") or []),
        "direct_allowed": bool(contract.get("direct_allowed", True)),
        "proxy_policy": contract.get("proxy_policy"),
        "unknown_fallback": bool(contract.get("unknown_fallback")),
        "aggregate_flow": bool(contract.get("aggregate_flow")),
        "aggregate_proxy_policy": contract.get("aggregate_proxy_policy"),
        "exact_aggregate_provider_terms": list(contract.get("exact_aggregate_provider_terms") or []),
        "component_proxy_terms": list(contract.get("component_proxy_terms") or []),
        "central_proxy_strategy": contract.get("central_proxy_strategy"),
        "sensitivity_proxy_candidates": list(contract.get("sensitivity_proxy_candidates") or []),
        "aggregate_flow_audit": contract.get("aggregate_flow_audit"),
        "family_gap_audit": contract.get("family_gap_audit"),
        "contract_alignment_status": "aligned" if family == norm(policy.get("semantic_class")) else "contract_overrides_inferred_semantic_class",
        "contract_alignment_reason": "provider_family_contract_is_authoritative_for_search_and_selector_hints",
        "target_semantic_family": target_semantic_family,
        "expected_provider_type": expected_provider_type,
        "require_market_dataset": False if electricity_generation_route else family in {"electricity", "fuel_or_energy_carrier_input", "industrial_gas", "freight_transport", "water_supply"},
        "allow_generation_dataset": bool(electricity_generation_route),
        "electricity_generation_route": electricity_generation_route,
        "preferred_query_terms": query_terms,
        "preferred_reference_terms": reference_terms[:8],
        "forbidden_terms": forbidden_terms,
        "proxy_allowed": proxy_allowed,
        "proxy_family": family if proxy_allowed else None,
        "fallback_provider_strategy": {
            "fertilizer_or_nutrient": "fertilizer_or_nutrient_family_only",
            "agrochemical_or_pesticide": "generic_pesticide_unspecified_proxy",
            "electricity": "market_utility_supply",
        "bulk_mineral_feedstock": "bulk_mineral_feedstock_supply",
        "fuel_or_energy_carrier_input": "fuel_or_energy_carrier_supply",
        "bitumen_or_asphalt_material": "bitumen_or_asphalt_material_supply",
        "aggregate_chemical_input": "aggregate_chemical_proxy_with_review",
        "aggregate_material_input": "aggregate_material_proxy_with_review",
        "aggregate_packaging_material_input": "aggregate_packaging_material_proxy_with_review",
        "aggregate_construction_material_input": "aggregate_construction_material_proxy_with_review",
        "aggregate_agrochemical_input": "aggregate_agrochemical_proxy_with_review",
        "industrial_gas": "industrial_gas_supply",
        "carbon_dioxide_feedstock": "carbon_dioxide_feedstock_supply",
        "cementitious_material": "cementitious_material_supply",
        "freight_transport": "freight_transport_service",
        "biosphere_emission": "biosphere_flow_mapping",
        "structural_non_input": "not_external_provider",
        "pulp_or_paper_feedstock": "pulp_or_paper_feedstock_family_proxy_with_review",
        "paper_chemical_auxiliary": "paper_chemical_auxiliary_proxy_with_review",
        "water_treatment_chemical_auxiliary": "water_treatment_chemical_auxiliary_proxy_with_review",
        "converting_packaging_auxiliary": "converting_packaging_auxiliary_proxy_with_review",
    }.get(family, "family_aligned_generic_supply"),
        "category_contract": "fertilizer_identity_preserving_proxy_guard" if family == "fertilizer_or_nutrient" else None,
        "required_identity_terms": _required_identity_terms_for_family(family, identity),
        "forbidden_identity_terms": forbidden_terms[:8],
        "alignment_notes": [
            "provider_family_contract_used_to_normalize_strategy_hints",
            "no_case_specific_branching",
        ],
    }
    if contract.get("route_type") == ROUTE_UNKNOWN_REVIEW or contract.get("unknown_fallback"):
        profile["required_identity_terms"] = []
    if contract.get("aggregate_flow"):
        profile["required_identity_terms"] = []
    if family == "source_alignment_avoided_product_credit":
        # The generated exchange label often contains audit words such as
        # "avoided", "credit", "crude", or "co-product".  Candidate identity
        # must be judged against the configured avoided-product query instead.
        profile["required_identity_terms"] = [
            str(x)
            for x in (source_credit_profile.get("required_identity_terms") or [])
            if str(x).strip()
        ]
        profile["source_credit_identity_profile"] = dict(source_credit_profile)
        profile["source_alignment_credit_family"] = source_credit_profile.get("credit_family")
    if contract.get("direct_allowed") is False and family in {
        "paper_chemical_auxiliary",
        "water_treatment_chemical_auxiliary",
        "generic_technosphere_input",
        "aggregate_chemical_input",
        "aggregate_material_input",
        "aggregate_packaging_material_input",
        "aggregate_construction_material_input",
        "aggregate_agrochemical_input",
    }:
        profile["required_identity_terms"] = []
    if family == "freight_transport":
        mode = _transport_mode(identity)
        if mode:
            profile["transport_mode"] = mode
            profile["required_identity_terms"] = _dedupe_preserve_order(
                _transport_mode_terms(mode)[:1]
                + [x for x in profile["required_identity_terms"] if x not in {"natural", "gas"}]
            )[:8]
            profile["required_transport_mode_terms"] = _transport_mode_terms(mode)
        else:
            profile["transport_mode"] = "lorry"
            profile["required_identity_terms"] = ["transport", "freight", "lorry"]
            profile["required_transport_mode_terms"] = _transport_mode_terms("lorry")
    elif family == "industrial_gas":
        gas = _first_matching_identity(str(identity), ELEMENTAL_INDUSTRIAL_GASES)
        if gas:
            profile["required_identity_terms"] = [gas]
            profile["simple_identity_token"] = gas
    elif family == "carbon_dioxide_feedstock":
        profile["required_identity_terms"] = ["carbon", "dioxide"]
        profile["simple_identity_token"] = "carbon dioxide"
    if family == "fertilizer_or_nutrient":
        profile["proxy_risk"] = "medium"
        profile["requires_user_review_later"] = True
    elif family == "agrochemical_or_pesticide":
        profile["proxy_risk"] = "high"
        profile["requires_user_review_later"] = True
    elif family in {"electricity", "fuel_or_energy_carrier_input", "industrial_gas", "carbon_dioxide_feedstock", "freight_transport"}:
        profile["proxy_risk"] = "medium"
    elif family == "circulating_cooling_water":
        profile["proxy_risk"] = "high"
        profile["requires_user_review_later"] = True
    elif family in {"paper_chemical_auxiliary", "water_treatment_chemical_auxiliary", "converting_packaging_auxiliary", "pulp_or_paper_feedstock", "cementitious_material"}:
        profile["proxy_risk"] = "high" if family != "pulp_or_paper_feedstock" else "medium"
        profile["requires_user_review_later"] = True
    elif contract.get("aggregate_flow"):
        profile["proxy_risk"] = "high"
        profile["requires_user_review_later"] = True
        profile["aggregate_review_only"] = True
    elif contract.get("route_type") == ROUTE_UNKNOWN_REVIEW or not bool(contract.get("direct_allowed", True)):
        profile["proxy_risk"] = "high"
        profile["requires_user_review_later"] = True
        profile["unknown_review_only"] = True
    else:
        profile["proxy_risk"] = "low" if family in {"water_supply", "biomass_residue_feedstock"} else "medium"
    return profile


def align_strategy_hints_to_provider_contract(
    strategy_hints: dict[str, Any] | None,
    *,
    record: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hints = dict(strategy_hints or {})
    profile = build_contract_aligned_hint_profile(record, policy)

    # Contract-aligned fields are authoritative.  Caller-provided hints remain
    # as trace data, but they must not override the operational family profile.
    hints["provider_family_contract"] = profile["provider_family_contract"]
    hints["provider_family"] = profile["provider_family"]
    hints["primary_family"] = profile.get("primary_family")
    hints["secondary_family"] = profile.get("secondary_family")
    hints["route_type"] = profile.get("route_type")
    hints["canonical_targets"] = list(profile.get("canonical_targets") or [])
    hints["direct_allowed"] = bool(profile.get("direct_allowed", True))
    hints["proxy_policy"] = profile.get("proxy_policy")
    hints["unknown_fallback"] = bool(profile.get("unknown_fallback"))
    hints["aggregate_flow"] = bool(profile.get("aggregate_flow"))
    hints["aggregate_proxy_policy"] = profile.get("aggregate_proxy_policy")
    hints["exact_aggregate_provider_terms"] = list(profile.get("exact_aggregate_provider_terms") or [])
    hints["component_proxy_terms"] = list(profile.get("component_proxy_terms") or [])
    hints["central_proxy_strategy"] = profile.get("central_proxy_strategy")
    hints["sensitivity_proxy_candidates"] = list(profile.get("sensitivity_proxy_candidates") or [])
    if profile.get("aggregate_flow_audit"):
        hints["aggregate_flow_audit"] = profile.get("aggregate_flow_audit")
    if profile.get("family_gap_audit"):
        hints["family_gap_audit"] = profile.get("family_gap_audit")
    hints["contract_alignment_status"] = profile["contract_alignment_status"]
    hints["contract_alignment_reason"] = profile["contract_alignment_reason"]
    hints["target_semantic_family"] = profile["target_semantic_family"]
    hints["require_market_dataset"] = bool(profile.get("require_market_dataset"))
    hints["allow_generation_dataset"] = bool(profile.get("allow_generation_dataset"))
    if profile.get("electricity_generation_route"):
        hints["electricity_generation_route"] = profile.get("electricity_generation_route")
    if profile.get("target_reference_product"):
        hints["target_reference_product"] = profile.get("target_reference_product")
    hints["expected_provider_type"] = list(profile["expected_provider_type"])
    hints["preferred_candidate_patterns"] = list(profile["preferred_query_terms"])
    hints["preferred_reference_terms"] = list(profile["preferred_reference_terms"])
    hints["forbidden_candidate_patterns"] = list(profile["forbidden_terms"])
    hints["forbidden_terms"] = list(profile["forbidden_terms"])
    hints["proxy_allowed"] = bool(profile["proxy_allowed"])
    hints["proxy_family"] = profile["proxy_family"]
    hints["fallback_provider_strategy"] = profile["fallback_provider_strategy"]
    if profile.get("category_contract"):
        hints["category_contract"] = profile["category_contract"]
    hints["required_identity_terms"] = list(profile["required_identity_terms"])
    hints["forbidden_identity_terms"] = list(profile["forbidden_identity_terms"])
    hints["provider_family_hint_profile"] = profile

    # Keep traceable context and original hints without letting them drive the
    # deterministic search/query contract.
    hints["original_strategy_hints"] = dict(strategy_hints or {})
    return hints


def classify_provider_families(text: Any) -> set[str]:
    t = norm(text)
    families: set[str] = set()
    for fam, spec in FAMILY_TERMS.items():
        if fam in {"generic_technosphere_input", "structural_non_input"}:
            continue
        if contains_any(t, spec.get("provider") or ()):
            families.add(fam)
    if not families and ("market for" in t or "market group for" in t or "production" in t):
        families.add("generic_technosphere_input")
    return families


def _looks_like_market_dataset(text: Any) -> bool:
    t = norm(text)
    return t.startswith("market for ") or t.startswith("market group for ")


def _candidate_reference_product(candidate: dict[str, Any] | None) -> str:
    if not isinstance(candidate, dict):
        return ""
    return str(
        candidate.get("reference_product_name")
        or candidate.get("reference_product")
        or candidate.get("provider_reference_product")
        or ""
    )


def _activity_name(candidate: dict[str, Any] | None) -> str:
    if not isinstance(candidate, dict):
        return ""
    if candidate.get("activity_name"):
        return str(candidate.get("activity_name") or "")
    name = str(candidate.get("name") or candidate.get("provider_name") or candidate.get("canonical_provider_name") or "")
    if name:
        return name
    candidate_name = str(candidate.get("candidate_name") or "")
    if "|" in candidate_name:
        return candidate_name.split("|", 1)[0].strip()
    return candidate_name


def _bitumen_context_allows_pitch_proxy(contract: dict[str, Any] | None) -> bool:
    if not isinstance(contract, dict):
        return False
    if contract.get("aluminum_electrolysis_bitumen_pitch_proxy"):
        return True
    return norm(contract.get("proxy_policy")) == "aluminum_electrolysis_bitumen_pitch_proxy_review"


def _aluminum_pitch_proxy_candidate_match(provider_text: Any, reference_product: Any = "") -> bool:
    full = norm(provider_text)
    ref = norm(reference_product)
    if contains_any(full, (
        "despergent",
        "despergents",
        "dispersant",
        "surfactant",
        "paper production",
        "paper chemical",
        "printing ink",
        "adhesive",
    )):
        return False
    if ref == "pitch":
        return True
    return contains_any(full, (
        "market for pitch | pitch",
        "pitch production, petroleum refinery operation",
    ))


def _supply_activity_domain_gate(
    family: str,
    candidate: dict[str, Any] | None,
    *,
    target_identity: str = "",
    contract: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Reject wrong activity domains before identity/geography can rescue them."""
    family = norm(family)
    activity = norm(_activity_name(candidate))
    full = norm(candidate_text(candidate))
    reasons: list[str] = []

    if family == "electricity":
        if any(x in activity for x in ("treatment of", "wastewater", "waste water", "sewage", "sludge", "landfill", "incineration")):
            return False, ["activity_domain_mismatch:electricity_candidate_is_waste_or_treatment_activity"]
        if not (
            _looks_like_market_dataset(activity)
            or activity.startswith("electricity production")
            or activity.startswith("electricity voltage transformation")
            or activity.startswith("electricity,")
            or activity.startswith("electricity ")
            or " production mix" in activity
            or " residual mix" in activity
            or " import from " in activity
            or "electricity supply" in activity
        ):
            return False, ["activity_domain_mismatch:electricity_requires_market_or_power_supply_activity"]
        reasons.append("activity_domain:electricity_market_or_power_supply")

    if family in {"water_supply", "circulating_cooling_water", "fuel_or_energy_carrier_input", "heat_or_steam_utility", "industrial_gas", "carbon_dioxide_feedstock"}:
        if any(x in activity for x in ("treatment of", "wastewater", "waste water", "sewage", "sludge", "landfill", "incineration")):
            return False, [f"activity_domain_mismatch:{family}_candidate_is_waste_or_treatment_activity"]
        if family == "water_supply" and any(x in full for x in ("sludge", "wastewater", "waste water", "sewage", "landfill", "incineration")):
            return False, ["activity_domain_mismatch:water_supply_candidate_is_waste_or_sludge_provider"]
        if family == "carbon_dioxide_feedstock" and contains_any(full, ("biosphere", "emission", "to air", "to water", "to soil")):
            return False, ["activity_domain_mismatch:carbon_dioxide_feedstock_candidate_is_biosphere_or_emission"]
        if family == "heat_or_steam_utility":
            ref_l = norm(_candidate_reference_product(candidate))
            if any(x in full for x in ("passenger car", "vehicle production", "transport, passenger", "transport, freight", "market for transport", "machinery production")):
                return False, ["activity_domain_mismatch:heat_or_steam_requires_heat_or_steam_supply_not_vehicle_or_transport_service"]
            if activity.startswith("heat production") or activity.startswith("steam production") or activity.startswith("market for heat") or activity.startswith("market for steam") or contains_any(ref_l, ("heat", "steam")):
                reasons.append("activity_domain:heat_or_steam_supply")
            else:
                return False, ["activity_domain_mismatch:heat_or_steam_requires_heat_or_steam_supply"]
            fuel_constraint = _heat_or_steam_fuel_constraint(target_identity)
            if fuel_constraint and not _heat_provider_satisfies_fuel_constraint(full, fuel_constraint):
                return False, [f"activity_domain_mismatch:heat_or_steam_requires_{fuel_constraint.replace(' ', '_')}_provider"]
        if family == "fuel_or_energy_carrier_input":
            ref_l = norm(_candidate_reference_product(candidate))
            target_l = norm(target_identity)
            target_is_heat_service = contains_any(
                target_l,
                (
                    "heat",
                    "steam",
                    "thermal energy",
                    "biomass energy",
                    "bioenergy",
                    "biomass heat",
                ),
            )
            candidate_is_heat_service = activity.startswith("heat production") or activity.startswith("steam production")
            if any(x in full for x in ("passenger car", "vehicle production", "transport, passenger", "transport, freight", "market for transport", "machinery production")):
                return False, ["activity_domain_mismatch:fuel_input_requires_fuel_or_heat_supply_not_vehicle_or_transport_service"]
            if any(x in activity for x in ("burned in", "combustion of")) and not contains_any(ref_l, ("heat", "steam")):
                return False, ["activity_domain_mismatch:fuel_input_requires_supply_dataset_not_combustion_activity"]
            if candidate_is_heat_service and not target_is_heat_service:
                return False, ["activity_domain_mismatch:fuel_input_requires_fuel_market_not_heat_or_steam_production"]
            if activity.startswith("market for ") or activity.startswith("market group for ") or (
                candidate_is_heat_service and target_is_heat_service
            ):
                reasons.append("activity_domain:fuel_or_energy_supply")

    if family in {"commodity_chemical", "solvent_or_organic_chemical", "metal_or_metal_catalyst", "bulk_mineral_feedstock"}:
        if any(x in activity for x in ("treatment of", "wastewater", "sewage", "landfill", "incineration")):
            return False, [f"activity_domain_mismatch:{family}_candidate_is_waste_or_treatment_activity"]

    if family == "bitumen_or_asphalt_material":
        if any(x in activity for x in ("treatment of", "wastewater", "sewage", "landfill", "incineration", "road construction")):
            return False, ["activity_domain_mismatch:bitumen_candidate_is_service_or_waste_activity"]
        if contains_any(full, BITUMEN_SPECIALTY_PRODUCT_TERMS):
            return False, ["activity_domain_mismatch:ordinary_bitumen_candidate_is_specialty_bitumen_product"]
        if _bitumen_context_allows_pitch_proxy(contract):
            if _aluminum_pitch_proxy_candidate_match(full, _candidate_reference_product(candidate)):
                reasons.append("activity_domain:aluminum_electrolysis_pitch_proxy_supply")
            else:
                return False, ["activity_domain_mismatch:aluminum_electrolysis_pitch_proxy_requires_pitch_supply"]
        elif not any(x in full for x in ("bitumen", "asphalt")):
            return False, ["activity_domain_mismatch:bitumen_requires_bitumen_or_asphalt_provider"]
        else:
            reasons.append("activity_domain:bitumen_or_asphalt_supply")

    if family in {
        "aggregate_chemical_input",
        "aggregate_material_input",
        "aggregate_packaging_material_input",
        "aggregate_construction_material_input",
        "aggregate_agrochemical_input",
    }:
        if any(x in activity for x in ("treatment of", "wastewater", "waste water", "sewage", "sludge", "landfill", "incineration")):
            return False, [f"activity_domain_mismatch:{family}_candidate_is_waste_or_treatment_activity"]
        if any(x in full for x in ("transport, freight", "market for electricity", "market group for electricity", "natural gas")):
            return False, [f"activity_domain_mismatch:{family}_candidate_is_cross_family_supply"]
        reasons.append("activity_domain:aggregate_provider_or_component_proxy")

    if family == "freight_transport":
        if any(x in activity for x in ("treatment of", "production", "market for electricity", "market group for electricity")) and "transport" not in full:
            return False, ["activity_domain_mismatch:freight_transport_requires_transport_activity"]

    if family == "water_treatment_chemical_auxiliary":
        if any(x in activity for x in ("tap water production", "water production", "treatment of", "wastewater", "waste water", "sewage", "sludge", "landfill", "incineration", "surface treatment", "mechanical treatment")):
            return False, ["activity_domain_mismatch:water_treatment_chemical_requires_chemical_supply_not_service_or_waste"]
        if not (
            _looks_like_market_dataset(activity)
            or any(x in full for x in ("aluminium sulfate", "aluminum sulfate", "polyaluminium chloride", "sodium hypochlorite", "neutralising agent", "neutralizing agent", "chemical, inorganic", "ion-exchanger"))
        ):
            return False, ["activity_domain_mismatch:water_treatment_chemical_requires_known_proxy_chemical"]
        reasons.append("activity_domain:water_treatment_chemical_supply_or_canonical_proxy")

    return True, reasons




def _normalize_polymer_identity_tokens(token_set: set[str]) -> set[str]:
    polymer_tokens = {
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
    form_tokens = {"resin", "granulate", "granulates", "granule", "granules", "pellet", "pellets"}
    if token_set & polymer_tokens:
        return {token for token in token_set if token not in form_tokens}
    return token_set

def _identity_compatible(target_identity: str, provider_text: str) -> tuple[bool, list[str]]:
    target_tokens = significant_tokens(target_identity)
    provider_tokens = significant_tokens(provider_text)
    overlap = target_tokens & provider_tokens
    if overlap:
        return True, ["identity_token_overlap:" + ",".join(sorted(overlap)[:6])]
    target_l = norm(target_identity)
    provider_l = norm(provider_text)
    for abbr, expansions in CHEMICAL_ABBREVIATION_EQUIVALENTS.items():
        if abbr in target_l and any(expansion in provider_l for expansion in expansions):
            return True, ["identity_abbreviation_equivalence:" + abbr]
    for source, proxies in FUNCTIONAL_PROXY_EQUIVALENTS.items():
        if source in target_l and any(proxy in provider_l for proxy in proxies):
            return True, ["functional_proxy_equivalence:" + source]

    return False, ["missing_identity_overlap"]


def _reference_identity_compatible(
    family: str,
    target_identity: str,
    reference_product: str,
    provider_text: str,
    contract: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    family = norm(family)
    target_l = norm(target_identity)
    provider_l = norm(provider_text)

    if family == "water_supply":
        if contains_any(provider_l, ("acid", "hydroxide", "sludge", "wwt", "wastewater", "waste water", "sewage")):
            return False, ["water_supply_provider_contains_non_supply_material_or_wastewater_terms"]
        target_requests_treated = _water_contract_requests_treated_water(
            contract,
            target_identity=target_l,
        )
        if not target_requests_treated and contains_any(reference_product, TREATED_WATER_PROVIDER_TERMS):
            return False, ["water_supply_treated_water_not_requested_by_flow_identity"]
        allowed_reference_terms = ["tap water", "market for water", "groundwater", "surface water", "process water", "irrigation"]
        if target_requests_treated:
            allowed_reference_terms.extend(TREATED_WATER_PROVIDER_TERMS)
        if contains_any(reference_product, tuple(allowed_reference_terms)):
            return True, ["water_supply_reference_product_match"]
        return False, ["missing_water_supply_reference_product_match"]

    if family == "heat_or_steam_utility":
        ref_l = norm(reference_product)
        if contains_any(provider_l, ("transport, freight", "vehicle production", "passenger car", "electricity")):
            return False, ["heat_or_steam_provider_contains_wrong_service_terms"]
        fuel_constraint = str((contract or {}).get("heat_or_steam_fuel_constraint") or _heat_or_steam_fuel_constraint(target_l))
        if fuel_constraint and not _heat_provider_satisfies_fuel_constraint(provider_l, fuel_constraint):
            return False, [f"heat_or_steam_provider_missing_{norm(fuel_constraint).replace(' ', '_')}_fuel_identity"]
        if contains_any(ref_l, ("heat", "steam")) or contains_any(provider_l, ("heat production", "steam production", "market for heat", "market for steam")):
            return True, ["heat_or_steam_reference_product_match"]
        return False, ["missing_heat_or_steam_reference_product_match"]

    if _chemical_feedstock_candidate_has_downstream_product_form(
        family=family,
        target_identity=target_l,
        provider_text=provider_l,
        reference_product=reference_product,
    ):
        return False, ["chemical_feedstock_candidate_is_downstream_polymer_or_resin_product"]

    if family == "bitumen_or_asphalt_material":
        if contains_any(provider_l, (
            "treatment of",
            "waste",
            "waste asphalt",
            "waste bitumen",
            "landfill",
            "incineration",
            "road construction",
            "acrylic binder",
            "laminating service",
            *BITUMEN_SPECIALTY_PRODUCT_TERMS,
        )):
            return False, ["bitumen_provider_contains_service_waste_or_non_bitumen_binder_terms"]
        if _bitumen_context_allows_pitch_proxy(contract):
            if _aluminum_pitch_proxy_candidate_match(provider_l, reference_product):
                return True, ["aluminum_electrolysis_bitumen_pitch_proxy_reference_match"]
            return False, ["missing_aluminum_electrolysis_pitch_proxy_reference_product_match"]
        if contains_any(provider_l, ("bitumen", "asphalt")):
            return True, ["bitumen_or_asphalt_reference_or_activity_match"]
        return False, ["missing_bitumen_or_asphalt_reference_product_match"]

    if family == "waste_treatment_or_disposal":
        reference_l = norm(reference_product)
        service_ok = True
        service_reason = "waste_treatment_service_unspecified"
        if _looks_like_wastewater_service_identity(target_l):
            service_ok = contains_any(provider_l, ("wastewater", "waste water", "sewage", "effluent")) and contains_any(provider_l, ("treatment", "disposal"))
            service_reason = "waste_treatment_service_match:wastewater_treatment"
        elif "sanitary landfill" in target_l:
            service_ok = "sanitary landfill" in provider_l
            service_reason = "waste_treatment_service_match:sanitary_landfill"
        elif "inert material landfill" in target_l:
            service_ok = "inert material landfill" in provider_l
            service_reason = "waste_treatment_service_match:inert_material_landfill"
        elif "landfill" in target_l:
            service_ok = "landfill" in provider_l
            service_reason = "waste_treatment_service_match:landfill"
        elif "incineration" in target_l or "incinerat" in target_l:
            service_ok = "incinerat" in provider_l
            service_reason = "waste_treatment_service_match:incineration"
        if not service_ok:
            return False, ["waste_treatment_service_mismatch:" + service_reason.rsplit(":", 1)[-1]]

        if _looks_like_wastewater_service_identity(target_l):
            if contains_any(provider_l, ("wastewater", "waste water", "sewage", "effluent")):
                return True, [service_reason, "waste_treatment_waste_type_match:wastewater"]
            return False, ["waste_treatment_waste_type_mismatch:wastewater"]
        if _looks_like_hydrocarbon_or_solvent_waste_identity(target_l):
            if (
                ("sanitary landfill" in target_l or "landfill" in target_l)
                and contains_any(provider_l, ("process-specific burdens", "sanitary landfill", "landfill"))
                and not contains_any(reference_l, ("municipal solid waste", "inert waste", "wood ash", "ash"))
            ):
                return True, [service_reason, "waste_treatment_service_proxy:hydrocarbon_or_solvent_to_generic_landfill"]
            compatible = contains_any(provider_l, (
                "refinery sludge",
                "waste mineral oil",
                "spent solvent",
                "hazardous waste",
                "oil",
                "hydrocarbon",
                "petroleum",
                "refinery",
                "solvent",
            ))
            incompatible = contains_any(reference_l, ("municipal solid waste", "inert waste", "wood ash", "ash"))
            if not compatible or incompatible:
                return False, ["waste_treatment_waste_type_mismatch:hydrocarbon_or_solvent_waste"]
            return True, [service_reason, "waste_treatment_waste_type_match:hydrocarbon_or_solvent_waste"]
        if _looks_like_ash_or_mineral_waste_identity(target_l):
            if contains_any(provider_l, ("ash", "inert", "mineral waste", "bottom ash", "fly ash")):
                return True, [service_reason, "waste_treatment_waste_type_match:ash_or_mineral_waste"]
            return False, ["waste_treatment_waste_type_mismatch:ash_or_mineral_waste"]
        if "inert" in target_l:
            if "inert" not in provider_l and "inert" not in norm(reference_product):
                return False, ["waste_treatment_waste_type_mismatch:inert"]
            return True, [service_reason, "waste_treatment_waste_type_match:inert"]
        if "municipal" in target_l or "solid waste" in target_l:
            if "waste" not in norm(reference_product):
                return False, ["waste_treatment_waste_type_mismatch:solid_waste"]
            return True, [service_reason, "waste_treatment_waste_type_match:solid_waste"]
        return True, [service_reason, "waste_treatment_family_proxy_match"]

    if family == "circulating_cooling_water":
        if contains_any(provider_l, ("tap water", "fresh water", "groundwater", "surface water")):
            return False, ["circulating_cooling_water_requires_source_alignment_or_reuse_boundary_contract"]
        if contains_any(reference_product, ("circulating cooling water", "recirculating cooling water", "recycled cooling water")):
            return True, ["circulating_cooling_water_reference_product_match"]
        return False, ["missing_circulating_cooling_water_reference_product_match"]

    if family == "bulk_mineral_feedstock" and contains_any(target_l, ("silica sand", "quartz sand")):
        if contains_any(provider_l, ("silica sand", "quartz sand")):
            return True, ["reference_product_identity_match:silica_sand_or_quartz_sand"]
        return False, ["bulk_mineral_identity_mismatch:silica_sand_requires_silica_or_quartz_sand"]

    if family == "carbon_graphite_electrode":
        if contains_any(provider_l, ("battery", "lithium", "lithium-ion", "lithium ion", "lic6", "negative electrode", "positive electrode")):
            return False, ["carbon_graphite_electrode_mismatch:battery_electrode_provider"]
        if contains_any(provider_l, ("graphite electrode", "carbon electrode", "market for graphite", "graphite production", " graphite", "petroleum coke", "carbon black")):
            return True, ["functional_proxy_equivalence:graphite_electrode_to_carbon_material"]
        return False, ["missing_graphite_or_carbon_electrode_proxy_identity"]

    if family == "metal_or_metal_catalyst":
        target_tokens = tokens(target_l)
        if target_tokens & {"alloy", "alloys"} or "ferroalloy" in target_l or "ferroalloys" in target_l:
            if contains_any(provider_l, (
                "ferroalloy",
                "ferromanganese",
                "ferrosilicon",
                "ferrochromium",
                "ferronickel",
                "ferroniobium",
                "iron-nickel-chromium alloy",
            )):
                return True, ["functional_proxy_equivalence:ferroalloy_to_steelmaking_alloy_component"]
            return False, ["missing_ferroalloy_or_metal_alloy_proxy_identity"]

    if family == "fuel_or_energy_carrier_input" and "coke oven gas" in target_l:
        if "coke oven gas" in provider_l:
            return True, ["reference_product_identity_match:coke_oven_gas"]
        return False, ["industrial_byproduct_gas_mismatch:coke_oven_gas_must_not_silently_map_to_natural_gas"]

    if family == "fuel_or_energy_carrier_input" and "coke breeze" in target_l:
        if "petroleum coke" in provider_l:
            return False, ["solid_fuel_proxy_mismatch:coke_breeze_must_not_map_to_petroleum_coke"]
        if "coke breeze" in provider_l:
            return True, ["reference_product_identity_match:coke_breeze"]
        if norm(reference_product) == "coke":
            return True, ["functional_proxy_equivalence:coke_breeze_to_coke"]
        return False, ["missing_required_identity_or_reviewed_proxy:coke_breeze_or_coke"]

    if family == "fuel_or_energy_carrier_input" and ("landfill gas" in target_l or "landfill methane" in target_l):
        if contains_any(provider_l, ("landfill", "biogas", "biomethane", "methane from waste")) and not contains_any(provider_l, ("sanitary landfill", "process-specific burdens", "treatment of", "municipal solid waste", "inert waste")):
            return True, ["functional_proxy_equivalence:landfill_gas_to_biogas_or_biomethane"]
        return False, ["fuel_identity_mismatch:landfill_gas_requires_biogas_or_biomethane_supply"]

    if family == "fuel_or_energy_carrier_input" and ("gasoline" in target_l or "petrol" in target_l):
        ref_l = norm(reference_product)
        if contains_any(ref_l, ("petrol", "gasoline")) and not contains_any(provider_l, ("passenger car", "vehicle", "transport", "petroleum coke", "petroleum refinery", "petroleum refinery operation")):
            return True, ["reference_product_identity_match:gasoline_or_petrol"]
        return False, ["fuel_identity_mismatch:gasoline_requires_petrol_or_gasoline_supply"]

    if family == "fuel_or_energy_carrier_input" and ("lpg" in target_l or "liquefied petroleum gas" in target_l):
        ref_l = norm(reference_product)
        if contains_any(ref_l, ("liquefied petroleum gas", " lpg", "(lpg)", "propane")) and not contains_any(provider_l, ("passenger car", "vehicle", "transport")):
            return True, ["reference_product_identity_match:lpg_or_propane"]
        return False, ["fuel_identity_mismatch:lpg_requires_lpg_or_propane_supply"]

    if family == "fuel_or_energy_carrier_input" and ("biomass energy" in target_l or "bioenergy" in target_l or "biomass heat" in target_l):
        ref_l = norm(reference_product)
        if contains_any(provider_l, ("ethanol", "methanol", "biodiesel", "petrol", "diesel", "market for biomass", "market for wood chips")):
            return False, ["energy_service_mismatch:biomass_energy_requires_heat_or_steam_not_biomass_feedstock_or_biofuel_product"]
        if contains_any(provider_l, ("heat production", "steam production", "heat, from", "heat, district or industrial")) and contains_any(provider_l, ("wood", "biomass", "chips", "residue")):
            return True, ["reference_product_identity_match:biomass_heat_energy_service"]
        if contains_any(ref_l, ("heat", "steam")) and contains_any(provider_l, ("wood", "biomass", "chips", "residue")):
            return True, ["reference_product_identity_match:biomass_heat_energy_service"]
        return False, ["energy_service_mismatch:biomass_energy_requires_heat_or_steam_provider"]

    if family in {"electricity", "electricity_grid_mix"}:
        ref_l = norm(reference_product)
        activity = norm(_activity_name({"activity_name": provider_l}))
        if contains_any(ref_l, ("aluminium industry", "aluminum industry", "cobalt industry", "coal mining", "internal use", "renewable energy products")):
            return False, ["electricity_supply_scope_mismatch:industry_specific_or_special_product_market"]
        if contains_any(provider_l, ("transmission network", "distribution network", "network construction", "maintenance, transmission")):
            return False, ["electricity_supply_scope_mismatch:grid_infrastructure_not_electricity_supply"]
        if "electricity" in ref_l and (
            activity.startswith("market for electricity")
            or activity.startswith("market group for electricity")
            or "electricity supply" in activity
            ):
            return True, ["electricity_market_supply_reference_match"]

    if family == "commodity_chemical" and (
        contains_any(target_l, ("calcium oxide", "quicklime")) or "cao" in tokens(target_l)
    ):
        if contains_any(provider_l, ("quicklime", "calcium oxide")) or "cao" in tokens(provider_l):
            return True, ["reference_product_identity_match:calcium_oxide_quicklime"]
        return False, ["missing_required_identity_in_reference_product:calcium_oxide_or_quicklime"]

    if family == "commodity_chemical" and contains_any(target_l, ("sodium carbonate", "soda ash", "na2co3")):
        if contains_any(provider_l, ("sodium carbonate", "soda ash", "na2co3")):
            return True, ["reference_product_identity_match:sodium_carbonate_soda_ash"]
        return False, ["missing_required_identity_in_reference_product:sodium_carbonate_or_soda_ash"]

    for source, proxies in FUNCTIONAL_PROXY_EQUIVALENTS.items():
        if source in target_l and any(proxy in provider_l for proxy in proxies):
            return True, ["functional_proxy_equivalence:" + source]
    ref_tokens = significant_tokens(reference_product)
    target_tokens = significant_tokens(target_identity)

    if family == "freight_transport":
        mode = _transport_mode(target_identity)
        mode_terms = _transport_mode_terms(mode)
        if mode_terms and not contains_any(provider_text, mode_terms):
            return False, ["transport_mode_mismatch:" + str(mode)]
        return True, ["transport_mode_match:" + str(mode or "unspecified")]

    if family == "water_treatment_chemical_auxiliary":
        if contains_any(provider_l, ("tap water production", "water production", "mechanical treatment", "surface treatment", "sludge", "sewage", "wastewater", "waste water", "landfill", "incineration")):
            return False, ["water_treatment_chemical_provider_contains_wrong_service_or_waste_terms"]
        if contains_any(reference_product, ("aluminium sulfate", "aluminum sulfate", "polyaluminium chloride", "poly aluminium chloride", "sodium hypochlorite", "neutralising agent", "neutralizing agent", "chemical, inorganic", "ion-exchanger")):
            return True, ["water_treatment_chemical_reference_proxy_match"]
        if contains_any(provider_l, ("water treatment chemical", "water treatment chemicals")):
            return True, ["water_treatment_chemical_provider_family_match"]
        return False, ["missing_water_treatment_chemical_reference_proxy_match"]

    gas = _first_matching_identity(str(target_identity), ELEMENTAL_INDUSTRIAL_GASES)
    if family == "industrial_gas" and gas:
        if gas not in ref_tokens:
            return False, ["missing_required_identity_in_reference_product:" + gas]
        extra = ref_tokens - {gas} - BENIGN_STATE_TOKENS
        if extra:
            return False, ["extra_reference_product_identity_tokens:" + ",".join(sorted(extra)[:8])]
        return True, ["reference_product_identity_match:" + gas]

    if family == "carbon_dioxide_feedstock":
        if not CARBON_DIOXIDE_FEEDSTOCK_TERMS.issubset(ref_tokens):
            return False, ["missing_required_identity_in_reference_product:carbon_dioxide"]
        extra = ref_tokens - CARBON_DIOXIDE_FEEDSTOCK_TERMS - BENIGN_STATE_TOKENS - {"chemical", "industry"}
        if extra:
            return False, ["extra_reference_product_identity_tokens:" + ",".join(sorted(extra)[:8])]
        return True, ["reference_product_identity_match:carbon_dioxide"]

    if family == "bulk_mineral_feedstock":
        mineral_aliases = [
            ("sandstone", {"sand", "sandstone", "gravel", "stone", "crushed"}),
            ("crushed stone", {"stone", "crushed", "gravel"}),
            ("limestone", {"limestone"}),
            ("dolomite", {"dolomite"}),
            ("gypsum", {"gypsum"}),
            ("clay", {"clay"}),
            ("shale", {"clay", "shale"}),
            ("gravel", {"gravel", "stone", "crushed"}),
            ("sand", {"sand"}),
            ("stone", {"stone", "crushed", "gravel"}),
        ]
        for label, acceptable in mineral_aliases:
            if label in target_l:
                if not (ref_tokens & acceptable):
                    return False, ["missing_required_identity_in_reference_product:" + label]
                extra = ref_tokens - acceptable - BENIGN_STATE_TOKENS - BENIGN_MINERAL_FORM_TOKENS - {"market", "aggregate"}
                if extra and not (label == "sandstone" and extra <= {"production"}):
                    return False, ["extra_reference_product_identity_tokens:" + ",".join(sorted(extra)[:8])]
                return True, ["reference_product_identity_match:" + label]
        return True, ["bulk_mineral_family_match"]

    if family == "metal_or_metal_catalyst":
        mineral_aliases = [
            ("iron corrective", {"iron", "ore", "ores", "crude", "concentrate"}),
            ("iron ore", {"iron", "ore", "ores", "crude", "concentrate"}),
            ("iron ores", {"iron", "ore", "ores", "crude", "concentrate"}),
            ("iron pellet", {"iron", "pellet"}),
            ("bauxite", {"bauxite"}),
            ("alumina", {"alumina"}),
            ("limestone", {"limestone"}),
            ("dolomite", {"dolomite"}),
            ("gypsum", {"gypsum"}),
        ]
        for label, acceptable in mineral_aliases:
            if label in target_l:
                if not (ref_tokens & acceptable):
                    return False, ["missing_required_identity_in_reference_product:" + label]
                extra = ref_tokens - acceptable - BENIGN_STATE_TOKENS - BENIGN_MINERAL_FORM_TOKENS - {"market"}
                if extra and not (label.startswith("iron ore") and extra <= {"63", "46", "fe"}):
                    return False, ["extra_reference_product_identity_tokens:" + ",".join(sorted(extra)[:8])]
                return True, ["reference_product_identity_match:" + label]
        metal_elements = {"antimony", "cobalt", "titanium", "chromium", "nickel", "platinum", "palladium", "copper", "zinc", "manganese"}
        for metal in metal_elements:
            if metal in target_l and "oxide" in target_l:
                if metal in ref_tokens and "oxide" in ref_tokens:
                    extra = ref_tokens - {metal, "oxide"} - BENIGN_STATE_TOKENS
                    if extra:
                        return False, ["extra_reference_product_identity_tokens:" + ",".join(sorted(extra)[:8])]
                    return True, ["reference_product_identity_match:" + metal + "_oxide"]
                return False, ["missing_required_identity_in_reference_product:" + metal + "_oxide"]
        metal_aliases = [
            ("ferrosilicon", {"ferrosilicon", "silicon", "iron"}),
            ("silicon metal", {"silicon", "metallurgical", "grade"}),
            ("silicon", {"silicon", "metallurgical", "grade"}),
            ("antimony", {"antimony"}),
            ("cobalt", {"cobalt"}),
            ("titanium", {"titanium"}),
            ("chromium", {"chromium"}),
            ("nickel", {"nickel"}),
            ("platinum", {"platinum"}),
            ("palladium", {"palladium"}),
        ]
        for label, acceptable in metal_aliases:
            if label in target_l:
                if not (ref_tokens & acceptable):
                    return False, ["missing_required_identity_in_reference_product:" + label]
                extra = ref_tokens - acceptable - BENIGN_STATE_TOKENS
                if extra:
                    return False, ["extra_reference_product_identity_tokens:" + ",".join(sorted(extra)[:8])]
                return True, ["reference_product_identity_match:" + label]

    if family == "commodity_chemical" and "silica gel" in norm(target_identity):
        if contains_any(reference_product, ("silica gel", "activated silica")):
            return True, ["reference_product_identity_or_proxy_match:silica_gel_or_activated_silica"]
        return False, ["missing_required_identity_in_reference_product:silica_gel_or_activated_silica"]

    if family in {"commodity_chemical", "solvent_or_organic_chemical"} and target_tokens:
        provider_l = norm(provider_text)
        target_l = norm(target_identity)
        for abbr, expansions in CHEMICAL_ABBREVIATION_EQUIVALENTS.items():
            if abbr in target_l and any(expansion in provider_l for expansion in expansions):
                return True, ["reference_product_identity_abbreviation_equivalence:" + abbr]
        target_tokens = _normalize_polymer_identity_tokens(set(target_tokens))
        ref_tokens = _normalize_polymer_identity_tokens(set(ref_tokens))
        missing = sorted(target_tokens - ref_tokens)
        if missing:
            return False, ["missing_required_identity_in_reference_product:" + ",".join(missing[:8])]
        if len(target_tokens) == 1:
            extra = ref_tokens - target_tokens - BENIGN_STATE_TOKENS
            if extra:
                return False, ["extra_reference_product_identity_tokens:" + ",".join(sorted(extra)[:8])]
        return True, ["reference_product_identity_match:" + ",".join(sorted(target_tokens)[:8])]

    return _identity_compatible(target_identity, provider_text)


def _aggregate_provider_role(contract: dict[str, Any], provider_text: str) -> tuple[str, list[str]]:
    if not contract.get("aggregate_flow"):
        return "", []
    text = norm(provider_text)
    exact_hits = [
        term for term in list(contract.get("exact_aggregate_provider_terms") or [])
        if norm(term) and norm(term) in text
    ]
    if exact_hits:
        return "exact_aggregate_provider", ["aggregate_exact_provider_terms:" + ",".join(exact_hits[:6])]
    component_hits = [
        term for term in list(contract.get("component_proxy_terms") or [])
        if norm(term) and norm(term) in text
    ]
    if component_hits:
        return "component_proxy_provider", ["aggregate_component_proxy_terms:" + ",".join(component_hits[:6])]
    return "unmatched_aggregate_provider", ["aggregate_provider_missing_exact_or_component_identity"]


def check_provider_family_compatibility(
    candidate: dict[str, Any] | None,
    contract: dict[str, Any] | None,
    *,
    record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return compatibility decision for a candidate/provider under a contract."""
    contract = contract if isinstance(contract, dict) else build_provider_family_contract(record, None)
    family = norm(contract.get("flow_family"))
    text = candidate_text(candidate)
    t = norm(text)
    reasons: list[str] = []
    warnings: list[str] = []

    if family == "structural_non_input":
        return {"compatible": True, "status": "not_applicable_structural", "provider_families": [], "reasons": ["structural_non_input_no_provider_required"], "warnings": []}

    if family == "source_alignment_avoided_product_credit":
        profile = contract.get("source_credit_identity_profile") if isinstance(contract.get("source_credit_identity_profile"), dict) else {}
        reference_product = ""
        unit = ""
        name = ""
        if isinstance(candidate, dict):
            name = str(candidate.get("activity_name") or candidate.get("name") or candidate.get("candidate_name") or "")
            reference_product = str(
                candidate.get("reference_product_name")
                or candidate.get("reference_product")
                or candidate.get("provider_reference_product")
                or ""
            )
            unit = str(candidate.get("reference_unit") or candidate.get("unit") or candidate.get("provider_unit") or "")
        source_credit_audit = source_credit_candidate_audit(
            profile,
            candidate_name=name,
            reference_product=reference_product,
            unit=unit,
        )
        if not source_credit_audit.get("ok"):
            return {
                "compatible": False,
                "status": "incompatible_source_credit_identity",
                "provider_families": sorted(classify_provider_families(t)),
                "reasons": ["source_credit_identity:" + str(source_credit_audit.get("status") or "mismatch")],
                "warnings": warnings,
                "contract": contract,
                "source_credit_identity_audit": source_credit_audit,
            }
        if any(x in t for x in ["transport", "sewage", "waste treatment", "equipment", "infrastructure"]):
            return {
                "compatible": False,
                "status": "incompatible_source_credit_provider_domain",
                "provider_families": sorted(classify_provider_families(t)),
                "reasons": ["source_credit_wrong_provider_domain"],
                "warnings": warnings,
                "contract": contract,
                "source_credit_identity_audit": source_credit_audit,
            }
        return {
            "compatible": True,
            "status": "compatible_source_credit_identity",
            "provider_families": sorted(classify_provider_families(t)),
            "reasons": ["source_credit_identity:" + str(source_credit_audit.get("status") or "match")],
            "warnings": warnings,
            "contract": contract,
            "source_credit_identity_audit": source_credit_audit,
        }

    if contract.get("route_type") == ROUTE_BIOSPHERE_FLOW:
        return {
            "compatible": False,
            "status": "biosphere_route_requires_biosphere_mapper_not_provider",
            "provider_families": sorted(classify_provider_families(t)),
            "reasons": ["biosphere_row_must_not_enter_technosphere_provider_selector"],
            "warnings": warnings,
            "contract": contract,
        }

    allowed_unit_dimensions = {
        norm(dim)
        for dim in (contract.get("unit_dimensions") or [])
        if norm(dim)
    }
    candidate_unit, candidate_unit_dimension = _candidate_unit_dimension(candidate)
    if allowed_unit_dimensions:
        unit_bridge = _provider_unit_bridge_allowed(
            family=family,
            contract=contract,
            candidate_unit_dimension=candidate_unit_dimension,
            allowed_unit_dimensions=allowed_unit_dimensions,
            candidate=candidate,
        )
        if unit_bridge:
            warnings.append(unit_bridge)
            candidate_unit_dimension = next(iter(allowed_unit_dimensions))
        if family == "freight_transport" and candidate_unit_dimension != "transport_service":
            return {
                "compatible": False,
                "status": "incompatible_provider_unit_dimension",
                "provider_families": sorted(classify_provider_families(t)),
                "reasons": [
                    "provider_unit_dimension_mismatch:freight_transport_requires_transport_service",
                ],
                "warnings": warnings,
                "contract": contract,
                "candidate_unit": candidate_unit,
                "candidate_unit_dimension": candidate_unit_dimension,
                "allowed_unit_dimensions": sorted(allowed_unit_dimensions),
            }
        if candidate_unit_dimension not in {"unknown"} and candidate_unit_dimension not in allowed_unit_dimensions:
            return {
                "compatible": False,
                "status": "incompatible_provider_unit_dimension",
                "provider_families": sorted(classify_provider_families(t)),
                "reasons": [
                    "provider_unit_dimension_mismatch:"
                    + candidate_unit_dimension
                    + "_not_in_"
                    + ",".join(sorted(allowed_unit_dimensions)),
                ],
                "warnings": warnings,
                "contract": contract,
                "candidate_unit": candidate_unit,
                "candidate_unit_dimension": candidate_unit_dimension,
                "allowed_unit_dimensions": sorted(allowed_unit_dimensions),
            }

    forbidden = list(contract.get("forbidden_provider_family_terms") or [])
    forbidden_hits = _terms_in_text(forbidden, t)
    if forbidden_hits:
        return {
            "compatible": False,
            "status": "incompatible_forbidden_provider_family",
            "provider_families": sorted(classify_provider_families(t)),
            "reasons": ["forbidden_provider_family_terms:" + ",".join(forbidden_hits[:8])],
            "warnings": warnings,
            "contract": contract,
        }

    ident = str(contract.get("flow_identity") or flow_identity(record, None))
    domain_ok, domain_reasons = _supply_activity_domain_gate(family, candidate, target_identity=ident, contract=contract)
    if not domain_ok:
        return {
            "compatible": False,
            "status": "incompatible_activity_domain",
            "provider_families": sorted(classify_provider_families(t)),
            "reasons": domain_reasons,
            "warnings": warnings,
            "contract": contract,
        }
    reasons.extend(domain_reasons)

    reference_product = ""
    if isinstance(candidate, dict):
        reference_product = str(
            candidate.get("reference_product_name")
            or candidate.get("reference_product")
            or candidate.get("provider_reference_product")
            or ""
        )
    if family in {"electricity", "electricity_grid_mix"}:
        electricity_scope_text = norm(" ".join([reference_product, _activity_name(candidate)]))
        if contains_any(
            electricity_scope_text,
            (
                "aluminium industry",
                "aluminum industry",
                "cobalt industry",
                "coal mining",
                "internal use",
                "renewable energy products",
            ),
        ):
            return {
                "compatible": False,
                "status": "incompatible_allowed_family_without_identity_match",
                "provider_families": sorted(classify_provider_families(t)),
                "reasons": ["electricity_supply_scope_mismatch:industry_specific_or_special_product_market"],
                "warnings": warnings,
                "contract": contract,
                "aggregate_provider_role": None,
            }
    if family == "electricity":
        reference_identity_ok, reference_identity_reasons = _reference_identity_compatible(family, ident, reference_product, t, contract)
        if not reference_identity_ok:
            return {
                "compatible": False,
                "status": "incompatible_allowed_family_without_identity_match",
                "provider_families": sorted(classify_provider_families(t)),
                "reasons": reference_identity_reasons,
                "warnings": warnings,
                "contract": contract,
            }
        allowed_hits = _terms_in_text(list(contract.get("allowed_provider_family_terms") or []), t)
        return {
            "compatible": True,
            "status": "compatible_allowed_provider_family_with_identity_overlap",
            "provider_families": sorted(classify_provider_families(t)),
            "reasons": reasons + ["allowed_provider_family_terms:" + ",".join(allowed_hits[:8] or ["electricity"])] + reference_identity_reasons,
            "warnings": warnings,
            "contract": contract,
            "aggregate_provider_role": None,
        }

    aggregate_role, aggregate_reasons = _aggregate_provider_role(contract, t)
    if contract.get("aggregate_flow") and aggregate_role == "unmatched_aggregate_provider":
        return {
            "compatible": False,
            "status": "incompatible_aggregate_provider_identity",
            "provider_families": sorted(classify_provider_families(t)),
            "reasons": aggregate_reasons,
            "warnings": warnings,
            "contract": contract,
            "aggregate_provider_role": aggregate_role,
        }
    if aggregate_role:
        reasons.extend(aggregate_reasons)
        warnings.append("aggregate_flow_candidate_is_review_proxy_not_exact_mapping")

    identity_ok, identity_reasons = _identity_compatible(ident, t)
    reference_identity_ok, reference_identity_reasons = _reference_identity_compatible(family, ident, reference_product, t, contract)
    required_terms = [str(x) for x in (contract.get("required_identity_terms") or []) if str(x).strip()]
    normalized_required_terms = list(
        _normalize_polymer_identity_tokens({norm(term) for term in required_terms if norm(term)})
    )
    required_identity_ok = bool(normalized_required_terms) and all(
        _contains_term(reference_product, term) or _contains_term(t, term)
        for term in normalized_required_terms
    )
    if _chemical_feedstock_candidate_has_downstream_product_form(
        family=family,
        target_identity=ident,
        provider_text=t,
        reference_product=reference_product,
    ):
        required_identity_ok = False
    if required_identity_ok and not reference_identity_ok:
        reference_identity_ok = True
        reference_identity_reasons = [
            "required_identity_terms_match:" + ",".join(normalized_required_terms[:8])
        ]

    allowed = list(contract.get("allowed_provider_family_terms") or [])
    allowed_hits = [term for term in allowed if norm(term) and norm(term) in t]
    if not allowed_hits and (
        contract.get("route_type") == ROUTE_UNKNOWN_REVIEW
        or contract.get("unknown_fallback")
        or contract.get("direct_allowed") is False
    ):
        generic_provider = any(x in t for x in ("market for", "market group for", "production", "treatment"))
        forbidden_unknown = _terms_in_text(forbidden, t)
        if generic_provider and not forbidden_unknown:
            return {
                "compatible": True,
                "status": "compatible_review_proxy_by_ontology_policy",
                "provider_families": sorted(classify_provider_families(t)),
                "reasons": reasons + ["ontology_non_direct_proxy_policy"],
                "warnings": warnings + ["non_direct_or_unknown_family_requires_review"],
                "contract": contract,
                "aggregate_provider_role": aggregate_role or None,
            }
    if allowed_hits:
        identity_sensitive_families = {
            "electricity",
            "electricity_grid_mix",
            "fuel_or_energy_carrier_input",
            "heat_or_steam_utility",
            "industrial_gas",
            "bulk_mineral_feedstock",
            "metal_or_metal_catalyst",
            "bitumen_or_asphalt_material",
            "carbon_graphite_electrode",
            "commodity_chemical",
            "solvent_or_organic_chemical",
            "freight_transport",
            "water_supply",
            "circulating_cooling_water",
            "water_treatment_chemical_auxiliary",
        }
        if family in identity_sensitive_families and not reference_identity_ok:
            return {
                "compatible": False,
                "status": "incompatible_allowed_family_without_identity_match",
                "provider_families": sorted(classify_provider_families(t)),
                "reasons": ["allowed_family_but_identity_mismatch:" + ",".join(allowed_hits[:8])] + reference_identity_reasons,
                "warnings": warnings,
                "contract": contract,
                "aggregate_provider_role": aggregate_role or None,
            }
        return {
            "compatible": True,
            "status": "compatible_allowed_provider_family_with_identity_overlap" if family in identity_sensitive_families else "compatible_allowed_provider_family",
            "provider_families": sorted(classify_provider_families(t)),
            "reasons": reasons + ["allowed_provider_family_terms:" + ",".join(allowed_hits[:8])] + (reference_identity_reasons if family in identity_sensitive_families else []),
            "warnings": warnings,
            "contract": contract,
            "aggregate_provider_role": aggregate_role or None,
        }

    # Generic and identity-sensitive fallback: require identity overlap for strict families.
    strict = bool(contract.get("strict_family_compatibility"))
    if strict:
        if reference_identity_ok:
            warnings.append("compatible_by_identity_overlap_without_family_term")
            return {
                "compatible": True,
                "status": "compatible_identity_overlap",
                "provider_families": sorted(classify_provider_families(t)),
                "reasons": reasons + reference_identity_reasons,
                "warnings": warnings,
                "contract": contract,
                "aggregate_provider_role": aggregate_role or None,
            }
        return {
            "compatible": False,
            "status": "incompatible_no_allowed_family_match",
            "provider_families": sorted(classify_provider_families(t)),
            "reasons": ["no_allowed_provider_family_match"] + reference_identity_reasons + identity_reasons,
            "warnings": warnings,
            "contract": contract,
            "aggregate_provider_role": aggregate_role or None,
        }

    # Non-strict generic inputs can pass, but keep audit.
    return {
        "compatible": True,
        "status": "compatible_generic_or_unrestricted",
        "provider_families": sorted(classify_provider_families(t)),
        "reasons": reasons + ["generic_contract_no_strict_family_required"],
        "warnings": warnings,
        "contract": contract,
        "aggregate_provider_role": aggregate_role or None,
    }


def candidate_sort_key(candidate: dict[str, Any]) -> tuple[Any, ...]:
    def f(key: str) -> float:
        try:
            return float(candidate.get(key) or 0.0)
        except Exception:
            return 0.0
    text = norm(candidate_text(candidate))
    activity = norm(_activity_name(candidate))
    ref = norm(_candidate_reference_product(candidate))
    exact_market_bonus = 0
    if activity.startswith("market for pesticide, unspecified") or activity.startswith("market group for pesticide, unspecified"):
        exact_market_bonus -= 5
    if activity.startswith("market for electricity, medium voltage") or activity.startswith("market group for electricity, medium voltage"):
        exact_market_bonus -= 4
    if "electricity, high voltage" in ref or "electricity, low voltage" in ref:
        exact_market_bonus += 2
    if any(x in text for x in ("passenger car", "transport, passenger", "vehicle production", "dewatering of ethanol", "market for biomass", "market for wood chips")):
        exact_market_bonus += 20
    return (-f("_combined_score"), -f("_policy_score"), exact_market_bonus, -f("retrieval_score"), text)


def choose_best_compatible_candidate(
    candidates: list[dict[str, Any]] | None,
    contract: dict[str, Any],
    *,
    record: dict[str, Any] | None = None,
) -> tuple[int | None, dict[str, Any] | None, list[dict[str, Any]]]:
    audits: list[dict[str, Any]] = []
    if not isinstance(candidates, list):
        return None, None, audits
    ranked = sorted([(i, c) for i, c in enumerate(candidates) if isinstance(c, dict)], key=lambda x: candidate_sort_key(x[1]))
    for i, c in ranked:
        audit = check_provider_family_compatibility(c, contract, record=record)
        audits.append({"index": i, "candidate": {k: c.get(k) for k in ["candidate_name", "activity_name", "reference_product_name", "reference_product", "location"]}, "audit": audit})
        if audit.get("compatible"):
            cc = dict(c)
            cc["provider_family_contract_audit"] = audit
            return i, cc, audits
    return None, None, audits


def attach_contract_to_policy(policy: dict[str, Any], record: dict[str, Any] | None = None) -> dict[str, Any]:
    pp = dict(policy or {})
    contract = build_provider_family_contract(record, pp)
    pp["provider_family_contract"] = contract
    pp["flow_family"] = contract.get("flow_family")
    pp["allowed_provider_family_terms"] = contract.get("allowed_provider_family_terms")
    pp["forbidden_provider_family_terms"] = contract.get("forbidden_provider_family_terms")
    pp["fallback_policy"] = contract.get("fallback_policy")
    pp["on_no_valid_provider"] = contract.get("on_no_valid_provider")
    return pp


def attach_contracts_to_policy_document(policy_doc: dict[str, Any], bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    out = dict(policy_doc or {})
    policies = out.get("policies") if isinstance(out.get("policies"), dict) else {}
    records = {}
    if isinstance(bundle, dict):
        recs = ((bundle.get("structured_lci") or {}).get("records") or []) if isinstance(bundle.get("structured_lci"), dict) else []
        records = {str(r.get("record_id")): r for r in recs if isinstance(r, dict) and r.get("record_id")}
    new_policies: dict[str, Any] = {}
    for rid, pol in policies.items():
        rec = records.get(str(rid), {})
        new_policies[str(rid)] = attach_contract_to_policy(pol if isinstance(pol, dict) else {}, rec)
    out["policies"] = new_policies
    out["provider_family_contract_schema"] = "provider_family_contract_v2_full_model"
    return out

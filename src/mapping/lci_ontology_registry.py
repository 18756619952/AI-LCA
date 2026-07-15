from __future__ import annotations

"""Open-world LCI exchange ontology used by mapping and optimization.

The registry is intentionally database-grounded but not case-specific. It gives
the pipeline a stable first pass over common LCI exchange types, and it provides
typed fallbacks when a new row cannot be placed into a precise secondary family.
"""

from dataclasses import asdict, dataclass, field
import re
from typing import Any


ROUTE_TECHNOSPHERE_PROVIDER = "technosphere_provider"
ROUTE_BIOSPHERE_FLOW = "biosphere_flow"
ROUTE_TRANSPORT_SERVICE = "transport_service"
ROUTE_WASTE_TREATMENT_SERVICE = "waste_treatment_service"
ROUTE_STRUCTURAL_OUTPUT = "structural_output"
ROUTE_SOURCE_CREDIT = "source_credit_provider"
ROUTE_UNKNOWN_REVIEW = "unknown_review"


@dataclass(frozen=True)
class OntologyFamily:
    primary_family: str
    secondary_family: str
    route_type: str
    aliases: tuple[str, ...] = ()
    identity_terms: tuple[str, ...] = ()
    canonical_targets: tuple[str, ...] = ()
    retrieval_queries: tuple[str, ...] = ()
    allowed_terms: tuple[str, ...] = ()
    forbidden_terms: tuple[str, ...] = ()
    unit_dimensions: tuple[str, ...] = ()
    direct_allowed: bool = True
    proxy_policy: str = "proxy_review"
    unknown_fallback: bool = False
    aggregate_flow: bool = False
    aggregate_proxy_policy: str = ""
    exact_aggregate_provider_terms: tuple[str, ...] = ()
    component_proxy_terms: tuple[str, ...] = ()
    central_proxy_strategy: str = ""
    sensitivity_proxy_candidates: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def token_set(value: Any) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", norm(value)) if t}


def contains_any(text: Any, terms: tuple[str, ...] | list[str] | set[str]) -> bool:
    t = norm(text)
    return any(term and norm(term) in t for term in terms)


def contains_bounded(text: Any, term: str) -> bool:
    """Match short identity terms without leaking into longer words."""
    t = norm(text)
    needle = norm(term)
    return bool(needle and re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", t))


def _is_source_alignment_credit_record(
    record: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
    text: str = "",
) -> bool:
    """Detect generated avoided-burden exchanges before structural labels fire."""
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
            text,
            record.get("semantic_class"),
            record.get("semantic_category"),
            policy.get("semantic_class"),
            policy.get("flow_family"),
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


def _fam(
    primary: str,
    secondary: str,
    route: str,
    *,
    aliases: tuple[str, ...] = (),
    identity_terms: tuple[str, ...] = (),
    canonical_targets: tuple[str, ...] = (),
    retrieval_queries: tuple[str, ...] = (),
    allowed_terms: tuple[str, ...] = (),
    forbidden_terms: tuple[str, ...] = (),
    unit_dimensions: tuple[str, ...] = (),
    direct_allowed: bool = True,
    proxy_policy: str = "proxy_review",
    unknown_fallback: bool = False,
    aggregate_flow: bool = False,
    aggregate_proxy_policy: str = "",
    exact_aggregate_provider_terms: tuple[str, ...] = (),
    component_proxy_terms: tuple[str, ...] = (),
    central_proxy_strategy: str = "",
    sensitivity_proxy_candidates: tuple[str, ...] = (),
    notes: str = "",
) -> OntologyFamily:
    return OntologyFamily(
        primary_family=primary,
        secondary_family=secondary,
        route_type=route,
        aliases=aliases,
        identity_terms=identity_terms,
        canonical_targets=canonical_targets,
        retrieval_queries=retrieval_queries or canonical_targets or identity_terms,
        allowed_terms=allowed_terms or canonical_targets or identity_terms,
        forbidden_terms=forbidden_terms,
        unit_dimensions=unit_dimensions,
        direct_allowed=direct_allowed,
        proxy_policy=proxy_policy,
        unknown_fallback=unknown_fallback,
        aggregate_flow=aggregate_flow,
        aggregate_proxy_policy=aggregate_proxy_policy,
        exact_aggregate_provider_terms=exact_aggregate_provider_terms,
        component_proxy_terms=component_proxy_terms,
        central_proxy_strategy=central_proxy_strategy,
        sensitivity_proxy_candidates=sensitivity_proxy_candidates,
        notes=notes,
    )


FAMILIES: tuple[OntologyFamily, ...] = (
    # Structural/output routes.
    _fam("structural", "structural_product_output", ROUTE_STRUCTURAL_OUTPUT, identity_terms=("product output", "co-product", "coproduct", "reference product", "avoided product"), direct_allowed=False, proxy_policy="not_external_provider"),
    _fam("structural", "avoided_product_credit", ROUTE_STRUCTURAL_OUTPUT, identity_terms=("avoided product", "credit", "substitution credit", "system expansion"), direct_allowed=False, proxy_policy="source_alignment_review"),
    _fam("source_alignment", "source_alignment_avoided_product_credit", ROUTE_SOURCE_CREDIT, identity_terms=("source alignment avoided product credit", "generated credit exchange", "avoided product credit"), canonical_targets=("market for avoided product", "avoided product production"), allowed_terms=("market for", "production"), unit_dimensions=("mass", "energy", "transport_service"), direct_allowed=True, proxy_policy="source_alignment_generated_credit_provider_required"),
    _fam("resource", "ambient_air_input", ROUTE_STRUCTURAL_OUTPUT, identity_terms=("air", "ambient air", "atmospheric air", "combustion air", "air for combustion", "air used for combustion", "air used for burning", "burning air", "intake air"), direct_allowed=False, proxy_policy="no_upstream_supply_burden"),

    # Biosphere/resource/land.
    _fam("biosphere", "biosphere_greenhouse_gas", ROUTE_BIOSPHERE_FLOW, identity_terms=("carbon dioxide", "co2", "methane", "ch4", "nitrous oxide", "n2o", "dinitrogen monoxide"), canonical_targets=("Carbon dioxide, fossil", "Carbon dioxide, biogenic", "Methane, fossil", "Methane, biogenic", "Dinitrogen monoxide"), allowed_terms=("air", "carbon dioxide", "methane", "nitrous oxide"), unit_dimensions=("mass",)),
    _fam("biosphere", "biosphere_fluorinated_greenhouse_gas", ROUTE_BIOSPHERE_FLOW, identity_terms=("tetrafluoromethane", "cf4", "hexafluoroethane", "c2f6", "perfluorocarbon", "pfc"), canonical_targets=("Tetrafluoromethane", "Hexafluoroethane"), allowed_terms=("air", "tetrafluoromethane", "hexafluoroethane", "perfluorocarbon"), unit_dimensions=("mass",), proxy_policy="assumption_review"),
    _fam("biosphere", "biosphere_acidifying_air_emission", ROUTE_BIOSPHERE_FLOW, identity_terms=("sulfur dioxide", "so2", "sulphur dioxide", "nitrogen oxides", "nox", "nitrogen dioxide", "no2", "ammonia", "nh3"), canonical_targets=("Sulfur dioxide", "Nitrogen oxides", "Ammonia"), allowed_terms=("air", "sulfur dioxide", "nitrogen oxides", "ammonia"), unit_dimensions=("mass",)),
    _fam("biosphere", "biosphere_halogen_acid_air_emission", ROUTE_BIOSPHERE_FLOW, identity_terms=("hydrogen fluoride", "hydrofluoric acid", "hf", "fluoride to air", "fluorides to air", "hydrogen chloride", "hydrochloric acid to air", "hcl", "hydrogen bromide", "hydrogen iodide"), canonical_targets=("Hydrogen fluoride", "Fluoride", "Hydrogen chloride", "Hydrogen bromide"), allowed_terms=("air", "hydrogen fluoride", "hydrofluoric acid", "fluoride", "hydrogen chloride", "hydrochloric acid", "halogen acid"), unit_dimensions=("mass",), proxy_policy="assumption_review"),
    _fam("biosphere", "biosphere_particulate_emission", ROUTE_BIOSPHERE_FLOW, identity_terms=("particulate", "particulates", "particulate matter", "pm2.5", "pm10", "dust"), canonical_targets=("Particulates, < 2.5 um", "Particulates, < 10 um", "Particulates, unspecified"), allowed_terms=("air", "particulate", "particulates"), unit_dimensions=("mass",), proxy_policy="assumption_review"),
    _fam("biosphere", "biosphere_voc_or_organic_air_emission", ROUTE_BIOSPHERE_FLOW, identity_terms=("nmvoc", "voc", "volatile organic", "benzene", "toluene", "pah", "polycyclic aromatic"), canonical_targets=("NMVOC, non-methane volatile organic compounds",), allowed_terms=("air", "nmvoc", "voc"), unit_dimensions=("mass",), proxy_policy="assumption_review"),
    _fam("biosphere", "biosphere_specific_organic_air_emission", ROUTE_BIOSPHERE_FLOW, identity_terms=("phenol", "1,4-dioxane", "dioxane", "biphenyl", "ethylene glycol", "acetaldehyde", "hydrocarbons, unspecified", "hydrocarbon emission"), canonical_targets=("Phenol", "1,4-Dioxane", "Biphenyl", "Ethylene glycol", "Acetaldehyde", "NMVOC, non-methane volatile organic compounds"), allowed_terms=("air", "phenol", "dioxane", "biphenyl", "ethylene glycol", "acetaldehyde", "hydrocarbon", "nmvoc"), unit_dimensions=("mass",), proxy_policy="assumption_review"),
    _fam("biosphere", "biosphere_specific_organic_water_emission", ROUTE_BIOSPHERE_FLOW, identity_terms=("phenol to water", "1,4-dioxane to water", "dioxane to water", "ethylene glycol to water", "acetaldehyde to water"), canonical_targets=("Phenol", "1,4-Dioxane", "Ethylene glycol", "Acetaldehyde"), allowed_terms=("water", "phenol", "dioxane", "ethylene glycol", "acetaldehyde"), unit_dimensions=("mass",), proxy_policy="assumption_review"),
    _fam("biosphere", "biosphere_oil_or_hydrocarbon_water_emission", ROUTE_BIOSPHERE_FLOW, identity_terms=("oils, unspecified", "oil to water", "petrol to water", "hydrocarbons to water", "petroleum hydrocarbons"), canonical_targets=("Oils, unspecified", "Hydrocarbons, unspecified"), allowed_terms=("water", "oil", "oils", "petrol", "hydrocarbon"), unit_dimensions=("mass",), proxy_policy="assumption_review"),
    _fam("biosphere", "biosphere_water_quality_indicator", ROUTE_BIOSPHERE_FLOW, identity_terms=("chemical oxygen demand", "cod", "biochemical oxygen demand", "bod", "bod5", "suspended solids", "tss"), canonical_targets=("COD, Chemical Oxygen Demand", "BOD5, Biological Oxygen Demand", "Suspended solids, unspecified"), retrieval_queries=("COD, Chemical Oxygen Demand", "BOD5, Biological Oxygen Demand", "Suspended solids, unspecified"), allowed_terms=("water", "cod", "bod", "suspended solids"), unit_dimensions=("mass",), proxy_policy="assumption_review"),
    _fam("biosphere", "biosphere_nutrient_water_emission", ROUTE_BIOSPHERE_FLOW, identity_terms=("nitrate", "phosphate", "phosphorus", "ammonium", "ammonia nitrogen", "nh3-n", "nh4", "nitrogen, total", "total nitrogen"), canonical_targets=("Nitrate", "Phosphate", "Phosphorus", "Ammonium, ion", "Ammonia", "Nitrogen"), allowed_terms=("water", "nitrate", "phosphate", "phosphorus", "ammonium", "ammonia", "nitrogen"), unit_dimensions=("mass",), proxy_policy="assumption_review"),
    _fam("biosphere", "biosphere_inorganic_ion_water_emission", ROUTE_BIOSPHERE_FLOW, identity_terms=("sulfate", "sulphate", "chloride to water", "fluoride to water"), canonical_targets=("Sulfate", "Chloride", "Fluoride"), allowed_terms=("water", "sulfate", "sulphate", "chloride", "fluoride"), unit_dimensions=("mass",), proxy_policy="assumption_review"),
    _fam("biosphere", "biosphere_metal_emission", ROUTE_BIOSPHERE_FLOW, identity_terms=("cadmium", "lead", "mercury", "chromium", "nickel", "copper", "zinc", "arsenic", "antimony"), canonical_targets=("Cadmium", "Lead", "Mercury", "Chromium", "Nickel", "Copper", "Zinc", "Arsenic", "Antimony"), allowed_terms=("air", "water", "soil"), unit_dimensions=("mass",), proxy_policy="assumption_review"),
    _fam("biosphere", "biosphere_pesticide_or_organic_soil_water_emission", ROUTE_BIOSPHERE_FLOW, identity_terms=("atrazine", "glyphosate", "acetamide", "pyridine", "pesticide to soil", "herbicide to soil"), allowed_terms=("soil", "water", "pesticide", "herbicide"), unit_dimensions=("mass",), proxy_policy="assumption_review"),
    _fam("resource", "resource_water_consumption", ROUTE_BIOSPHERE_FLOW, identity_terms=("water consumption", "water, natural origin", "groundwater", "surface water", "water input"), canonical_targets=("Water", "Water, unspecified natural origin"), allowed_terms=("water", "natural resource"), unit_dimensions=("mass", "volume"), proxy_policy="assumption_review"),
    _fam("land", "land_occupation_or_transformation", ROUTE_BIOSPHERE_FLOW, identity_terms=("land occupation", "land transformation", "land use", "transformation to", "occupation"), canonical_targets=("Transformation, to arable land, unspecified use", "Occupation, arable land"), allowed_terms=("land", "natural resource"), unit_dimensions=("area", "area_time"), proxy_policy="assumption_review"),

    # Energy/utilities.
    _fam("energy", "electricity_grid_mix", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("electricity", "power", "grid"), canonical_targets=("market group for electricity", "market for electricity", "electricity, medium voltage", "electricity, high voltage", "electricity, low voltage"), allowed_terms=("electricity", "market for electricity", "market group for electricity"), forbidden_terms=("operation, computer", "network construction", "electric bicycle", "treatment of", "waste treatment", "wastewater", "sewage", "sludge", "landfill", "incineration"), unit_dimensions=("energy",)),
    _fam("energy", "heat_or_steam_utility", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("heat", "steam", "district heat", "process heat"), canonical_targets=("market for heat", "market for steam", "heat production", "steam production"), allowed_terms=("heat", "steam"), forbidden_terms=("construction", "network"), unit_dimensions=("energy", "mass"), proxy_policy="proxy_review"),
    _fam("energy", "solid_fuel", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("coal", "hard coal", "anthracite", "coke", "coke breeze", "charcoal", "petroleum coke", "bituminous coal"), canonical_targets=("market for hard coal", "market for coke", "market for petroleum coke"), allowed_terms=("coal", "anthracite", "coke", "charcoal", "fuel"), forbidden_terms=("fertilizer", "transport"), unit_dimensions=("mass", "energy"), proxy_policy="identity_preserving_or_reviewed_energy_proxy"),
    _fam("energy", "liquid_fuel", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("diesel", "gasoline", "petrol", "fuel oil", "residual oil", "biodiesel", "ethanol fuel", "kerosene"), canonical_targets=("market for diesel", "market for petrol", "market for gasoline", "market for heavy fuel oil", "market for biodiesel"), allowed_terms=("diesel", "gasoline", "petrol", "fuel oil", "biodiesel", "fuel"), forbidden_terms=("lubricant", "solvent", "vehicle operation"), unit_dimensions=("mass", "volume", "energy")),
    _fam("energy", "gaseous_fuel", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("natural gas", "landfill gas", "landfill methane", "biogas", "biomethane", "methane fuel", "propane", "lpg", "liquefied petroleum gas", "coke oven gas"), canonical_targets=("market for natural gas", "market for biomethane", "market for biogas", "market for propane", "market for liquefied petroleum gas", "coke oven gas"), allowed_terms=("natural gas", "landfill gas", "biogas", "biomethane", "propane", "liquefied petroleum gas", "coke oven gas", "gas"), forbidden_terms=("pipeline construction", "lubricant", "solvent"), unit_dimensions=("mass", "volume", "energy"), proxy_policy="identity_preserving_only_for_industrial_byproduct_gas"),
    _fam("energy", "industrial_gas_input", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("hydrogen", "nitrogen", "oxygen", "argon", "compressed air"), canonical_targets=("market for hydrogen", "market for nitrogen", "market for oxygen", "market for argon", "market for compressed air"), allowed_terms=("hydrogen", "nitrogen", "oxygen", "argon", "industrial gas", "compressed air"), forbidden_terms=("fertilizer", "pesticide", "emission", "chemical oxygen demand", "biochemical oxygen demand"), unit_dimensions=("mass", "volume")),
    _fam("chemical", "carbon_dioxide_feedstock", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("carbon dioxide", "co2"), canonical_targets=("market for carbon dioxide, liquid", "market for carbon dioxide, in chemical industry", "carbon dioxide production, liquid"), retrieval_queries=("market for carbon dioxide, liquid", "market for carbon dioxide", "carbon dioxide, liquid", "carbon dioxide production"), allowed_terms=("carbon dioxide", "co2", "liquid", "chemical industry", "market for"), forbidden_terms=("emission", "emissions", "to air", "to water", "to soil", "biosphere", "sequestration", "storage", "transport", "pipeline"), unit_dimensions=("mass",), proxy_policy="proxy_review"),
    _fam("energy", "refrigerant_input", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("refrigerant", "r134a", "r410a", "ammonia refrigerant"), canonical_targets=("market for refrigerant",), allowed_terms=("refrigerant",), forbidden_terms=("refrigeration machine", "equipment"), unit_dimensions=("mass",), proxy_policy="proxy_review"),

    # Transport/services.
    _fam("transport", "road_freight_transport", ROUTE_TRANSPORT_SERVICE, identity_terms=("transport", "freight", "lorry", "truck", "road"), canonical_targets=("market for transport, freight, lorry", "transport, freight, lorry"), allowed_terms=("transport", "freight", "lorry", "truck", "road"), forbidden_terms=("vehicle production", "road construction"), unit_dimensions=("transport_service",)),
    _fam("transport", "rail_freight_transport", ROUTE_TRANSPORT_SERVICE, identity_terms=("transport", "freight", "rail", "train", "railway"), canonical_targets=("market for transport, freight train", "transport, freight train"), allowed_terms=("transport", "freight", "rail", "train", "railway"), forbidden_terms=("vehicle production", "railway construction"), unit_dimensions=("transport_service",)),
    _fam("transport", "water_freight_transport", ROUTE_TRANSPORT_SERVICE, identity_terms=("transport", "freight", "ship", "barge", "inland waterway", "sea", "ocean"), canonical_targets=("market for transport, freight, sea", "transport, freight, sea", "transport, freight, ocean", "transport, freight, inland waterways, barge"), allowed_terms=("transport", "freight", "ship", "barge", "sea", "ocean", "inland waterway"), forbidden_terms=("ship production", "port construction"), unit_dimensions=("transport_service",)),
    _fam("transport", "pipeline_transport", ROUTE_TRANSPORT_SERVICE, identity_terms=("pipeline transport", "pipe line transport", "transport by pipeline"), canonical_targets=("market for transport, pipeline", "transport, pipeline", "market for transport, freight, pipeline", "transport, freight, pipeline"), allowed_terms=("transport", "pipeline"), forbidden_terms=("pipeline construction",), unit_dimensions=("transport_service",)),
    _fam("transport", "air_freight_transport", ROUTE_TRANSPORT_SERVICE, identity_terms=("air freight", "air transport", "aircraft freight"), canonical_targets=("market for transport, freight, aircraft", "transport, freight, aircraft"), allowed_terms=("transport", "freight", "aircraft", "air"), forbidden_terms=("aircraft production", "airport construction"), unit_dimensions=("transport_service",)),

    # Water and treatment services.
    _fam("water", "circulating_cooling_water", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("circulating cooling water", "recirculating cooling water", "recycled cooling water"), retrieval_queries=("circulating cooling water", "recirculating cooling water"), allowed_terms=("circulating cooling water", "recirculating cooling water", "recycled cooling water"), forbidden_terms=("tap water", "fresh water", "groundwater", "surface water", "wastewater", "sewage"), unit_dimensions=("mass", "volume"), direct_allowed=False, proxy_policy="source_alignment_or_reuse_boundary_contract_required"),
    _fam("water", "water_supply", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("water", "fresh water", "tap water", "process water", "cooling water", "deionized water", "deionised water", "demineralized water", "demineralised water", "groundwater", "surface water"), canonical_targets=("market for tap water", "tap water production", "market for water", "water, completely softened"), allowed_terms=("water", "tap water", "groundwater", "surface water", "process water", "demineralized", "demineralised", "deionized", "deionised"), forbidden_terms=("acid", "hydroxide", "sludge", "wastewater", "sewage", "water treatment chemical"), unit_dimensions=("mass", "volume")),
    _fam("water", "wastewater_treatment_service", ROUTE_WASTE_TREATMENT_SERVICE, identity_terms=("wastewater treatment", "waste water treatment", "sewage treatment", "effluent treatment"), canonical_targets=("treatment of wastewater", "market for wastewater treatment", "sewage treatment"), allowed_terms=("wastewater", "waste water", "sewage", "treatment"), forbidden_terms=("tap water production", "water supply"), unit_dimensions=("mass", "volume"), proxy_policy="proxy_review"),

    # Chemicals.
    _fam("chemical", "commodity_inorganic_chemical", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("acid", "hydroxide", "oxide", "carbonate", "chloride", "sulfate", "sulphate", "nitrate", "phosphate", "salt", "fluoride salt", "cryolite", "lime", "quicklime", "calcium oxide", "cao", "soda ash", "sodium hydroxide", "potassium hydroxide", "naoh", "koh", "koh solution"), canonical_targets=("market for sodium hydroxide", "market for potassium hydroxide", "market for sulfuric acid", "market for hydrochloric acid", "market for soda ash", "market for lime", "market for quicklime", "market for cryolite"), allowed_terms=("acid", "hydroxide", "oxide", "carbonate", "chloride", "sulfate", "sulphate", "fluoride", "cryolite", "chemical", "lime", "quicklime", "calcium oxide", "cao", "soda ash", "sodium hydroxide", "potassium hydroxide", "naoh", "koh"), forbidden_terms=("pesticide", "transport", "waste treatment"), unit_dimensions=("mass",)),
    _fam("chemical", "silica_or_silicate_chemical", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("silica gel", "sio2", "silicon dioxide", "activated silica", "silica sand", "silica fume", "silica support", "silica adsorbent"), canonical_targets=("market for activated silica", "activated silica production", "market for silica sand", "silica sand production"), retrieval_queries=("market for activated silica", "activated silica", "silica gel", "sio2", "silicon dioxide", "market for silica sand"), allowed_terms=("silica", "activated silica", "silica gel", "sio2", "silicon dioxide", "silica sand", "silica fume", "silica support", "silica adsorbent"), forbidden_terms=("activated carbon", "sodium methoxide", "potassium methoxide", "methoxide", "methylate", "diethanolamine", "transport", "waste treatment"), unit_dimensions=("mass",), proxy_policy="proxy_review"),
    _fam("chemical", "commodity_organic_chemical", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("methanol", "ethanol", "ethylene", "propylene", "benzene", "toluene", "formaldehyde", "acetic acid", "organic chemical"), canonical_targets=("market for methanol", "market for ethanol", "market for ethylene", "market for propylene", "market for benzene", "market for toluene"), allowed_terms=("methanol", "ethanol", "ethylene", "propylene", "benzene", "toluene", "organic chemical"), forbidden_terms=("pesticide", "transport", "waste treatment"), unit_dimensions=("mass",)),
    _fam("chemical", "industrial_solvent", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("solvent", "hexane", "acetone", "isopropanol", "isopropyl alcohol", "toluene solvent", "diethanolamine", "ethanolamine", "alkanolamine", "monoethanolamine", "triethanolamine"), canonical_targets=("market for hexane", "market for acetone", "market for isopropanol", "market for diethanolamine", "market for ethanolamine", "market for solvent"), allowed_terms=("solvent", "hexane", "acetone", "isopropanol", "toluene", "diethanolamine", "ethanolamine", "alkanolamine", "monoethanolamine", "triethanolamine"), forbidden_terms=("fuel", "combustion", "waste treatment"), unit_dimensions=("mass",)),
    _fam("material", "lubricant_input", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("lubricant", "lubricants", "lubricating oil", "auxiliary oil"), canonical_targets=("market for lubricating oil", "lubricating oil production"), allowed_terms=("lubricant", "lubricants", "lubricating oil", "oil, mineral"), forbidden_terms=("solvent", "hexane", "acetone", "fuel", "combustion", "waste treatment"), unit_dimensions=("mass", "volume"), proxy_policy="proxy_review"),
    _fam("chemical", "process_reagent_or_catalyst", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("catalyst", "reagent", "enzyme", "enzymes", "amylase", "alpha-amylase", "glucoamylase", "methoxide", "methylate", "activated carbon"), canonical_targets=("market for enzyme", "enzyme production", "market for alpha-amylase", "alpha-amylase production", "market for glucoamylase", "glucoamylase production", "market for sodium methoxide", "market for potassium methoxide", "market for activated carbon"), allowed_terms=("catalyst", "reagent", "enzyme", "enzymes", "amylase", "alpha-amylase", "glucoamylase", "methoxide", "methylate", "activated carbon", "chemical"), forbidden_terms=("fertilizer", "pesticide", "transport"), unit_dimensions=("mass",), proxy_policy="proxy_review"),
    _fam("chemical", "water_treatment_coagulant", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("aluminium sulfate", "aluminum sulfate", "polyaluminium chloride", "coagulant", "flocculant"), canonical_targets=("market for aluminium sulfate", "market for polyaluminium chloride", "market for flocculant"), allowed_terms=("aluminium sulfate", "aluminum sulfate", "polyaluminium chloride", "coagulant", "flocculant"), forbidden_terms=("tap water production", "mechanical treatment", "surface treatment", "residue", "storage tank"), unit_dimensions=("mass",), proxy_policy="proxy_review"),
    _fam("chemical", "water_treatment_neutralizing_agent", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("neutralising agent", "neutralizing agent", "sodium hydroxide", "lime for water treatment", "ph adjustment"), canonical_targets=("market for neutralising agent, sodium hydroxide-equivalent", "market for sodium hydroxide", "market for lime"), allowed_terms=("neutralising agent", "neutralizing agent", "sodium hydroxide", "lime", "water treatment"), forbidden_terms=("tap water production", "mechanical treatment", "surface treatment", "residue"), unit_dimensions=("mass",), proxy_policy="proxy_review"),
    _fam("chemical", "water_treatment_disinfectant", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("sodium hypochlorite", "chlorine", "ozone", "disinfectant"), canonical_targets=("market for sodium hypochlorite", "market for chlorine", "market for ozone"), allowed_terms=("sodium hypochlorite", "chlorine", "ozone", "disinfectant", "water treatment"), forbidden_terms=("tap water production", "mechanical treatment", "surface treatment", "residue"), unit_dimensions=("mass",), proxy_policy="proxy_review"),
    _fam("chemical", "generic_chemical_aggregate", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("chemicals", "process chemicals", "auxiliary chemicals", "chemical inputs", "additives", "reagents and additives", "catalysts and additives", "consumables"), canonical_targets=("market for chemical, organic", "market for chemical, inorganic", "chemical production, organic", "chemical production, inorganic"), retrieval_queries=("market for chemical, organic", "market for chemical, inorganic", "chemical production", "process chemicals", "chemical inputs"), allowed_terms=("chemical", "chemical, organic", "chemical, inorganic", "additive", "reagent", "catalyst", "market for"), forbidden_terms=("electricity", "natural gas", "transport", "freight", "waste treatment", "landfill", "incineration", "sludge"), unit_dimensions=("mass",), direct_allowed=False, proxy_policy="proxy_review", aggregate_flow=True, aggregate_proxy_policy="prefer_exact_aggregate_provider_then_reviewed_component_proxy", exact_aggregate_provider_terms=("market for chemical, organic", "market for chemical, inorganic", "chemical production, organic", "chemical production, inorganic", "market for chemical"), component_proxy_terms=("additive", "reagent", "catalyst", "solvent", "chemical"), central_proxy_strategy="generic_chemical_aggregate_proxy", sensitivity_proxy_candidates=("market for chemical, organic", "market for chemical, inorganic")),
    _fam("chemical", "water_treatment_generic_chemical", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("chemicals for water treatment", "water treatment chemicals", "chemicals water treatment"), canonical_targets=("market for chemical, inorganic", "market for aluminium sulfate", "market for neutralising agent, sodium hydroxide-equivalent", "market for sodium hypochlorite"), allowed_terms=("water treatment", "aluminium sulfate", "polyaluminium chloride", "sodium hypochlorite", "neutralising agent", "chemical, inorganic", "chemical"), forbidden_terms=("tap water production", "water production", "mechanical treatment", "surface treatment", "residue", "storage tank", "impact extrusion", "sludge", "sewage", "wastewater", "waste water", "landfill", "incineration"), unit_dimensions=("mass",), direct_allowed=False, proxy_policy="proxy_review", aggregate_flow=True, aggregate_proxy_policy="prefer_exact_aggregate_provider_then_reviewed_component_proxy", exact_aggregate_provider_terms=("market for chemical, inorganic", "water treatment chemicals", "chemicals for water treatment"), component_proxy_terms=("aluminium sulfate", "polyaluminium chloride", "sodium hypochlorite", "neutralising agent"), central_proxy_strategy="water_treatment_chemical_aggregate_proxy", sensitivity_proxy_candidates=("market for aluminium sulfate", "market for sodium hypochlorite", "market for neutralising agent, sodium hydroxide-equivalent")),
    _fam("chemical", "paper_chemical_generic_aggregate", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("chemicals, paper production", "paper production chemicals", "chemicals paper production"), canonical_targets=("market for chemical, organic", "market for chemical, inorganic", "market for retention aid, for paper production", "market for rosin size, for paper production", "market for alkylketene dimer sizing agent, for paper production", "market for optical brighteners, for paper production"), allowed_terms=("chemical", "chemical, organic", "chemical, inorganic", "paper production", "retention aid", "rosin size", "sizing agent", "deinking emulsion", "optical brighteners", "pitch despergents"), forbidden_terms=("sludge", "electricity", "natural gas", "transport", "waste treatment"), unit_dimensions=("mass",), direct_allowed=False, proxy_policy="proxy_review", aggregate_flow=True, aggregate_proxy_policy="prefer_exact_aggregate_provider_then_reviewed_component_proxy", exact_aggregate_provider_terms=("paper production chemicals", "paper chemicals", "market for chemical, organic", "market for chemical, inorganic", "market for chemical"), component_proxy_terms=("retention aid", "rosin size", "sizing agent", "alkylketene dimer", "optical brighteners", "deinking emulsion"), central_proxy_strategy="paper_chemical_aggregate_proxy", sensitivity_proxy_candidates=("market for retention aid, for paper production", "market for rosin size, for paper production", "market for alkylketene dimer sizing agent, for paper production", "market for optical brighteners, for paper production")),
    _fam("chemical", "paper_retention_aid", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("retention aid",), canonical_targets=("market for retention aid, for paper production",), allowed_terms=("retention aid", "paper production"), forbidden_terms=("sludge", "waste treatment"), unit_dimensions=("mass",)),
    _fam("chemical", "paper_sizing_agent", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("rosin size", "sizing agent", "alkylketene dimer"), canonical_targets=("market for rosin size, for paper production", "market for alkylketene dimer sizing agent, for paper production"), allowed_terms=("rosin size", "sizing agent", "alkylketene dimer", "paper production"), forbidden_terms=("sludge", "waste treatment"), unit_dimensions=("mass",)),

    # Materials/feedstocks/agriculture.
    _fam("material", "pulp_or_paper_feedstock", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("pulp", "kraft pulp", "sulfate pulp", "sulphate pulp", "bctmp", "deinked pulp", "paper pulp"), canonical_targets=("market for sulfate pulp", "sulfate pulp production, from hardwood, bleached", "sulfate pulp production, from softwood, bleached", "market for chemi-thermomechanical pulp", "market for deinked pulp, wet lap"), allowed_terms=("pulp", "sulfate pulp", "sulphate pulp", "chemi-thermomechanical pulp", "deinked pulp"), forbidden_terms=("electricity", "transport", "sludge"), unit_dimensions=("mass",)),
    _fam("material", "polymer_resin", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("polyethylene", "polypropylene", "polystyrene", "polyvinyl chloride", "pet", "hdpe", "ldpe", "resin", "granulate"), canonical_targets=("market for polyethylene, high density, granulate", "market for polyethylene terephthalate, granulate", "market for polypropylene, granulate", "market for polystyrene, high impact"), allowed_terms=("polyethylene", "polypropylene", "polyvinyl", "polystyrene", "polyethylene terephthalate", "granulate", "resin"), forbidden_terms=("ethylene oxide", "ethylene dichloride", "waste treatment"), unit_dimensions=("mass",)),
    _fam("material", "petrochemical_monomer_or_intermediate", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("ethylene", "propylene", "terephthalic acid", "purified terephthalic acid", "isophthalic acid", "aromatic dicarboxylic acid", "pta", "ethylene glycol", "monoethylene glycol", "meg", "paraxylene", "px"), canonical_targets=("market for ethylene", "market for propylene", "market for purified terephthalic acid", "market for isophthalic acid", "market for ethylene glycol", "market for paraxylene"), allowed_terms=("ethylene", "propylene", "terephthalic acid", "purified terephthalic acid", "isophthalic acid", "aromatic dicarboxylic acid", "pta", "ethylene glycol", "monoethylene glycol", "meg", "paraxylene", "px"), forbidden_terms=("polyethylene terephthalate", "polyethylene", "polyester resin", "unsaturated polyester", "polymer", "resin", "granulate", "waste treatment"), unit_dimensions=("mass",)),
    _fam("material", "bulk_mineral_feedstock", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("sandstone", "sand", "gravel", "stone", "crushed stone", "limestone", "dolomite", "gypsum", "clay", "shale", "marl", "chalk", "basalt", "trap rock", "diabase", "gabbro", "granite", "aggregate"), canonical_targets=("market for sand", "sand production", "market for gravel, crushed", "gravel production, crushed", "market for stone, crushed", "market for basalt", "basalt quarry operation", "market for limestone, crushed", "limestone quarry operation", "market for dolomite", "market for gypsum", "gypsum quarry operation", "clay pit operation"), retrieval_queries=("market for sand", "sand production", "market for gravel, crushed", "gravel production, crushed", "market for stone, crushed", "market for basalt", "basalt quarry operation", "basalt", "diabase", "trap rock", "market for limestone, crushed", "limestone quarry operation", "market for dolomite", "market for gypsum", "gypsum quarry operation", "clay pit operation"), allowed_terms=("sandstone", "sand", "gravel", "stone", "limestone", "dolomite", "gypsum", "clay", "shale", "marl", "chalk", "basalt", "trap rock", "diabase", "gabbro", "granite", "aggregate"), forbidden_terms=("transport", "infrastructure construction", "treatment of", "waste", "residue", "slag", "ash", "bottom ash", "fly ash", "refractory", "metal", "steel", "aluminium", "aluminum", "copper", "antimony"), unit_dimensions=("mass",)),
    _fam("material", "metal_or_mineral_feedstock", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("aluminium", "aluminum", "steel", "iron", "copper", "antimony", "bauxite", "alumina", "ore", "silicon metal", "ferrosilicon", "silicon"), canonical_targets=("market for aluminium", "market for steel", "market for copper", "market for antimony", "market for bauxite", "market for alumina", "market for silicon, metallurgical grade", "silicon production, metallurgical grade", "market for silicon", "market for ferrosilicon"), retrieval_queries=("market for silicon, metallurgical grade", "silicon production, metallurgical grade", "market for ferrosilicon", "ferrosilicon production", "market for aluminium", "market for steel", "market for copper", "market for antimony", "market for bauxite", "market for alumina"), allowed_terms=("aluminium", "aluminum", "steel", "iron", "copper", "antimony", "bauxite", "alumina", "ore", "silicon", "ferrosilicon"), forbidden_terms=("transport", "infrastructure construction", "treatment of", "waste", "residue", "slag", "ash", "bottom ash", "fly ash", "refractory"), unit_dimensions=("mass",)),
    _fam("material", "cementitious_or_glass_material", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("cement", "clinker", "slag", "fly ash", "calcined clay", "glass", "cullet", "refractory", "refractory material"), canonical_targets=("market for cement", "clinker production", "market for slag", "market for fly ash", "market for packaging glass", "market for glass cullet", "market for refractory material, acid"), allowed_terms=("cement", "clinker", "slag", "fly ash", "calcined clay", "glass", "cullet", "refractory", "refractory material"), forbidden_terms=("building construction", "road construction", "transport"), unit_dimensions=("mass",)),
    _fam("material", "petroleum_bitumen_material", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("bitumen", "asphalt binder", "asphalt"), canonical_targets=("market for bitumen", "bitumen production", "market for asphalt"), allowed_terms=("bitumen", "asphalt", "petroleum product"), forbidden_terms=("transport", "road construction", "treatment of", "waste", "emission", "adhesive", "adhesive compound", "seal", "sealant", "emulsion", "cutback", "polymer modified", "modified bitumen", "roofing", "membrane", "mastic"), unit_dimensions=("mass",), proxy_policy="proxy_review"),
    _fam("material", "carbon_graphite_electrode", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("graphite electrode", "carbon electrode", "electric arc furnace electrode", "eaf electrode", "electrode"), canonical_targets=("market for graphite", "graphite production", "market for petroleum coke", "market for carbon black"), retrieval_queries=("graphite electrode", "carbon electrode", "electric arc furnace electrode", "eaf electrode", "market for graphite", "graphite production", "market for petroleum coke", "market for carbon black"), allowed_terms=("graphite", "carbon electrode", "graphite electrode", "petroleum coke", "carbon black"), forbidden_terms=("battery", "lithium", "lithium-ion", "lithium ion", "lic6", "negative electrode", "positive electrode", "cathode", "anode", "fertilizer", "fertiliser"), unit_dimensions=("mass",), direct_allowed=False, proxy_policy="proxy_review"),
    _fam("material", "steelmaking_ferroalloy_input", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("ferroalloy", "ferroalloys", "ferromanganese", "ferrosilicon", "ferrochromium", "ferronickel", "ferroniobium", "alloy", "alloys"), canonical_targets=("market for ferromanganese", "market for ferrosilicon", "market for ferrochromium", "market for ferronickel", "market for ferroniobium", "market for iron-nickel-chromium alloy"), retrieval_queries=("steelmaking ferroalloy", "ferroalloy", "ferromanganese", "ferrosilicon", "ferrochromium", "ferronickel", "ferroniobium", "iron-nickel-chromium alloy"), allowed_terms=("ferroalloy", "ferromanganese", "ferrosilicon", "ferrochromium", "ferronickel", "ferroniobium", "iron-nickel-chromium alloy", "alloy"), forbidden_terms=("fertilizer", "fertiliser", "nitrogen fertiliser", "phosphorus fertiliser", "potassium fertiliser", "pesticide", "transport", "waste treatment", "landfill", "incineration"), unit_dimensions=("mass",), direct_allowed=False, proxy_policy="proxy_review"),
    _fam("material", "generic_material_aggregate", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("materials", "raw materials", "process materials", "material inputs", "consumables", "input materials"), canonical_targets=("market for material", "market for chemical, inorganic", "market for chemical, organic"), retrieval_queries=("market for material", "raw materials", "process materials", "material inputs"), allowed_terms=("material", "market for", "production", "chemical, organic", "chemical, inorganic"), forbidden_terms=("electricity", "natural gas", "transport", "freight", "waste treatment", "landfill", "incineration", "emission"), unit_dimensions=("mass", "item"), direct_allowed=False, proxy_policy="proxy_review", aggregate_flow=True, aggregate_proxy_policy="prefer_exact_aggregate_provider_then_reviewed_component_proxy", exact_aggregate_provider_terms=("market for material", "raw materials", "process materials", "material input", "materials, unspecified"), component_proxy_terms=("chemical", "polymer", "plastic", "polyethylene", "metal", "steel", "aluminium", "aluminum", "mineral", "paper", "wood", "glass", "cement"), central_proxy_strategy="generic_material_aggregate_proxy", sensitivity_proxy_candidates=("market for chemical, inorganic", "market for chemical, organic")),
    _fam("material", "auxiliary_material_aggregate", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("auxiliary materials", "auxiliaries", "operating supplies", "consumables", "maintenance materials"), canonical_targets=("market for chemical, organic", "market for chemical, inorganic", "market for lubricating oil"), retrieval_queries=("auxiliary materials", "operating supplies", "consumables", "market for chemical"), allowed_terms=("chemical", "material", "lubricating oil", "solvent", "additive", "market for"), forbidden_terms=("electricity", "natural gas", "transport", "freight", "waste treatment", "landfill", "incineration"), unit_dimensions=("mass", "item"), direct_allowed=False, proxy_policy="proxy_review", aggregate_flow=True, aggregate_proxy_policy="prefer_exact_aggregate_provider_then_reviewed_component_proxy", exact_aggregate_provider_terms=("auxiliary materials", "operating supplies", "consumables", "market for material", "market for chemical"), component_proxy_terms=("lubricating oil", "solvent", "additive", "chemical", "adhesive"), central_proxy_strategy="auxiliary_material_aggregate_proxy", sensitivity_proxy_candidates=("market for chemical, organic", "market for chemical, inorganic", "market for lubricating oil")),
    _fam("packaging", "packaging_material_aggregate", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("packaging materials", "packaging inputs", "materials for converting", "converting materials", "packaging consumables"), canonical_targets=("market for packaging film, low density polyethylene", "market for printing ink", "market for polyurethane adhesive", "market for EUR-flat pallet"), retrieval_queries=("packaging materials", "materials for converting", "market for packaging film", "market for printing ink", "market for adhesive"), allowed_terms=("packaging", "film", "printing ink", "adhesive", "pallet", "plastic wrap", "strapping", "market for"), forbidden_terms=("electricity", "natural gas", "transport", "freight", "waste treatment", "waste plastic"), unit_dimensions=("mass", "item"), direct_allowed=False, proxy_policy="proxy_review", aggregate_flow=True, aggregate_proxy_policy="prefer_exact_aggregate_provider_then_reviewed_component_proxy", exact_aggregate_provider_terms=("packaging materials", "materials for converting", "converting materials", "packaging inputs"), component_proxy_terms=("printing ink", "packaging film", "adhesive", "pallet", "plastic wrap", "strapping"), central_proxy_strategy="packaging_material_aggregate_proxy", sensitivity_proxy_candidates=("market for printing ink", "market for packaging film, low density polyethylene", "market for polyurethane adhesive", "market for EUR-flat pallet")),
    _fam("material", "construction_material_aggregate", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("construction materials", "building materials", "civil construction materials", "mineral aggregates"), canonical_targets=("market for cement", "market for steel", "market for gravel", "market for sand", "market for concrete"), retrieval_queries=("construction materials", "building materials", "market for cement", "market for gravel", "market for sand"), allowed_terms=("construction material", "building material", "cement", "steel", "gravel", "sand", "concrete", "aggregate", "market for"), forbidden_terms=("electricity", "natural gas", "transport", "freight", "waste treatment", "landfill", "incineration"), unit_dimensions=("mass", "volume", "item"), direct_allowed=False, proxy_policy="proxy_review", aggregate_flow=True, aggregate_proxy_policy="prefer_exact_aggregate_provider_then_reviewed_component_proxy", exact_aggregate_provider_terms=("construction materials", "building materials", "market for construction material", "market for building material"), component_proxy_terms=("cement", "steel", "gravel", "sand", "concrete", "aggregate"), central_proxy_strategy="construction_material_aggregate_proxy", sensitivity_proxy_candidates=("market for cement", "market for steel", "market for gravel", "market for sand")),
    _fam("agriculture", "fertilizer_nutrient_input", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("fertilizer", "fertiliser", "nitrogen", "phosphorus", "potassium", "urea", "ammonium", "nitrate", "phosphate", "dap", "map", "npk", "as n", "as p2o5", "as k2o"), canonical_targets=("market for inorganic nitrogen fertiliser, as N", "market for inorganic phosphorus fertiliser, as P2O5", "market for inorganic potassium fertiliser, as K2O", "market for urea", "market for ammonium sulfate"), allowed_terms=("fertilizer", "fertiliser", "nitrogen fertiliser", "phosphorus fertiliser", "potassium fertiliser", "urea", "ammonium", "nitrate", "phosphate"), forbidden_terms=("pesticide", "herbicide", "plant protection", "transport"), unit_dimensions=("mass",), proxy_policy="proxy_review"),
    _fam("agriculture", "agrochemical_generic_aggregate", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("pesticides", "agrochemicals", "plant protection products", "crop protection chemicals", "pesticides and herbicides"), canonical_targets=("market for pesticide, unspecified", "market for herbicide", "market for fungicide", "market for insecticide"), retrieval_queries=("market for pesticide, unspecified", "plant protection product", "crop protection chemical", "agrochemical"), allowed_terms=("pesticide", "herbicide", "fungicide", "insecticide", "plant protection", "crop protection", "agrochemical"), forbidden_terms=("fertilizer", "fertiliser", "urea", "ammonium phosphate", "transport", "electricity"), unit_dimensions=("mass", "area"), direct_allowed=False, proxy_policy="proxy_review", aggregate_flow=True, aggregate_proxy_policy="prefer_exact_aggregate_provider_then_reviewed_component_proxy", exact_aggregate_provider_terms=("market for pesticide, unspecified", "plant protection products", "crop protection chemicals", "agrochemicals"), component_proxy_terms=("herbicide", "fungicide", "insecticide", "pesticide"), central_proxy_strategy="agrochemical_aggregate_proxy", sensitivity_proxy_candidates=("market for herbicide", "market for fungicide", "market for insecticide")),
    _fam("agriculture", "agrochemical_pesticide_input", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("pesticide", "herbicide", "fungicide", "insecticide", "plant protection", "crop protection"), canonical_targets=("market for pesticide, unspecified", "market for herbicide", "market for fungicide", "market for insecticide"), allowed_terms=("pesticide", "herbicide", "fungicide", "insecticide", "plant protection"), forbidden_terms=("fertilizer", "fertiliser", "urea", "ammonium phosphate"), unit_dimensions=("mass",), proxy_policy="proxy_review"),
    _fam("agriculture", "seed_or_biomass_feedstock", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("seed", "grain", "corn", "soybean", "sugarcane", "stover", "straw", "forest residue", "wood chips", "biomass"), canonical_targets=("market for maize grain", "market for soybean", "market for sugarcane", "market for forest residues", "market for wood chips"), allowed_terms=("seed", "grain", "corn", "maize", "soybean", "sugarcane", "stover", "straw", "forest residue", "wood chips", "biomass"), forbidden_terms=("facility construction", "transport"), unit_dimensions=("mass",)),
    _fam("packaging", "converting_packaging_auxiliary", ROUTE_TECHNOSPHERE_PROVIDER, identity_terms=("ink", "plastic wrap", "strapping", "glue", "adhesive", "pallet", "packaging film"), canonical_targets=("market for printing ink", "market for packaging film, low density polyethylene", "market for polyurethane adhesive", "market for EUR-flat pallet"), allowed_terms=("printing ink", "packaging film", "adhesive", "pallet", "plastic wrap", "strapping"), forbidden_terms=("electricity", "waste plastic", "transport"), unit_dimensions=("mass", "item"), proxy_policy="proxy_review"),

    # Waste/recycling.
    _fam("waste", "solid_waste_treatment", ROUTE_WASTE_TREATMENT_SERVICE, identity_terms=("solid waste", "municipal solid waste", "inert waste", "landfill", "incineration", "final disposal"), canonical_targets=("treatment of municipal solid waste, sanitary landfill", "treatment of inert waste, inert material landfill", "treatment of waste, incineration"), allowed_terms=("waste", "landfill", "incineration", "treatment"), forbidden_terms=("market for product", "production"), unit_dimensions=("mass",), proxy_policy="proxy_review"),
    _fam("waste", "sludge_waste_treatment", ROUTE_WASTE_TREATMENT_SERVICE, identity_terms=("sludge", "paper sludge", "sewage sludge", "wastewater sludge"), canonical_targets=("treatment of sludge", "market for sludge from pulp and paper production", "treatment of sewage sludge"), allowed_terms=("sludge", "treatment", "pulp and paper"), forbidden_terms=("fertilizer", "nitrogen", "product supply"), unit_dimensions=("mass",), direct_allowed=False, proxy_policy="proxy_review"),
    _fam("waste", "recovered_or_recycled_material_output", ROUTE_STRUCTURAL_OUTPUT, identity_terms=("scrap", "recycled", "secondary", "recovered material", "waste paper", "waste plastic", "cullet"), canonical_targets=("recovered material output",), allowed_terms=("scrap", "recycled", "secondary", "recovered"), unit_dimensions=("mass",), direct_allowed=False, proxy_policy="source_alignment_review"),

    # Unknown typed fallbacks.
    _fam("unknown", "unknown_chemical_input", ROUTE_UNKNOWN_REVIEW, identity_terms=("chemical", "additive", "reagent", "compound"), retrieval_queries=("chemical production", "market for chemical"), allowed_terms=("chemical", "market for", "production"), unit_dimensions=("mass",), direct_allowed=False, proxy_policy="unresolved_review", unknown_fallback=True),
    _fam("unknown", "unknown_material_input", ROUTE_UNKNOWN_REVIEW, identity_terms=("material", "feedstock", "input"), retrieval_queries=("market for material", "production"), allowed_terms=("market for", "production"), unit_dimensions=("mass",), direct_allowed=False, proxy_policy="unresolved_review", unknown_fallback=True),
    _fam("unknown", "unknown_energy_or_utility", ROUTE_UNKNOWN_REVIEW, identity_terms=("energy", "utility", "power", "fuel"), retrieval_queries=("energy supply", "market for fuel"), allowed_terms=("energy", "fuel", "utility"), unit_dimensions=("energy", "mass", "volume"), direct_allowed=False, proxy_policy="unresolved_review", unknown_fallback=True),
    _fam("unknown", "unknown_service_input", ROUTE_UNKNOWN_REVIEW, identity_terms=("service", "operation", "processing"), retrieval_queries=("service", "treatment", "operation"), allowed_terms=("service", "operation", "treatment"), unit_dimensions=("transport_service", "unknown"), direct_allowed=False, proxy_policy="unresolved_review", unknown_fallback=True),
    _fam("unknown", "unknown_waste_or_output", ROUTE_UNKNOWN_REVIEW, identity_terms=("waste", "residue", "output", "discard"), retrieval_queries=("waste treatment", "market for waste"), allowed_terms=("waste", "residue", "treatment"), unit_dimensions=("mass",), direct_allowed=False, proxy_policy="unresolved_review", unknown_fallback=True),
    _fam("unknown", "unknown_biosphere_flow", ROUTE_BIOSPHERE_FLOW, identity_terms=("to air", "to water", "to soil", "emission", "resource"), retrieval_queries=("biosphere flow",), allowed_terms=("air", "water", "soil", "resource"), unit_dimensions=("mass", "volume", "area"), direct_allowed=False, proxy_policy="unresolved_review", unknown_fallback=True),
)


FAMILY_BY_SECONDARY = {f.secondary_family: f for f in FAMILIES}
ALIAS_TO_SECONDARY: dict[str, str] = {}
for family in FAMILIES:
    ALIAS_TO_SECONDARY[norm(family.secondary_family)] = family.secondary_family
    for alias in family.aliases:
        ALIAS_TO_SECONDARY[norm(alias)] = family.secondary_family


LEGACY_TO_SECONDARY = {
    "electricity": "electricity_grid_mix",
    "energy_carrier": "gaseous_fuel",
    "fuel_or_energy_carrier_input": "gaseous_fuel",
    "industrial_gas": "industrial_gas_input",
    "freight_transport": "road_freight_transport",
    "freight_transport_service": "road_freight_transport",
    "process_water_or_cooling_water": "water_supply",
    "water_supply": "water_supply",
    "waste_treatment_or_disposal": "solid_waste_treatment",
    "biomass_residue_feedstock": "seed_or_biomass_feedstock",
    "catalyst_or_process_reagent": "process_reagent_or_catalyst",
    "lubricant_or_auxiliary_material": "lubricant_input",
    "bulk_mineral_feedstock": "bulk_mineral_feedstock",
    "metal_or_metal_catalyst": "metal_or_mineral_feedstock",
    "infrastructure_or_capital_equipment": "unknown_service_input",
    "quicklime_or_calcium_oxide": "commodity_inorganic_chemical",
    "agricultural_liming_or_caco3": "commodity_inorganic_chemical",
    "commodity_chemical": "commodity_inorganic_chemical",
    "solvent_or_organic_chemical": "industrial_solvent",
    "aggregate_chemical_input": "generic_chemical_aggregate",
    "aggregate_material_input": "generic_material_aggregate",
    "aggregate_packaging_material_input": "packaging_material_aggregate",
    "aggregate_construction_material_input": "construction_material_aggregate",
    "aggregate_agrochemical_input": "agrochemical_generic_aggregate",
    "pulp_or_paper_feedstock": "pulp_or_paper_feedstock",
    "paper_chemical_auxiliary": "paper_chemical_generic_aggregate",
    "water_treatment_chemical_auxiliary": "water_treatment_generic_chemical",
    "converting_packaging_auxiliary": "converting_packaging_auxiliary",
    "fertilizer_or_nutrient": "fertilizer_nutrient_input",
    "nutrient": "fertilizer_nutrient_input",
    "nutrient_or_fertilizer": "fertilizer_nutrient_input",
    "nutrient_or_fertiliser": "fertilizer_nutrient_input",
    "agrochemical_or_pesticide": "agrochemical_pesticide_input",
    "industrial_enzyme": "process_reagent_or_catalyst",
    "biological_process_input": "seed_or_biomass_feedstock",
    "biosphere_emission": "unknown_biosphere_flow",
    "structural_non_input": "structural_product_output",
    "ambient_air_input": "ambient_air_input",
    "generic_technosphere_input": "unknown_material_input",
}


def family_for_secondary(secondary_family: str) -> OntologyFamily | None:
    key = norm(secondary_family).replace(" ", "_").replace("-", "_")
    secondary = ALIAS_TO_SECONDARY.get(key) or LEGACY_TO_SECONDARY.get(key)
    return FAMILY_BY_SECONDARY.get(secondary or "")


def _text_from_record(record: dict[str, Any] | None, policy: dict[str, Any] | None = None) -> str:
    parts: list[str] = []
    for obj in [record or {}, policy or {}]:
        if isinstance(obj, dict):
            for key in ("flow_name", "raw_flow_name", "canonical_flow_name", "name", "flow_type", "direction", "category", "object_type", "unit"):
                if obj.get(key) not in (None, "", [], {}):
                    parts.append(str(obj.get(key)))
            raw = obj.get("raw")
            if isinstance(raw, dict):
                for key in ("flow_name", "flow_type", "direction", "category"):
                    if raw.get(key) not in (None, "", [], {}):
                        parts.append(str(raw.get(key)))
            cp = obj.get("context_pack")
            if isinstance(cp, dict):
                for key in ("flow_name", "flow_type", "unit"):
                    if cp.get(key) not in (None, "", [], {}):
                        parts.append(str(cp.get(key)))
    return " | ".join(parts)


def _flow_label_text(record: dict[str, Any] | None, policy: dict[str, Any] | None = None) -> str:
    parts: list[str] = []
    for obj in [record or {}, policy or {}]:
        if isinstance(obj, dict):
            for key in ("flow_name", "raw_flow_name", "canonical_flow_name", "name"):
                if obj.get(key) not in (None, "", [], {}):
                    parts.append(str(obj.get(key)))
    return " | ".join(parts)


def _source_unit_text(record: dict[str, Any] | None, policy: dict[str, Any] | None = None) -> str:
    for obj in [record or {}, policy or {}]:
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
    transport_units = {
        "tkm",
        "t km",
        "t*km",
        "t-km",
        "ton km",
        "ton kilometer",
        "ton-kilometer",
        "ton*kilometer",
        "metric ton kilometer",
        "kg kilometer",
        "kg-kilometer",
        "kg km",
        "kg*km",
    }
    if u in transport_units or "ton kilometer" in u or "ton-kilometer" in u or re.search(r"\bt\s*[\-* ]\s*km\b", u):
        return "transport_service"
    if u in {
        "kg",
        "kilogram",
        "kilograms",
        "g",
        "gram",
        "grams",
        "mg",
        "milligram",
        "milligrams",
        "t",
        "ton",
        "tons",
        "metric ton",
        "metric tons",
    }:
        return "mass"
    if u in {
        "l",
        "liter",
        "liters",
        "litre",
        "litres",
        "ml",
        "milliliter",
        "milliliters",
        "m3",
        "m^3",
        "cubic meter",
        "cubic meters",
    }:
        return "volume"
    if u in {"j", "kj", "mj", "gj", "wh", "kwh", "mwh"}:
        return "energy"
    return "unknown"


def _electricity_family_from_record(
    record: dict[str, Any] | None,
    policy: dict[str, Any] | None,
    flow_label: str,
) -> OntologyFamily | None:
    label = norm(flow_label)
    if not label:
        return None
    if any(x in label for x in ("emission", "emissions", "to air", "to water", "to soil", "wastewater", "waste water")):
        return None
    unit_dim = _unit_dimension(_source_unit_text(record, policy))
    if "electricity" in label or "grid electricity" in label:
        return FAMILY_BY_SECONDARY["electricity_grid_mix"]
    if unit_dim == "energy" and any(contains_bounded(label, x) for x in ("power", "grid")):
        return FAMILY_BY_SECONDARY["electricity_grid_mix"]
    return None


def _transport_service_family_from_record(
    record: dict[str, Any] | None,
    policy: dict[str, Any] | None,
    flow_label: str,
) -> OntologyFamily | None:
    transport = _transport_family_from_label(flow_label)
    unit_dim = _unit_dimension(_source_unit_text(record, policy))
    if unit_dim == "transport_service":
        return transport or FAMILY_BY_SECONDARY["road_freight_transport"]
    if any(x in norm(flow_label) for x in ("ton-km", "ton kilometer", "kg kilometer", "kg-kilometer")):
        return transport or FAMILY_BY_SECONDARY["road_freight_transport"]
    return None


def _fuel_family_from_label(flow_label: str) -> OntologyFamily | None:
    label = norm(flow_label)
    if (
        label.startswith("water")
        or "water withdrawal" in label
        or "water use" in label
        or "wastewater" in label
        or "waste water" in label
        or "sewage" in label
        or "effluent" in label
        or "electricity" in label
        or "grid electricity" in label
        or "air used for" in label
        or label.startswith("air ")
        or label.startswith("carbon dioxide")
        or label.startswith("co2")
        or "infrastructure" in label
        or "capacity" in label
        or "tank" in label
        or "storage" in label
        or "internal intermediate" in label
        or "internal_intermediate" in label
    ):
        return None
    if "coke oven gas" in label:
        return FAMILY_BY_SECONDARY["gaseous_fuel"]
    if any(x in label for x in ("natural gas", "landfill gas", "landfill methane", "biogas", "biomethane", "propane", "lpg", "liquefied petroleum gas", "methane fuel", "gaseous fuel", "gas utility")):
        return FAMILY_BY_SECONDARY["gaseous_fuel"]
    if any(x in label for x in ("hard coal", "coal", "coke", "charcoal", "petroleum coke", "solid fuel", "anthracite", "bituminous")):
        return FAMILY_BY_SECONDARY["solid_fuel"]
    if any(x in label for x in ("diesel", "gasoline", "fuel oil", "residual oil", "waste oil", "used oil", "biodiesel", "kerosene")) or contains_bounded(label, "petrol"):
        return FAMILY_BY_SECONDARY["liquid_fuel"]
    return None


def _is_waste_treatment_service_text(text: str) -> bool:
    label = norm(text)
    if any(x in label for x in ("landfill gas", "landfill methane")):
        return False
    if any(x in label for x in ("energy credit", "avoided product", "substitution credit", "credit from waste-to-energy")):
        return False
    return any(
        x in label
        for x in (
            "to landfill",
            "landfill",
            "sanitary landfill",
            "inert material landfill",
            "to incineration",
            "incineration",
            "waste incineration",
            "waste-to-energy",
            "waste to energy",
            "waste to-energy",
            "wte",
            "final disposal",
            "waste treatment",
            "waste disposal",
            "solid waste treatment",
            "municipal solid waste treatment",
        )
    )


def _is_wastewater_service_label(text: Any) -> bool:
    label = norm(text)
    if not label:
        return False
    if any(x in label for x in (
        "chemicals for wastewater treatment",
        "chemicals for water treatment",
        "water treatment chemicals",
        "water treatment chemical",
    )):
        return False
    return any(x in label for x in ("wastewater", "waste water", "sewage", "effluent", "liquid waste"))


def _waste_output_service_family(record: dict[str, Any] | None = None, policy: dict[str, Any] | None = None) -> OntologyFamily | None:
    """Classify waste outputs that require a treatment service.

    LCI tables often mark foreground residuals as ``waste_output`` even when the
    row represents a disposal/treatment demand.  Only explicit recovered or
    recycled material outputs should be treated as structural foreground outputs.
    """
    record = record if isinstance(record, dict) else {}
    policy = policy if isinstance(policy, dict) else {}
    flow_label = norm(_flow_label_text(record, policy))
    text = norm(_text_from_record(record, policy))
    flow_type = norm(record.get("flow_type") or policy.get("flow_type"))
    category = norm(record.get("category") or policy.get("category"))
    direction = norm(record.get("direction") or policy.get("direction"))
    if "output" in direction and not any(x in flow_type + " " + category for x in ("waste", "residue", "sludge")):
        return None
    if not any(x in flow_type for x in ("waste_output", "waste_or_recycled_output")) and not any(
        x in category for x in ("solid_waste", "wastewater", "waste")
    ):
        return None
    if any(
        x in flow_label or x in category
        for x in (
            "recycled material output",
            "recovered material output",
            "recycled_material_output",
            "co_product",
            "coproduct",
        )
    ):
        return None
    if any(x in flow_label for x in ("recycled output", "secondary output", "cullet output")):
        return None
    explicit_treatment = any(
        x in text
        for x in (
            "treatment",
            "disposal",
            "landfill",
            "incineration",
            "final disposal",
            "to landfill",
            "to incineration",
            "waste-to-energy",
            "waste to energy",
        )
    )
    if "sludge" in flow_label or "sludge" in category:
        return FAMILY_BY_SECONDARY["sludge_waste_treatment"] if explicit_treatment else FAMILY_BY_SECONDARY["recovered_or_recycled_material_output"]
    if any(x in flow_label for x in ("wastewater", "waste water", "sewage", "effluent", "liquid waste")) or "wastewater" in category:
        return FAMILY_BY_SECONDARY["wastewater_treatment_service"]
    if explicit_treatment or any(x in text for x in ("solid_waste_treatment", "solid waste treatment")):
        return FAMILY_BY_SECONDARY["solid_waste_treatment"]
    if any(x in text for x in ("solid_waste", "solid waste", "waste_output", "waste output", "residue", "waste generated")):
        return FAMILY_BY_SECONDARY["recovered_or_recycled_material_output"]
    return None


def _fertilizer_family_from_label(flow_label: str) -> OntologyFamily | None:
    """Resolve explicit fertilizer/nutrient inputs before elemental gas words.

    Labels such as "Nitrogen fertilizer" are agricultural nutrient supplies,
    not industrial nitrogen gas.  Keep the check narrow so plain "Nitrogen gas"
    remains an industrial gas input.
    """
    label = norm(flow_label)
    if not label:
        return None
    if (
        any(x in label for x in ("fertilizer", "fertiliser", "potash", "npk"))
        or any(x in label for x in ("urea", "ammonium nitrate", "phosphate fertilizer", "phosphate fertiliser"))
        or any(contains_bounded(label, marker) for marker in ("as n", "as p2o5", "as k2o"))
    ):
        return FAMILY_BY_SECONDARY["fertilizer_nutrient_input"]
    return None


def _industrial_gas_family_from_label(flow_label: str) -> OntologyFamily | None:
    """Resolve elemental industrial gases before broad energy-carrier policy."""
    label = norm(flow_label)
    if not label:
        return None
    if any(x in label for x in ("natural gas", "biogas", "biomethane", "methane fuel", "coke oven gas", "lpg", "liquefied petroleum gas", "propane")):
        return None
    if (
        any(contains_bounded(label, gas) for gas in ("hydrogen", "nitrogen", "oxygen", "argon"))
        or "compressed air" in label
    ):
        return FAMILY_BY_SECONDARY["industrial_gas_input"]
    return None


def _material_family_from_label(flow_label: str) -> OntologyFamily | None:
    """Resolve explicit material identity before process-use context.

    Cement and mineral LCIs often use labels such as "Limestone, crushed, for
    clinker raw meal".  The provider identity is limestone, while "clinker raw
    meal" is the use context.  This guard keeps the material identity from being
    overwritten by downstream product words.
    """
    label = norm(flow_label)
    if not label:
        return None
    if "silica sand" in label or "silica gel" in label or "silica fume" in label or "silicon dioxide" in label or "sio2" in label:
        return FAMILY_BY_SECONDARY["silica_or_silicate_chemical"]
    if any(x in label for x in ("diethanolamine", "ethanolamine", "alkanolamine", "monoethanolamine", "triethanolamine")):
        return FAMILY_BY_SECONDARY["industrial_solvent"]
    if "quicklime" in label or "calcium oxide" in label or contains_bounded(label, "cao"):
        return FAMILY_BY_SECONDARY["commodity_inorganic_chemical"]
    if "catalyst" in label or "reagent" in label:
        return FAMILY_BY_SECONDARY["process_reagent_or_catalyst"]
    if "iron corrective" in label or ("iron" in label and "corrective" in label):
        return FAMILY_BY_SECONDARY["metal_or_mineral_feedstock"]
    if any(x in label for x in ("slag", "fly ash", "pozzolan", "pozzolana", "supplementary cementitious", "scm", "mineral admixture")):
        return FAMILY_BY_SECONDARY["cementitious_or_glass_material"]
    if "calcined clay" in label:
        return FAMILY_BY_SECONDARY["cementitious_or_glass_material"]
    if label in {"clinker", "cement"} or label.startswith("clinker,") or label.startswith("cement,"):
        return FAMILY_BY_SECONDARY["cementitious_or_glass_material"]
    if "refractory material" in label or contains_bounded(label, "refractory"):
        return FAMILY_BY_SECONDARY["cementitious_or_glass_material"]
    if "electrode" in label and not any(x in label for x in ("battery", "lithium", "lithium-ion", "lithium ion", "lic6", "negative electrode", "positive electrode")):
        return FAMILY_BY_SECONDARY["carbon_graphite_electrode"]
    label_tokens = token_set(label)
    if (
        {"alloy", "alloys"} & label_tokens
        or any(x in label for x in ("ferroalloy", "ferroalloys", "ferromanganese", "ferrosilicon", "ferrochromium", "ferronickel", "ferroniobium"))
    ):
        return FAMILY_BY_SECONDARY["steelmaking_ferroalloy_input"]
    if any(x in label for x in ("sandstone", "limestone", "dolomite", "gypsum", "kaolinitic clay", "clay", "sand", "gravel", "crushed stone", "stone", "shale", "marl", "chalk", "basalt", "trap rock", "diabase", "gabbro", "granite", "aggregate")):
        return FAMILY_BY_SECONDARY["bulk_mineral_feedstock"]
    if any(x in label for x in ("iron ore", "iron ores", "bauxite", "alumina", "aluminium", "aluminum", "steel", "copper", "antimony", "silicon metal", "ferrosilicon")) or ("ore" in label_tokens and "iron" in label_tokens):
        return FAMILY_BY_SECONDARY["metal_or_mineral_feedstock"]
    return None


def _fuel_inventory_family_from_record(record: dict[str, Any] | None, policy: dict[str, Any] | None, flow_label: str) -> OntologyFamily | None:
    family = _fuel_family_from_label(flow_label)
    if family is None:
        return None
    if _unit_dimension(_source_unit_text(record, policy)) not in {"mass", "volume", "energy"}:
        return None
    if _transport_family_from_label(flow_label) is not None and not any(
        x in flow_label
        for x in (
            " for transport",
            " for railway transport",
            " for rail transport",
            " for road transport",
            " transport fuel",
            "fuel for transport",
            "fuel used for transport",
            "diesel for",
            "coal for",
            "gasoline for",
            "petrol for",
            "fuel oil for",
        )
    ):
        return None
    if _unit_dimension(_source_unit_text(record, policy)) in {"mass", "volume", "energy"}:
        return family
    return None


def _has_list_or_mixture_syntax(text: str) -> bool:
    return any(sep in text for sep in (",", ";", " and ", " or ", " and/or ", " / ", "/", "+"))


def _looks_like_generic_aggregate_label(text: Any, terms: tuple[str, ...], *, allow_list_syntax: bool = False) -> bool:
    t = norm(text)
    if not t:
        return False
    if any(norm(term) in t for term in terms):
        return True
    if allow_list_syntax and _has_list_or_mixture_syntax(t) and any(x in t for x in ("materials", "chemicals", "additives", "consumables", "reagents")):
        return True
    return False


def _aggregate_family_from_flow_label(flow_label: str) -> OntologyFamily | None:
    """Resolve specific aggregate exchange labels before broad policy labels.

    Upstream semantic policy can carry a broad chemical/material class from an
    earlier stage.  For aggregate rows, the row label itself is often the only
    reliable identity, e.g. paper chemicals or water-treatment chemicals.  Use
    the most specific aggregate ontology match so a broad commodity class cannot
    erase that identity.
    """
    label = norm(flow_label)
    if not label:
        return None

    ordered_patterns = (
        (
            "water_treatment_generic_chemical",
            (
                "chemicals for water treatment",
                "water treatment chemicals",
                "chemicals water treatment",
                "generic water treatment chemical",
                "water treatment additive",
                "water treatment reagent",
                "wwt chemicals",
                "water treatment chemical mix",
                "chemicals for wastewater treatment",
                "water treatment consumables",
            ),
            False,
        ),
        (
            "paper_chemical_generic_aggregate",
            (
                "chemicals, paper production",
                "chemicals paper production",
                "paper production chemicals",
                "paper chemicals",
                "paper chemical",
                "pulp and paper chemicals",
                "paper mill chemicals",
                "chemicals for paper production",
                "papermaking chemicals",
            ),
            False,
        ),
        (
            "packaging_material_aggregate",
            (
                "packaging materials",
                "packaging inputs",
                "materials for converting",
                "converting materials",
                "packaging consumables",
                "ink, plastic wrap",
                "ink and adhesive",
            ),
            False,
        ),
        (
            "construction_material_aggregate",
            (
                "construction materials",
                "building materials",
                "civil construction materials",
                "mineral aggregates",
            ),
            False,
        ),
        (
            "auxiliary_material_aggregate",
            (
                "auxiliary materials",
                "auxiliaries",
                "operating supplies",
                "maintenance materials",
                "process consumables",
            ),
            False,
        ),
        (
            "agrochemical_generic_aggregate",
            (
                "pesticides",
                "agrochemicals",
                "plant protection products",
                "crop protection chemicals",
                "pesticides and herbicides",
            ),
            False,
        ),
        (
            "generic_chemical_aggregate",
            (
                "process chemicals",
                "auxiliary chemicals",
                "chemical inputs",
                "chemical additives",
                "reagents and additives",
                "catalysts and additives",
                "chemical consumables",
                "chemical mix",
                "chemicals mix",
                "washing agents",
                "washing agent",
                "cleaning agents",
                "cleaning agent",
                "alkaline cleaners",
                "alkaline cleaner",
                "alkaline cleaning agents",
                "alkaline cleaning agent",
                "alkaline detergents",
                "alkaline detergent",
                "detergents",
                "detergent",
                "surfactants",
                "surfactant",
                "wetting agents",
                "wetting agent",
                "surface active agent",
                "surface-active agent",
                "citrus extract",
                "citrus oil",
                "citrus solvent",
                "citrus terpenes",
                "d-limonene",
                "limonene",
                "terpene solvent",
                "defoamants",
                "defoamant",
                "defoamers",
                "defoamer",
                "anti-foam",
                "anti foam",
                "antifoam",
            ),
            True,
        ),
        (
            "generic_material_aggregate",
            (
                "raw materials",
                "process materials",
                "material inputs",
                "materials",
                "input materials",
                "consumable materials",
            ),
            True,
        ),
    )
    for secondary, terms, allow_list_syntax in ordered_patterns:
        if _looks_like_generic_aggregate_label(label, terms, allow_list_syntax=allow_list_syntax):
            return FAMILY_BY_SECONDARY[secondary]
    return None


def is_biosphere_text(text: Any) -> bool:
    t = norm(text)
    if any(x in t for x in (" to air", " to water", " to soil", "emission", "emissions", "biosphere", "elementary flow")):
        return True
    return any(
        x in t
        for x in (
            "chemical oxygen demand",
            "biochemical oxygen demand",
            "suspended solids",
            "particulate matter",
            "sulfur dioxide",
            "sulphur dioxide",
            "nitrogen dioxide",
            "nitrogen oxides",
            "ammonia nitrogen",
            "cod",
            "bod",
            "bod5",
            "tss",
        )
    )


def is_unburdened_ambient_air_label(text: Any) -> bool:
    t = norm(text)
    if "air" not in t:
        return False
    if any(
        token in t
        for token in (
            "compressed air",
            "liquid air",
            "industrial air",
            "instrument air",
            "medical air",
            "purified air",
            "air separation",
            "oxygen-enriched air",
            "oxygen enriched air",
            "air freight",
            "air transport",
            "aircraft",
            "emission",
            "exhaust",
            "flue gas",
        )
    ):
        return False
    return bool(
        t == "air"
        or (
            t.startswith("air ")
            and any(token in t for token in (" burning", " combustion", " burner", " furnace", " boiler"))
        )
        or any(
            token in t
            for token in (
                "ambient air",
                "atmospheric air",
                "combustion air",
                "air for combustion",
                "air used for combustion",
                "air used for burning",
                "burning air",
                "intake air",
                "air_natural_input",
            )
        )
    )


def _transport_family_from_label(flow_label: str) -> OntologyFamily | None:
    """Resolve explicit transport mode from the exchange label itself."""
    if not (
        "transport" in flow_label
        or "freight" in flow_label
        or "ton-km" in flow_label
        or "ton kilometer" in flow_label
        or "haulage" in flow_label
        or "cargo" in flow_label
        or "shipment" in flow_label
        or "logistics" in flow_label
    ):
        return None
    if any(x in flow_label for x in ("pipeline", "pipe line", "pipe transport")):
        return FAMILY_BY_SECONDARY["pipeline_transport"]
    if any(x in flow_label for x in ("rail", "train", "railway", "haulage")):
        return FAMILY_BY_SECONDARY["rail_freight_transport"]
    if any(x in flow_label for x in ("ship transport", "freight ship", "ship freight", "barge", "inland waterway", "sea", "ocean", "water transport", "marine", "vessel")):
        return FAMILY_BY_SECONDARY["water_freight_transport"]
    if any(x in flow_label for x in ("air", "aircraft", "air freight")):
        return FAMILY_BY_SECONDARY["air_freight_transport"]
    return FAMILY_BY_SECONDARY["road_freight_transport"]


def classify_lci_exchange(record: dict[str, Any] | None = None, policy: dict[str, Any] | None = None) -> OntologyFamily:
    text = _text_from_record(record, policy)
    t = norm(text)
    flow_label = norm(_flow_label_text(record, policy))
    toks = token_set(t)
    flow_labels = [
        (record or {}).get("raw_flow_name"),
        (record or {}).get("canonical_flow_name"),
        (record or {}).get("flow_name"),
        (record or {}).get("name"),
        (policy or {}).get("raw_flow_name"),
        (policy or {}).get("canonical_flow_name"),
        (policy or {}).get("flow_name"),
        (policy or {}).get("name"),
    ]
    has_exact_plain_water_label = any(norm(x) == "water" for x in flow_labels)
    # Source-alignment credits are generated negative technosphere exchanges.
    # They often contain words such as "avoided" or "co-product", but after
    # generation they must be mapped to the avoided provider, not reclassified as
    # structural product output.
    if _is_source_alignment_credit_record(record, policy, t):
        return FAMILY_BY_SECONDARY["source_alignment_avoided_product_credit"]
    waste_output_service = _waste_output_service_family(record, policy)
    if waste_output_service is not None:
        return waste_output_service
    if "sludge" in flow_label or "sludge" in t:
        return FAMILY_BY_SECONDARY["sludge_waste_treatment"]
    if any(x in flow_label for x in ("chemical oxygen demand", "biochemical oxygen demand", "suspended solids", "bod5")) or (
        token_set(flow_label) & {"cod", "bod", "tss"}
    ):
        return FAMILY_BY_SECONDARY["biosphere_water_quality_indicator"]
    if _is_wastewater_service_label(flow_label) or (not flow_label and _is_wastewater_service_label(t)):
        return FAMILY_BY_SECONDARY["wastewater_treatment_service"]
    if _is_waste_treatment_service_text(flow_label) or (not flow_label and _is_waste_treatment_service_text(t)):
        return FAMILY_BY_SECONDARY["solid_waste_treatment"]

    transport_override = _transport_family_from_label(flow_label)
    electricity_override = _electricity_family_from_record(record, policy, flow_label)
    transport_service_override = _transport_service_family_from_record(record, policy, flow_label)
    fuel_inventory_override = _fuel_inventory_family_from_record(record, policy, flow_label)
    fertilizer_override = _fertilizer_family_from_label(flow_label)
    industrial_gas_override = _industrial_gas_family_from_label(flow_label)
    aggregate_override = _aggregate_family_from_flow_label(flow_label)
    if electricity_override is not None:
        return electricity_override
    if transport_service_override is not None:
        return transport_service_override
    if aggregate_override is not None:
        return aggregate_override
    if fertilizer_override is not None:
        return fertilizer_override
    biosphere_context = (
        is_biosphere_text(t)
        or any(x in t for x in ("emission", "emissions", "elementary_flow", "elementary flow", "to air", "to water", "to soil"))
    )
    if industrial_gas_override is not None and not biosphere_context:
        return industrial_gas_override
    explicit = norm((policy or {}).get("secondary_family") or (policy or {}).get("flow_family") or (record or {}).get("secondary_family") or "")
    if explicit:
        fam = family_for_secondary(explicit)
        if fam is not None:
            if (
                fuel_inventory_override is not None
                and fam.route_type in {ROUTE_WASTE_TREATMENT_SERVICE, ROUTE_UNKNOWN_REVIEW}
                and any(x in flow_label for x in ("landfill gas", "landfill methane"))
            ):
                return fuel_inventory_override
            if fuel_inventory_override is not None and fam.route_type == ROUTE_TRANSPORT_SERVICE:
                return fuel_inventory_override
            # Broad freight labels from upstream policy should not erase an
            # explicit transport mode present in the exchange name.
            if fam.secondary_family in {
                "road_freight_transport",
                "rail_freight_transport",
                "water_freight_transport",
                "pipeline_transport",
                "air_freight_transport",
            } and transport_override is not None:
                return transport_override
            return fam
    if is_unburdened_ambient_air_label(flow_label):
        return FAMILY_BY_SECONDARY["ambient_air_input"]

    # Strong exchange identities must override inherited broad semantic classes.
    # Upstream planning often labels fuels as generic energy carriers and water
    # rows as water_supply. Preserve the more specific identity here so query
    # generation and provider gates cannot silently degrade industrial byproduct
    # gas, recirculating-water, or wastewater-service records into ordinary
    # market supplies.
    if (
        any(x in flow_label for x in (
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
        and not any(x in flow_label for x in (
            "chemicals for wastewater treatment",
            "chemicals for water treatment",
            "water treatment chemicals",
            "water treatment chemical",
            "water treatment additive",
            "water treatment reagent",
            "wwt chemicals",
        ))
    ):
        return FAMILY_BY_SECONDARY["wastewater_treatment_service"]
    if fuel_inventory_override is not None:
        return fuel_inventory_override
    if transport_override is not None:
        return transport_override
    if (
        is_biosphere_text(t)
        or any(x in t for x in ("emission", "emissions", "elementary_flow", "elementary flow", "to air", "to water", "to soil"))
    ):
        if any(x in t for x in ("carbon dioxide", "co2", "methane", "ch4", "nitrous oxide", "n2o", "dinitrogen monoxide")):
            return FAMILY_BY_SECONDARY["biosphere_greenhouse_gas"]
    if any(x in flow_label for x in ("circulating cooling water", "recirculating cooling water", "recycled cooling water")):
        return FAMILY_BY_SECONDARY["circulating_cooling_water"]
    if (
        has_exact_plain_water_label
        or flow_label.startswith("water,")
        or "water withdrawal" in flow_label
        or "water use" in flow_label
        or "water loss" in flow_label
        or any(x in flow_label for x in ("fresh water", "tap water", "process water", "cooling water", "deionized water", "deionised water", "demineralized water", "demineralised water", "groundwater", "surface water", "industrial water", "feedwater"))
    ) and not any(x in t for x in ("emission", "to air", "to water", "to soil", "consumption", "resource", "natural origin", "natural water", "wastewater", "waste water")):
        return FAMILY_BY_SECONDARY["water_supply"]
    if fuel_inventory_override is not None:
        return fuel_inventory_override
    if any(x in flow_label for x in ("biomass energy", "bioenergy", "biomass heat", "bio heat")):
        return FAMILY_BY_SECONDARY["heat_or_steam_utility"]
    if "electricity" in flow_label or "grid electricity" in flow_label:
        return FAMILY_BY_SECONDARY["electricity_grid_mix"]
    fuel_family = _fuel_family_from_label(flow_label)
    if fuel_family is not None:
        return fuel_family

    semantic_explicit = norm((record or {}).get("semantic_class") or (record or {}).get("semantic_category") or "")
    if semantic_explicit and semantic_explicit not in {"generic_technosphere_input", "unknown", "none", "other"}:
        fam = family_for_secondary(semantic_explicit)
        if fam is not None and fam.route_type != ROUTE_UNKNOWN_REVIEW:
            return fam

    # Structural/output first.
    if any(x in t for x in ("co-product", "coproduct", "avoided product", "substitution credit", "energy credit")) or "energy_credit" in t:
        return FAMILY_BY_SECONDARY["avoided_product_credit" if "credit" in t or "avoided" in t else "structural_product_output"]
    if any(x in t for x in ("recycled output", "secondary output", "recovered material output", "recycled material output", "cullet output")):
        return FAMILY_BY_SECONDARY["recovered_or_recycled_material_output"]
    if "product output" in t or ("output" in t and "waste" not in t and "emission" not in t):
        return FAMILY_BY_SECONDARY["structural_product_output"]

    # Biosphere/resource/land before provider families.
    if (
        "land transformation" in t
        or "land occupation" in t
        or "land use" in t
        or "transformation to" in t
        or "transformation, to" in t
        or "occupation " in t
    ):
        return FAMILY_BY_SECONDARY["land_occupation_or_transformation"]
    if any(x in t for x in ("water consumption", "water, natural origin", "water natural origin", "groundwater resource", "surface water resource", "water input, natural", "water input natural", "natural water withdrawal", "water resource input", "water consumed", "resource_water", "resource water")) or (
        "water" in toks and any(x in t for x in ("resource_flow", "resource flow", "natural_resource_input", "natural resource input"))
    ):
        return FAMILY_BY_SECONDARY["resource_water_consumption"]
    if (
        is_biosphere_text(t)
        or any(x in t for x in ("carbon dioxide fossil", "carbon dioxide biogenic", "methane fossil", "dinitrogen monoxide", "particulates", "pm2.5", "pm10", "pm >10", "airborne particles"))
        or (("to air" in t or "to water" in t or "to soil" in t) and toks)
        or "ammonia volatil" in t
    ):
        if any(x in t for x in ("carbon dioxide", "co2", "methane", "ch4", "nitrous oxide", "n2o", "dinitrogen monoxide")):
            return FAMILY_BY_SECONDARY["biosphere_greenhouse_gas"]
        if any(x in t for x in ("tetrafluoromethane", "cf4", "hexafluoroethane", "c2f6", "perfluorocarbon")):
            return FAMILY_BY_SECONDARY["biosphere_fluorinated_greenhouse_gas"]
        if any(x in t for x in ("chemical oxygen demand", " cod", " cod ", "biochemical oxygen demand", " bod", "bod5", "suspended solids", " tss")):
            return FAMILY_BY_SECONDARY["biosphere_water_quality_indicator"]
        if "particulate" in t or "particulates" in t or " pm" in t or "pm2" in t or "pm10" in t or "dust" in t or "particles" in t:
            return FAMILY_BY_SECONDARY["biosphere_particulate_emission"]
        if any(x in t for x in ("sulfur dioxide", "sulphur dioxide", "so2", "nitrogen oxides", "nox", "nitrogen dioxide", "no2", "ammonia", "nh3", "ammonia nitrogen")):
            return FAMILY_BY_SECONDARY["biosphere_acidifying_air_emission" if "air" in t or "to air" in t or "sulfur" in t or "sulphur" in t or "so2" in t or "nitrogen dioxide" in t or "nox" in t or "nh3 emission" in t or "ammonia volatil" in t else "biosphere_nutrient_water_emission"]
        if any(x in t for x in ("hydrogen fluoride", "hydrofluoric acid", "fluoride to air", "fluorides to air", "hydrogen chloride", "hydrochloric acid to air", "hydrogen bromide", "hydrogen iodide")) or toks & {"hf", "hcl"}:
            return FAMILY_BY_SECONDARY["biosphere_halogen_acid_air_emission"]
        if any(x in t for x in ("nitrate", "phosphate", "phosphorus", "ammonium", "nh4")):
            return FAMILY_BY_SECONDARY["biosphere_nutrient_water_emission"]
        if any(x in t for x in ("nutrient", "total nitrogen", "nitrogen, total")) and ("water" in t or "to water" in t):
            return FAMILY_BY_SECONDARY["biosphere_nutrient_water_emission"]
        if any(x in t for x in ("sulfate", "sulphate", "chloride to water", "fluoride to water")) and ("water" in t or "to water" in t):
            return FAMILY_BY_SECONDARY["biosphere_inorganic_ion_water_emission"]
        if any(x in t for x in ("cadmium", "lead", "mercury", "chromium", "nickel", "copper", "zinc", "arsenic", "antimony")):
            return FAMILY_BY_SECONDARY["biosphere_metal_emission"]
        if any(x in t for x in ("heavy metal", "metal to air", "metal to water", "metal to soil")):
            return FAMILY_BY_SECONDARY["biosphere_metal_emission"]
        if any(x in t for x in ("atrazine", "glyphosate", "pesticide", "herbicide")):
            return FAMILY_BY_SECONDARY["biosphere_pesticide_or_organic_soil_water_emission"]
        if any(x in t for x in ("oils, unspecified", "oil to water", "petrol", "petroleum hydrocarbons", "hydrocarbons to water")) and ("water" in t or "to water" in t):
            return FAMILY_BY_SECONDARY["biosphere_oil_or_hydrocarbon_water_emission"]
        if any(x in t for x in ("phenol", "1,4-dioxane", "dioxane", "ethylene glycol", "acetaldehyde")) and ("water" in t or "to water" in t):
            return FAMILY_BY_SECONDARY["biosphere_specific_organic_water_emission"]
        if any(x in t for x in ("phenol", "1,4-dioxane", "dioxane", "biphenyl", "ethylene glycol", "acetaldehyde", "hydrocarbons, unspecified", "hydrocarbon emission")):
            return FAMILY_BY_SECONDARY["biosphere_specific_organic_air_emission"]
        if any(x in t for x in ("nmvoc", "voc", "volatile organic", "pah", "benzene", "toluene")):
            return FAMILY_BY_SECONDARY["biosphere_voc_or_organic_air_emission"]
        if "acid gas" in t:
            return FAMILY_BY_SECONDARY["biosphere_acidifying_air_emission"]
        return FAMILY_BY_SECONDARY["unknown_biosphere_flow"]

    if any(x in t for x in ("unknown", "unlisted", "proprietary")):
        if any(x in t for x in ("chemical", "additive", "reagent", "compound")):
            return FAMILY_BY_SECONDARY["unknown_chemical_input"]
        if any(x in t for x in ("service", "operation", "processing")):
            return FAMILY_BY_SECONDARY["unknown_service_input"]
        return FAMILY_BY_SECONDARY["unknown_material_input"]

    # Prefer explicit exchange identity from the flow label over broader
    # process/stage context. Transport service labels remain services even when
    # they name the transported fuel or vehicle fuel.
    if fuel_inventory_override is not None:
        return fuel_inventory_override
    if transport_override is not None:
        return transport_override
    if (
        has_exact_plain_water_label
        or flow_label.startswith("water,")
        or "water withdrawal" in flow_label
        or "water use" in flow_label
        or "water loss" in flow_label
        or any(x in flow_label for x in ("fresh water", "tap water", "process water", "cooling water", "deionized water", "deionised water", "demineralized water", "demineralised water", "groundwater", "surface water", "industrial water", "feedwater"))
    ) and not any(x in t for x in ("emission", "to air", "to water", "to soil", "consumption", "resource", "natural origin", "natural water", "wastewater", "waste water")):
        return FAMILY_BY_SECONDARY["water_supply"]
    fuel_family = _fuel_family_from_label(flow_label)
    if fuel_family is not None:
        return fuel_family
    material_family = _material_family_from_label(flow_label)
    if material_family is not None:
        return material_family
    if any(x in flow_label for x in ("lubricant", "lubricants", "lubricating oil")):
        return FAMILY_BY_SECONDARY["lubricant_input"]
    if any(x in flow_label for x in ("circulating cooling water", "recirculating cooling water", "recycled cooling water")):
        return FAMILY_BY_SECONDARY["circulating_cooling_water"]
    if (
        has_exact_plain_water_label
        or flow_label.startswith("water,")
        or "water withdrawal" in flow_label
        or "water use" in flow_label
        or "water loss" in flow_label
        or any(x in flow_label for x in ("fresh water", "tap water", "process water", "cooling water", "deionized water", "deionised water", "demineralized water", "demineralised water", "groundwater", "surface water", "industrial water", "feedwater"))
    ) and not any(x in t for x in ("emission", "to air", "to water", "to soil", "consumption", "resource", "natural origin", "wastewater", "waste water")):
        return FAMILY_BY_SECONDARY["water_supply"]
    if ("carbon dioxide" in flow_label or contains_bounded(flow_label, "co2")) and not any(
        x in t for x in ("emission", "emissions", "to air", "to water", "to soil", "biosphere", "elementary_flow", "elementary flow")
    ):
        return FAMILY_BY_SECONDARY["carbon_dioxide_feedstock"]

    # Services.
    if "transport" in t or "freight" in t or "ton-km" in t or "ton kilometer" in t or "haulage" in t or "cargo" in t or "shipment" in t or "logistics" in t:
        if any(x in t for x in ("pipeline", "pipe line", "pipe transport")):
            return FAMILY_BY_SECONDARY["pipeline_transport"]
        if any(x in t for x in ("rail", "train", "railway", "haulage")):
            return FAMILY_BY_SECONDARY["rail_freight_transport"]
        if any(x in t for x in ("ship transport", "freight ship", "barge", "inland waterway", "sea", "ocean", "water transport", "marine")):
            return FAMILY_BY_SECONDARY["water_freight_transport"]
        if "air" in t or "aircraft" in t or "cargo" in t or "shipment" in t or "logistics" in t:
            return FAMILY_BY_SECONDARY["air_freight_transport"]
        return FAMILY_BY_SECONDARY["road_freight_transport"]
    if any(x in t for x in ("pipeline service", "pipeline transfer")):
        return FAMILY_BY_SECONDARY["pipeline_transport"]
    if any(x in t for x in ("air cargo", "air shipment", "air logistics")):
        return FAMILY_BY_SECONDARY["air_freight_transport"]
    if "rail haulage" in t:
        return FAMILY_BY_SECONDARY["rail_freight_transport"]
    if any(x in flow_label for x in ("chemicals for wastewater treatment", "chemicals for water treatment", "water treatment chemicals", "chemicals water treatment", "water treatment chemical", "water treatment additive", "water treatment reagent", "wwt chemicals", "water treatment consumables")):
        return FAMILY_BY_SECONDARY["water_treatment_generic_chemical"]
    if any(x in flow_label for x in (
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
        return FAMILY_BY_SECONDARY["generic_chemical_aggregate"]
    if any(x in t for x in ("wastewater treatment", "waste water treatment", "sewage treatment", "effluent treatment")):
        return FAMILY_BY_SECONDARY["wastewater_treatment_service"]
    if any(x in t for x in ("wastewater service", "wwt service", "sewage disposal", "effluent disposal")):
        return FAMILY_BY_SECONDARY["wastewater_treatment_service"]
    if any(x in t for x in ("landfill", "incineration", "solid waste", "final disposal", "waste treatment")):
        return FAMILY_BY_SECONDARY["solid_waste_treatment"]
    if "waste disposal" in t:
        return FAMILY_BY_SECONDARY["solid_waste_treatment"]
    if "sludge" in t:
        return FAMILY_BY_SECONDARY["sludge_waste_treatment"]

    # Energy/utilities.
    if "electricity" in t or "power" in t or "grid" in t:
        return FAMILY_BY_SECONDARY["electricity_grid_mix"]
    if "steam" in t or "heat" in t or "thermal energy" in t or "biomass energy" in t or "bioenergy" in t:
        return FAMILY_BY_SECONDARY["heat_or_steam_utility"]
    if any(x in t for x in ("natural gas", "landfill gas", "landfill methane", "biogas", "biomethane", "propane", "lpg", "methane fuel", "gaseous fuel", "gas utility", "coke oven gas")):
        return FAMILY_BY_SECONDARY["gaseous_fuel"]
    if any(x in t for x in ("hard coal", " coal", "coal ", "coke", "charcoal", "petroleum coke", "solid fuel", "anthracite", "bituminous")):
        return FAMILY_BY_SECONDARY["solid_fuel"]
    if any(x in t for x in ("diesel", "gasoline", "petrol", "fuel oil", "residual oil", "biodiesel", "kerosene")):
        return FAMILY_BY_SECONDARY["liquid_fuel"]
    if any(x in t for x in ("hydrogen", "nitrogen", "oxygen", "argon", "compressed air", "industrial gas")):
        return FAMILY_BY_SECONDARY["industrial_gas_input"]
    if ("carbon dioxide" in t or contains_bounded(t, "co2")) and not any(
        x in t for x in ("emission", "emissions", "to air", "to water", "to soil", "biosphere", "elementary_flow", "elementary flow")
    ):
        return FAMILY_BY_SECONDARY["carbon_dioxide_feedstock"]
    if "refrigerant" in t:
        return FAMILY_BY_SECONDARY["refrigerant_input"]

    # Water supply before generic chemicals. Plain "Water" technosphere rows are
    # supply/service inputs unless an elementary-flow/resource context was seen
    # above.
    if any(x in t for x in ("circulating cooling water", "recirculating cooling water", "recycled cooling water")):
        return FAMILY_BY_SECONDARY["circulating_cooling_water"]
    if has_exact_plain_water_label and not any(x in t for x in ("emission", "to air", "to water", "to soil", "consumption", "resource", "wastewater", "waste water")):
        return FAMILY_BY_SECONDARY["water_supply"]
    if t in {"water", "water | kg", "water | kilogram", "water | tonne", "water | m3", "water | cubic meter"} or (
        toks == {"water"} and not any(x in t for x in ("emission", "to air", "to water", "to soil", "consumption", "resource", "wastewater", "waste water"))
    ):
        return FAMILY_BY_SECONDARY["water_supply"]
    if any(x in t for x in ("fresh water", "tap water", "process water", "cooling water", "deionized water", "deionised water", "demineralized water", "demineralised water", "groundwater", "surface water", "industrial water", "feedwater", "water withdrawal", "water use", "water loss")):
        return FAMILY_BY_SECONDARY["water_supply"]

    # Chemicals.
    if any(x in flow_label for x in ("chemicals for water treatment", "water treatment chemicals", "chemicals water treatment", "generic water treatment chemical", "water treatment additive", "water treatment reagent", "wwt chemicals", "water treatment chemical mix", "chemicals for wastewater treatment", "water treatment consumables")):
        return FAMILY_BY_SECONDARY["water_treatment_generic_chemical"]
    if any(x in flow_label for x in (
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
        return FAMILY_BY_SECONDARY["generic_chemical_aggregate"]
    if any(x in t for x in ("aluminium sulfate", "aluminum sulfate", "polyaluminium chloride", "coagulant", "flocculant")):
        return FAMILY_BY_SECONDARY["water_treatment_coagulant"]
    if any(x in t for x in ("neutralising agent", "neutralizing agent", "ph adjustment")):
        return FAMILY_BY_SECONDARY["water_treatment_neutralizing_agent"]
    if any(x in t for x in ("sodium hypochlorite", "chlorine", "ozone", "disinfectant")):
        return FAMILY_BY_SECONDARY["water_treatment_disinfectant"]
    if any(x in flow_label for x in ("chemicals, paper production", "chemicals paper production", "paper production chemicals", "paper chemicals", "paper chemical", "pulp and paper chemicals", "paper mill chemicals", "chemicals for paper production", "papermaking chemicals")):
        return FAMILY_BY_SECONDARY["paper_chemical_generic_aggregate"]
    if "retention aid" in t:
        return FAMILY_BY_SECONDARY["paper_retention_aid"]
    if any(x in t for x in ("rosin size", "sizing agent", "alkylketene dimer")):
        return FAMILY_BY_SECONDARY["paper_sizing_agent"]
    if any(x in t for x in ("solvent", "hexane", "acetone", "isopropanol", "isopropyl alcohol", "organic solvent", "cleaning solvent", "extraction solvent", "diethanolamine", "ethanolamine", "alkanolamine", "monoethanolamine", "triethanolamine")):
        return FAMILY_BY_SECONDARY["industrial_solvent"]
    if any(x in t for x in ("potassium hydroxide", "sodium hydroxide", "koh solution", "naoh solution")) or toks & {"koh", "naoh"}:
        return FAMILY_BY_SECONDARY["commodity_inorganic_chemical"]
    if any(x in t for x in ("silica gel", "sio2", "silicon dioxide", "activated silica", "silica sand", "silica fume", "silica support", "silica adsorbent")):
        return FAMILY_BY_SECONDARY["silica_or_silicate_chemical"]
    if any(x in t for x in ("catalyst", "reagent", "methoxide", "methylate", "activated carbon")) and not _looks_like_generic_aggregate_label(flow_label, ("reagents and additives", "catalysts and additives", "chemical additives", "chemical mix", "chemicals mix")):
        return FAMILY_BY_SECONDARY["process_reagent_or_catalyst"]

    # Materials/agriculture/packaging.
    if _looks_like_generic_aggregate_label(flow_label, ("construction materials", "building materials", "civil construction materials", "mineral aggregates")):
        return FAMILY_BY_SECONDARY["construction_material_aggregate"]
    if _looks_like_generic_aggregate_label(flow_label, ("packaging materials", "packaging inputs", "materials for converting", "converting materials", "packaging consumables", "ink, plastic wrap", "ink and adhesive")):
        return FAMILY_BY_SECONDARY["packaging_material_aggregate"]
    if _looks_like_generic_aggregate_label(flow_label, ("auxiliary materials", "auxiliaries", "operating supplies", "maintenance materials", "process consumables")):
        return FAMILY_BY_SECONDARY["auxiliary_material_aggregate"]
    if _looks_like_generic_aggregate_label(flow_label, ("pesticides", "agrochemicals", "plant protection products", "crop protection chemicals", "pesticides and herbicides")):
        return FAMILY_BY_SECONDARY["agrochemical_generic_aggregate"]
    if _looks_like_generic_aggregate_label(flow_label, ("process chemicals", "auxiliary chemicals", "chemical inputs", "chemicals", "additives", "reagents and additives", "catalysts and additives", "chemical additives", "chemical consumables", "chemical mix", "chemicals mix"), allow_list_syntax=True):
        return FAMILY_BY_SECONDARY["generic_chemical_aggregate"]
    if _looks_like_generic_aggregate_label(flow_label, ("raw materials", "process materials", "material inputs", "materials", "input materials", "consumable materials"), allow_list_syntax=True):
        return FAMILY_BY_SECONDARY["generic_material_aggregate"]

    if any(x in t for x in ("fertilizer", "fertiliser", "urea", "ammonium nitrate", "phosphate fertilizer", "potassium fertilizer", " dap", " map", "npk")) or any(
        contains_bounded(t, marker) for marker in ("as n", "as p2o5", "as k2o")
    ) or toks & {"dap", "map", "npk"}:
        return FAMILY_BY_SECONDARY["fertilizer_nutrient_input"]
    if any(x in t for x in ("pesticide", "herbicide", "fungicide", "insecticide", "plant protection", "crop protection", "agrochemical", "pest control", "weed control")):
        return FAMILY_BY_SECONDARY["agrochemical_pesticide_input"]
    if any(x in t for x in ("pulp", "kraft pulp", "sulfate pulp", "sulphate pulp", "bctmp", "deinked pulp", "paper pulp", "softwood pulp", "hardwood pulp", "mechanical pulp")):
        return FAMILY_BY_SECONDARY["pulp_or_paper_feedstock"]
    if any(x in t for x in ("terephthalic acid", "isophthalic acid", "aromatic dicarboxylic acid", "pta", "ethylene glycol", "meg", "monoethylene glycol", "paraxylene", "petrochemical intermediate", "px feedstock", "pet intermediate")):
        return FAMILY_BY_SECONDARY["petrochemical_monomer_or_intermediate"]
    if any(x in t for x in ("polyethylene", "polypropylene", "polystyrene", "polyvinyl", "pet resin", "hdpe", "ldpe", "plastic resin", "polymer granulate", "pet granulate")):
        return FAMILY_BY_SECONDARY["polymer_resin"]
    if any(x in t for x in ("silica gel", "sio2", "silicon dioxide", "activated silica", "silica sand", "silica fume", "silica support", "silica adsorbent")):
        return FAMILY_BY_SECONDARY["silica_or_silicate_chemical"]
    if any(x in t for x in ("cement", "clinker", "slag", "fly ash", "calcined clay", "glass", "cullet", "refractory material")) or contains_bounded(t, "refractory"):
        return FAMILY_BY_SECONDARY["cementitious_or_glass_material"]
    if any(x in t for x in ("bitumen", "asphalt binder")) or t.strip() == "asphalt":
        return FAMILY_BY_SECONDARY["petroleum_bitumen_material"]
    if (
        "electrode" in t
        and not any(x in t for x in ("battery", "lithium", "lithium-ion", "lithium ion", "lic6", "negative electrode", "positive electrode"))
    ):
        return FAMILY_BY_SECONDARY["carbon_graphite_electrode"]
    if any(x in t for x in ("ferroalloy", "ferroalloys", "ferromanganese", "ferrosilicon", "ferrochromium", "ferronickel", "ferroniobium")) or t.strip() in {"alloy", "alloys"}:
        return FAMILY_BY_SECONDARY["steelmaking_ferroalloy_input"]
    if any(x in t for x in ("sandstone", "limestone", "dolomite", "gypsum", "clay", "sand", "gravel", "crushed stone", "stone", "shale", "marl", "chalk", "basalt", "granite", "aggregate")):
        return FAMILY_BY_SECONDARY["bulk_mineral_feedstock"]
    if any(x in t for x in ("aluminium", "aluminum", "steel", "iron", "copper", "antimony", "bauxite", "alumina", "silicon metal", "ferrosilicon")) or "ore" in toks or ("silicon" in toks and "dioxide" not in toks):
        return FAMILY_BY_SECONDARY["metal_or_mineral_feedstock"]
    if any(x in t for x in ("seed", "grain", "corn", "maize", "soybean", "sugarcane", "stover", "straw", "forest residue", "wood chips", "biomass")):
        return FAMILY_BY_SECONDARY["seed_or_biomass_feedstock"]
    if any(x in t for x in ("ink", "plastic wrap", "strapping", "glue", "adhesive", "pallet", "packaging film")):
        return FAMILY_BY_SECONDARY["converting_packaging_auxiliary"]
    if any(x in t for x in ("scrap", "recycled", "secondary", "recovered material", "waste paper", "waste plastic", "cullet")):
        return FAMILY_BY_SECONDARY["recovered_or_recycled_material_output"]
    if any(x in t for x in ("methanol", "ethanol", "ethylene", "propylene", "benzene", "toluene", "formaldehyde", "acetic acid", "organic chemical")):
        return FAMILY_BY_SECONDARY["commodity_organic_chemical"]
    if any(x in t for x in ("acid", "hydroxide", "oxide", "carbonate", "chloride", "sulfate", "sulphate", "fluoride salt", "cryolite", "soda ash", "quicklime", "calcium oxide", " lime", "lime ", "chemical", "koh", "naoh")) or contains_bounded(t, "cao"):
        return FAMILY_BY_SECONDARY["commodity_inorganic_chemical"]

    # Unknown-but-typed fallbacks.
    if any(x in t for x in ("waste", "residue", "discard")):
        return FAMILY_BY_SECONDARY["unknown_waste_or_output"]
    if any(x in t for x in ("energy", "utility", "fuel")):
        return FAMILY_BY_SECONDARY["unknown_energy_or_utility"]
    if any(x in t for x in ("service", "operation", "processing")):
        return FAMILY_BY_SECONDARY["unknown_service_input"]
    if any(x in t for x in ("chemical", "additive", "compound")):
        return FAMILY_BY_SECONDARY["unknown_chemical_input"]
    return FAMILY_BY_SECONDARY["unknown_material_input"]


def ontology_profile(record: dict[str, Any] | None = None, policy: dict[str, Any] | None = None) -> dict[str, Any]:
    family = classify_lci_exchange(record, policy)
    return family.to_dict()


def canonical_targets_for_record(record: dict[str, Any] | None = None, policy: dict[str, Any] | None = None) -> list[str]:
    return list(classify_lci_exchange(record, policy).canonical_targets)


def unknown_gap_audit(record: dict[str, Any], policy: dict[str, Any] | None = None) -> dict[str, Any] | None:
    family = classify_lci_exchange(record, policy)
    if not family.unknown_fallback:
        return None
    text = _text_from_record(record, policy)
    return {
        "status": "unknown_but_typed",
        "primary_family": family.primary_family,
        "secondary_family": family.secondary_family,
        "route_type": family.route_type,
        "proxy_policy": family.proxy_policy,
        "direct_allowed": family.direct_allowed,
        "flow_text": text,
        "recommended_action": "review_or_promote_family_if_repeated_or_material",
        "llm_family_proposal_allowed": True,
        "registry_mutation_allowed": False,
    }


def aggregate_flow_audit(record: dict[str, Any], policy: dict[str, Any] | None = None) -> dict[str, Any] | None:
    family = classify_lci_exchange(record, policy)
    if not family.aggregate_flow:
        return None
    return {
        "status": "aggregate_flow_proxy_required",
        "primary_family": family.primary_family,
        "secondary_family": family.secondary_family,
        "route_type": family.route_type,
        "proxy_policy": family.proxy_policy,
        "aggregate_proxy_policy": family.aggregate_proxy_policy,
        "direct_allowed": family.direct_allowed,
        "exact_aggregate_provider_terms": list(family.exact_aggregate_provider_terms),
        "component_proxy_terms": list(family.component_proxy_terms),
        "central_proxy_strategy": family.central_proxy_strategy,
        "sensitivity_proxy_candidates": list(family.sensitivity_proxy_candidates),
        "flow_text": _flow_label_text(record, policy) or _text_from_record(record, policy),
        "recommended_action": "prefer_matching_aggregate_provider_or_report_reviewed_component_proxy_with_sensitivity",
    }

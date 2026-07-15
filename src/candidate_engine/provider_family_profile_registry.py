from __future__ import annotations

"""Provider-family profile registry for candidate governance.

This module is the common contract layer shared by baseline-style candidate
selection and optimization provider-substitution candidate screening. It is
configuration-like: it does not query Brightway and it does not call an LLM.
It defines semantic envelopes for common LCA provider families.

Design principles:
- Flow-specific patches are forbidden.
- Family-level profiles are allowed.
- Profiles provide hard constraints, scoring hints, false-positive guards, and
  audit labels used by the candidate probe/governance layer.
- Unknown families fall back to ``generic_technosphere_provider`` and should not
  be treated as strict final optimization without review.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

try:
    from src.mapping.lci_ontology_registry import family_for_secondary
except Exception:  # pragma: no cover
    family_for_secondary = None


@dataclass(frozen=True)
class ProviderFamilyProfile:
    profile_id: str
    aliases: List[str]
    description: str
    allowed_units: List[str] = field(default_factory=list)
    allowed_reference_prefixes: List[str] = field(default_factory=list)
    allowed_reference_terms: List[str] = field(default_factory=list)
    required_any_terms: List[str] = field(default_factory=list)
    preferred_activity_terms: List[str] = field(default_factory=list)
    preferred_market_terms: List[str] = field(default_factory=list)
    forbidden_activity_terms: List[str] = field(default_factory=list)
    forbidden_reference_terms: List[str] = field(default_factory=list)
    false_positive_terms: List[str] = field(default_factory=list)
    basis_terms: List[str] = field(default_factory=list)
    strict_location_required: bool = False
    allow_screening_fallback: bool = True
    requires_lcia_intensity_screen: bool = True
    default_required_max_ratio: float = 0.8
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _norm_key(value: Optional[str]) -> str:
    return (value or "").strip().lower().replace("-", "_").replace(" ", "_")


ONTOLOGY_SECONDARY_TO_OPTIMIZATION_PROFILE: Dict[str, ProviderFamilyProfile] = {}


ELECTRICITY_LOW_CARBON = ProviderFamilyProfile(
    profile_id="electricity_low_carbon",
    aliases=["low_carbon_electricity", "electricity_low_carbon", "renewable_electricity", "green_electricity"],
    description="Functionally equivalent low-carbon or renewable electricity supply provider.",
    allowed_units=["kilowatt hour", "kwh"],
    allowed_reference_prefixes=["electricity"],
    allowed_reference_terms=["electricity"],
    required_any_terms=["renewable", "wind", "photovoltaic", "solar", "hydro", "run-of-river", "geothermal"],
    preferred_activity_terms=["market for electricity", "market group for electricity", "electricity production"],
    preferred_market_terms=["market for electricity", "market group for electricity"],
    forbidden_activity_terms=[
        "ethanol production", "sweet sorghum", "aluminium industry", "aluminum industry", "captive",
        "by-product", "byproduct", "pumped storage", "energy use, electric bicycle", "operation, computer",
        "operation, laptop", "foam glass", "housing system", "transmission network construction",
        "distribution network construction",
    ],
    forbidden_reference_terms=["energy use", "operation", "transport", "foam glass", "computer", "laptop", "housing", "network"],
    false_positive_terms=["electric bicycle", "foam glass", "operation, computer", "operation, laptop", "housing system", "transport service"],
    default_required_max_ratio=0.8,
    notes="Final electricity providers should normally be market/market group datasets; production datasets are review/proxy candidates. Voltage transformation and grid infrastructure are not final providers.",
)

HYDROGEN_LOW_CARBON = ProviderFamilyProfile(
    profile_id="hydrogen_low_carbon",
    aliases=["low_carbon_hydrogen", "hydrogen_low_carbon", "green_hydrogen", "renewable_hydrogen"],
    description="Low-carbon hydrogen supply provider; not hydrogen-containing chemicals.",
    allowed_units=["kilogram", "kg", "cubic meter", "m3"],
    allowed_reference_prefixes=["hydrogen"],
    allowed_reference_terms=["hydrogen"],
    required_any_terms=["electrolysis", "electrolyser", "electrolyzer", "renewable", "wind", "solar", "photovoltaic", "hydro", "biomass"],
    preferred_activity_terms=["market for hydrogen", "hydrogen production", "hydrogen, gaseous", "electrolysis"],
    preferred_market_terms=["market for hydrogen"],
    forbidden_activity_terms=["hydrogen peroxide", "ammonia", "methanol", "refinery gas", "chlor-alkali", "hydrogen chloride"],
    forbidden_reference_terms=["hydrogen peroxide", "ammonia", "methanol", "chloride"],
    false_positive_terms=["hydrogen peroxide", "hydrogen chloride", "ammonia", "methanol"],
    default_required_max_ratio=0.85,
    notes="Candidate must supply hydrogen itself. Conventional SMR/coal hydrogen should not pass a low-carbon hydrogen profile unless a specific CCS/low-carbon route is named and screened.",
)

FUEL_GAS_LOW_CARBON = ProviderFamilyProfile(
    profile_id="fuel_gas_low_carbon",
    aliases=["low_carbon_gas", "biomethane", "biogas", "renewable_natural_gas", "rng", "gas_low_carbon"],
    description="Lower-carbon gaseous fuel provider such as biomethane/biogas where functionally compatible with gaseous fuel demand.",
    allowed_units=["megajoule", "mj", "kilowatt hour", "kwh", "cubic meter", "m3", "kilogram", "kg"],
    allowed_reference_terms=["natural gas", "methane", "biomethane", "biogas", "gas"],
    required_any_terms=["biomethane", "biogas", "renewable", "landfill gas", "digester", "anaerobic", "waste gas"],
    preferred_activity_terms=["market for", "biomethane", "biogas", "gas production", "anaerobic digestion"],
    preferred_market_terms=["market for"],
    forbidden_activity_terms=["lubricant", "solvent", "chemical feedstock", "infrastructure", "pipeline construction"],
    forbidden_reference_terms=["lubricant", "solvent", "infrastructure"],
    false_positive_terms=["pipeline construction", "gas pipeline", "operation"],
    default_required_max_ratio=0.85,
    notes="Gas switching often changes reference product. Strict provider substitution should require functional/unit compatibility and may need separate fuel-switching materialization rather than same-product provider replacement.",
)

HEAT_STEAM_LOW_CARBON = ProviderFamilyProfile(
    profile_id="heat_steam_low_carbon",
    aliases=["heat_or_steam_low_carbon", "steam_low_carbon", "process_heat_low_carbon", "low_carbon_heat", "low_carbon_steam"],
    description="Lower-carbon process heat or steam provider.",
    allowed_units=["megajoule", "mj", "kilowatt hour", "kwh", "kilogram", "kg"],
    allowed_reference_terms=["heat", "steam"],
    required_any_terms=["biomass", "biogas", "electric", "heat pump", "solar", "geothermal", "waste heat", "renewable", "steam"],
    preferred_activity_terms=["heat production", "steam production", "market for heat", "market for steam", "heat pump", "waste heat"],
    preferred_market_terms=["market for heat", "market for steam"],
    forbidden_activity_terms=["infrastructure", "construction", "district heating network construction"],
    forbidden_reference_terms=["infrastructure", "network"],
    false_positive_terms=["construction", "network", "pipe"],
    default_required_max_ratio=0.85,
    notes="Heat/steam candidates must preserve useful-energy basis and avoid infrastructure-only datasets.",
)

LIQUID_FUEL_LOW_CARBON = ProviderFamilyProfile(
    profile_id="liquid_fuel_low_carbon",
    aliases=["low_carbon_liquid_fuel", "biofuel", "renewable_diesel", "sustainable_liquid_fuel", "fuel_low_carbon"],
    description="Lower-carbon liquid fuel provider with compatible energy/fuel function.",
    allowed_units=["megajoule", "mj", "kilogram", "kg", "liter", "litre"],
    allowed_reference_terms=["diesel", "gasoline", "petrol", "fuel oil", "ethanol", "biodiesel", "biofuel", "kerosene", "jet fuel"],
    required_any_terms=["bio", "renewable", "biodiesel", "ethanol", "hvo", "sustainable", "waste oil", "used cooking oil"],
    preferred_activity_terms=["market for", "biofuel", "biodiesel", "ethanol production", "renewable diesel", "hvo"],
    preferred_market_terms=["market for"],
    forbidden_activity_terms=["lubricant", "solvent", "infrastructure", "vehicle operation"],
    forbidden_reference_terms=["lubricant", "solvent", "vehicle"],
    false_positive_terms=["vehicle", "engine", "infrastructure"],
    default_required_max_ratio=0.85,
    notes="Liquid fuel switching can change chemistry; strict results require energy-basis conversion and LCIA screening.",
)

FERTILIZER_LOW_CARBON = ProviderFamilyProfile(
    profile_id="fertilizer_low_carbon",
    aliases=["low_carbon_fertilizer", "fertilizer_low_carbon", "nutrient_low_carbon", "green_ammonia", "low_carbon_urea", "green_urea"],
    description="Low-carbon fertilizer/nutrient supply provider with nutrient-basis compatibility.",
    allowed_units=["kilogram", "kg"],
    allowed_reference_terms=["fertiliser", "fertilizer", "nitrogen", "phosphorus", "phosphate", "potassium", "urea", "ammonium", "ammonia"],
    required_any_terms=["green", "low-carbon", "low carbon", "renewable", "electrolysis", "ammonia", "urea", "nitrate", "ammonium"],
    preferred_activity_terms=["market for inorganic", "fertiliser", "fertilizer", "urea", "ammonium", "ammonia production"],
    preferred_market_terms=["market for"],
    forbidden_activity_terms=["pesticide", "herbicide", "chemical feedstock", "pharmaceutical", "plant protection"],
    forbidden_reference_terms=["pesticide", "herbicide", "plant protection"],
    false_positive_terms=["pesticide", "herbicide", "fungicide", "insecticide"],
    basis_terms=["as n", "as p2o5", "as k2o", "nitrogen", "phosphorus", "potassium"],
    default_required_max_ratio=0.9,
    notes="Must preserve N/P/P2O5/K/K2O nutrient basis or explicitly record a conversion assumption.",
)

CHEMICAL_FEEDSTOCK_LOW_CARBON = ProviderFamilyProfile(
    profile_id="chemical_feedstock_low_carbon",
    aliases=["low_carbon_chemical", "chemical_low_carbon", "chemical_feedstock_substitution", "bio_based_chemical"],
    description="Functionally equivalent chemical/feedstock provider with lower-carbon, bio-based, recycled, or alternative route evidence.",
    allowed_units=["kilogram", "kg"],
    allowed_reference_terms=[],
    required_any_terms=["bio", "biomass", "renewable", "recycled", "secondary", "waste", "electrolysis", "low-carbon", "low carbon"],
    preferred_activity_terms=["market for", "production", "bio", "recycled", "from biomass", "from waste", "electrolysis"],
    preferred_market_terms=["market for"],
    forbidden_activity_terms=["infrastructure", "construction", "transport service", "waste treatment", "treatment of"],
    forbidden_reference_terms=["infrastructure", "transport", "treatment"],
    false_positive_terms=["infrastructure", "transport service", "waste treatment"],
    default_required_max_ratio=0.9,
    notes="For strict provider substitution, candidate should preserve the same reference product and unit. Route claims require LCIA intensity screening and human review.",
)

BIO_OR_RECYCLED_MATERIAL_FEEDSTOCK = ProviderFamilyProfile(
    profile_id="bio_based_or_recycled_material_feedstock",
    aliases=["bio_based_or_recycled_material_feedstock", "bio_based_material_feedstock", "recycled_material_feedstock", "low_carbon_material_feedstock", "alternative_feedstock_pathway"],
    description="Functionally equivalent material/feedstock provider substitution, including bio-based, recycled, or otherwise lower-carbon providers for the same reference product.",
    allowed_units=["kilogram", "kg"],
    allowed_reference_terms=[],
    required_any_terms=["bio", "recycled", "secondary", "renewable", "waste", "pyrolysis", "biomass", "ethanol", "dehydration", "sugarcane"],
    preferred_activity_terms=["market for", "production", "bio", "recycled", "from ethanol", "from biomass", "from pyrolysis"],
    preferred_market_terms=["market for", "market group for"],
    forbidden_activity_terms=["infrastructure", "construction", "plant construction", "transport service", "operation", "treatment of", "waste treatment"],
    forbidden_reference_terms=["infrastructure", "transport", "operation", "treatment", "plant"],
    false_positive_terms=["ethylene oxide", "ethylene dichloride", "pipeline system", "infrastructure", "transport service"],
    default_required_max_ratio=0.95,
    notes="Candidate must preserve the same reference product and unit; bio/recycled/feedstock-pathway claims require human review and LCIA intensity screening.",
)

RECYCLED_PLASTIC_RESIN = ProviderFamilyProfile(
    profile_id="recycled_plastic_resin",
    aliases=["recycled_plastic", "recycled_polymer", "recycled_resin", "pcr_plastic", "secondary_plastic"],
    description="Recycled plastic resin/provider with same polymer-grade reference product where the case product/input is a plastic resin.",
    allowed_units=["kilogram", "kg"],
    allowed_reference_terms=["polyethylene", "polypropylene", "polystyrene", "polyvinyl", "pet", "polyethylene terephthalate", "granulate", "resin"],
    required_any_terms=["recycled", "secondary", "post-consumer", "post consumer", "pcr", "regranulate"],
    preferred_activity_terms=["market for", "recycling", "recycled", "granulate"],
    preferred_market_terms=["market for"],
    forbidden_activity_terms=["waste treatment", "incineration", "landfill", "sorting facility construction", "transport"],
    forbidden_reference_terms=["waste", "treatment", "transport"],
    false_positive_terms=["waste treatment", "incineration", "landfill", "ethylene oxide", "ethylene dichloride"],
    default_required_max_ratio=0.9,
    notes="This is for resin-to-resin substitution, not monomer/feedstock substitution. Do not use recycled HDPE to replace ethylene.",
)

RECYCLED_METAL_FEEDSTOCK = ProviderFamilyProfile(
    profile_id="recycled_metal_feedstock",
    aliases=["secondary_metal", "recycled_metal", "scrap_metal", "metal_recycled_content", "low_carbon_metal"],
    description="Secondary/recycled metal material provider with same metal/form reference product where functionally compatible.",
    allowed_units=["kilogram", "kg"],
    allowed_reference_terms=["steel", "iron", "aluminium", "aluminum", "copper", "nickel", "zinc", "scrap", "secondary"],
    required_any_terms=["secondary", "recycled", "scrap", "remelt", "electric arc furnace", "eaf"],
    preferred_activity_terms=["market for", "secondary", "recycled", "remelting", "electric arc furnace"],
    preferred_market_terms=["market for"],
    forbidden_activity_terms=["mine construction", "building construction", "infrastructure", "ore", "transport service"],
    forbidden_reference_terms=["ore", "mine", "infrastructure", "transport"],
    false_positive_terms=["ore", "mine", "tailings", "infrastructure"],
    default_required_max_ratio=0.9,
    notes="Must preserve metal identity and product form; primary-to-secondary substitution may require quality/allocation review.",
)

RECYCLED_GLASS_MINERAL = ProviderFamilyProfile(
    profile_id="recycled_glass_or_mineral_material",
    aliases=["recycled_glass", "cullet", "recycled_mineral", "secondary_glass", "secondary_mineral"],
    description="Recycled glass/mineral material provider such as cullet or secondary aggregate where same material function is preserved.",
    allowed_units=["kilogram", "kg"],
    allowed_reference_terms=["glass", "cullet", "aggregate", "gypsum", "mineral", "sand", "gravel"],
    required_any_terms=["recycled", "secondary", "cullet", "waste glass", "recovered"],
    preferred_activity_terms=["market for", "recycled", "cullet", "secondary"],
    preferred_market_terms=["market for"],
    forbidden_activity_terms=["infrastructure", "construction", "transport service", "landfill"],
    forbidden_reference_terms=["infrastructure", "transport", "landfill"],
    false_positive_terms=["transport", "landfill", "infrastructure"],
    default_required_max_ratio=0.9,
    notes="Must preserve material function and avoid treatment-only datasets unless explicitly modeling recycling process branch.",
)

CEMENTITIOUS_LOW_CLINKER = ProviderFamilyProfile(
    profile_id="cementitious_material_low_clinker",
    aliases=["low_clinker_cement", "scm_substitution", "supplementary_cementitious_material", "cement_low_carbon", "low_carbon_cement"],
    description="Lower-clinker cementitious material or SCM provider where binder/cement function is compatible.",
    allowed_units=["kilogram", "kg"],
    allowed_reference_terms=["cement", "clinker", "slag", "fly ash", "pozzolan", "limestone", "calcined clay"],
    required_any_terms=["slag", "fly ash", "pozzolan", "limestone", "calcined clay", "low clinker", "cement", "scm"],
    preferred_activity_terms=["market for cement", "cement production", "slag", "fly ash", "calcined clay", "limestone"],
    preferred_market_terms=["market for"],
    forbidden_activity_terms=["building construction", "road construction", "concrete mixing plant construction", "transport service"],
    forbidden_reference_terms=["building", "road", "transport"],
    false_positive_terms=["construction", "building", "road", "transport"],
    default_required_max_ratio=0.9,
    notes="Cement/SCM substitutions frequently change binder recipe rather than same-provider replacement; treat as strict only when reference product/function is compatible.",
)

TRANSPORT_LOW_CARBON = ProviderFamilyProfile(
    profile_id="transport_low_carbon",
    aliases=["low_carbon_transport", "transport_mode_shift", "transport_low_carbon", "rail_freight_substitution", "shipping_freight_substitution"],
    description="Lower-carbon transport service provider with mode and unit-basis compatibility.",
    allowed_units=["ton kilometer", "tkm", "kilometer", "km", "person kilometer", "pkm"],
    allowed_reference_terms=["transport", "freight", "lorry", "rail", "ship", "barge", "truck", "ton kilometer"],
    required_any_terms=["transport", "freight", "lorry", "rail", "ship", "barge", "truck", "electric", "train"],
    preferred_activity_terms=["transport", "freight", "rail", "ship", "barge", "lorry"],
    preferred_market_terms=["market for", "market group for"],
    forbidden_activity_terms=["vehicle production", "road construction", "maintenance", "infrastructure"],
    forbidden_reference_terms=["vehicle", "road", "infrastructure"],
    false_positive_terms=["vehicle production", "road construction", "infrastructure"],
    default_required_max_ratio=0.9,
    notes="Transport substitution must preserve service unit such as tkm/pkm/km and should record mode-shift assumptions.",
)

PACKAGING_RECYCLED_LIGHTWEIGHT = ProviderFamilyProfile(
    profile_id="packaging_recycled_or_lightweighted",
    aliases=["recycled_packaging", "packaging_lightweighting", "low_carbon_packaging", "packaging_material_recycled"],
    description="Packaging material provider with recycled content or material reduction compatibility.",
    allowed_units=["kilogram", "kg"],
    allowed_reference_terms=["packaging", "film", "bottle", "container", "cardboard", "paper", "plastic", "glass", "aluminium", "aluminum"],
    required_any_terms=["recycled", "secondary", "lightweight", "light-weight", "packaging", "returnable", "reusable"],
    preferred_activity_terms=["market for", "packaging", "recycled", "bottle", "container", "film"],
    preferred_market_terms=["market for"],
    forbidden_activity_terms=["waste treatment", "incineration", "landfill", "transport service"],
    forbidden_reference_terms=["waste", "treatment", "transport"],
    false_positive_terms=["waste treatment", "landfill", "incineration"],
    default_required_max_ratio=0.9,
    notes="Packaging substitutions may change product design; strict provider replacement requires same packaging function and unit.",
)

SOLVENT_LOW_CARBON_RECYCLED = ProviderFamilyProfile(
    profile_id="solvent_low_carbon_or_recycled",
    aliases=["recycled_solvent", "low_carbon_solvent", "solvent_recovery", "bio_based_solvent"],
    description="Recovered/recycled/bio-based solvent provider with compatible solvent function.",
    allowed_units=["kilogram", "kg"],
    allowed_reference_terms=["solvent", "ethanol", "methanol", "acetone", "toluene", "hexane", "isopropanol"],
    required_any_terms=["recycled", "recovered", "distillation", "bio", "renewable", "solvent"],
    preferred_activity_terms=["market for", "solvent", "recovered", "recycling", "distillation"],
    preferred_market_terms=["market for"],
    forbidden_activity_terms=["fuel", "combustion", "incineration", "waste treatment", "infrastructure"],
    forbidden_reference_terms=["fuel", "waste", "infrastructure"],
    false_positive_terms=["fuel", "combustion", "incineration", "waste treatment"],
    default_required_max_ratio=0.9,
    notes="Solvent recovery may require foreground loop modeling; same-product provider replacement requires purity/function review.",
)

WASTE_TREATMENT_RECYCLING = ProviderFamilyProfile(
    profile_id="waste_treatment_recycling_or_avoided_disposal",
    aliases=["recycling_treatment", "waste_recycling", "avoided_disposal", "waste_treatment_low_carbon"],
    description="Waste-treatment route substitution toward recycling/recovery instead of landfill/incineration where waste function and allocation boundary are explicit.",
    allowed_units=["kilogram", "kg"],
    allowed_reference_terms=["treatment", "waste", "recycling", "landfill", "incineration"],
    required_any_terms=["recycling", "recovery", "sorting", "material recovery", "composting", "anaerobic", "treatment"],
    preferred_activity_terms=["treatment of", "recycling", "material recovery", "sorting", "composting", "anaerobic digestion"],
    preferred_market_terms=["market for"],
    forbidden_activity_terms=["production", "market for electricity", "infrastructure construction"],
    forbidden_reference_terms=["product", "electricity", "infrastructure"],
    false_positive_terms=["construction", "infrastructure"],
    default_required_max_ratio=0.95,
    notes="Waste-route substitutions are boundary/allocation sensitive. Avoided-burden claims must not be silently mixed into attributional provider replacement.",
)

WATER_WASTEWATER_LOW_IMPACT = ProviderFamilyProfile(
    profile_id="water_or_wastewater_treatment_efficiency",
    aliases=["low_impact_water", "water_treatment_low_carbon", "wastewater_treatment_low_carbon", "water_reuse"],
    description="Water supply or wastewater treatment route with lower impact or reuse/recycling function.",
    allowed_units=["cubic meter", "m3", "kilogram", "kg"],
    allowed_reference_terms=["water", "wastewater", "sewage", "treatment"],
    required_any_terms=["water", "wastewater", "reuse", "recycling", "treatment", "desalination", "sewage"],
    preferred_activity_terms=["market for water", "water production", "wastewater treatment", "water treatment", "reuse"],
    preferred_market_terms=["market for"],
    forbidden_activity_terms=["water pump construction", "infrastructure", "pipe construction"],
    forbidden_reference_terms=["infrastructure", "pipe", "pump"],
    false_positive_terms=["construction", "infrastructure", "pipe"],
    default_required_max_ratio=0.9,
    notes="Water/wastewater substitutions require compatible service basis and local boundary review.",
)

CARBON_CAPTURE_CONTROL = ProviderFamilyProfile(
    profile_id="carbon_capture_or_direct_emission_control",
    aliases=["carbon_capture", "ccs", "ccu", "direct_emission_control", "emission_mitigation"],
    description="Direct-emission control or carbon capture route; usually not a simple provider substitution.",
    allowed_units=["kilogram", "kg", "megajoule", "mj", "kilowatt hour", "kwh"],
    allowed_reference_terms=["carbon dioxide", "co2", "capture", "emission", "treatment"],
    required_any_terms=["capture", "ccs", "ccu", "scrubbing", "abatement", "treatment", "carbon dioxide"],
    preferred_activity_terms=["carbon capture", "carbon dioxide capture", "treatment", "scrubbing"],
    preferred_market_terms=["market for"],
    forbidden_activity_terms=["storage tank construction", "pipeline construction", "infrastructure only"],
    forbidden_reference_terms=["infrastructure", "pipeline"],
    false_positive_terms=["infrastructure", "pipeline construction"],
    default_required_max_ratio=0.95,
    notes="Usually belongs to direct-emission-control or new-process-branch materialization, not ordinary provider replacement.",
)

GENERIC_TECHNOSPHERE = ProviderFamilyProfile(
    profile_id="generic_technosphere_provider",
    aliases=["generic", "generic_technosphere_input", "generic_material_supply"],
    description="Generic technosphere provider. Used only when no specific family profile exists.",
    allow_screening_fallback=True,
    requires_lcia_intensity_screen=False,
    default_required_max_ratio=1.0,
    notes="Fallback profile; should not be used for final strict optimization without a family-specific contract.",
)

_PROFILES = [
    ELECTRICITY_LOW_CARBON,
    HYDROGEN_LOW_CARBON,
    FUEL_GAS_LOW_CARBON,
    HEAT_STEAM_LOW_CARBON,
    LIQUID_FUEL_LOW_CARBON,
    FERTILIZER_LOW_CARBON,
    CHEMICAL_FEEDSTOCK_LOW_CARBON,
    BIO_OR_RECYCLED_MATERIAL_FEEDSTOCK,
    RECYCLED_PLASTIC_RESIN,
    RECYCLED_METAL_FEEDSTOCK,
    RECYCLED_GLASS_MINERAL,
    CEMENTITIOUS_LOW_CLINKER,
    TRANSPORT_LOW_CARBON,
    PACKAGING_RECYCLED_LIGHTWEIGHT,
    SOLVENT_LOW_CARBON_RECYCLED,
    WASTE_TREATMENT_RECYCLING,
    WATER_WASTEWATER_LOW_IMPACT,
    CARBON_CAPTURE_CONTROL,
    GENERIC_TECHNOSPHERE,
]

_PROFILE_BY_KEY: Dict[str, ProviderFamilyProfile] = {}
for profile in _PROFILES:
    _PROFILE_BY_KEY[_norm_key(profile.profile_id)] = profile
    for alias in profile.aliases:
        _PROFILE_BY_KEY[_norm_key(alias)] = profile

ONTOLOGY_SECONDARY_TO_OPTIMIZATION_PROFILE = {
    "electricity_grid_mix": ELECTRICITY_LOW_CARBON,
    "heat_or_steam_utility": HEAT_STEAM_LOW_CARBON,
    "solid_fuel": LIQUID_FUEL_LOW_CARBON,
    "liquid_fuel": LIQUID_FUEL_LOW_CARBON,
    "gaseous_fuel": FUEL_GAS_LOW_CARBON,
    "industrial_gas_input": HYDROGEN_LOW_CARBON,
    "road_freight_transport": TRANSPORT_LOW_CARBON,
    "rail_freight_transport": TRANSPORT_LOW_CARBON,
    "water_freight_transport": TRANSPORT_LOW_CARBON,
    "pipeline_transport": TRANSPORT_LOW_CARBON,
    "air_freight_transport": TRANSPORT_LOW_CARBON,
    "water_supply": WATER_WASTEWATER_LOW_IMPACT,
    "wastewater_treatment_service": WATER_WASTEWATER_LOW_IMPACT,
    "solid_waste_treatment": WASTE_TREATMENT_RECYCLING,
    "sludge_waste_treatment": WASTE_TREATMENT_RECYCLING,
    "commodity_inorganic_chemical": CHEMICAL_FEEDSTOCK_LOW_CARBON,
    "commodity_organic_chemical": CHEMICAL_FEEDSTOCK_LOW_CARBON,
    "generic_chemical_aggregate": CHEMICAL_FEEDSTOCK_LOW_CARBON,
    "industrial_solvent": SOLVENT_LOW_CARBON_RECYCLED,
    "process_reagent_or_catalyst": CHEMICAL_FEEDSTOCK_LOW_CARBON,
    "water_treatment_coagulant": CHEMICAL_FEEDSTOCK_LOW_CARBON,
    "water_treatment_neutralizing_agent": CHEMICAL_FEEDSTOCK_LOW_CARBON,
    "water_treatment_disinfectant": CHEMICAL_FEEDSTOCK_LOW_CARBON,
    "water_treatment_generic_chemical": CHEMICAL_FEEDSTOCK_LOW_CARBON,
    "paper_chemical_generic_aggregate": CHEMICAL_FEEDSTOCK_LOW_CARBON,
    "paper_retention_aid": CHEMICAL_FEEDSTOCK_LOW_CARBON,
    "paper_sizing_agent": CHEMICAL_FEEDSTOCK_LOW_CARBON,
    "pulp_or_paper_feedstock": BIO_OR_RECYCLED_MATERIAL_FEEDSTOCK,
    "polymer_resin": RECYCLED_PLASTIC_RESIN,
    "petrochemical_monomer_or_intermediate": BIO_OR_RECYCLED_MATERIAL_FEEDSTOCK,
    "metal_or_mineral_feedstock": RECYCLED_METAL_FEEDSTOCK,
    "cementitious_or_glass_material": CEMENTITIOUS_LOW_CLINKER,
    "petroleum_bitumen_material": LIQUID_FUEL_LOW_CARBON,
    "generic_material_aggregate": GENERIC_TECHNOSPHERE,
    "auxiliary_material_aggregate": CHEMICAL_FEEDSTOCK_LOW_CARBON,
    "packaging_material_aggregate": PACKAGING_RECYCLED_LIGHTWEIGHT,
    "construction_material_aggregate": CEMENTITIOUS_LOW_CLINKER,
    "fertilizer_nutrient_input": FERTILIZER_LOW_CARBON,
    "agrochemical_generic_aggregate": CHEMICAL_FEEDSTOCK_LOW_CARBON,
    "agrochemical_pesticide_input": CHEMICAL_FEEDSTOCK_LOW_CARBON,
    "seed_or_biomass_feedstock": BIO_OR_RECYCLED_MATERIAL_FEEDSTOCK,
    "converting_packaging_auxiliary": PACKAGING_RECYCLED_LIGHTWEIGHT,
    "unknown_chemical_input": GENERIC_TECHNOSPHERE,
    "unknown_material_input": GENERIC_TECHNOSPHERE,
    "unknown_energy_or_utility": GENERIC_TECHNOSPHERE,
    "unknown_service_input": GENERIC_TECHNOSPHERE,
    "unknown_waste_or_output": GENERIC_TECHNOSPHERE,
}


def _ontology_profile_for_key(key: Optional[str]) -> ProviderFamilyProfile | None:
    if family_for_secondary is None:
        return None
    fam = family_for_secondary(key or "")
    if fam is None:
        return None
    return ONTOLOGY_SECONDARY_TO_OPTIMIZATION_PROFILE.get(fam.secondary_family)


def get_provider_family_profile(
    target_provider_family: Optional[str],
    flow_family: Optional[str] = None,
    intervention_goal: Optional[str] = None,
) -> ProviderFamilyProfile:
    """Return the best available family profile for a target provider family.

    Lookup order prioritizes explicit ``target_provider_family``, then
    ``intervention_goal``, then ``flow_family``. Heuristics catch common LCA
    wording when the exact family label is not yet normalized.
    """
    for key in [target_provider_family, intervention_goal, flow_family]:
        nk = _norm_key(key)
        if nk in _PROFILE_BY_KEY:
            return _PROFILE_BY_KEY[nk]
        ontology_profile = _ontology_profile_for_key(key)
        if ontology_profile is not None:
            return ontology_profile

    joined = " ".join([target_provider_family or "", flow_family or "", intervention_goal or ""]).lower()
    if any(x in joined for x in ["electric", "renewable power", "green power"]):
        return ELECTRICITY_LOW_CARBON if any(x in joined for x in ["low", "renew", "green", "solar", "wind", "hydro"]) else GENERIC_TECHNOSPHERE
    if "hydrogen" in joined:
        return HYDROGEN_LOW_CARBON
    if any(x in joined for x in ["biomethane", "biogas", "natural gas", "gas fuel", "rng"]):
        return FUEL_GAS_LOW_CARBON
    if any(x in joined for x in ["steam", "process heat", "heat pump", "waste heat"]):
        return HEAT_STEAM_LOW_CARBON
    if any(x in joined for x in ["diesel", "gasoline", "biofuel", "ethanol", "biodiesel", "liquid fuel", "jet fuel"]):
        return LIQUID_FUEL_LOW_CARBON
    if any(x in joined for x in ["fertil", "nutrient", "urea", "ammonia", "ammonium"]):
        return FERTILIZER_LOW_CARBON
    if any(x in joined for x in ["cement", "clinker", "scm", "fly ash", "slag", "calcined clay"]):
        return CEMENTITIOUS_LOW_CLINKER
    if any(x in joined for x in ["transport", "freight", "lorry", "truck", "rail", "barge", "ship"]):
        return TRANSPORT_LOW_CARBON
    if any(x in joined for x in ["recycled plastic", "polymer", "pcr", "resin"]):
        return RECYCLED_PLASTIC_RESIN
    if any(x in joined for x in ["metal", "steel", "aluminium", "aluminum", "copper", "scrap"]):
        return RECYCLED_METAL_FEEDSTOCK
    if any(x in joined for x in ["glass", "cullet", "aggregate", "mineral"]):
        return RECYCLED_GLASS_MINERAL
    if any(x in joined for x in ["packaging", "lightweight"]):
        return PACKAGING_RECYCLED_LIGHTWEIGHT
    if any(x in joined for x in ["solvent", "recovered solvent"]):
        return SOLVENT_LOW_CARBON_RECYCLED
    if any(x in joined for x in ["waste treatment", "recycling", "landfill", "incineration", "avoided disposal"]):
        return WASTE_TREATMENT_RECYCLING
    if any(x in joined for x in ["water", "wastewater", "sewage"]):
        return WATER_WASTEWATER_LOW_IMPACT
    if any(x in joined for x in ["carbon capture", "ccs", "ccu", "direct emission", "emission control"]):
        return CARBON_CAPTURE_CONTROL
    if any(x in joined for x in ["bio", "recycled", "secondary", "feedstock", "alternative pathway"]):
        return BIO_OR_RECYCLED_MATERIAL_FEEDSTOCK
    if any(x in joined for x in ["chemical", "feedstock"]):
        return CHEMICAL_FEEDSTOCK_LOW_CARBON
    return GENERIC_TECHNOSPHERE


def list_provider_family_profiles() -> List[Dict[str, Any]]:
    return [p.to_dict() for p in _PROFILES]

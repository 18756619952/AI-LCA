from __future__ import annotations

import re


LOW_CARBON_ELECTRICITY_ROUTE_PATTERNS = (
    "photovoltaic",
    "solar",
    "wind",
    "hydro",
    "hydropower",
    "geothermal",
    "nuclear",
)


def _contains_route_term(text: str, term: str) -> bool:
    """Match electricity generation routes as terms, not substrings."""
    if not term:
        return False
    aliases = {
        "solar": ("solar",),
        "hydro": ("hydro", "hydropower", "hydro power", "hydroelectric", "hydroelectricity"),
        "hydropower": ("hydropower", "hydro power", "hydroelectric", "hydroelectricity"),
    }.get(term, (term,))
    for alias in aliases:
        if re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", text):
            return True
    return False


def explicit_electricity_generation_route(raw_flow_name: str | None, canonical_flow_name: str | None = None) -> str:
    text = f"{raw_flow_name or ''} {canonical_flow_name or ''}".lower()
    if "electricity" not in text and "power" not in text:
        return ""
    for term in LOW_CARBON_ELECTRICITY_ROUTE_PATTERNS:
        if _contains_route_term(text, term):
            if term == "solar":
                return "photovoltaic"
            if term == "hydropower":
                return "hydro"
            return term
    return ""


def infer_carrier_family(raw_flow_name: str | None, canonical_flow_name: str | None = None) -> str:
    text = f"{raw_flow_name or ''} {canonical_flow_name or ''}".lower()
    if "electricity" in text:
        return "electricity"
    if "biomass energy" in text or "bioenergy" in text or "biomass heat" in text or "bio heat" in text:
        return "biomass_heat"
    if "lpg" in text or "liquefied petroleum gas" in text:
        return "lpg_fuel"
    if "coke oven gas" in text:
        return "industrial_byproduct_gas"
    if "natural gas" in text:
        return "combustible_gas"
    if "hydrogen" in text:
        return "industrial_hydrogen"
    if any(term in text for term in ["coke breeze", "coke", "anthracite", "hard coal", "coal", "charcoal", "petroleum coke"]):
        return "solid_fuel"
    if any(term in text for term in ["diesel", "gasoline", "petrol", "fuel oil", "kerosene"]):
        return "liquid_fuel"
    if "propane" in text:
        return "combustible_gas"
    return "utility_generic"


def get_carrier_family_policy(raw_flow_name: str | None, canonical_flow_name: str | None = None) -> dict:
    family = infer_carrier_family(raw_flow_name, canonical_flow_name)
    electricity_route = explicit_electricity_generation_route(raw_flow_name, canonical_flow_name)

    policies = {
        "electricity": {
            "family": "electricity",
            "require_market_dataset": False if electricity_route else True,
            "allow_generation_dataset": bool(electricity_route),
            "electricity_generation_route": electricity_route,
            "preferred_candidate_patterns": (
                [
                    f"electricity production, {electricity_route}",
                    f"{electricity_route} electricity",
                    "electricity, low voltage",
                ]
                if electricity_route
                else [
                    "market group for electricity, medium voltage",
                    "market for electricity, medium voltage",
                    "electricity, medium voltage",
                ]
            ),
            "hard_forbidden_patterns": (
                [
                    "import from",
                    "treatment of",
                    "waste treatment",
                    "wastewater",
                    "sewage",
                    "sludge",
                    "landfill",
                    "incineration",
                ]
                if electricity_route
                else [
                    "power plant",
                    "electricity production",
                    "import from",
                    "treatment of",
                    "waste treatment",
                    "wastewater",
                    "sewage",
                    "sludge",
                    "landfill",
                    "incineration",
                ]
            ),
        },
        "combustible_gas": {
            "family": "combustible_gas",
            "require_market_dataset": True,
            "preferred_candidate_patterns": [
                "market group for liquefied petroleum gas",
                "market for liquefied petroleum gas",
                "liquefied petroleum gas",
                "lpg",
                "market for propane",
                "propane",
                "market for natural gas, low pressure",
                "market for natural gas, high pressure",
                "natural gas, low pressure",
                "natural gas, high pressure",
            ],
            "hard_forbidden_patterns": [
                "at extraction",
                "unprocessed",
                "processing plant",
                "vented",
                "flare",
            ],
        },
        "lpg_fuel": {
            "family": "lpg_fuel",
            "require_market_dataset": True,
            "preferred_candidate_patterns": [
                "market group for liquefied petroleum gas",
                "market for liquefied petroleum gas",
                "liquefied petroleum gas",
                "lpg",
                "market for propane",
                "propane",
            ],
            "hard_forbidden_patterns": [
                "natural gas",
                "passenger car",
                "vehicle",
                "transport",
                "burned in",
                "machinery",
            ],
        },
        "biomass_heat": {
            "family": "biomass_heat",
            "require_market_dataset": False,
            "preferred_candidate_patterns": [
                "heat production, wood chips",
                "heat production, hardwood chips",
                "heat production, softwood chips",
                "heat production, biomass",
                "market for heat, from wood chips",
                "heat, from wood chips",
                "wood chips, burned in furnace",
                "biomass heat",
            ],
            "hard_forbidden_patterns": [
                "ethanol",
                "methanol",
                "biodiesel",
                "petrol",
                "diesel",
                "market for biomass",
                "market for wood chips",
            ],
        },
        "industrial_byproduct_gas": {
            "family": "industrial_byproduct_gas",
            "require_market_dataset": False,
            "preferred_candidate_patterns": [
                "coke oven gas",
                "market for coke oven gas",
            ],
            "hard_forbidden_patterns": [
                "market for natural gas",
                "natural gas, low pressure",
                "natural gas, high pressure",
            ],
        },
        "solid_fuel": {
            "family": "solid_fuel",
            "require_market_dataset": True,
            "preferred_candidate_patterns": [
                "market for coke",
                "coke",
                "market for hard coal",
                "hard coal",
                "anthracite",
                "coke breeze",
                "charcoal",
                "market for petroleum coke",
            ],
            "hard_forbidden_patterns": [
                "burned in",
                "heat production",
                "transport",
            ],
        },
        "liquid_fuel": {
            "family": "liquid_fuel",
            "require_market_dataset": True,
            "preferred_candidate_patterns": [
                "market for light fuel oil",
                "light fuel oil",
                "market for heavy fuel oil",
                "heavy fuel oil",
                "market for residual fuel oil",
                "residual fuel oil",
                "market for diesel",
                "diesel",
                "market for petrol, unleaded",
                "market for petrol, low-sulfur",
                "market for petrol",
                "petrol, unleaded",
                "petrol, low-sulfur",
                "gasoline",
                "petrol",
                "kerosene",
            ],
            "hard_forbidden_patterns": [
                "burned in",
                "diesel-electric generating set",
                "for oil and gas extraction",
            ],
        },
        "industrial_hydrogen": {
            "family": "industrial_hydrogen",
            "require_market_dataset": True,
            "preferred_candidate_patterns": [
                "market for hydrogen, gaseous",
                "market group for hydrogen, gaseous",
                "hydrogen, gaseous",
                "market for hydrogen",
            ],
            "hard_forbidden_patterns": [
                "hydrogen peroxide",
                "hydrogen sulfide",
                "steam reforming",
                "electrolysis",
            ],
        },
        "utility_generic": {
            "family": "utility_generic",
            "require_market_dataset": True,
            "preferred_candidate_patterns": ["market for"],
            "hard_forbidden_patterns": [],
        },
    }
    return dict(policies[family])

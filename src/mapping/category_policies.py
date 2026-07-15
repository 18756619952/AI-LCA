from __future__ import annotations

"""Reusable category-level policies for LCI-to-Brightway mapping.

This module intentionally avoids per-flow patches.  It provides:
- broad object-type classification signals;
- category-level search/query hints;
- generic material identity gates for commodity chemicals/minerals;
- high-risk category detection for audit/reviewer routing.

Specific chemical names may appear only as examples within broad families
(e.g., ammonia/urea as nitrogenous nutrient compounds), not as record-id or
test-case-specific branches.
"""

import re
from typing import Any


def norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def tokens(value: Any) -> list[str]:
    return [t for t in re.split(r"[^a-zA-Z0-9]+", norm(value)) if t]


def token_set(value: Any) -> set[str]:
    return set(tokens(value))


def contains_any(text: Any, terms: list[str] | tuple[str, ...] | set[str]) -> bool:
    t = norm(text)
    return any(norm(term) and norm(term) in t for term in terms)


def has_regex(text: Any, patterns: list[str] | tuple[str, ...]) -> bool:
    t = norm(text)
    for pattern in patterns:
        try:
            if re.search(pattern, t, flags=re.I):
                return True
        except re.error:
            continue
    return False


def contains_nutrient_basis_marker(text: Any) -> bool:
    """Match reporting bases such as "as N" as standalone phrases."""
    return has_regex(text, (r"\bas\s+n\b", r"\bas\s+p2o5\b", r"\bas\s+k2o\b"))


CATEGORY_TERMS: dict[str, dict[str, Any]] = {
    "transport_service": {
        "terms": ["transport", "freight", "lorry", "truck", "shipping", "rail", "barge"],
        "units": ["tkm", "t*km", "ton kilometer", "ton kilometre", "ton-km", "tonne kilometer"],
    },
    "nutrient": {
        "terms": [
            "fertilizer", "fertiliser", "nutrient", "nitrogen", "phosphorus", "potassium",
            "p2o5", "k2o", "ammonia", "ammonium", "nitrate", "phosphate", "potash", "urea",
        ],
        "search_terms": [
            "fertiliser", "fertilizer", "inorganic fertiliser", "nitrogen fertiliser",
            "phosphorus fertiliser", "potassium fertiliser", "ammonium", "nitrate", "phosphate",
        ],
        "forbidden_terms": [
            "organic", "organo-mineral", "manure", "compost", "waste", "recycled",
            "transport", "packaging", "equipment", "infrastructure", "treatment",
        ],
    },
    "energy_carrier": {
        "terms": [
            "electricity", "power", "heat", "steam", "fuel", "diesel", "gasoline", "petrol",
            "natural gas", "methane", "biogas", "hydrogen", "fuel oil", "lpg", "propane",
            "coal", "hard coal", "anthracite", "coke", "coke breeze", "coke oven gas",
            "charcoal", "petroleum coke", "biomethane",
        ],
    },
    "bio_process_input": {
        "terms": [
            "enzyme", "enzymes", "biocatalyst", "microorganism", "microbial", "fermentation organism",
            "culture", "yeast", "bacteria", "fungi",
        ],
        "regex": [r"\b[a-z][a-z0-9-]*ase\b"],
        "search_terms": ["enzyme", "enzymes", "biocatalyst", "microorganism", "fermentation", "biomass"],
    },
    "agrochemical_or_pesticide": {
        # Taxonomy fallback for crop-protection products. This is intentionally
        # broader than a fixed herbicide/pesticide word list; LLM/semantic
        # planning remains the primary classifier, and these terms only provide
        # deterministic recall when LLM output is absent or unstable.
        "terms": [
            "herbicide", "pesticide", "insecticide", "fungicide", "agrochemical",
            "plant protection product", "plant protection chemical", "crop protection",
            "crop protection agent", "crop protection chemical", "weed control",
            "weed killer", "weedkiller", "pest control", "disease control",
            "foliar spray", "spray agent", "field application chemical",
            "formulated agricultural chemical", "active ingredient",
        ],
        "use_role_terms": [
            "weed", "pest", "fungal", "disease", "crop protection", "plant protection",
            "field application", "foliar", "spray", "pre-emergence", "post-emergence",
        ],
        "stage_terms": [
            "cultivation", "agriculture", "field", "farm", "plantation", "crop",
            "nursery", "growing", "harvest", "land preparation",
        ],
        "search_terms": [
            "market for pesticide, unspecified",
            "pesticide, unspecified",
            "market for plant protection product",
            "agrochemical",
            "herbicide",
            "pesticide",
            "fungicide",
            "insecticide",
        ],
    },
    "formulated_material": {
        "terms": ["herbicide", "pesticide", "insecticide", "fungicide", "active ingredient", "agrochemical", "plant protection product"],
    },
    "bulk_mineral_or_ph_regulator": {
        "terms": [
            "lime", "limestone", "dolomite", "carbonate", "oxide", "hydroxide",
            "ph regulator", "neutralising agent", "neutralizing agent", "soil amendment",
            "liming agent", "mineral amendment",
        ],
        "search_terms": ["lime", "limestone", "carbonate", "oxide", "hydroxide", "neutralising agent", "neutralizing agent"],
    },
    "commodity_chemical": {
        "terms": [
            "acid", "hydroxide", "oxide", "carbonate", "chloride", "sulfate", "sulphate",
            "nitrate", "phosphate", "ammonia", "ammonium", "solvent", "chemical",
            "sodium hydroxide", "potassium hydroxide", "naoh", "koh", "soda ash",
        ],
    },
}

TRANSPORT_SERVICE_UNITS = {norm(x) for x in CATEGORY_TERMS["transport_service"]["units"]} | {
    "ton km",
    "t km",
    "t*km",
    "t-km",
    "kg kilometer",
    "kg-kilometer",
    "kg km",
    "kg*km",
}

INVENTORY_UNITS = {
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
    "tonne",
    "tonnes",
    "l",
    "liter",
    "liters",
    "litre",
    "litres",
    "m3",
    "cubic meter",
    "cubic meters",
    "cubic metre",
    "cubic metres",
    "mj",
    "gj",
    "kwh",
    "mwh",
}

CHEMICAL_CLASS_TERMS = {
    "acid", "hydroxide", "oxide", "carbonate", "chloride", "sulfate", "sulphate",
    "nitrate", "phosphate", "ammonia", "ammonium", "solvent", "chemical", "urea",
}

COMMON_NON_IDENTITY_TOKENS = {
    "market", "group", "for", "production", "of", "the", "a", "an", "and", "or", "in", "at",
    "to", "from", "with", "without", "water", "solution", "state", "grade", "as", "unspecified",
    "regional", "global", "row", "glo", "rerc", "cutoff", "brightway", "ecoinvent",
    "kg", "kilogram", "mj", "kwh", "ton", "tonne", "transport", "freight",
}

ANION_OR_CLASS_TOKENS = {
    "carbonate", "oxide", "hydroxide", "chloride", "sulfate", "sulphate", "nitrate",
    "phosphate", "acid", "ammonia", "ammonium", "urea",
}


def looks_like_transport_service(text: Any, unit: Any = None, flow_type: Any = None) -> bool:
    combined = f"{text} {flow_type or ''} {unit or ''}"
    unit_l = norm(unit)
    text_l = norm(text)
    if unit_l in INVENTORY_UNITS and contains_any(text_l, CATEGORY_TERMS["energy_carrier"]["terms"]):
        return False
    return (
        unit_l in TRANSPORT_SERVICE_UNITS
        or contains_any(combined, CATEGORY_TERMS["transport_service"]["terms"])
    )


def looks_like_nutrient(text: Any) -> bool:
    t = norm(text)
    if contains_any(
        t,
        (
            "potassium hydroxide",
            "sodium hydroxide",
            "koh",
            "naoh",
            "hydroxide solution",
        ),
    ):
        return False
    return contains_any(text, CATEGORY_TERMS["nutrient"]["terms"])


def looks_like_energy_carrier(text: Any) -> bool:
    return contains_any(text, CATEGORY_TERMS["energy_carrier"]["terms"])


def looks_like_bio_process_input(text: Any) -> bool:
    return contains_any(text, CATEGORY_TERMS["bio_process_input"]["terms"]) or has_regex(
        text, CATEGORY_TERMS["bio_process_input"]["regex"]
    )


def looks_like_formulated_material(text: Any) -> bool:
    t = norm(text)
    if contains_any(t, CATEGORY_TERMS["formulated_material"]["terms"]):
        return True
    # Parentheses alone are common for concentration, purity, and abbreviations
    # such as "KOH solution (35%)" or "purified terephthalic acid (PTA)".
    # Treat them as formulated-material anchors only when the row already has
    # crop-protection or active-ingredient language.
    if "(" in str(text or "") and ")" in str(text or ""):
        return contains_any(
            t,
            tuple(CATEGORY_TERMS["agrochemical_or_pesticide"]["terms"])
            + tuple(CATEGORY_TERMS["agrochemical_or_pesticide"]["use_role_terms"]),
        )
    return False


def looks_like_agrochemical_or_pesticide(text: Any, stage: Any = None, context: Any = None) -> bool:
    """Classify crop-protection/agrochemical inputs by function role.

    Fertilizer/nutrient identities are explicitly excluded from this family.
    Field-applied nutrients and crop-protection chemicals share agricultural
    context, but they are not substitutable proxy families.
    """
    combined = f"{text or ''} {context or ''}"
    # Category guard: nutrient identities such as DAP, ammonium phosphate, urea,
    # potash, P2O5/K2O/N must remain in fertilizer/nutrient mapping.  The guard
    # is applied to the flow identity itself, not broad context/stage text, so a
    # stage named "nutrient recovery" does not suppress real crop-protection
    # records.
    if contains_any(text, FERTILIZER_IDENTITY_TERMS):
        return False
    stage_l = norm(stage)
    terms = CATEGORY_TERMS["agrochemical_or_pesticide"]["terms"]
    use_terms = CATEGORY_TERMS["agrochemical_or_pesticide"]["use_role_terms"]
    stage_terms = CATEGORY_TERMS["agrochemical_or_pesticide"]["stage_terms"]
    if contains_any(combined, terms):
        return True
    # Role/context pair: e.g., "weed control agent" in cultivation stage.
    return contains_any(combined, use_terms) and (contains_any(stage_l, stage_terms) or contains_any(combined, stage_terms))


def agrochemical_proxy_policy(text: Any, stage: Any = None, context: Any = None) -> dict[str, Any]:
    """Return a reusable proxy policy for crop-protection chemicals.

    The policy is family-level: it does not depend on a particular flow name.
    It can be attached to LCI-SG mapping plans, semantic mapping policies, or
    legacy strategy hints and should be preserved downstream unless an explicit
    invalid/reject gate is triggered.
    """
    is_family = looks_like_agrochemical_or_pesticide(text, stage=stage, context=context)
    return {
        "flow_family": "agrochemical_or_pesticide" if is_family else None,
        "chemical_use_role": "crop_protection" if is_family else None,
        "proxy_allowed": bool(is_family),
        "proxy_family": "agrochemical_or_pesticide" if is_family else None,
        "proxy_strategy": "generic_pesticide_unspecified_proxy" if is_family else None,
        "proxy_risk": "high" if is_family else None,
        "preferred_query_terms": list(CATEGORY_TERMS["agrochemical_or_pesticide"].get("search_terms") or []) if is_family else [],
        "fallback_provider_strategy": "market_for_pesticide_unspecified" if is_family else None,
        "requires_assumption": bool(is_family),
        "requires_user_review_later": bool(is_family),
    }


def looks_like_bulk_mineral_or_ph_regulator(text: Any) -> bool:
    return contains_any(text, CATEGORY_TERMS["bulk_mineral_or_ph_regulator"]["terms"])


def looks_like_commodity_chemical(text: Any) -> bool:
    return contains_any(text, CATEGORY_TERMS["commodity_chemical"]["terms"])


def high_risk_mapping_category(text: Any) -> str | None:
    """Return a broad high-risk category label, not a flow-specific exception."""
    # Explicit exchange identities beat process context suffixes such as
    # "ammonia plant" or "steam production".
    if contains_any(text, ["lubricant", "lubricants", "lubricating oil"]):
        return None
    if contains_any(text, ["water", "natural gas", "diesel", "fuel oil", "residual oil"]):
        return None
    if looks_like_bio_process_input(text):
        return "bio_process_input_or_biocatalyst"
    if looks_like_agrochemical_or_pesticide(text) or looks_like_formulated_material(text):
        return "agrochemical_or_pesticide"
    if looks_like_bulk_mineral_or_ph_regulator(text):
        return "bulk_mineral_or_ph_regulator"
    if looks_like_nutrient(text):
        return "nutrient_or_fertilizer"
    if looks_like_commodity_chemical(text):
        return "commodity_chemical_identity_sensitive"
    if contains_any(text, ["emission", "carbon dioxide", "methane", "nitrous oxide", "n2o", "co2", "ch4"]):
        return "direct_emission_or_biosphere"
    return None


def significant_identity_tokens(text: Any) -> set[str]:
    toks = token_set(text)
    return {
        t for t in toks
        if len(t) >= 3
        and t not in COMMON_NON_IDENTITY_TOKENS
        and not t.isdigit()
    }


def chemical_class_tokens(text: Any) -> set[str]:
    return significant_identity_tokens(text) & CHEMICAL_CLASS_TERMS


def extract_compound_signature(text: Any) -> tuple[str | None, str | None]:
    """Very small generic signature for common inorganic names.

    Returns (leading_identity_token, anion/class_token).  For "calcium carbonate",
    returns ("calcium", "carbonate").  It is intentionally heuristic and used only
    as a conservative mismatch penalty/gate, not as chemical parsing truth.
    """
    toks = tokens(text)
    for idx, tok in enumerate(toks):
        if tok in ANION_OR_CLASS_TOKENS:
            head = toks[idx - 1] if idx > 0 else None
            if head in COMMON_NON_IDENTITY_TOKENS:
                head = None
            return head, tok
    return None, None


def identity_overlap_score(target: Any, candidate_text: Any) -> tuple[float, list[str]]:
    target_l = norm(target)
    cand_l = norm(candidate_text)
    if not target_l:
        return 0.0, []

    reasons: list[str] = []
    score = 0.0

    if target_l and target_l in cand_l:
        score += 180.0
        reasons.append("material_identity:target_phrase_present")

    target_terms = significant_identity_tokens(target_l)
    cand_terms = significant_identity_tokens(cand_l)
    overlap = target_terms & cand_terms
    if overlap:
        score += min(80.0, 18.0 * len(overlap))
        reasons.append("material_identity:token_overlap:" + ",".join(sorted(overlap)))

    target_head, target_class = extract_compound_signature(target_l)
    cand_head, cand_class = extract_compound_signature(cand_l)
    if target_class and cand_class:
        if target_class == cand_class and target_head and cand_head:
            if target_head == cand_head:
                score += 120.0
                reasons.append(f"material_identity:compound_signature_match:{target_head}_{target_class}")
            else:
                score -= 220.0
                reasons.append(f"material_identity:compound_head_mismatch:{target_head}_vs_{cand_head}_{target_class}")
        elif target_class != cand_class:
            score -= 80.0
            reasons.append(f"material_identity:compound_class_mismatch:{target_class}_vs_{cand_class}")

    return score, reasons


def material_identity_gate(target: Any, candidate_name: Any, reference_product: Any) -> tuple[bool, list[str]]:
    """Generic conservative identity gate for commodity chemicals/materials."""
    target_l = norm(target)
    if not target_l:
        return True, []
    candidate_text = norm(f"{candidate_name} || {reference_product}")

    # Only gate identity-sensitive chemical/mineral-like targets.
    if not (
        looks_like_commodity_chemical(target_l)
        or looks_like_bulk_mineral_or_ph_regulator(target_l)
        or chemical_class_tokens(target_l)
    ):
        return True, []

    target_terms = significant_identity_tokens(target_l)
    cand_terms = significant_identity_tokens(candidate_text)
    target_classes = chemical_class_tokens(target_l)

    if target_l in candidate_text:
        return True, ["material_identity_gate:target_phrase_present"]

    # Require at least one non-class identity token for named chemicals/minerals.
    non_class_target_terms = target_terms - CHEMICAL_CLASS_TERMS
    if non_class_target_terms and not (non_class_target_terms & cand_terms):
        return False, ["material_identity_gate:missing_nonclass_identity_token"]

    # Require shared class token when target declares a chemical class.
    if target_classes and not (target_classes & chemical_class_tokens(candidate_text)):
        return False, ["material_identity_gate:missing_chemical_class_token"]

    target_head, target_class = extract_compound_signature(target_l)
    cand_head, cand_class = extract_compound_signature(candidate_text)
    if target_class and cand_class and target_class == cand_class and target_head and cand_head and target_head != cand_head:
        return False, ["material_identity_gate:compound_head_mismatch"]

    return True, ["material_identity_gate:category_identity_satisfied"]


def default_search_terms_for_object_type(object_type: str, raw_flow_name: str, canonical_flow_name: str) -> list[str]:
    text = f"{raw_flow_name} {canonical_flow_name}"
    if object_type == "bio_input" or looks_like_bio_process_input(text):
        return list(CATEGORY_TERMS["bio_process_input"]["search_terms"])
    if object_type == "nutrient" or looks_like_nutrient(text):
        return list(CATEGORY_TERMS["nutrient"]["search_terms"])
    if looks_like_bulk_mineral_or_ph_regulator(text):
        return list(CATEGORY_TERMS["bulk_mineral_or_ph_regulator"]["search_terms"])
    return []


def infer_bio_process_role(text: Any) -> tuple[str, list[str]]:
    t = norm(text)
    if contains_any(t, ["enzyme", "biocatalyst"]) or has_regex(t, CATEGORY_TERMS["bio_process_input"]["regex"]):
        return "industrial_biocatalyst_input", ["enzyme", "enzymes", "industrial enzyme", "biocatalyst"]
    if contains_any(t, ["microorganism", "microbial", "fermentation organism", "culture", "yeast", "bacteria", "fungi"]):
        return "fermentation_biological_input", ["microorganism", "fermentation", "biomass", "culture"]
    return "biological_process_input", list(CATEGORY_TERMS["bio_process_input"]["search_terms"])

# --------------------------------------------------------------------------------------
# Fertilizer / nutrient identity contracts
# --------------------------------------------------------------------------------------

FERTILIZER_IDENTITY_TERMS = (
    "fertilizer", "fertiliser", "nutrient", "nitrogen", "phosphorus", "potassium",
    "p2o5", "k2o",
    "ammonia", "ammonium", "nitrate", "phosphate", "potash", "urea",
    "diammonium phosphate", "di-ammonium phosphate", "dap",
    "monoammonium phosphate", "mono-ammonium phosphate", "map",
    "ammonium phosphate", "phosphate fertiliser", "phosphate fertilizer",
    "np fertilizer", "np fertiliser", "n-p fertilizer", "n-p fertiliser",
    "compound fertilizer", "compound fertiliser", "npk fertilizer", "npk fertiliser",
    "potassium chloride", "kcl", "muriate of potash", "potassium sulphate", "potassium sulfate",
    "ammonium nitrate", "ammonium sulfate", "ammonium sulphate", "urea ammonium nitrate",
)

FERTILIZER_PROVIDER_TERMS = (
    "fertiliser", "fertilizer", "inorganic fertiliser", "inorganic fertilizer",
    "nitrogen fertiliser", "nitrogen fertilizer", "phosphorus fertiliser", "phosphorus fertilizer",
    "potassium fertiliser", "potassium fertilizer", "ammonium", "nitrate", "phosphate",
    "phosphate fertiliser", "phosphate fertilizer", "potash", "urea",
)

PESTICIDE_PROVIDER_TERMS = (
    "pesticide", "herbicide", "fungicide", "insecticide", "agrochemical",
    "plant protection", "crop protection", "weed control", "weed killer", "pest control",
)


def looks_like_fertilizer_or_nutrient(text: Any, context: Any = None) -> bool:
    """Return True for fertilizer/nutrient identities and nutrient compounds.

    Provider-family contract v1 uses *flow identity* as the trigger.  Broad
    process/stage phrases such as "nutrient recovery" are not sufficient because
    they can surround non-nutrient inputs such as Hexane or Natural gas.  Optional
    context may add support only when the flow text already contains a nutrient
    marker or a recognized nutrient compound.
    """
    flow_text = norm(text)
    if not flow_text:
        return False

    # Strong nutrient-bearing identities.  These can trigger the contract from
    # the flow name alone.
    if contains_any(flow_text, FERTILIZER_IDENTITY_TERMS) or contains_nutrient_basis_marker(flow_text):
        return True

    # Retain the older nutrient taxonomy only for flow names, not for stage or
    # process context.  This prevents "lipid extraction and nutrient recovery"
    # from turning solvent/fuel records into fertilizer records.
    return looks_like_nutrient(flow_text)


def looks_like_pesticide_provider(text: Any) -> bool:
    return contains_any(text, PESTICIDE_PROVIDER_TERMS)


def looks_like_fertilizer_provider(text: Any) -> bool:
    return contains_any(text, FERTILIZER_PROVIDER_TERMS) or contains_nutrient_basis_marker(text)


def fertilizer_proxy_policy(text: Any, stage: Any = None, context: Any = None) -> dict[str, Any]:
    """Return the category contract for fertilizer/nutrient inputs.

    The contract is not a flow-specific provider lock.  It states the allowed
    fallback family and the forbidden cross-family proxies.  Exact datasets are
    still preferred, but if no exact provider is accepted, fallback must remain
    within fertilizer/nutrient datasets instead of drifting into pesticide or
    other field-chemical proxies.
    """
    # Full-model v2: fertilizer identity must be triggered by the flow name/text
    # itself, not by broad stage/process context such as "nutrient recovery".
    # Context may inform preferred query terms below, but cannot turn Hexane or
    # Natural gas into a fertilizer/nutrient record.
    flow_text = str(text or "")
    combined = f"{text or ''} {stage or ''} {context or ''}"
    is_family = looks_like_fertilizer_or_nutrient(flow_text)
    preferred: list[str] = []
    t = norm(flow_text)
    if "diammonium phosphate" in t or re.search(r"\bdap\b", t):
        preferred.extend([
            "diammonium phosphate",
            "ammonium phosphate fertilizer",
            "ammonium phosphate fertiliser",
            "phosphate fertilizer",
            "phosphate fertiliser",
            "market for inorganic phosphorus fertiliser, as P2O5",
            "inorganic phosphorus fertiliser, as P2O5",
        ])
    elif "monoammonium phosphate" in t or re.search(r"\bmap\b", t) or "ammonium phosphate" in t:
        preferred.extend([
            "ammonium phosphate fertilizer",
            "ammonium phosphate fertiliser",
            "phosphate fertilizer",
            "phosphate fertiliser",
            "market for inorganic phosphorus fertiliser, as P2O5",
        ])
    elif any(x in t for x in ["phosphorus", "phosphate", "p2o5"]):
        preferred.extend([
            "market for inorganic phosphorus fertiliser, as P2O5",
            "inorganic phosphorus fertiliser, as P2O5",
            "phosphorus fertiliser",
            "phosphate fertiliser",
        ])
    elif any(x in t for x in ["potassium", "potash", "k2o", "kcl", "potassium chloride"]):
        preferred.extend([
            "market for inorganic potassium fertiliser, as K2O",
            "inorganic potassium fertiliser, as K2O",
            "potassium fertiliser",
            "potash fertiliser",
        ])
    elif any(x in t for x in ["nitrogen", "ammonia", "ammonium", "nitrate", "urea", " as n"]):
        preferred.extend([
            "market for inorganic nitrogen fertiliser, as N",
            "inorganic nitrogen fertiliser, as N",
            "market for urea",
            "urea fertiliser",
            "ammonium nitrate fertiliser",
            "ammonia fertiliser",
        ])
    else:
        preferred.extend([
            "inorganic fertiliser",
            "inorganic fertilizer",
            "market for inorganic fertiliser",
            "fertiliser, inorganic",
            "fertilizer, inorganic",
        ])

    # Keep order while de-duplicating.
    seen: set[str] = set()
    preferred = [x for x in preferred if not (norm(x) in seen or seen.add(norm(x)))]

    return {
        "flow_family": "fertilizer_or_nutrient" if is_family else None,
        "chemical_use_role": "nutrient_supply" if is_family else None,
        "proxy_allowed": bool(is_family),
        "proxy_family": "fertilizer_or_nutrient" if is_family else None,
        "proxy_strategy": "fertilizer_nutrient_family_proxy" if is_family else None,
        "proxy_risk": "medium" if is_family else None,
        "preferred_query_terms": preferred if is_family else [],
        "allowed_provider_family_terms": list(FERTILIZER_PROVIDER_TERMS) if is_family else [],
        "forbidden_provider_family_terms": list(PESTICIDE_PROVIDER_TERMS) if is_family else [],
        "fallback_provider_strategy": "fertilizer_or_nutrient_family_only" if is_family else None,
        "requires_assumption": bool(is_family),
        "requires_user_review_later": bool(is_family),
        "category_contract": "fertilizer_identity_preserving_proxy_guard" if is_family else None,
    }

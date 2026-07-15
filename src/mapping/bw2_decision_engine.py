from __future__ import annotations

from typing import Any
import re

from src.mapping.category_policies import (
    CATEGORY_TERMS,
    CHEMICAL_CLASS_TERMS,
    contains_any,
    identity_overlap_score,
    looks_like_bio_process_input,
    looks_like_bulk_mineral_or_ph_regulator,
    looks_like_commodity_chemical,
)


def _norm(text: str | None) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _tokenize_words(text: str | None) -> list[str]:
    return [t for t in re.split(r"[^a-zA-Z0-9]+", _norm(text)) if t]


def _contains_phrase(text: str, phrase: str) -> bool:
    t = f" {_norm(text)} "
    p = f" {_norm(phrase)} "
    return bool(_norm(phrase)) and p in t


def _contains_any_phrase(text: str, patterns: list[str]) -> bool:
    return any(_contains_phrase(text, p) for p in patterns if _norm(p))


def _has_token(text: str, token: str) -> bool:
    toks = set(_tokenize_words(text))
    return _norm(token) in toks


def _semantic_tags_for_candidate(candidate: dict[str, Any]) -> set[str]:
    cand_name = _norm(candidate.get("candidate_name"))
    cand_ref = _norm(candidate.get("reference_product_name"))
    cand_unit = _norm(candidate.get("reference_unit"))
    text = f"{cand_name} || {cand_ref}"
    tags: set[str] = set()

    if _contains_any_phrase(text, ["market for", "market group for"]):
        tags.add("market_supply")

    if (
        _contains_any_phrase(text, ["transport"])
        or _contains_any_phrase(text, ["lorry"])
        or cand_unit in {"ton kilometer", "t*km"}
    ):
        tags.add("transport_service")
        tags.add("freight")

    if _contains_any_phrase(text, ["refrigeration machine", "reefer", "cooling", "freezing", "refrigerant"]):
        tags.add("refrigerated_logistics")

    if _contains_any_phrase(text, ["infrastructure", "wagon", "container", "machine", "equipment", "packing"]):
        tags.add("equipment_or_infrastructure")

    if _contains_any_phrase(text, ["waste", "treatment", "venting", "stockpiling", "sludge"]):
        tags.add("waste_treatment")
        tags.add("treatment_process")

    # FIX: fertilizer detection must tolerate punctuation like "fertiliser,"
    tokens = set(_tokenize_words(text))
    if {"fertiliser", "fertilizer", "fertilisers", "fertilizers"} & tokens:
        tags.add("fertilizer_supply")

    if _contains_phrase(text, "inorganic"):
        tags.add("inorganic")

    if _contains_any_phrase(text, ["organo-mineral", "organo mineral"]):
        tags.add("organo_mineral")

    if _has_token(text, "organic") or _contains_any_phrase(text, ["manure", "compost"]):
        tags.add("organic")

    if _contains_phrase(text, "manure"):
        tags.add("manure")

    if _contains_phrase(text, "compost"):
        tags.add("compost")

    if _contains_any_phrase(text, ["recycled", "waste-derived", "waste derived"]):
        tags.add("waste_derived")

    if looks_like_bio_process_input(text):
        tags.add("bio_input")

    if contains_any(text, CATEGORY_TERMS["energy_carrier"]["terms"]):
        tags.add("fuel_or_energy_supply")

    if looks_like_commodity_chemical(text) or looks_like_bulk_mineral_or_ph_regulator(text):
        tags.add("material_supply")

    return tags


def _object_type_bonus(object_type: str, cand_name: str, cand_ref: str, cand_unit: str) -> float:
    name_ref = f"{_norm(cand_name)} || {_norm(cand_ref)}"
    unit_l = _norm(cand_unit)
    bonus = 0.0

    if object_type == "transport_service":
        if unit_l in {"ton kilometer", "t*km"}:
            bonus += 25.0
        if _contains_any_phrase(name_ref, ["transport"]) and _contains_any_phrase(name_ref, ["lorry"]):
            bonus += 18.0

    if object_type == "energy_carrier":
        if _contains_any_phrase(name_ref, ["market for", "market group for"]):
            bonus += 10.0
        if _contains_any_phrase(name_ref, ["electricity", "natural gas", "diesel", "hydrogen"]):
            bonus += 8.0

    if object_type == "nutrient":
        nutrient_tokens = set(_tokenize_words(name_ref))
        if {"fertiliser", "fertilizer", "fertilisers", "fertilizers"} & nutrient_tokens:
            bonus += 18.0

    if object_type == "bio_input":
        if looks_like_bio_process_input(name_ref):
            bonus += 12.0

    return bonus


def _target_reference_product_score(strategy_hints: dict[str, Any], candidate: dict[str, Any]) -> tuple[float, list[str]]:
    target = _norm(strategy_hints.get("target_reference_product"))
    cand_ref = _norm(candidate.get("reference_product_name"))
    cand_name = _norm(candidate.get("candidate_name"))
    text = f"{cand_name} || {cand_ref}"
    reasons: list[str] = []
    score = 0.0

    if not target:
        return score, reasons

    if cand_ref == target:
        score += 120.0
        reasons.append("target_reference_exact_match")
        return score, reasons

    if target and target in cand_ref:
        score += 28.0
        reasons.append("target_reference_partial_match")

    if target and target in text:
        score += 18.0
        reasons.append("target_reference_text_match")

    return score, reasons


def _semantic_constraint_score(strategy_hints: dict[str, Any], candidate: dict[str, Any]) -> tuple[float, list[str]]:
    required = set(strategy_hints.get("required_semantic_tags") or [])
    forbidden = set(strategy_hints.get("forbidden_semantic_tags") or [])
    family = _norm(strategy_hints.get("target_semantic_family"))
    tags = _semantic_tags_for_candidate(candidate)

    score = 0.0
    reasons: list[str] = []

    if required:
        matched = required & tags
        missing = required - tags
        score += 10.0 * len(matched)
        for tag in sorted(matched):
            reasons.append(f"required_semantic_tag:{tag}")
        score -= 8.0 * len(missing)
        for tag in sorted(missing):
            reasons.append(f"missing_required_semantic_tag:{tag}")

    if forbidden:
        hit = forbidden & tags
        if hit:
            score -= 70.0 * len(hit)
            for tag in sorted(hit):
                reasons.append(f"forbidden_semantic_tag:{tag}")

    if family == "inorganic_fertilizer_supply":
        if "organo_mineral" in tags:
            score -= 140.0
            reasons.append("semantic_contradiction:organo_mineral_vs_inorganic")
        if "organic" in tags:
            score -= 160.0
            reasons.append("semantic_contradiction:organic_vs_inorganic")
        if "manure" in tags or "compost" in tags:
            score -= 180.0
            reasons.append("semantic_contradiction:biogenic_fertilizer_vs_inorganic")
        if "waste_treatment" in tags or "treatment_process" in tags:
            score -= 140.0
            reasons.append("semantic_contradiction:treatment_process_vs_supply")
        if "transport_service" in tags or "equipment_or_infrastructure" in tags:
            score -= 160.0
            reasons.append("semantic_contradiction:service_or_equipment_vs_fertilizer_supply")

    if family == "freight_transport_service":
        if "refrigerated_logistics" in tags:
            score -= 90.0
            reasons.append("semantic_contradiction:refrigerated_vs_plain_freight")
        if "equipment_or_infrastructure" in tags:
            score -= 120.0
            reasons.append("semantic_contradiction:equipment_vs_transport_service")

    if family == "market_utility_supply":
        if "equipment_or_infrastructure" in tags or "waste_treatment" in tags:
            score -= 100.0
            reasons.append("semantic_contradiction:non_supply_dataset_for_utility")

    return score, reasons


def _penalty_for_bad_patterns(
    *,
    raw_flow_name: str,
    object_type: str,
    strategy_name: str,
    cand_name: str,
    cand_ref: str,
) -> tuple[float, list[str]]:
    text = f"{_norm(cand_name)} || {_norm(cand_ref)}"
    penalties: list[str] = []
    score = 0.0
    flow_l = _norm(raw_flow_name)

    if object_type == "transport_service":
        if _contains_any_phrase(text, ["refrigeration machine", "reefer", "freezing", "cooling", "refrigerant"]):
            score -= 80.0
            penalties.append("transport_cold_chain_penalty")

    # Utility/material penalties are category-level:
    # - transformation/generation routes are discouraged when a market supply is requested;
    # - indirect neutralising-agent datasets are discouraged for named commodity chemicals;
    # - wrong compound signatures are discouraged for common inorganic names.
    if object_type in {"energy_carrier", "utility"}:
        if contains_any(text, ["to generic market for", "import from", "electricity production", "power plant"]):
            score -= 70.0
            penalties.append("utility_non_market_or_generation_route_penalty")
        if contains_any(text, ["vehicle grade"]) and contains_any(flow_l, ["gas", "fuel"]):
            score -= 50.0
            penalties.append("energy_carrier_grade_context_penalty")

    if object_type in {"material", "generic_material", "material_supply"} or looks_like_commodity_chemical(flow_l):
        if contains_any(text, ["neutralising agent", "neutralizing agent"]) and not contains_any(text, list(CHEMICAL_CLASS_TERMS)):
            score -= 45.0
            penalties.append("commodity_indirect_agent_penalty")

        identity_score, identity_reasons = identity_overlap_score(flow_l, text)
        if identity_score < 0:
            score += identity_score
            penalties.extend(identity_reasons)

        if looks_like_bulk_mineral_or_ph_regulator(flow_l) and contains_any(text, ["soil ph raising agent", "limestone", "liming agent"]):
            score += 50.0
            penalties.append("bulk_mineral_liming_semantics_bonus")

    return score, penalties


def _preference_boosts(
    *,
    raw_flow_name: str,
    object_type: str,
    strategy_hints: dict[str, Any],
    cand_name: str,
    cand_ref: str,
) -> tuple[float, list[str]]:
    text = f"{_norm(cand_name)} || {_norm(cand_ref)}"
    boosts: list[str] = []
    score = 0.0

    preferred_patterns = list(strategy_hints.get("preferred_candidate_patterns") or [])

    if preferred_patterns:
        for p in preferred_patterns:
            p_l = _norm(p)
            if p_l and p_l in text:
                score += 8.0
                boosts.append(f"preferred_pattern:{p}")

    carrier_family = _norm(strategy_hints.get("carrier_family"))
    if carrier_family:
        if carrier_family == "electricity" and contains_any(text, ["market group for electricity", "market for electricity"]):
            score += 24.0
            boosts.append("carrier_family_market_supply_boost:electricity")
        elif carrier_family == "combustible_gas" and contains_any(text, ["market for natural gas", "market group for natural gas"]):
            score += 24.0
            boosts.append("carrier_family_market_supply_boost:combustible_gas")
        elif carrier_family == "industrial_hydrogen" and contains_any(text, ["market for hydrogen", "market group for hydrogen"]):
            score += 24.0
            boosts.append("carrier_family_market_supply_boost:industrial_hydrogen")
        elif carrier_family == "liquid_fuel" and contains_any(text, ["market for diesel", "market for fuel", "market group for fuel"]):
            score += 18.0
            boosts.append("carrier_family_market_supply_boost:liquid_fuel")

    if object_type == "transport_service":
        if contains_any(text, ["market group for transport, freight", "market for transport, freight"]):
            score += 24.0
            boosts.append("transport_freight_market_supply_boost")
        if contains_any(text, ["lorry", "truck"]) and not contains_any(text, ["refrigeration machine", "reefer", "freezing", "cooling"]):
            score += 12.0
            boosts.append("transport_plain_road_freight_boost")

    target = _norm(strategy_hints.get("target_reference_product") or raw_flow_name)
    if looks_like_commodity_chemical(target) or looks_like_bulk_mineral_or_ph_regulator(target):
        identity_score, identity_reasons = identity_overlap_score(target, text)
        if identity_score > 0:
            score += min(identity_score, 120.0)
            boosts.extend(identity_reasons)

    return score, boosts




def _context_sensitive_mapping_guard(
    *,
    raw_flow_name: str,
    object_type: str,
    cand_name: str,
    cand_ref: str,
    strategy_hints: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Conservative downgrade for plausible-but-context-sensitive material matches.

    This is category-level, not a single-flow patch: bulk/agricultural mineral inputs
    should not be silently accepted when the candidate is a specialty/high-purity
    chemistry route. They may still be usable, but should be manual/proxy reviewed.
    """
    flow_l = _norm(raw_flow_name)
    text = f"{_norm(cand_name)} || {_norm(cand_ref)}"
    family = _norm(strategy_hints.get("target_semantic_family"))
    reasons: list[str] = []

    specialty_terms = [
        "precipitated", "purified", "pharmaceutical", "laboratory", "reagent",
        "high purity", "micronized", "specialty", "chemical production",
    ]

    looks_bulk_mineral = looks_like_bulk_mineral_or_ph_regulator(flow_l) or family in {
        "generic_material_supply", "bulk_mineral_input", "agricultural_liming_agent"
    }
    looks_specialty_candidate = contains_any(text, specialty_terms)
    has_aglime_semantics = contains_any(text, ["soil ph raising agent", "limestone", "liming agent", "mineral amendment"])

    if looks_bulk_mineral and looks_specialty_candidate and not has_aglime_semantics:
        reasons.append("context_sensitive_bulk_mineral_vs_specialty_chemical_candidate")
        return True, reasons

    return False, reasons

def score_candidate(
    *,
    raw_flow_name: str,
    object_type: str,
    strategy_name: str,
    strategy_hints: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    cand_name = str(candidate.get("candidate_name") or "")
    cand_ref = str(candidate.get("reference_product_name") or "")
    cand_unit = str(candidate.get("reference_unit") or "")
    base = float(candidate.get("retrieval_score") or 0.0)

    score = base
    reasons: list[str] = [f"base_retrieval={base:.2f}"]

    score += _object_type_bonus(object_type, cand_name, cand_ref, cand_unit)

    target_score, target_reasons = _target_reference_product_score(strategy_hints, candidate)
    score += target_score
    reasons.extend(target_reasons)

    semantic_score, semantic_reasons = _semantic_constraint_score(strategy_hints, candidate)
    score += semantic_score
    reasons.extend(semantic_reasons)

    pref_score, pref_reasons = _preference_boosts(
        raw_flow_name=raw_flow_name,
        object_type=object_type,
        strategy_hints=strategy_hints,
        cand_name=cand_name,
        cand_ref=cand_ref,
    )
    score += pref_score
    reasons.extend(pref_reasons)

    penalty_score, penalty_reasons = _penalty_for_bad_patterns(
        raw_flow_name=raw_flow_name,
        object_type=object_type,
        strategy_name=strategy_name,
        cand_name=cand_name,
        cand_ref=cand_ref,
    )
    score += penalty_score
    reasons.extend(penalty_reasons)

    family = _norm(strategy_hints.get("target_semantic_family"))
    tags = _semantic_tags_for_candidate(candidate)

    decision = "accept"
    if score < 20:
        decision = "reject"
    elif score < 60:
        decision = "escalate"

    if family == "inorganic_fertilizer_supply":
        if "inorganic" not in tags:
            if decision == "accept":
                decision = "escalate"
                reasons.append("acceptance_gate:missing_inorganic_blocks_accept")
        if "fertilizer_supply" not in tags:
            decision = "reject" if score < 80 else "escalate"
            reasons.append("acceptance_gate:missing_fertilizer_supply_blocks_direct_accept")

    context_sensitive, context_reasons = _context_sensitive_mapping_guard(
        raw_flow_name=raw_flow_name,
        object_type=object_type,
        cand_name=cand_name,
        cand_ref=cand_ref,
        strategy_hints=strategy_hints,
    )
    if context_sensitive:
        # Category-level conservative gate: chemically plausible but context-sensitive
        # matches are not direct accepts. Downstream closure may still keep a calculable
        # candidate under manual/proxy review, but the judge must expose uncertainty here.
        reasons.extend(context_reasons)
        reasons.append("review_gate:context_sensitive_match_requires_manual_or_proxy_review")
        if score >= 60:
            decision = "escalate"

    return {
        "candidate": candidate,
        "final_score": float(score),
        "decision": decision,
        "reasons": reasons,
    }


def choose_best_candidate(
    *,
    raw_flow_name: str,
    object_type: str,
    strategy_name: str,
    strategy_hints: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    scored = [
        score_candidate(
            raw_flow_name=raw_flow_name,
            object_type=object_type,
            strategy_name=strategy_name,
            strategy_hints=strategy_hints,
            candidate=c,
        )
        for c in candidates
    ]
    scored.sort(key=lambda x: x["final_score"], reverse=True)

    selected = scored[0] if scored else None

    return {
        "scored_candidates": scored,
        "selected": selected,
        "selection_mode": "rule_based_candidate_judge_v6_fertilizer_token_fix",
    }
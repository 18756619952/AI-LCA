from __future__ import annotations

from typing import List

from .request_schema import CandidateSelectionRequest, CandidateRecord
from .provider_family_profile_registry import get_provider_family_profile
from .utils import clamp01, contains_any, detect_voltage, norm

LOW_CARBON_TERMS = ["renewable", "wind", "photovoltaic", "solar", "hydro", "run-of-river"]


def score_candidate_features(request: CandidateSelectionRequest, candidates: List[CandidateRecord]) -> List[CandidateRecord]:
    baseline_voltage = detect_voltage(request.baseline_provider_name or "", request.baseline_reference_product or "")
    fallback_locations = set(request.allowed_fallback_locations or [])
    profile = get_provider_family_profile(request.target_provider_family, request.flow_family, request.intervention_goal)
    for c in candidates:
        text = f"{c.provider_name} {c.reference_product} {c.provider_family}"
        profile_score = 1.0 if not c.bucket.startswith("rejected_") else 0.0
        if profile.profile_id == "electricity_low_carbon":
            ref_product_score = 1.0 if norm(c.reference_product).startswith("electricity") else 0.0
            tech_score = 1.0 if contains_any(text, profile.required_any_terms) else 0.0
        elif profile.allowed_reference_terms:
            ref_product_score = 1.0 if contains_any(c.reference_product, profile.allowed_reference_terms) else 0.4
            tech_score = 1.0 if contains_any(text, profile.required_any_terms or profile.preferred_activity_terms) else 0.5
        else:
            ref_product_score = 0.7
            tech_score = 0.7
        if request.target_location and c.location == request.target_location:
            location_score = 1.0
        elif c.location in fallback_locations:
            location_score = 0.75
        elif c.location in {"GLO", "RoW", "RER"}:
            location_score = 0.6
        else:
            location_score = 0.35
        c.voltage = c.voltage or detect_voltage(c.provider_name, c.reference_product)
        if baseline_voltage == "unknown":
            voltage_score = 0.5
        elif c.voltage == baseline_voltage:
            voltage_score = 1.0
        elif c.voltage == "unknown":
            voltage_score = 0.4
        else:
            voltage_score = 0.15
        name_norm = norm(c.provider_name)
        if profile.preferred_market_terms and contains_any(c.provider_name, profile.preferred_market_terms):
            market_score = 1.0
        elif "market" in name_norm:
            market_score = 0.85
        elif "production" in name_norm:
            market_score = 0.55
        else:
            market_score = 0.4
        forbidden_penalty = 1.0 if c.bucket.startswith("rejected_") else 0.0
        voltage_mismatch_penalty = 0.25 if voltage_score < 0.5 and baseline_voltage != "unknown" else 0.0
        location_penalty = 0.15 if location_score < 0.75 else 0.0
        deterministic_score = (0.25*profile_score + 0.15*ref_product_score + 0.15*tech_score + 0.15*location_score + 0.20*voltage_score + 0.10*market_score - 0.30*forbidden_penalty - voltage_mismatch_penalty - location_penalty)
        c.deterministic_scores = {
            "profile_score": clamp01(profile_score),
            "reference_product_score": clamp01(ref_product_score),
            "technology_score": clamp01(tech_score),
            "location_score": clamp01(location_score),
            "voltage_score": clamp01(voltage_score),
            "market_representativeness_score": clamp01(market_score),
            "forbidden_penalty": clamp01(forbidden_penalty),
            "voltage_mismatch_penalty": clamp01(voltage_mismatch_penalty),
            "location_fallback_penalty": clamp01(location_penalty),
            "deterministic_score": clamp01(deterministic_score),
        }
    return candidates

from __future__ import annotations

from typing import Dict, List, Tuple

from .request_schema import CandidateSelectionRequest, CandidateRecord
from .utils import contains_any, detect_voltage, norm


LOW_CARBON_ELECTRICITY_TERMS = ["renewable", "wind", "photovoltaic", "solar", "hydro", "run-of-river"]
FORBIDDEN_ELECTRICITY_TERMS = [
    "ethanol production", "sweet sorghum", "aluminium industry", "aluminum industry",
    "captive", "by-product", "byproduct", "pumped storage",
]


def bucket_candidates(request: CandidateSelectionRequest, candidates: List[CandidateRecord]) -> Tuple[List[CandidateRecord], Dict[str, int]]:
    counts: Dict[str, int] = {}
    baseline_voltage = detect_voltage(request.baseline_provider_name or "", request.baseline_reference_product or "")

    for c in candidates:
        # Family hard filters may already have rejected a candidate before bucketing.
        # Preserve that decision and do not reassign it to a valid bucket.
        if c.bucket.startswith("rejected_"):
            counts[c.bucket] = counts.get(c.bucket, 0) + 1
            continue
        c.voltage = detect_voltage(c.provider_name, c.reference_product)
        text = f"{c.provider_name} {c.reference_product} {c.provider_family}"

        if (request.target_provider_family or "").lower() in {"low_carbon_electricity", "electricity_low_carbon", "renewable_electricity"}:
            if contains_any(text, FORBIDDEN_ELECTRICITY_TERMS):
                c.bucket = "rejected_forbidden_activity"
                c.skipped_reason = "forbidden_electricity_activity_family"
            elif not contains_any(text, LOW_CARBON_ELECTRICITY_TERMS):
                c.bucket = "rejected_not_low_carbon"
                c.skipped_reason = "missing_low_carbon_electricity_semantics"
            elif baseline_voltage != "unknown" and c.voltage == baseline_voltage:
                c.bucket = "same_voltage_renewable_market" if "market" in norm(c.provider_name) else "same_voltage_renewable_production"
            elif c.location == request.target_location and request.target_location:
                c.bucket = "target_location_voltage_review"
            elif c.location in set(request.allowed_fallback_locations):
                c.bucket = "fallback_renewable_market_review" if "market" in norm(c.provider_name) else "fallback_renewable_production_review"
            else:
                c.bucket = "nonregional_renewable_review"
        else:
            if c.location == request.target_location and request.target_location:
                c.bucket = "target_location_candidate"
            elif c.location in set(request.allowed_fallback_locations):
                c.bucket = "fallback_location_candidate"
            else:
                c.bucket = "nonregional_candidate"
        counts[c.bucket] = counts.get(c.bucket, 0) + 1
    return candidates, counts


DEFAULT_BUCKET_CAPS = {
    "same_voltage_renewable_market": 10,
    "same_voltage_renewable_production": 10,
    "target_location_voltage_review": 8,
    "fallback_renewable_market_review": 10,
    "fallback_renewable_production_review": 10,
    "nonregional_renewable_review": 5,
    "target_location_candidate": 10,
    "fallback_location_candidate": 10,
    "nonregional_candidate": 5,
}


def select_bucket_top_k(candidates: List[CandidateRecord], bucket_caps: Dict[str, int] | None = None) -> List[CandidateRecord]:
    caps = dict(DEFAULT_BUCKET_CAPS)
    if bucket_caps:
        caps.update(bucket_caps)
    by_bucket: Dict[str, List[CandidateRecord]] = {}
    for c in candidates:
        if c.bucket.startswith("rejected_"):
            continue
        by_bucket.setdefault(c.bucket, []).append(c)
    selected: List[CandidateRecord] = []
    for bucket, items in by_bucket.items():
        items.sort(key=lambda c: (-c.deterministic_scores.get("deterministic_score", 0.0), -float(c.raw_score or 0.0), c.provider_name))
        cap = caps.get(bucket, 5)
        for i, c in enumerate(items):
            c.bucket_rank = i + 1
            if i < cap:
                c.selected_for_llm_scoring = True
                selected.append(c)
            else:
                c.skipped_reason = "skipped_by_bucket_cap"
    return selected

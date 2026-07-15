from __future__ import annotations

"""Family-specific hard filters for candidate governance.

Hard filters are deterministic family-level contracts. They reject candidates
which are not functionally compatible before LLM scoring and LCIA intensity
screening. They are not flow-specific patches.
"""

from typing import Dict, Iterable, List, Tuple

from .provider_family_profile_registry import ProviderFamilyProfile, get_provider_family_profile
from .request_schema import CandidateRecord, CandidateSelectionRequest
from .utils import contains_any, norm


_ALLOWED_KWH = {"kilowatt hour", "kwh"}
_ALLOWED_KG = {"kilogram", "kg"}


def _starts_with_any(value: str, prefixes: Iterable[str]) -> bool:
    n = norm(value)
    return any(n.startswith(norm(p)) for p in prefixes if p)


def _contains_any(value: str, terms: Iterable[str]) -> bool:
    return contains_any(value, list(terms))


def _unit_normalized(unit: str) -> str:
    return norm(unit).replace("kilowatt-hour", "kilowatt hour")


def _reject(c: CandidateRecord, reason: str, profile: ProviderFamilyProfile) -> None:
    c.bucket = "rejected_hard_filter"
    c.skipped_reason = reason
    c.reasons.append(reason)
    c.metadata.setdefault("hard_filter", {})
    c.metadata["hard_filter"].update({"accepted": False, "reason": reason, "profile_id": profile.profile_id})


def _accept(c: CandidateRecord, profile: ProviderFamilyProfile, warnings: List[str] | None = None) -> None:
    c.metadata.setdefault("hard_filter", {})
    c.metadata["hard_filter"].update({"accepted": True, "reason": "passed_family_hard_filter", "profile_id": profile.profile_id, "warnings": warnings or []})


def _electricity_hard_filter(request: CandidateSelectionRequest, c: CandidateRecord, profile: ProviderFamilyProfile) -> None:
    text = f"{c.provider_name} {c.reference_product} {c.provider_family}"
    unit = _unit_normalized(c.unit)
    rp = norm(c.reference_product)
    name = norm(c.provider_name)

    if unit not in _ALLOWED_KWH:
        _reject(c, "electricity_candidate_unit_not_kwh", profile)
        return
    if not rp.startswith("electricity"):
        _reject(c, "electricity_reference_product_not_electricity_supply", profile)
        return
    if _contains_any(text, profile.forbidden_activity_terms) or _contains_any(c.reference_product, profile.forbidden_reference_terms) or _contains_any(text, profile.false_positive_terms):
        _reject(c, "electricity_false_positive_or_forbidden_activity", profile)
        return
    if not (name.startswith("market for electricity") or name.startswith("market group for electricity") or name.startswith("electricity production")):
        _reject(c, "electricity_activity_not_supply_market_or_production_final_provider", profile)
        return
    if not _contains_any(text, profile.required_any_terms):
        # Ordinary grid markets are not acceptable for low-carbon substitution.
        _reject(c, "electricity_missing_low_carbon_semantics", profile)
        return
    _accept(c, profile)


def _hydrogen_hard_filter(request: CandidateSelectionRequest, c: CandidateRecord, profile: ProviderFamilyProfile) -> None:
    text = f"{c.provider_name} {c.reference_product} {c.provider_family}"
    unit = _unit_normalized(c.unit)
    rp = norm(c.reference_product)
    if unit and unit not in {"kilogram", "kg", "cubic meter", "m3"}:
        _reject(c, "hydrogen_candidate_unit_not_mass_or_volume", profile)
        return
    if not rp.startswith("hydrogen"):
        _reject(c, "hydrogen_reference_product_not_hydrogen", profile)
        return
    if _contains_any(text, profile.forbidden_activity_terms) or _contains_any(c.reference_product, profile.forbidden_reference_terms):
        _reject(c, "hydrogen_false_positive_or_forbidden_activity", profile)
        return
    _accept(c, profile)


def _fertilizer_hard_filter(request: CandidateSelectionRequest, c: CandidateRecord, profile: ProviderFamilyProfile) -> None:
    text = f"{c.provider_name} {c.reference_product} {c.provider_family}"
    unit = _unit_normalized(c.unit)
    if unit and unit not in _ALLOWED_KG:
        _reject(c, "fertilizer_candidate_unit_not_kg", profile)
        return
    if _contains_any(text, profile.false_positive_terms) or _contains_any(text, profile.forbidden_activity_terms):
        _reject(c, "fertilizer_false_positive_or_forbidden_activity", profile)
        return
    if not _contains_any(text, profile.required_any_terms):
        _reject(c, "fertilizer_missing_nutrient_or_fertilizer_semantics", profile)
        return
    _accept(c, profile)


def _transport_hard_filter(request: CandidateSelectionRequest, c: CandidateRecord, profile: ProviderFamilyProfile) -> None:
    text = f"{c.provider_name} {c.reference_product} {c.provider_family}"
    if _contains_any(text, profile.forbidden_activity_terms):
        _reject(c, "transport_forbidden_activity", profile)
        return
    if not _contains_any(text, profile.required_any_terms):
        _reject(c, "transport_missing_transport_service_semantics", profile)
        return
    _accept(c, profile)


def _generic_profile_filter(request: CandidateSelectionRequest, c: CandidateRecord, profile: ProviderFamilyProfile) -> None:
    text = f"{c.provider_name} {c.reference_product} {c.provider_family}"
    if profile.forbidden_activity_terms and _contains_any(text, profile.forbidden_activity_terms):
        _reject(c, f"{profile.profile_id}_forbidden_activity", profile)
        return
    if profile.required_any_terms and not _contains_any(text, profile.required_any_terms):
        _reject(c, f"{profile.profile_id}_missing_required_semantics", profile)
        return
    if profile.allowed_units:
        unit = _unit_normalized(c.unit)
        allowed = {norm(u) for u in profile.allowed_units}
        if unit and unit not in allowed:
            _reject(c, f"{profile.profile_id}_unit_not_allowed", profile)
            return
    if profile.allowed_reference_prefixes and not _starts_with_any(c.reference_product, profile.allowed_reference_prefixes):
        _reject(c, f"{profile.profile_id}_reference_prefix_not_allowed", profile)
        return
    _accept(c, profile)


def apply_candidate_hard_filter(request: CandidateSelectionRequest, candidate: CandidateRecord) -> CandidateRecord:
    profile = get_provider_family_profile(request.target_provider_family, request.flow_family, request.intervention_goal)
    pid = profile.profile_id
    if pid == "electricity_low_carbon":
        _electricity_hard_filter(request, candidate, profile)
    elif pid == "hydrogen_low_carbon":
        _hydrogen_hard_filter(request, candidate, profile)
    elif pid == "fertilizer_low_carbon":
        _fertilizer_hard_filter(request, candidate, profile)
    elif pid == "transport_low_carbon":
        _transport_hard_filter(request, candidate, profile)
    else:
        _generic_profile_filter(request, candidate, profile)
    return candidate


def apply_candidate_hard_filters(request: CandidateSelectionRequest, candidates: List[CandidateRecord]) -> Tuple[List[CandidateRecord], Dict[str, int]]:
    counts: Dict[str, int] = {"accepted": 0, "rejected": 0}
    reason_counts: Dict[str, int] = {}
    out: List[CandidateRecord] = []
    for c in candidates:
        apply_candidate_hard_filter(request, c)
        accepted = not c.bucket.startswith("rejected_")
        counts["accepted" if accepted else "rejected"] += 1
        if not accepted:
            reason_counts[c.skipped_reason or "unknown"] = reason_counts.get(c.skipped_reason or "unknown", 0) + 1
        out.append(c)
    counts["reason_counts"] = reason_counts  # type: ignore[assignment]
    return out, counts

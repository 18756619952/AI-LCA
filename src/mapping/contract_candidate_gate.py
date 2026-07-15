from __future__ import annotations

from typing import Any

from src.mapping.llm_mapping_contract import norm_text, infer_domain_from_text


GENERIC_IDENTITY_WEAK_TERMS = {
    "inorganic", "organic", "chemical", "material", "market", "production",
    "fertiliser", "fertilizer", "supply", "product", "compound",
}


def _candidate_text(candidate: dict[str, Any]) -> str:
    parts = [
        candidate.get("candidate_name"),
        candidate.get("name"),
        candidate.get("reference_product_name"),
        candidate.get("reference_product"),
        candidate.get("provider_name"),
        candidate.get("location"),
    ]
    return " || ".join(norm_text(p) for p in parts if p is not None)


def _candidate_id(candidate: dict[str, Any]) -> Any:
    return candidate.get("candidate_id") or candidate.get("provider_id") or candidate.get("mapped_candidate_id") or candidate.get("id")


def _candidate_name(candidate: dict[str, Any]) -> str:
    return str(candidate.get("candidate_name") or candidate.get("provider_name") or candidate.get("name") or "")


def _reference_product(candidate: dict[str, Any]) -> str:
    return str(candidate.get("reference_product_name") or candidate.get("reference_product") or "")


def _dataset_type(candidate_text: str) -> str | None:
    if "market group for" in candidate_text or "market for" in candidate_text:
        return "market"
    if "production" in candidate_text or "production of" in candidate_text:
        return "production"
    if "transport" in candidate_text:
        return "service"
    if "treatment" in candidate_text:
        return "treatment"
    return None


def _identity_match_score(contract: dict[str, Any], candidate_text: str) -> tuple[float, list[str], list[str]]:
    features = [norm_text(x) for x in contract.get("required_identity_features") or []]
    features = [x for x in features if x and x not in GENERIC_IDENTITY_WEAK_TERMS]
    if not features:
        return 0.5, [], []

    hits = []
    misses = []
    for f in features:
        if f in candidate_text:
            hits.append(f)
        else:
            misses.append(f)

    score = len(hits) / max(len(features), 1)
    return score, hits, misses


def evaluate_candidate_against_contract(
    record: dict[str, Any],
    candidate: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    text = _candidate_text(candidate)
    reasons: list[str] = []
    hard_fail_reasons: list[str] = []

    for pat in contract.get("forbidden_candidate_patterns") or []:
        p = norm_text(pat)
        if p and p in text:
            hard_fail_reasons.append(f"forbidden_candidate_pattern:{p}")

    required_type = contract.get("required_dataset_type")
    actual_type = _dataset_type(text)
    if required_type and actual_type and required_type != actual_type:
        reasons.append(f"dataset_type_mismatch:{required_type}_vs_{actual_type}")
    elif required_type and actual_type == required_type:
        reasons.append(f"dataset_type_match:{actual_type}")

    identity_score, identity_hits, identity_misses = _identity_match_score(contract, text)
    if identity_hits:
        reasons.append("identity_hits:" + ",".join(identity_hits))
    if identity_misses:
        reasons.append("identity_misses:" + ",".join(identity_misses))

    target_domain = contract.get("target_domain")
    candidate_domain = infer_domain_from_text(text)

    if target_domain and candidate_domain and target_domain != candidate_domain:
        incompatible = {
            ("material_supply", "transport_service"),
            ("material_supply", "waste_treatment"),
            ("material_supply", "equipment_or_infrastructure"),
            ("material_supply", "specialty_material_domain"),
            ("biological_process_input", "transport_service"),
            ("biological_process_input", "waste_treatment"),
            ("biological_process_input", "energy_carrier"),
            ("energy_carrier", "transport_service"),
            ("transport_service", "material_supply"),
        }
        if (target_domain, candidate_domain) in incompatible:
            hard_fail_reasons.append(f"domain_conflict:{target_domain}_vs_{candidate_domain}")
        else:
            reasons.append(f"domain_difference:{target_domain}_vs_{candidate_domain}")
    elif target_domain and candidate_domain:
        reasons.append(f"domain_match:{target_domain}")

    proxy_allowed = bool(contract.get("proxy_allowed"))
    direct_like = identity_score >= 0.60
    proxy_like = not direct_like

    if proxy_like and not proxy_allowed:
        hard_fail_reasons.append("proxy_not_allowed_by_contract")

    if identity_score < 0.34:
        hard_fail_reasons.append(f"identity_score_too_low:{identity_score:.2f}")

    is_valid = not hard_fail_reasons
    if is_valid and direct_like:
        match_type = "direct"
        risk_level = "none" if identity_score >= 0.80 else "low"
    elif is_valid and proxy_allowed:
        match_type = "proxy"
        risk_level = "medium" if identity_score >= 0.34 else "high"
    else:
        match_type = "invalid"
        risk_level = "critical"

    return {
        "candidate_id": _candidate_id(candidate),
        "candidate_name": _candidate_name(candidate),
        "reference_product_name": _reference_product(candidate),
        "location": candidate.get("location"),
        "is_valid": is_valid,
        "match_type": match_type,
        "risk_level": risk_level,
        "identity_score": identity_score,
        "target_domain": target_domain,
        "candidate_domain": candidate_domain,
        "reasons": reasons,
        "hard_fail_reasons": hard_fail_reasons,
        "candidate": candidate,
    }


def selected_candidate_payload(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_name": _candidate_name(candidate),
        "candidate_id": _candidate_id(candidate),
        "reference_product_name": _reference_product(candidate),
        "reference_unit": candidate.get("reference_unit"),
        "location": candidate.get("location"),
        "provider_resolution_status": candidate.get("provider_resolution_status", "resolved"),
    }

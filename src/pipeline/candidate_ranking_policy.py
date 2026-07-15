"""Deterministic candidate ranking policy for LLM-LCA mapping.

This module applies flow-level semantic mapping policy to database candidates.  It
is not a provider lock and does not hardcode individual record ids.  It provides
stable tie-breaks and category-level penalties/bonuses before candidates are sent
to the LLM selector.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def n(x: Any) -> str:
    return str(x or "").strip().lower()


def load_json(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    return data if isinstance(data, dict) else {}


def candidate_id(c: dict[str, Any] | None) -> str:
    if not isinstance(c, dict):
        return ""
    return str(c.get("candidate_id") or c.get("provider_id") or c.get("activity_id") or c.get("id") or "")


def candidate_text(c: dict[str, Any]) -> str:
    parts = [
        c.get("candidate_name"), c.get("activity_name"), c.get("name"),
        c.get("reference_product_name"), c.get("reference_product"),
        c.get("reference_unit"), c.get("unit"), c.get("location"),
    ]
    return n(" | ".join(str(x or "") for x in parts))


def policy_for_record(policy_doc: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    rid = str(record.get("record_id") or record.get("id") or "")
    policies = policy_doc.get("policies") if isinstance(policy_doc.get("policies"), dict) else {}
    p = policies.get(rid)
    return p if isinstance(p, dict) else {}


def _contains_any(text: str, terms: list[Any]) -> list[str]:
    out: list[str] = []
    for term in terms or []:
        t = n(term)
        if t and t in text:
            out.append(t)
    return out


def _retrieval_score(c: dict[str, Any]) -> float:
    for key in ["_retrieval_score", "retrieval_score", "score", "combined_score"]:
        try:
            if c.get(key) is not None:
                return float(c.get(key))
        except Exception:
            pass
    return 0.0


def semantic_policy_score_candidate(c: dict[str, Any], policy: dict[str, Any], target_location: str | None = None) -> tuple[float, list[str]]:
    if not policy:
        return 0.0, []
    text = candidate_text(c)
    activity = n(c.get("activity_name") or c.get("candidate_name"))
    ref = n(c.get("reference_product_name") or c.get("reference_product"))
    loc = n(c.get("location"))
    reasons: list[str] = []
    score = 0.0

    # Provider type preference.
    for typ in policy.get("expected_provider_type") or []:
        t = n(typ)
        if t and (activity.startswith(t) or t in activity):
            score += 25.0
            reasons.append(f"expected_provider_type:{t}")
            break

    # Preferred terms.
    hits = _contains_any(activity, policy.get("preferred_activity_terms") or [])
    if hits:
        score += 35.0 + 8.0 * min(3, len(hits))
        reasons.append("preferred_activity_terms:" + ",".join(hits[:4]))
    hits = _contains_any(ref, policy.get("preferred_reference_terms") or [])
    if hits:
        score += 35.0 + 8.0 * min(3, len(hits))
        reasons.append("preferred_reference_terms:" + ",".join(hits[:4]))

    # Penalized and forbidden terms.
    hits = _contains_any(activity, policy.get("penalized_activity_terms") or [])
    if hits:
        score -= 25.0 * len(hits)
        reasons.append("penalized_activity_terms:" + ",".join(hits[:4]))
    hits = _contains_any(ref, policy.get("penalized_reference_terms") or [])
    if hits:
        score -= 25.0 * len(hits)
        reasons.append("penalized_reference_terms:" + ",".join(hits[:4]))
    hits = _contains_any(text, policy.get("unsupported_specificity_terms") or [])
    if hits:
        score -= 45.0 * len(hits)
        reasons.append("unsupported_specificity_penalty:" + ",".join(hits[:6]))
    hits = _contains_any(text, policy.get("forbidden_terms") or [])
    if hits:
        score -= 200.0 * len(hits)
        reasons.append("forbidden_terms:" + ",".join(hits[:6]))

    # Generic, category-level refinements.
    cls = n(policy.get("semantic_class"))
    target_family = n(policy.get("target_semantic_family"))
    generation_route = n(policy.get("electricity_generation_route"))
    allow_generation_dataset = bool(policy.get("allow_generation_dataset")) or target_family == "electricity_generation_route_supply"
    if cls == "electricity" and allow_generation_dataset and generation_route:
        if "electricity production" in activity and generation_route in text:
            score += 120.0
            reasons.append(f"electricity_generation_route_match:{generation_route}")
        if activity.startswith("market for electricity") or activity.startswith("market group for electricity"):
            score -= 120.0
            reasons.append("route_specific_electricity_deprioritizes_generic_market")
        if generation_route == "photovoltaic":
            source_text = n(" ".join(str(policy.get(k) or "") for k in [
                "flow_name",
                "raw_flow_name",
                "canonical_flow_name",
                "target_reference_product",
                "default_assumption",
            ]))
            source_requests_building_pv = any(
                term in source_text
                for term in ["roof", "flat-roof", "slanted-roof", "facade", "building integrated", "building-integrated"]
            )
            for term in ["flat-roof", "slanted-roof", "facade", "roof"]:
                if term in source_text and term in text:
                    score += 170.0
                    reasons.append(f"photovoltaic_source_requested_installation_type:{term}")
                    break
            if "open ground" in text or "utility scale" in text or "570kwp" in text:
                score += 140.0
                reasons.append("photovoltaic_generic_supply_prefers_open_ground")
            if not source_requests_building_pv and any(
                term in text
                for term in ["facade", "flat-roof", "slanted-roof", "roof installation", "laminated, integrated"]
            ):
                score -= 90.0
                reasons.append("photovoltaic_building_specific_deprioritized_without_source_request")
    elif cls == "electricity":
        # Electricity markets are geography-sensitive.  A generic market group is
        # acceptable only when no exact local market is available; it must not
        # outrank an exact target-location market.
        if "electricity" in ref and activity.startswith("market for electricity"):
            score += 45.0
            reasons.append("electricity_market_for_supply")
        if "electricity" in ref and "market group for electricity" in activity:
            score += 8.0
            reasons.append("electricity_market_group_generic_acceptable")
        if "medium voltage" in ref:
            score += 70.0
            reasons.append("unspecified_electricity_default_medium_voltage")
        if "high voltage" in ref or "low voltage" in ref:
            score -= 35.0
            reasons.append("unspecified_electricity_non_default_voltage_penalty")
    elif cls == "freight_transport":
        if "transport, freight, lorry, unspecified" in ref or "transport, freight, lorry, unspecified" in activity:
            score += 90.0
            reasons.append("generic_freight_default_unspecified_lorry")
        if "refriger" in text or "freezing" in text or "cooling" in text or "reefer" in text:
            score -= 120.0
            reasons.append("unsupported_refrigerated_transport_penalty")
        if re.search(r"\b(euro[0-9]|[0-9]+\.?[0-9]*-[0-9]+\.?[0-9]*|metric ton|ton,)\b", text):
            score -= 35.0
            reasons.append("unsupported_specific_vehicle_class_or_standard_penalty")
    elif cls == "quicklime_or_calcium_oxide":
        if "quicklime" in ref and "market for quicklime" in activity:
            score += 45.0
            reasons.append("quicklime_market_match")
        if "milled" in ref and "loose" in ref:
            score += 45.0
            reasons.append("default_quicklime_milled_loose")
        if "packed" in ref or "packed" in activity:
            score -= 35.0
            reasons.append("packed_form_penalty")
        if "in pieces" in ref:
            score -= 20.0
            reasons.append("specific_piece_form_penalty")
    elif cls == "fertilizer_or_nutrient":
        if any(t in text for t in ["pesticide", "herbicide", "fungicide", "insecticide", "agrochemical", "plant protection", "crop protection"]):
            score -= 600.0
            reasons.append("fertilizer_contract_forbids_pesticide_proxy")
        if any(t in text for t in ["fertiliser", "fertilizer", "inorganic fertiliser", "inorganic fertilizer", "phosphate", "ammonium", "nitrate", "urea", "potash", "as n", "as p2o5", "as k2o"]):
            score += 120.0
            reasons.append("fertilizer_provider_family_match")
        if policy.get("category_contract") == "fertilizer_identity_preserving_proxy_guard":
            score += 30.0
            reasons.append("fertilizer_identity_category_contract")
    elif cls in {"agrochemical_or_pesticide", "agrochemical_pesticide_input"}:
        if activity.startswith("market for pesticide, unspecified") or ref == "pesticide, unspecified":
            score += 140.0
            reasons.append("generic_pesticide_unspecified_market_preferred")
        if "to generic market for pesticide, unspecified" in activity:
            score -= 45.0
            reasons.append("conversion_to_generic_market_less_direct_than_market_dataset")
    elif cls in {"fuel_or_energy_carrier_input", "energy_carrier"}:
        if any(t in text for t in ["passenger car", "vehicle production", "transport, passenger", "market for transport"]):
            score -= 650.0
            reasons.append("fuel_supply_contract_forbids_vehicle_or_transport_service")
        if any(t in text for t in ["dewatering of ethanol", "ethanol from biomass", "market for biomass", "market for wood chips"]):
            score -= 300.0
            reasons.append("energy_service_contract_forbids_biomass_feedstock_or_biofuel_product")
        if activity.startswith("market for petrol") or "petrol" in ref:
            score += 90.0
            reasons.append("petrol_supply_market_match")
        if activity.startswith("market for liquefied petroleum gas") or "liquefied petroleum gas" in ref:
            score += 90.0
            reasons.append("lpg_supply_market_match")
        if activity.startswith("heat production") and any(t in text for t in ["wood", "biomass", "chips", "residue"]):
            score += 85.0
            reasons.append("biomass_heat_service_match")

    # Location: exact requested geography must dominate fallback geography.
    # This prevents a generic GLO/RER market group from overriding a source-
    # aligned subnational or national market that is available in ecoinvent.
    target_norm = n(target_location)
    if target_norm:
        if loc == target_norm:
            score += 180.0
            reasons.append("target_location_exact_hard_preference")
            if cls == "electricity" and activity.startswith("market for electricity"):
                score += 80.0
                reasons.append("electricity_exact_market_for_preferred_over_market_group")
        else:
            score -= 80.0
            reasons.append("non_target_location_penalty")
            if loc in {"row", "glo", "rer"}:
                reasons.append("fallback_location_only_after_target_absent")
    elif loc in {"row", "glo", "rer"}:
        score += 8.0
        reasons.append("fallback_location_acceptable")

    return score, reasons


def rerank_candidates(record: dict[str, Any], candidates: list[dict[str, Any]], policy: dict[str, Any], target_location: str | None = None) -> list[dict[str, Any]]:
    if not candidates:
        return []
    out: list[dict[str, Any]] = []
    for c in candidates:
        cc = dict(c)
        retrieval = _retrieval_score(cc)
        policy_score, reasons = semantic_policy_score_candidate(cc, policy, target_location=target_location)
        combined = retrieval + policy_score
        cc["_policy_score"] = policy_score
        cc["_policy_reasons"] = reasons
        cc["_combined_score"] = combined
        if policy:
            cc["_semantic_policy_class"] = policy.get("semantic_class")
        out.append(cc)

    # Stable sort: combined score first, then deterministic tie-break fields.
    def key(c: dict[str, Any]) -> tuple[Any, ...]:
        return (
            -float(c.get("_combined_score") or 0.0),
            -float(c.get("_policy_score") or 0.0),
            -float(c.get("_retrieval_score") or c.get("retrieval_score") or 0.0),
            n(c.get("activity_name") or c.get("candidate_name")),
            n(c.get("reference_product_name") or c.get("reference_product")),
            n(c.get("location")),
            candidate_id(c),
        )
    out.sort(key=key)
    return out

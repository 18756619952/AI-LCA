from __future__ import annotations

from typing import Any

from .schema import (
    BaselineRowContract,
    CandidateEvaluation,
    ComputabilityDecision,
    DECISION_EXCLUDED_STRUCTURAL,
    DECISION_INCLUDED_BIOSPHERE,
    DECISION_INCLUDED_BW2_PROVIDER,
    DECISION_INCLUDED_EXTERNAL_FACTOR,
    DECISION_UNRESOLVED_BLOCKING,
    DECISION_UNRESOLVED_NONBLOCKING,
    DECISION_ZERO_BURDEN,
    ROLE_BIOSPHERE_EMISSION,
    ROLE_EXTERNAL_FACTOR,
    ROLE_INTERNAL_CONNECTOR,
    ROLE_SOURCE_CREDIT,
    ROLE_UNRESOLVED_DATA_GAP,
    ROLE_ZERO_BURDEN_INPUT,
)
from .utils import norm, unit_dimension


def make_computability_decisions(
    *,
    rows: list[Any],
    contracts: list[BaselineRowContract],
    evaluations: list[CandidateEvaluation],
    source_profile: dict[str, Any],
) -> list[ComputabilityDecision]:
    row_by_id = {
        str((row.to_dict() if hasattr(row, "to_dict") else dict(row)).get("record_id") or ""):
        (row.to_dict() if hasattr(row, "to_dict") else dict(row))
        for row in rows
    }
    evals_by_id: dict[str, list[CandidateEvaluation]] = {}
    for ev in evaluations:
        evals_by_id.setdefault(ev.record_id, []).append(ev)
    decisions: list[ComputabilityDecision] = []
    for contract in contracts:
        accepted = [
            ev
            for ev in evals_by_id.get(contract.record_id, [])
            if ev.decision == "accept" and _candidate_allowed_in_final_lcia(contract, ev)
        ]
        selected = _best_candidate(accepted, contract, source_profile)
        override_factor = _external_factor_for_contract(
            contract,
            source_profile,
            row=row_by_id.get(contract.record_id) or {},
            require_override=True,
        )
        if override_factor:
            decisions.append(
                ComputabilityDecision(
                    record_id=contract.record_id,
                    final_status=DECISION_INCLUDED_EXTERNAL_FACTOR,
                    calculation_route="explicit_external_factor_override_provider",
                    include_in_lcia=True,
                    reason="source_alignment_external_factor_overrides_database_provider",
                    external_factor=override_factor,
                    review_required=True,
                    audit={"contract": contract.to_dict(), "overridden_candidate_count": len(accepted)},
                )
            )
            continue
        if contract.chosen_role == ROLE_BIOSPHERE_EMISSION:
            decisions.append(
                ComputabilityDecision(
                    record_id=contract.record_id,
                    final_status=DECISION_INCLUDED_BIOSPHERE,
                    calculation_route=contract.calculation_route,
                    include_in_lcia=True,
                    reason="contract_role_biosphere_emission",
                    review_required=contract.review_required,
                    audit={"contract": contract.to_dict()},
                )
            )
            continue
        if contract.chosen_role == ROLE_ZERO_BURDEN_INPUT:
            decisions.append(
                ComputabilityDecision(
                    record_id=contract.record_id,
                    final_status=DECISION_ZERO_BURDEN,
                    calculation_route=contract.calculation_route,
                    include_in_lcia=False,
                    reason="source_boundary_zero_burden_input",
                    audit={"contract": contract.to_dict()},
                )
            )
            continue
        if contract.chosen_role == ROLE_INTERNAL_CONNECTOR:
            decisions.append(
                ComputabilityDecision(
                    record_id=contract.record_id,
                    final_status=DECISION_EXCLUDED_STRUCTURAL,
                    calculation_route=contract.calculation_route,
                    include_in_lcia=False,
                    reason="foreground_structural_or_internal_connector",
                    audit={"contract": contract.to_dict()},
                )
            )
            continue
        if contract.chosen_role == ROLE_EXTERNAL_FACTOR:
            factor = _external_factor_for_contract(contract, source_profile, row=row_by_id.get(contract.record_id) or {})
            if factor:
                decisions.append(
                    ComputabilityDecision(
                        record_id=contract.record_id,
                        final_status=DECISION_INCLUDED_EXTERNAL_FACTOR,
                        calculation_route="explicit_external_factor",
                        include_in_lcia=True,
                        reason="external_factor_parameter_available",
                        external_factor=factor,
                        review_required=True,
                        audit={"contract": contract.to_dict()},
                    )
                )
            else:
                decisions.append(_unresolved(contract, "external_factor_missing_numeric_factor"))
            continue
        if contract.chosen_role == ROLE_UNRESOLVED_DATA_GAP:
            decisions.append(_unresolved(contract, "row_role_unresolved_data_gap"))
            continue
        if contract.chosen_role == ROLE_SOURCE_CREDIT and not contract.requires_provider:
            factor = _source_credit_external_factor(contract, row=row_by_id.get(contract.record_id) or {})
            if factor:
                decisions.append(
                    ComputabilityDecision(
                        record_id=contract.record_id,
                        final_status=DECISION_INCLUDED_EXTERNAL_FACTOR,
                        calculation_route="explicit_source_credit_external_factor",
                        include_in_lcia=True,
                        reason="source_credit_materialized_as_explicit_external_factor",
                        external_factor=factor,
                        review_required=True,
                        audit={"contract": contract.to_dict()},
                    )
                )
                continue
            if _source_credit_is_required(contract, source_profile):
                decisions.append(_unresolved(contract, "source_credit_missing_explicit_avoided_product_contract"))
            else:
                decisions.append(
                    ComputabilityDecision(
                        record_id=contract.record_id,
                        final_status=DECISION_EXCLUDED_STRUCTURAL,
                        calculation_route=contract.calculation_route,
                        include_in_lcia=False,
                        reason="source_credit_without_explicit_avoided_product_excluded_nonblocking",
                        review_required=True,
                        audit={"contract": contract.to_dict()},
                    )
                )
            continue
        if contract.chosen_role == ROLE_SOURCE_CREDIT and not selected:
            decisions.append(_unresolved(contract, "source_credit_provider_not_mapped"))
            continue
        if contract.requires_provider:
            if selected:
                decisions.append(
                    ComputabilityDecision(
                        record_id=contract.record_id,
                        final_status=DECISION_INCLUDED_BW2_PROVIDER,
                        calculation_route=contract.calculation_route,
                        include_in_lcia=True,
                        reason="accepted_candidate_passed_unified_evaluator",
                        selected_candidate=selected.raw_candidate,
                        review_required=contract.review_required or selected.evidence_level == "database_proxy",
                        audit={"contract": contract.to_dict(), "candidate_evaluation": selected.to_dict()},
                    )
                )
            else:
                factor = _external_factor_for_contract(contract, source_profile, row=row_by_id.get(contract.record_id) or {})
                if factor:
                    decisions.append(
                        ComputabilityDecision(
                            record_id=contract.record_id,
                            final_status=DECISION_INCLUDED_EXTERNAL_FACTOR,
                            calculation_route="explicit_external_factor_after_provider_mapping_failure",
                            include_in_lcia=True,
                            reason="no_accepted_database_candidate_external_factor_parameter_available",
                            external_factor=factor,
                            review_required=True,
                            audit={"contract": contract.to_dict()},
                        )
                    )
                else:
                    if _can_leave_provider_gap_nonblocking(
                        contract,
                        row=row_by_id.get(contract.record_id) or {},
                        evaluations=evals_by_id.get(contract.record_id, []),
                    ):
                        decisions.append(
                            _unresolved_nonblocking(
                                contract,
                                "minor_aggregate_component_recipe_missing_nonblocking_data_gap",
                            )
                        )
                        continue
                    decisions.append(_unresolved(contract, "no_accepted_database_candidate_after_evaluator"))
            continue
        decisions.append(_unresolved(contract, "no_supported_calculation_route"))
    return decisions


def _best_candidate(
    candidates: list[CandidateEvaluation],
    contract: BaselineRowContract,
    source_profile: dict[str, Any],
) -> CandidateEvaluation | None:
    if not candidates:
        return None
    def key(ev: CandidateEvaluation) -> tuple[int, int, int, int, float]:
        raw = ev.raw_candidate or {}
        direct = 1 if ev.evidence_level == "database_exact" else 0
        unit_alignment = _candidate_unit_alignment_score(ev, contract)
        provider_intent = _candidate_provider_intent_score(ev, contract)
        geography = _candidate_geography_score(ev, source_profile)
        market_supply = _candidate_market_supply_score(ev, contract, source_profile)
        try:
            score = float(raw.get("retrieval_score") or 0)
        except Exception:
            score = 0.0
        return direct, unit_alignment, geography, provider_intent, market_supply, score
    return sorted(candidates, key=key, reverse=True)[0]


def _candidate_unit_alignment_score(ev: CandidateEvaluation, contract: BaselineRowContract) -> int:
    source_dim = norm(getattr(contract, "unit_dimension", ""))
    if not source_dim:
        return 0
    raw = ev.raw_candidate or {}
    candidate_unit = str(raw.get("reference_unit") or raw.get("unit") or raw.get("provider_unit") or ev.unit or "")
    candidate_dim = norm(unit_dimension(candidate_unit))
    if candidate_dim == source_dim:
        return 80
    if candidate_dim == "unknown":
        return -30
    return 0


def _candidate_provider_intent_score(ev: CandidateEvaluation, contract: BaselineRowContract) -> int:
    raw = ev.raw_candidate or {}
    activity = str(raw.get("activity_name") or raw.get("candidate_name") or ev.provider_name or "").strip().lower()
    reference = str(raw.get("reference_product_name") or raw.get("reference_product") or ev.reference_product or "").strip().lower()
    target = _target_reference_product(contract)
    if not activity:
        return 0
    family = str(contract.provider_family or "").strip().lower()
    provider_contract = contract.provider_family_contract if isinstance(contract.provider_family_contract, dict) else {}
    if family == "heat_or_steam_utility":
        flow = str(contract.flow_name or "").strip().lower()
        text = f"{activity} {reference}"
        score = 0
        if "heat production" in activity or "steam production" in activity:
            score += 80
        if "market for heat, district or industrial" in activity:
            score += 65
        elif "market group for heat, district or industrial" in activity:
            score += 60
        elif activity.startswith("market for heat"):
            score += 40
        if "district or industrial" in reference:
            score += 40
        if "natural gas" in flow and "natural gas" in text:
            score += 25
        if "industrial furnace" in activity:
            score += 30
        if "boiler" in activity and "industrial" not in activity:
            score += 5
        if any(term in text for term in ("central or small-scale", "heat pump", "jakobsberg")):
            score -= 70
        if "co-generation" in activity or "cogeneration" in activity:
            score -= 20
        canonical = [
            str(x or "").strip().lower()
            for x in (provider_contract.get("canonical_targets") or [])
            if str(x or "").strip()
        ]
        if activity in canonical or reference in canonical:
            score += 20
        return score
    if target and activity in {target, f"market for {target}", f"market group for {target}", f"{target} production", f"production of {target}"}:
        return 60
    if (activity.startswith("market for ") or activity.startswith("market group for ")) and target and target in reference:
        return 55
    if target and (
        activity.startswith(f"{target} production")
        or activity.startswith(f"production of {target}")
        or activity.startswith(f"{target},")
    ):
        return 52
    if activity.startswith("market for "):
        return 35
    if target and target in activity and any(token in activity for token in ("production", "manufacture", "synthesis")):
        return 30
    if any(token in activity for token in ("factory construction", "plant construction", "infrastructure", "facility construction")):
        return -50
    if target and target in reference and target not in activity and any(
        token in activity
        for token in (
            "pulp production",
            "sawmill",
            "refinery",
            "treatment of",
            "waste",
            "electricity production",
            "heat production",
        )
    ):
        return -20
    return 0


def _target_reference_product(contract: BaselineRowContract) -> str:
    provider_contract = contract.provider_family_contract if isinstance(contract.provider_family_contract, dict) else {}
    if str(contract.provider_family or "").strip().lower() == "heat_or_steam_utility":
        targets = provider_contract.get("canonical_targets")
        if isinstance(targets, list):
            for value in targets:
                text = str(value or "").strip().lower()
                if text:
                    return text
    target = str(provider_contract.get("llm_target_reference_product") or "").strip().lower()
    if target:
        return target
    targets = provider_contract.get("canonical_targets")
    if isinstance(targets, list):
        for value in targets:
            text = str(value or "").strip().lower()
            if not text:
                continue
            if text.startswith("market for "):
                text = text[len("market for "):]
            if text.endswith(" production"):
                text = text[: -len(" production")]
            return text
    return str(contract.flow_name or "").strip().lower()


def _candidate_geography_score(ev: CandidateEvaluation, source_profile: dict[str, Any]) -> int:
    raw = ev.raw_candidate or {}
    location = str(raw.get("location") or ev.location or "").strip().upper()
    target = str(source_profile.get("target_location") or "").strip().upper() if isinstance(source_profile, dict) else ""
    fallbacks = [
        str(x or "").strip().upper()
        for x in (source_profile.get("location_fallback") or [])
        if str(x or "").strip()
    ] if isinstance(source_profile, dict) else []
    activity = str(raw.get("activity_name") or raw.get("candidate_name") or ev.provider_name or "").lower()
    if target and location == target:
        return 100
    if _activity_mentions_target_region(activity, target):
        return 95
    if location in _regional_locations_for_target(target):
        return 85
    if location in fallbacks:
        fallback_rank = max(0, len(fallbacks) - fallbacks.index(location))
        base = 40 + fallback_rank
        if location in {"GLO", "ROW"}:
            base -= 10
        return base
    if location in {"GLO", "ROW"}:
        return 25
    return 0


def _candidate_market_supply_score(
    ev: CandidateEvaluation,
    contract: BaselineRowContract,
    source_profile: dict[str, Any],
) -> int:
    family = str(contract.provider_family or "").lower()
    raw = ev.raw_candidate or {}
    activity = str(raw.get("activity_name") or raw.get("candidate_name") or ev.provider_name or "").lower()
    target = str(source_profile.get("target_location") or "").strip().upper() if isinstance(source_profile, dict) else ""
    if family not in {"electricity", "electricity_grid_mix"}:
        return 0
    if "market group for electricity" in activity:
        return 30
    if "market for electricity" in activity:
        return 28
    if "import from" in activity:
        return 26 if _activity_mentions_target_region(activity, target) else -20
    if "production mix" in activity:
        return 10
    return 0


def _activity_mentions_target_region(activity: str, target: str) -> bool:
    if not activity or not target:
        return False
    target_l = target.lower()
    aliases = {
        "US": (" us-", "usa", "united states", "us-"),
        "CA": (" ca-", "canada", "ca-"),
        "PL": (" pl", "poland", "pl-"),
        "CN": (" cn", "china", "cn-"),
        "RER": ("rer", "europe"),
    }
    return target_l in activity or any(alias in activity for alias in aliases.get(target, ()))


def _regional_locations_for_target(target: str) -> set[str]:
    if target in {"PL", "DE", "FR", "ES", "IT", "NL", "BE", "AT", "CZ", "DK", "SE", "NO", "FI", "EU"}:
        return {"RER", "EUROPE"}
    if target in {"US", "CA", "MX"}:
        return {"RNA", "NORTH AMERICA"}
    return set()


def _candidate_allowed_in_final_lcia(contract: BaselineRowContract, ev: CandidateEvaluation) -> bool:
    raw = ev.raw_candidate or {}
    evaluation = raw.get("evaluation") if isinstance(raw.get("evaluation"), dict) else {}
    status = str(evaluation.get("status") or ev.status or "")
    ontology_policy = evaluation.get("ontology_policy") if isinstance(evaluation.get("ontology_policy"), dict) else {}
    risk = str(evaluation.get("risk_level") or "").lower()
    provider_contract = contract.provider_family_contract if isinstance(contract.provider_family_contract, dict) else {}
    if _candidate_violates_source_unit_contract(contract, ev):
        return False
    if provider_contract.get("source_required_location"):
        required = str(provider_contract.get("source_required_location") or "").strip()
        got = str(raw.get("location") or "").strip()
        if required and got != required:
            return False
    aggregate_flow = bool(ontology_policy.get("aggregate_flow") or provider_contract.get("aggregate_flow"))
    if aggregate_flow and not _aggregate_proxy_allowed_in_final_lcia(provider_contract, raw):
        return False
    contextual_identity = _contextual_identity_disambiguation_passed(provider_contract, evaluation)
    if (ontology_policy.get("unknown_fallback") or provider_contract.get("unknown_fallback")) and not contextual_identity:
        return False
    if "review_required_by_ontology" in status and risk in {"high", "very_high", "critical"} and not contextual_identity:
        return False
    if (
        risk == "high"
        and ev.evidence_level == "database_proxy"
        and _accepted_waste_treatment_service_proxy(contract, evaluation)
    ):
        return True
    if risk == "high" and ev.evidence_level == "database_proxy" and not aggregate_flow and not contextual_identity:
        return False
    return True


def _contextual_identity_disambiguation_passed(provider_contract: dict[str, Any], evaluation: dict[str, Any]) -> bool:
    disambig = provider_contract.get("contextual_disambiguation") if isinstance(provider_contract, dict) else {}
    if not isinstance(disambig, dict) or disambig.get("status") != "applied":
        return False
    identity_gate = evaluation.get("identity_gate") if isinstance(evaluation.get("identity_gate"), dict) else {}
    if not identity_gate.get("ok"):
        return False
    required = [str(x) for x in (provider_contract.get("required_identity_terms") or []) if str(x).strip()]
    if not required:
        return False
    matched = [str(x) for x in (identity_gate.get("required_identity_terms") or []) if str(x).strip()]
    return set(required).issubset(set(matched))


def _accepted_waste_treatment_service_proxy(contract: BaselineRowContract, evaluation: dict[str, Any]) -> bool:
    family = str(contract.provider_family or "").lower()
    provider_contract = contract.provider_family_contract if isinstance(contract.provider_family_contract, dict) else {}
    flow_family = str(provider_contract.get("flow_family") or "").lower()
    if "waste_treatment_or_disposal" not in {family, flow_family}:
        return False
    status = str(evaluation.get("status") or "")
    if status not in {
        "accepted_waste_treatment_material_family_proxy",
        "accepted_waste_treatment_service_proxy",
    }:
        return False
    identity_gate = evaluation.get("identity_gate") if isinstance(evaluation.get("identity_gate"), dict) else {}
    return bool(identity_gate.get("ok")) and identity_gate.get("status") == "waste_treatment_service_match"


def _aggregate_proxy_allowed_in_final_lcia(provider_contract: dict[str, Any], raw_candidate: dict[str, Any]) -> bool:
    """Allow only explicit aggregate-provider datasets, not arbitrary components.

    Aggregate LCI rows such as "washing agents" can be represented by database
    aggregate chemical markets when the contract explicitly names them.  This is
    different from accepting any candidate found during broad retrieval.
    """
    text = " ".join(
        str(raw_candidate.get(k) or "").strip().lower()
        for k in (
            "activity_name",
            "candidate_name",
            "provider_name",
            "reference_product",
            "reference_product_name",
        )
    )
    if any(
        term in text
        for term in (
            "factory",
            "facility",
            "facilities",
            "infrastructure",
            "decommissioned",
            "carbon dioxide",
            "steam",
            "heat",
            "electricity",
            "natural gas",
            "wastewater",
            "waste water",
            "sludge",
            "treatment of",
            "landfill",
            "incineration",
        )
    ):
        return False
    exact_terms = [
        str(x or "").strip().lower()
        for x in provider_contract.get("exact_aggregate_provider_terms") or []
        if str(x or "").strip()
    ]
    if exact_terms and any(term in text for term in exact_terms):
        return True
    component_terms = [
        str(x or "").strip().lower()
        for x in provider_contract.get("component_proxy_terms") or []
        if str(x or "").strip()
    ]
    proxy_policy = str(provider_contract.get("aggregate_proxy_policy") or provider_contract.get("proxy_policy") or "").lower()
    reviewed_component_proxy_allowed = any(
        token in proxy_policy
        for token in ("component_proxy", "reviewed_component", "prefer_exact_aggregate_provider_then_reviewed_component_proxy")
    )
    return bool(reviewed_component_proxy_allowed and component_terms and any(term in text for term in component_terms))


def _candidate_violates_source_unit_contract(contract: BaselineRowContract, ev: CandidateEvaluation) -> bool:
    raw = ev.raw_candidate or {}
    source_dim = norm(getattr(contract, "unit_dimension", ""))
    candidate_unit = str(
        raw.get("reference_unit")
        or raw.get("unit")
        or raw.get("provider_unit")
        or ev.unit
        or ""
    )
    candidate_dim = norm(unit_dimension(candidate_unit))
    unit_text = norm(candidate_unit)
    activity = norm(raw.get("activity_name") or raw.get("candidate_name") or ev.provider_name)
    reference = norm(raw.get("reference_product_name") or raw.get("reference_product") or ev.reference_product)
    text = f"{activity} {reference}"
    if source_dim == "mass":
        if any(term in unit_text for term in (" day", "day", " hour", "hour", " year", "year")):
            return True
        if "operation" in activity and candidate_dim not in {"mass", "volume", "energy"}:
            return True
    if source_dim == "energy" and _contract_flow_is_heat_or_steam(contract):
        if candidate_dim == "volume" and not any(term in text for term in ("heat", "steam", "thermal")):
            return True
    if source_dim == "volume" and candidate_dim == "energy" and _contract_flow_is_gaseous_fuel(contract, text):
        return True
    return False


def _contract_flow_is_heat_or_steam(contract: BaselineRowContract) -> bool:
    flow = norm(getattr(contract, "flow_name", ""))
    family = norm(getattr(contract, "provider_family", ""))
    provider_contract = contract.provider_family_contract if isinstance(contract.provider_family_contract, dict) else {}
    contract_family = norm(provider_contract.get("flow_family") or "")
    return (
        flow in {"heat", "steam"}
        or "process heat" in flow
        or "thermal energy" in flow
        or family == "heat_or_steam_utility"
        or contract_family == "heat_or_steam_utility"
    )


def _contract_flow_is_gaseous_fuel(contract: BaselineRowContract, candidate_text: str = "") -> bool:
    flow = norm(getattr(contract, "flow_name", ""))
    family = norm(getattr(contract, "provider_family", ""))
    provider_contract = contract.provider_family_contract if isinstance(contract.provider_family_contract, dict) else {}
    contract_family = norm(provider_contract.get("flow_family") or "")
    contract_secondary = norm(provider_contract.get("secondary_family") or "")
    text = norm(" ".join([
        flow,
        family,
        contract_family,
        contract_secondary,
        candidate_text,
    ]))
    return any(term in text for term in ("biogas", "natural gas", "methane", "landfill gas", "gaseous_fuel"))


def _can_leave_provider_gap_nonblocking(
    contract: BaselineRowContract,
    *,
    row: dict[str, Any],
    evaluations: list[CandidateEvaluation],
) -> bool:
    """Permit only tiny auxiliary rows to become audited data gaps.

    This is deliberately narrower than accepting a bad proxy.  It avoids
    blocking an otherwise complete screening baseline on a trace solvent,
    catalyst, or mixed auxiliary package, while keeping fuels, electricity,
    feedstocks, source credits, and large material flows blocking until they
    have a defensible mapping, recipe, or external factor.
    """
    provider_contract = contract.provider_family_contract if isinstance(contract.provider_family_contract, dict) else {}
    if _source_required_or_credit_sensitive(contract):
        return False
    family = str(contract.provider_family or provider_contract.get("flow_family") or "").lower()
    flow_family = str(provider_contract.get("flow_family") or "").lower()
    role = str(contract.chosen_role or "").lower()
    text = " ".join(
        str(row.get(k) or "").lower()
        for k in ("flow_name", "flow_type", "category", "notes")
    )
    blocking_families = {
        "fuel_or_energy_carrier_input",
        "electricity",
        "freight_transport",
        "biomass_residue_feedstock",
        "pulp_or_paper_feedstock",
        "polymer_resin",
        "cementitious_material",
        "bulk_mineral_feedstock",
        "carbon_dioxide_feedstock",
        "source_alignment_avoided_product_credit",
    }
    if _looks_like_database_absent_industrial_byproduct_gas(text):
        return bool(evaluations)
    if _looks_like_database_absent_circulating_cooling_water(text):
        return bool(evaluations)
    if family in blocking_families or flow_family in blocking_families:
        return False
    if role in {"fuel_supply_only", "fuel_supply_plus_combustion", "source_credit"}:
        return False
    if any(term in text for term in ("electricity", "fuel", "natural gas", "coal", "diesel", "transport", "feedstock")):
        return False
    amount = _row_amount(row)
    if amount is None:
        return False
    unit = str(row.get("unit") or contract.unit_dimension or "").strip().lower()
    # Nonblocking only for small foreground masses.  Values are normalized enough
    # for the benchmark CSV conventions and intentionally conservative.
    if unit in {"kg", "kilogram", "kilograms"}:
        mass_kg = amount
    elif unit in {"g", "gram", "grams"}:
        mass_kg = amount / 1000.0
    elif unit in {"ton", "tonne", "metric ton", "t"}:
        mass_kg = amount * 1000.0
    else:
        return False
    if _looks_like_minor_biochemical_auxiliary(text):
        return bool(evaluations) and mass_kg <= 0.01
    if _looks_like_minor_cleaning_auxiliary(text):
        return bool(evaluations) and mass_kg <= 0.1
    if provider_contract.get("aggregate_flow"):
        if provider_contract.get("direct_allowed"):
            return False
        if str(provider_contract.get("proxy_policy") or "").lower() not in {"proxy_review", "review"}:
            return False
        if mass_kg > 1.0:
            return False
        accepted_component_proxy = any(
            ev.decision == "accept"
            and str(ev.evidence_level or "").lower() == "database_proxy"
            and "aggregate" in str(ev.status or "").lower()
            for ev in evaluations
        )
        return accepted_component_proxy
    if family not in {
        "solvent_or_organic_chemical",
        "catalyst_or_process_reagent",
        "water_treatment_chemical_auxiliary",
        "paper_chemical_auxiliary",
        "lubricant_or_auxiliary_material",
        "commodity_chemical",
    }:
        return False
    if mass_kg > 0.001:
        return False
    accepted_component_proxy = any(
        ev.decision == "accept"
        and str(ev.evidence_level or "").lower() == "database_proxy"
        and "aggregate" in str(ev.status or "").lower()
        for ev in evaluations
    )
    return bool(evaluations) and not accepted_component_proxy


def _looks_like_minor_biochemical_auxiliary(text: str) -> bool:
    key = str(text or "").lower()
    if not key:
        return False
    return any(term in key for term in (
        "biochemical_input",
        "fermentation nutrient",
        "fermentation media",
        "fermentation medium",
        "culture medium",
        "corn steep liquor",
        "steep liquor",
        "yeast extract",
        "peptone",
        "enzyme",
        "amylase",
    ))


def _looks_like_minor_cleaning_auxiliary(text: str) -> bool:
    key = str(text or "").lower()
    if not key:
        return False
    return any(term in key for term in (
        "alkaline cleaner",
        "cleaning agent",
        "cleaner",
        "detergent",
        "washing agent",
    ))


def _looks_like_database_absent_industrial_byproduct_gas(text: str) -> bool:
    key = str(text or "").lower()
    if not key:
        return False
    return any(term in key for term in (
        "coke oven gas",
        "blast furnace gas",
        "converter gas",
        "basic oxygen furnace gas",
    ))


def _looks_like_database_absent_circulating_cooling_water(text: str) -> bool:
    key = str(text or "").lower()
    if not key:
        return False
    if "wastewater" in key or "waste water" in key or "sewage" in key:
        return False
    return any(
        term in key
        for term in (
            "circulating cooling water",
            "recirculating cooling water",
            "recycled cooling water",
        )
    )


def _source_required_or_credit_sensitive(contract: BaselineRowContract) -> bool:
    validation = contract.validation if isinstance(contract.validation, dict) else {}
    if validation.get("source_credit_explicit_database_target"):
        return True
    provider_contract = contract.provider_family_contract if isinstance(contract.provider_family_contract, dict) else {}
    if provider_contract.get("source_required_location"):
        return True
    if provider_contract.get("source_required_provider"):
        return True
    return False


def _row_amount(row: dict[str, Any]) -> float | None:
    try:
        return float(row.get("amount"))
    except Exception:
        return None


def _external_factor_for_contract(
    contract: BaselineRowContract,
    source_profile: dict[str, Any],
    *,
    row: dict[str, Any] | None = None,
    require_override: bool = False,
) -> dict[str, Any] | None:
    row = row if isinstance(row, dict) else {}
    md = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    existing = row.get("external_factor") if isinstance(row.get("external_factor"), dict) else md.get("external_factor") if isinstance(md.get("external_factor"), dict) else {}
    if existing:
        if require_override and not _external_factor_override_mode(existing):
            return None
        raw_value = existing.get("factor_value", existing.get("value"))
        try:
            value = float(raw_value)
        except Exception:
            value = None
        if value is not None:
            return {
                **existing,
                "schema_version": existing.get("schema_version") or "lci_first_external_factor_v1",
                "factor_value": value,
                "source_verification": existing.get("source_verification") or "not_performed",
                "human_review_required": existing.get("human_review_required", True),
            }
    for rule in source_profile.get("external_factor_rules") or []:
        if not isinstance(rule, dict):
            continue
        if rule.get("enabled") is False:
            continue
        if require_override and not _external_factor_override_mode(rule):
            continue
        if not _external_factor_rule_matches_contract(rule, contract):
            continue
        factor = rule.get("external_factor") if isinstance(rule.get("external_factor"), dict) else rule
        raw_value = factor.get("factor_value", factor.get("value"))
        try:
            value = float(raw_value)
        except Exception:
            continue
        return {
            "schema_version": "lci_first_external_factor_v1",
            "factor_value": value,
            "factor_unit": factor.get("factor_unit") or factor.get("unit") or rule.get("unit"),
            "factor_base_amount": factor.get("factor_base_amount") or rule.get("factor_base_amount"),
            "factor_base_unit": factor.get("factor_base_unit") or rule.get("factor_base_unit"),
            "factor_application_mode": factor.get("factor_application_mode") or factor.get("application_mode") or rule.get("factor_application_mode") or rule.get("application_mode"),
            "source_claim": factor.get("source_claim") or rule.get("source_claim"),
            "source_basis": factor.get("source_basis") or rule.get("source_basis"),
            "source_verification": factor.get("source_verification") or rule.get("source_verification") or "not_performed",
            "human_review_required": bool(rule.get("requires_review", factor.get("human_review_required", True))),
        }
    return None


def _external_factor_override_mode(rule_or_factor: dict[str, Any]) -> bool:
    factor = rule_or_factor.get("external_factor") if isinstance(rule_or_factor.get("external_factor"), dict) else {}
    mode = (
        rule_or_factor.get("application_mode")
        or rule_or_factor.get("external_factor_application_mode")
        or rule_or_factor.get("factor_application_mode")
        or factor.get("application_mode")
        or factor.get("external_factor_application_mode")
        or factor.get("factor_application_mode")
        or ""
    )
    mode_text = str(mode or "").strip().lower().replace("-", "_").replace(" ", "_")
    return mode_text in {
        "override_provider",
        "replace_provider",
        "external_factor_override_provider",
        "source_factor_override",
        "source_factor_overrides_provider",
        "source_aligned_factor_override",
    }


def _source_credit_external_factor(contract: BaselineRowContract, *, row: dict[str, Any] | None = None) -> dict[str, Any] | None:
    row = row if isinstance(row, dict) else {}
    name = str(row.get("flow_name") or contract.flow_name or "").lower()
    category = str(row.get("category") or "").lower()
    unit = str(row.get("unit") or "").strip()
    try:
        amount = float(row.get("amount"))
    except Exception:
        return None
    if amount >= 0:
        return None
    unit_norm = unit.lower()
    if unit_norm not in {"kg", "kilogram", "kilograms", "g", "gram", "grams", "t", "ton", "tonne", "tonnes"}:
        return None
    text = " ".join([name, category])
    if not ("carbon dioxide" in text or "co2" in text or "source_alignment_credit" in text):
        return None
    return {
        "schema_version": "lci_first_external_factor_v1",
        "factor_value": 1.0,
        "factor_unit": f"kg CO2-Eq/{unit or 'unit'}",
        "factor_base_amount": amount,
        "factor_base_unit": unit,
        "source_claim": "Explicit negative source-alignment credit row in LCI.",
        "source_verification": "not_performed",
        "human_review_required": True,
        "factor_basis": "explicit_negative_source_credit_amount",
    }


def _external_factor_rule_matches_contract(rule: dict[str, Any], contract: BaselineRowContract) -> bool:
    rid = str(contract.record_id or "").strip().lower()
    explicit_ids = [
        rule.get("record_id"),
        rule.get("row_id"),
        rule.get("trigger_record_id"),
        rule.get("source_record_id"),
        rule.get("generated_record_id"),
    ]
    id_terms = [str(x or "").strip().lower() for x in explicit_ids if str(x or "").strip()]
    if id_terms:
        return rid in id_terms
    flow_terms = [
        rule.get("flow_name"),
        rule.get("trigger_flow_name"),
        rule.get("generated_flow_name"),
        rule.get("match"),
        rule.get("contains"),
        rule.get("pattern"),
        rule.get("name"),
    ]
    text = f"{contract.flow_name or ''}".strip().lower()
    term_values = [str(x or "").strip().lower() for x in flow_terms if str(x or "").strip()]
    if term_values:
        return any(term in text for term in term_values)
    return False


def _source_credit_is_required(contract: BaselineRowContract, source_profile: dict[str, Any]) -> bool:
    if not isinstance(source_profile, dict):
        return False
    validation = contract.validation if isinstance(contract.validation, dict) else {}
    if validation.get("source_credit_explicit_database_target"):
        return True
    rules = source_profile.get("credit_rules") or []
    if not isinstance(rules, list):
        return False
    rid = str(contract.record_id or "").strip().lower()
    for rule in rules:
        if not isinstance(rule, dict) or rule.get("enabled") is False:
            continue
        rule_id = str(rule.get("rule_id") or "")
        if validation.get("source_credit_rule_id") and validation.get("source_credit_rule_id") == rule_id:
            return bool(rule.get("required", rule.get("blocking_if_unmapped", rule.get("must_compute", False))))
        ids = [
            rule.get("record_id"),
            rule.get("row_id"),
            rule.get("trigger_record_id"),
            rule.get("generated_record_id"),
        ]
        if rid and any(rid == str(x or "").strip().lower() for x in ids if x):
            return bool(rule.get("required", rule.get("blocking_if_unmapped", rule.get("must_compute", False))))
    return False


def _unresolved(contract: BaselineRowContract, reason: str) -> ComputabilityDecision:
    return ComputabilityDecision(
        record_id=contract.record_id,
        final_status=DECISION_UNRESOLVED_BLOCKING,
        calculation_route=contract.calculation_route,
        include_in_lcia=False,
        reason=reason,
        blocking=True,
        review_required=True,
        audit={"contract": contract.to_dict()},
    )


def _unresolved_nonblocking(contract: BaselineRowContract, reason: str) -> ComputabilityDecision:
    return ComputabilityDecision(
        record_id=contract.record_id,
        final_status=DECISION_UNRESOLVED_NONBLOCKING,
        calculation_route=contract.calculation_route,
        include_in_lcia=False,
        reason=reason,
        blocking=False,
        review_required=True,
        audit={"contract": contract.to_dict()},
    )

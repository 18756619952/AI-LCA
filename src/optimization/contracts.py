from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .flow_semantics import is_fuel_inventory_exchange, is_transport_service_exchange, record_unit
from .io import write_json
from .schema import CalculationContract


def build_contracts(*, scenario_doc: dict[str, Any], case_model: dict[str, Any], output_dir: Path,
                    allow_exploratory_assumptions: bool = False) -> dict[str, Any]:
    scenarios = scenario_doc.get("scenarios") or []
    records_by_id = {str(r.get("record_id") or ""): r for r in case_model.get("records") or []}
    opportunities_by_id = {
        str(o.get("opportunity_family_id") or ""): o
        for o in scenario_doc.get("opportunity_space") or []
        if isinstance(o, dict)
    }
    contracts: list[CalculationContract] = []
    for scenario in scenarios:
        if not isinstance(scenario, dict):
            continue
        if scenario.get('calculation_mode') == 'coupled_energy_balance':
            from .coupled_energy import build_coupled_contract
            contracts.append(build_coupled_contract(scenario, case_model,
                allow_assumptions=allow_exploratory_assumptions))
            continue
        target_scope = _scenario_target_scope(scenario)
        derived_scope = _derive_target_scope_records(
            scenario,
            records_by_id=records_by_id,
            opportunities_by_id=opportunities_by_id,
        )
        raw_affected = [rid for rid in scenario.get("affected_record_ids") or [] if rid in records_by_id]
        affected = _choose_affected_records(
            scenario,
            raw_affected=raw_affected,
            derived_affected=derived_scope["affected"],
            derived_reason=str(derived_scope.get("reason") or ""),
            records_by_id=records_by_id,
        )
        target_scope_reason = _target_scope_reason(
            raw_affected=raw_affected,
            derived_scope=derived_scope,
            chosen_affected=affected,
        )
        mode = _normalized_calculation_mode(scenario.get("calculation_mode") or "not_computable", scenario, affected, records_by_id)
        llm_mode = str(scenario.get("calculation_mode") or "not_computable")
        llm_not_computable_reason = str(scenario.get("not_computable_reason") or "")
        scenario_for_contract = dict(scenario)
        scenario_for_contract["calculation_mode"] = mode
        if mode == "external_factor" and target_scope == "energy_system":
            paired_affected = _energy_system_external_factor_records(
                scenario_for_contract,
                affected,
                records_by_id,
                expand_pairs=True,
            )
            if paired_affected and paired_affected != affected:
                affected = paired_affected
                target_scope_reason = f"{target_scope_reason};completed_matching_fuel_combustion_pairs"
        contract_type = _contract_type(mode, scenario_for_contract)
        status = "computable"
        reason = ""
        if mode == "not_computable":
            status = "not_computable"
            reason = llm_not_computable_reason or "scenario_declared_not_computable"
            contract_type = "not_computable_contract"
        params = _parameters_for_scenario(scenario_for_contract, affected, records_by_id)
        parameter_audit = _parameter_audit(mode, scenario_for_contract, params)
        scope_factor_allowed = _scope_factor_without_affected_records_allowed(
            mode=mode,
            scenario=scenario_for_contract,
            params=params,
            parameter_audit=parameter_audit,
            case_model=case_model,
        )
        material_conflict = _explicit_target_material_conflicts_with_affected_records(
            scenario_for_contract,
            affected,
            records_by_id,
        )
        if affected and material_conflict and scope_factor_allowed:
            affected = []
            params.pop("baseline_flows", None)
            target_scope_reason = (
                f"{target_scope_reason};explicit_row_material_conflict_reinterpreted_as_product_or_route_scope_factor"
            )
        if affected:
            compatibility = _compatible_affected_records(mode, scenario_for_contract, affected, records_by_id)
            affected = compatibility["affected"]
            if not affected and status == "computable":
                if scope_factor_allowed:
                    params.pop("baseline_flows", None)
                    target_scope_reason = (
                        f"{target_scope_reason};{compatibility['reason']}_reinterpreted_as_product_or_route_scope_factor"
                    )
                else:
                    status = "not_computable"
                    reason = compatibility["reason"]
        scope_factor_without_rows = bool(scope_factor_allowed and not affected)
        if scope_factor_without_rows:
            params["product_scope_baseline_impact"] = float(case_model.get("baseline_total_impact") or 0.0)
            params["product_scope_factor_basis"] = "source_backed_product_or_route_scope_factor_without_row_binding"
            target_scope_reason = f"{target_scope_reason};product_or_route_scope_factor_without_row_binding"
        if not affected and not scope_factor_without_rows and status == "computable":
            status = "not_computable"
            reason = "no_affected_baseline_record"
        if _is_pure_geography_provider_scenario(scenario_for_contract):
            status = "not_computable"
            reason = "pure_geography_provider_change_is_sensitivity_not_optimization"
            mode = "not_computable"
            contract_type = "not_computable_contract"
        elif _is_same_product_geography_only(scenario_for_contract, affected, records_by_id):
            status = "not_computable"
            reason = "same_product_geography_substitution_without_mechanism"
            mode = "not_computable"
            contract_type = "not_computable_contract"
        elif mode == "amount_scaling" and not _is_foreground_amount_scaling(
            scenario_for_contract,
            affected,
            records_by_id,
            parameter_audit=parameter_audit,
        ):
            status = "not_computable"
            reason = "amount_scaling_targets_internal_background_process_not_foreground_exchange"
            mode = "not_computable"
            contract_type = "not_computable_contract"
        elif (
            status == "computable"
            and affected
            and _explicit_target_material_conflicts_with_affected_records(scenario_for_contract, affected, records_by_id)
        ):
            status = "not_computable"
            reason = "explicit_target_material_conflicts_with_affected_records"
            mode = "not_computable"
            contract_type = "not_computable_contract"
        if status == "computable" and parameter_audit["missing_required_parameter"]:
            status = "not_computable"
            reason = "not_computable_missing_parameter"
        if status == "computable" and _parameter_source_claim_contains_placeholder(parameter_audit):
            status = "not_computable"
            reason = "parameter_source_claim_placeholder_or_example"
            mode = "not_computable"
            contract_type = "not_computable_contract"
        if status == "computable" and not allow_exploratory_assumptions and _parameter_source_claim_explicitly_lacks_specific_source(parameter_audit):
            status = "not_computable"
            reason = "parameter_source_claim_lacks_specific_source"
            mode = "not_computable"
            contract_type = "not_computable_contract"
        if status == "computable" and not allow_exploratory_assumptions and _parameter_source_claim_is_unsupported_expert_assumption(parameter_audit, mode):
            status = "not_computable"
            reason = "parameter_source_claim_unsupported_expert_assumption"
            mode = "not_computable"
            contract_type = "not_computable_contract"
        if (
            status == "computable"
            and _direct_co2_ccs_requires_structured_boundary_model(
                mode,
                scenario_for_contract,
                affected,
                records_by_id,
            )
        ):
            status = "not_computable"
            reason = "direct_co2_ccs_requires_structured_energy_and_storage_boundary_model"
            mode = "not_computable"
            contract_type = "not_computable_contract"
        if (
            status == "computable"
            and not allow_exploratory_assumptions
            and _assumption_only_external_factor_is_not_formally_computable(
                mode,
                scenario_for_contract,
                parameter_audit,
            )
        ):
            status = "not_computable"
            reason = "assumption_only_external_factor_requires_source_backed_parameter_or_database_model"
            mode = "not_computable"
            contract_type = "not_computable_contract"
        if (
            status == "computable"
            and not allow_exploratory_assumptions
            and _high_risk_production_route_external_factor_is_not_formally_computable(
                mode,
                scenario_for_contract,
                parameter_audit,
            )
        ):
            status = "not_computable"
            reason = "production_route_external_factor_requires_database_replacement_or_verified_product_specific_model"
            mode = "not_computable"
            contract_type = "not_computable_contract"
        exploratory_warnings = []
        if allow_exploratory_assumptions:
            source_checks = [
                ("parameter_source_claim_lacks_specific_source", _parameter_source_claim_explicitly_lacks_specific_source(parameter_audit)),
                ("parameter_source_claim_unsupported_expert_assumption", _parameter_source_claim_is_unsupported_expert_assumption(parameter_audit, mode)),
                ("assumption_only_external_factor_requires_source_backed_parameter_or_database_model", _assumption_only_external_factor_is_not_formally_computable(mode, scenario_for_contract, parameter_audit)),
                ("production_route_external_factor_requires_database_replacement_or_verified_product_specific_model", _high_risk_production_route_external_factor_is_not_formally_computable(mode, scenario_for_contract, parameter_audit)),
            ]
            exploratory_warnings = [reason for reason, applies in source_checks if applies]
            params["hitl_exploratory_policy"] = {
                "enabled": True, "unresolved_source_warnings": exploratory_warnings,
                "scientific_approval": "NOT_GRANTED", "source_verified_by_policy": False,
            }
        contracts.append(CalculationContract(
            contract_id=f"{scenario.get('scenario_id')}_contract",
            scenario_id=str(scenario.get("scenario_id") or ""),
            contract_type=contract_type,
            calculation_mode=mode,
            affected_record_ids=affected,
            baseline_record_ids=affected,
            parameters=params,
            database_search_terms=[str(x) for x in scenario.get("database_search_terms") or []],
            evidence_level=scenario.get("evidence_level") or "assumption_only",
            result_layer=scenario.get("result_layer") or "exploratory",
            boundary_risk=scenario.get("boundary_risk") or "high",
            assumptions=scenario.get("assumptions") if isinstance(scenario.get("assumptions"), list) else [],
            computability_status=status,
            not_computable_reason=reason,
            parameter_source_type=parameter_audit["parameter_source_type"],
            parameter_source_claim=parameter_audit["parameter_source_claim"],
            parameter_verification_status=parameter_audit["parameter_verification_status"],
            human_review_required=parameter_audit["human_review_required"],
            uncertainty_note=parameter_audit["uncertainty_note"],
            target_scope=target_scope,
            target_product=str(scenario.get("target_product") or ""),
            target_material=str(scenario.get("target_material") or ""),
            opportunity_family_id=str(scenario.get("opportunity_family_id") or scenario.get("scenario_family_id") or ""),
            target_scope_reason=target_scope_reason,
            llm_declared_calculation_mode=llm_mode,
            llm_not_computable_reason=llm_not_computable_reason,
            system_normalization_notes=_system_normalization_notes(
                llm_mode=llm_mode,
                normalized_mode=mode,
                scenario=scenario,
                params=params,
                status=status,
                reason=reason,
            ),
        ))
    doc = {
        "schema_version": "baseline_driven_optimization_contracts_v1",
        "case_id": case_model.get("case_id"),
        "contract_count": len(contracts),
        "contracts": [c.to_dict() for c in contracts],
    }
    write_json(output_dir / "03_contracts" / "calculation_contracts.json", doc)
    return doc


def _contract_type(mode: str, scenario: dict[str, Any] | None = None) -> str:
    text = _scenario_text(scenario or {})
    target_scope = _scenario_target_scope(scenario or {})
    if mode == "database_replacement" and target_scope == "production_route":
        return "production_route_contract"
    if mode == "ratio_replacement" and target_scope == "product_composition":
        return "product_composition_replacement_contract"
    if mode in {"ratio_replacement", "external_factor"} and target_scope == "production_route":
        return "product_route_replacement_contract"
    if mode == "database_replacement" and any(x in text for x in ["production route", "membrane", "chlor-alkali", "technology route"]):
        return "production_route_contract"
    if mode == "database_replacement" and any(x in text for x in ["low-carbon", "low carbon", "renewable"]):
        return "provider_replacement_contract"
    return {
        "amount_scaling": "amount_scaling_contract",
        "database_replacement": "provider_replacement_contract",
        "ratio_replacement": "material_replacement_contract",
        "fuel_switch": "fuel_switch_contract",
        "transport_switch": "transport_switch_contract",
        "external_factor": "external_factor_contract",
    }.get(mode, "not_computable_contract")


def _parameters_for_scenario(scenario: dict[str, Any], affected: list[str], records_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    mode = scenario.get("calculation_mode")
    assumptions = scenario.get("assumptions") if isinstance(scenario.get("assumptions"), list) else []
    params: dict[str, Any] = {
        "assumption_values": assumptions,
        "parameter_intervals": _parameter_intervals(scenario, assumptions),
        "target_scope": _scenario_target_scope(scenario),
        "target_product": scenario.get("target_product") or "",
        "target_material": scenario.get("target_material") or "",
        "opportunity_family_id": scenario.get("opportunity_family_id") or scenario.get("scenario_family_id") or "",
    }
    if mode == "amount_scaling":
        raw_reduction_percents = _assumption_values(
            assumptions,
            "reduction_percent",
            fallback_names=["emission_reduction_percent", "consumption_reduction_percent"],
            fuzzy_suffixes=["reduction_percent"],
            value_kind="percent",
        )
        params["reduction_percents"] = _filter_amount_reduction_percents(
            raw_reduction_percents,
            scenario=scenario,
            assumptions=assumptions,
        )
        params["parameter_intervals"] = _filter_amount_reduction_intervals(
            params["parameter_intervals"],
            scenario=scenario,
            assumptions=assumptions,
        )
        if raw_reduction_percents and not params["reduction_percents"]:
            params["rejected_parameter_reason"] = "amount_scaling_percent_values_look_like_yield_or_efficiency_levels_not_reductions"
    elif mode in {"ratio_replacement", "fuel_switch", "transport_switch"}:
        params["replacement_ratios"] = _assumption_values(
            assumptions,
            "replacement_ratio",
            fallback_names=[
                "energy_replacement_share",
                "fuel_replacement_share",
                "fuel_switch_share",
                "mode_shift_share",
                "transport_shift_share",
                "rail_shift_share",
                "modal_shift_share",
                "transport_mode_shift_share",
            ],
            fuzzy_suffixes=[
                "replacement_share",
                "replacement_ratio",
                "switch_share",
                "shift_share",
                "mode_share",
                "modal_shift_share",
                "utilization_rate",
            ],
            value_kind="share",
        )
        if mode == "fuel_switch":
            params["replacement_ratios"] = params["replacement_ratios"] or _assumption_values(
                assumptions,
                "energy_replacement_share",
                fallback_names=["fuel_replacement_share", "fuel_switch_share"],
                fuzzy_suffixes=["replacement_share", "switch_share"],
                value_kind="share",
            )
        if mode == "transport_switch":
            params["replacement_ratios"] = params["replacement_ratios"] or _assumption_values(
                assumptions,
                "mode_shift_share",
                fallback_names=["transport_shift_share", "rail_shift_share", "modal_shift_share"],
                fuzzy_suffixes=["shift_share", "mode_share", "modal_shift_share"],
                value_kind="share",
            )
        params["relative_impact_reduction_percents"] = _assumption_values(
            assumptions,
            "relative_impact_reduction_percent",
            fallback_names=[
                "impact_reduction_percent",
                "substitute_reduction_percent",
                "replacement_reduction_percent",
                "relative_ghg_reduction_percent",
                "ghg_reduction_percent",
            ],
            fuzzy_suffixes=[
                "impact_reduction_percent",
                "intensity_reduction_percent",
                "ghg_reduction_percent",
                "emission_reduction_percent",
                "carbon_reduction_percent",
            ],
            value_kind="percent",
        )
        params["substitute_intensity_ratios"] = _assumption_values(
            assumptions,
            "substitute_intensity_ratio",
            fallback_names=[
                "relative_intensity_ratio",
                "replacement_intensity_ratio",
                "substitute_unit_impact_ratio",
                "relative_unit_impact_ratio",
            ],
            fuzzy_suffixes=[
                "intensity_ratio",
                "unit_impact_ratio",
                "emission_factor_ratio",
                "carbon_intensity_ratio",
            ],
            value_kind="share",
        )
        params["substitute_absolute_intensities"] = _absolute_substitute_intensity_values(assumptions)
    elif mode == "database_replacement":
        params["replacement_ratios"] = _assumption_values(
            assumptions,
            "replacement_ratio",
            fallback_names=["energy_replacement_share", "procurement_share", "supply_share"],
            fuzzy_suffixes=["replacement_share", "replacement_ratio", "switch_share", "procurement_share", "supply_share"],
            value_kind="share",
        )
        params["replacement_ratio"] = params["replacement_ratios"][0] if params["replacement_ratios"] else 1.0
        params["relative_impact_reduction_percents"] = _assumption_values(
            assumptions,
            "relative_impact_reduction_percent",
            fallback_names=[
                "impact_reduction_percent",
                "substitute_reduction_percent",
                "replacement_reduction_percent",
                "relative_ghg_reduction_percent",
                "ghg_reduction_percent",
            ],
            fuzzy_suffixes=[
                "impact_reduction_percent",
                "intensity_reduction_percent",
                "ghg_reduction_percent",
                "emission_reduction_percent",
                "carbon_reduction_percent",
            ],
            value_kind="percent",
        )
        params["substitute_intensity_ratios"] = _assumption_values(
            assumptions,
            "substitute_intensity_ratio",
            fallback_names=[
                "relative_intensity_ratio",
                "replacement_intensity_ratio",
                "substitute_unit_impact_ratio",
                "relative_unit_impact_ratio",
            ],
            fuzzy_suffixes=[
                "intensity_ratio",
                "unit_impact_ratio",
                "emission_factor_ratio",
                "carbon_intensity_ratio",
            ],
            value_kind="share",
        )
        params["substitute_absolute_intensities"] = _absolute_substitute_intensity_values(assumptions)
    elif mode == "not_computable":
        params["replacement_ratios"] = _assumption_values(
            assumptions,
            "replacement_ratio",
            fallback_names=[
                "energy_replacement_share",
                "fuel_replacement_share",
                "fuel_switch_share",
                "mode_shift_share",
                "transport_shift_share",
                "rail_shift_share",
                "modal_shift_share",
                "transport_mode_shift_share",
            ],
            fuzzy_suffixes=[
                "replacement_share",
                "replacement_ratio",
                "switch_share",
                "shift_share",
                "mode_share",
                "modal_shift_share",
            ],
            value_kind="share",
        )
        params["relative_impact_reduction_percents"] = _assumption_values(
            assumptions,
            "relative_impact_reduction_percent",
            fallback_names=[
                "impact_reduction_percent",
                "substitute_reduction_percent",
                "replacement_reduction_percent",
                "relative_ghg_reduction_percent",
                "ghg_reduction_percent",
            ],
            fuzzy_suffixes=[
                "impact_reduction_percent",
                "intensity_reduction_percent",
                "ghg_reduction_percent",
                "emission_reduction_percent",
                "carbon_reduction_percent",
            ],
            value_kind="percent",
        )
        params["substitute_intensity_ratios"] = _assumption_values(
            assumptions,
            "substitute_intensity_ratio",
            fallback_names=[
                "relative_intensity_ratio",
                "replacement_intensity_ratio",
                "substitute_unit_impact_ratio",
                "relative_unit_impact_ratio",
            ],
            fuzzy_suffixes=[
                "intensity_ratio",
                "unit_impact_ratio",
                "emission_factor_ratio",
                "carbon_intensity_ratio",
            ],
            value_kind="share",
        )
        params["substitute_absolute_intensities"] = _absolute_substitute_intensity_values(assumptions)
    elif mode == "external_factor":
        params["external_reduction_percents"] = _assumption_values(
            assumptions,
            "external_reduction_percent",
            fallback_names=[
                "reduction_percent",
                "capture_efficiency_percent",
                "direct_capture_efficiency_percent",
                "abatement_efficiency_percent",
                "capture_rate_percent",
                "relative_impact_reduction_percent",
                "impact_reduction_percent",
                "emission_reduction_percent",
                "ghg_reduction_percent",
            ],
            fuzzy_suffixes=[
                "reduction_percent",
                "impact_reduction_percent",
                "emission_reduction_percent",
                "capture_efficiency_percent",
                "direct_capture_efficiency_percent",
                "abatement_efficiency_percent",
                "capture_rate_percent",
            ],
            value_kind="percent",
        )
        params["replacement_ratios"] = _assumption_values(
            assumptions,
            "replacement_ratio",
            fallback_names=["energy_replacement_share", "mode_shift_share"],
            fuzzy_suffixes=["replacement_share", "replacement_ratio", "shift_share", "switch_share"],
            value_kind="share",
        )
        params["substitute_intensity_ratios"] = _assumption_values(
            assumptions,
            "substitute_intensity_ratio",
            fallback_names=[
                "relative_intensity_ratio",
                "replacement_intensity_ratio",
                "substitute_unit_impact_ratio",
                "relative_unit_impact_ratio",
            ],
            fuzzy_suffixes=[
                "intensity_ratio",
                "unit_impact_ratio",
                "emission_factor_ratio",
                "carbon_intensity_ratio",
            ],
            value_kind="share",
        )
        params["substitute_absolute_intensities"] = _absolute_substitute_intensity_values(assumptions)
        params["relative_impact_reduction_percents"] = _assumption_values(
            assumptions,
            "relative_impact_reduction_percent",
            fallback_names=[
                "impact_reduction_percent",
                "substitute_reduction_percent",
                "replacement_reduction_percent",
                "relative_ghg_reduction_percent",
                "ghg_reduction_percent",
            ],
            fuzzy_suffixes=[
                "impact_reduction_percent",
                "intensity_reduction_percent",
                "ghg_reduction_percent",
                "emission_reduction_percent",
                "carbon_reduction_percent",
            ],
            value_kind="percent",
        )
    if affected:
        params["baseline_flows"] = [
            {
                "record_id": rid,
                "flow_name": records_by_id[rid].get("flow_name"),
                "amount": records_by_id[rid].get("amount"),
                "converted_amount": records_by_id[rid].get("converted_amount"),
                "unit": records_by_id[rid].get("unit"),
                "provider_name": records_by_id[rid].get("provider_name"),
                "reference_product": records_by_id[rid].get("reference_product"),
                "impact": records_by_id[rid].get("impact"),
            }
            for rid in affected
        ]
    if mode == "ratio_replacement" and _has_direct_burden_displacement_claim(scenario):
        params["direct_burden_displacement_factor"] = 1.0
        params["direct_burden_displacement_basis"] = "methodology_claimed_cutoff_or_zero_virgin_burden"
    return params


def _filter_amount_reduction_percents(
    values: list[float],
    *,
    scenario: dict[str, Any],
    assumptions: list[dict[str, Any]],
) -> list[float]:
    return [
        value
        for value in values
        if not _amount_reduction_value_looks_like_performance_level(value, scenario=scenario, assumptions=assumptions)
    ]


def _filter_amount_reduction_intervals(
    intervals: dict[str, dict[str, Any]],
    *,
    scenario: dict[str, Any],
    assumptions: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    if not isinstance(intervals, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for interval, bundle in intervals.items():
        if not isinstance(bundle, dict):
            continue
        name = str(bundle.get("parameter_name") or "").lower()
        if name not in {"reduction_percent", "emission_reduction_percent", "consumption_reduction_percent"} and not name.endswith("reduction_percent"):
            out[interval] = bundle
            continue
        try:
            value = float(bundle.get("value"))
        except Exception:
            out[interval] = bundle
            continue
        if not _amount_reduction_value_looks_like_performance_level(value, scenario=scenario, assumptions=assumptions):
            out[interval] = bundle
    return out


def _amount_reduction_value_looks_like_performance_level(
    value: float,
    *,
    scenario: dict[str, Any],
    assumptions: list[dict[str, Any]],
) -> bool:
    try:
        numeric = float(value)
    except Exception:
        return False
    if numeric < 80:
        return False
    text = _blob(
        scenario.get("scenario_id"),
        scenario.get("name"),
        scenario.get("description"),
        scenario.get("mechanism"),
        scenario.get("target_material"),
        scenario.get("selection_rationale"),
        scenario.get("technical_feasibility_rationale"),
        scenario.get("parameter_basis"),
        scenario.get("opportunity_review_rationale"),
        " ".join(_assumption_text(a) for a in assumptions if isinstance(a, dict)),
    ).lower()
    if not any(term in text for term in ["yield", "efficiency", "conversion", "purity", "grade", "performance level"]):
        return False
    if _has_explicit_high_amount_reduction_claim(text):
        return False
    performance_level_patterns = [
        r"\d+(?:\.\d+)?\s*(?:-|to|–|—)\s*\d+(?:\.\d+)?\s*%\s*(?:yield|efficiency|conversion|purity|grade)",
        r"(?:yield|efficiency|conversion|purity|grade)[^.;:]{0,80}\d+(?:\.\d+)?\s*(?:-|to|–|—)\s*\d+(?:\.\d+)?\s*%",
        r"(?:yield|efficiency|conversion|purity|grade)\s+(?:level|range|is|are|was|reaches|reached|can reach|already|currently|typical|typically|modern|reported|at|of|around|about|approximately)[^.;:]{0,80}\d+(?:\.\d+)?\s*%",
        r"\d+(?:\.\d+)?\s*%\s*(?:yield|efficiency|conversion|purity|grade)(?!\s+improv)",
    ]
    if any(re.search(pattern, text) for pattern in performance_level_patterns):
        return True
    if "marginal yield improvement" in text or "marginal yield improvements" in text:
        return True
    return False


def _assumption_text(assumption: dict[str, Any]) -> str:
    return _blob(
        assumption.get("name"),
        assumption.get("values"),
        assumption.get("parameter_value"),
        assumption.get("parameter_set"),
        assumption.get("unit"),
        assumption.get("source_basis"),
        assumption.get("source_claim"),
        assumption.get("uncertainty_note"),
    )


def _has_explicit_high_amount_reduction_claim(text: str) -> bool:
    high_value = r"(?:8\d|9\d|100)(?:\.\d+)?\s*%"
    return bool(
        re.search(r"(?:reduc(?:e|ed|tion|ing)|decreas(?:e|ed|ing)|savings?|saved|cut|lower(?:ed)?|less|avoid(?:ed)?)[^.;:]{0,80}" + high_value, text)
        or re.search(high_value + r"[^.;:]{0,50}(?:reduc(?:e|ed|tion|ing)|decreas(?:e|ed|ing)|savings?|saved|cut|lower(?:ed)?|less|avoid(?:ed)?)", text)
    )


def _parameter_intervals(scenario: dict[str, Any], assumptions: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    scenario_set = scenario.get("parameter_set") if isinstance(scenario.get("parameter_set"), dict) else {}
    intervals: dict[str, dict[str, Any]] = {}
    for interval in ["conservative", "central", "ambitious"]:
        value = scenario_set.get(interval) if isinstance(scenario_set, dict) else None
        normalized = _normalize_interval_parameter(value)
        if normalized:
            intervals[interval] = _merge_interval_payload(intervals.get(interval), normalized)
    for assumption in assumptions:
        if not isinstance(assumption, dict):
            continue
        aset = assumption.get("parameter_set") if isinstance(assumption.get("parameter_set"), dict) else {}
        added_from_parameter_set = False
        for interval in ["conservative", "central", "ambitious"]:
            normalized = _normalize_interval_parameter(aset.get(interval), assumption=assumption)
            if normalized:
                intervals[interval] = _merge_interval_payload(intervals.get(interval), normalized)
                added_from_parameter_set = True
        if not added_from_parameter_set:
            values = _coerce_values(assumption.get("values"))
            values = _ordered_values_for_intervals(assumption, values)
            if len(values) >= 3:
                for interval, value in zip(["conservative", "central", "ambitious"], values[:3]):
                    normalized = _interval_payload(value, assumption)
                    intervals[interval] = _merge_interval_payload(intervals.get(interval), normalized)
            elif len(values) == 1:
                normalized = _interval_payload(values[0], assumption)
                intervals["central"] = _merge_interval_payload(intervals.get("central"), normalized)
    return intervals


def _ordered_values_for_intervals(assumption: dict[str, Any], values: list[float]) -> list[float]:
    if len(values) < 2:
        return values
    name = str(assumption.get("name") or "").lower()
    lower_is_better = any(
        token in name
        for token in [
            "substitute_intensity_ratio",
            "relative_intensity_ratio",
            "replacement_intensity_ratio",
            "substitute_unit_impact_ratio",
            "relative_unit_impact_ratio",
            "emission_factor_ratio",
            "carbon_intensity_ratio",
        ]
    )
    higher_is_better = any(
        token in name
        for token in [
            "reduction_percent",
            "capture_efficiency_percent",
            "capture_rate_percent",
            "abatement_efficiency_percent",
            "replacement_ratio",
            "replacement_share",
            "energy_replacement_share",
            "mode_shift_share",
            "transport_shift_share",
            "external_reduction_percent",
            "relative_impact_reduction_percent",
            "impact_reduction_percent",
            "ghg_reduction_percent",
        ]
    ) or _is_percent_reduction_parameter_name(name)
    if lower_is_better:
        return sorted(values, reverse=True)
    if higher_is_better:
        return sorted(values, key=lambda value: abs(float(value)))
    return values


def _merge_interval_payload(existing: dict[str, Any] | None, payload: dict[str, Any]) -> dict[str, Any]:
    if not payload:
        return existing or {}
    merged = dict(existing or {})
    name = str(payload.get("parameter_name") or "").strip() or "parameter"
    params = dict(merged.get("parameters") or {})
    params[name] = payload
    merged["parameters"] = params
    if "parameter_name" not in merged or str(merged.get("parameter_name") or "") in {"", "parameter"}:
        merged.update({k: v for k, v in payload.items() if k != "parameters"})
    if name in {"replacement_ratio", "energy_replacement_share", "mode_shift_share", "reduction_percent", "external_reduction_percent"} or _is_percent_reduction_parameter_name(name):
        merged.update({k: v for k, v in payload.items() if k != "parameters"})
    source_claims = [str(x) for x in [merged.get("source_claim"), payload.get("source_claim")] if x]
    source_bases = [str(x) for x in [merged.get("source_basis"), payload.get("source_basis")] if x]
    notes = [str(x) for x in [merged.get("uncertainty_note"), payload.get("uncertainty_note")] if x]
    if source_claims:
        merged["source_claim"] = "; ".join(dict.fromkeys(source_claims))
        merged["source_verification"] = "not_performed"
    if source_bases:
        merged["source_basis"] = "; ".join(dict.fromkeys(source_bases))
    if notes:
        merged["uncertainty_note"] = "; ".join(dict.fromkeys(notes))
    merged["human_review_required"] = True
    return merged


def _normalize_interval_parameter(value: Any, assumption: dict[str, Any] | None = None) -> dict[str, Any]:
    if isinstance(value, dict):
        raw = value.get("value")
        if raw is None:
            raw = value.get("parameter_value")
        try:
            numeric = float(raw)
        except Exception:
            return {}
        name = value.get("parameter_name") or (assumption or {}).get("name") or ""
        unit = value.get("unit") or (assumption or {}).get("unit") or ""
        numeric = _normalize_parameter_value(numeric, unit, name=name, value_kind=_value_kind_for_name(name))
        if numeric is None:
            return {}
        numeric, converted = _maybe_convert_residual_share_parameter(numeric, name=name, assumption=assumption or {}, value_payload=value)
        uncertainty_note = value.get("uncertainty_note") or (assumption or {}).get("uncertainty_note") or ""
        if converted:
            uncertainty_note = "; ".join(
                x for x in [str(uncertainty_note).strip(), "Converted from residual/input factor to changed/replaced share."]
                if x
            )
        return {
            "parameter_name": name,
            "value": numeric,
            "unit": _canonical_unit(unit, name),
            "source_basis": value.get("source_basis") or (assumption or {}).get("source_basis") or "",
            "source_claim": value.get("source_claim") or (assumption or {}).get("source_claim") or "",
            "source_verification": "not_performed" if (value.get("source_claim") or (assumption or {}).get("source_claim")) else "",
            "human_review_required": True,
            "uncertainty_note": uncertainty_note,
        }
    try:
        return _interval_payload(float(value), assumption or {})
    except Exception:
        return {}


def _interval_payload(value: float, assumption: dict[str, Any]) -> dict[str, Any]:
    name = assumption.get("name") or ""
    unit = assumption.get("unit") or ""
    normalized = _normalize_parameter_value(value, unit, name=name, value_kind=_value_kind_for_name(name))
    if normalized is None:
        return {}
    normalized, converted = _maybe_convert_residual_share_parameter(normalized, name=name, assumption=assumption)
    uncertainty_note = assumption.get("uncertainty_note") or ""
    if converted:
        uncertainty_note = "; ".join(
            x for x in [str(uncertainty_note).strip(), "Converted from residual/input factor to changed/replaced share."]
            if x
        )
    return {
        "parameter_name": name,
        "value": normalized,
        "unit": _canonical_unit(unit, name),
        "source_basis": assumption.get("source_basis") or assumption.get("source_type") or "",
        "source_claim": assumption.get("source_claim") or assumption.get("citation_or_url") or assumption.get("source") or "",
        "source_verification": "not_performed" if (
            assumption.get("source_claim") or assumption.get("citation_or_url") or assumption.get("source")
        ) else "",
        "human_review_required": True,
        "uncertainty_note": uncertainty_note,
    }


def _value_kind_for_name(name: Any) -> str:
    text = str(name or "").lower()
    if text in {
        "replacement_ratio",
        "energy_replacement_share",
        "fuel_replacement_share",
        "fuel_switch_share",
        "mode_shift_share",
        "transport_shift_share",
        "rail_shift_share",
        "modal_shift_share",
        "transport_mode_shift_share",
        "procurement_share",
        "supply_share",
    } or any(
        text.endswith(suffix)
        for suffix in [
            "replacement_share",
            "replacement_ratio",
            "switch_share",
            "shift_share",
            "mode_share",
            "modal_shift_share",
            "procurement_share",
            "supply_share",
            "utilization_rate",
        ]
    ):
        return "share"
    if (
        text in {"reduction_percent", "external_reduction_percent"}
        or text.endswith("reduction_percent")
        or _is_percent_reduction_parameter_name(text)
    ):
        return "percent"
    return "raw"


def _normalize_parameter_value(value: float, unit: Any, *, name: Any, value_kind: str) -> float | None:
    unit_text = str(unit or "").lower()
    kind = value_kind if value_kind != "raw" else _value_kind_for_name(name)
    normalized = float(value)
    if kind == "share":
        if "percent" in unit_text or normalized > 1.0:
            normalized = normalized / 100.0
        if normalized < -10 or normalized > 1:
            return None
    elif kind == "percent":
        if ("fraction" in unit_text or "share" in unit_text) and 0 <= normalized <= 1:
            normalized = normalized * 100.0
        if normalized < 0 and _negative_percent_is_reduction_magnitude(name):
            normalized = abs(normalized)
        upper_bound = _percent_upper_bound_for_name(name)
        if normalized < 0 or normalized > upper_bound:
            return None
    return normalized


def _maybe_convert_residual_share_parameter(
    value: float,
    *,
    name: Any,
    assumption: dict[str, Any],
    value_payload: dict[str, Any] | None = None,
) -> tuple[float, bool]:
    name_text = str(name or "").lower()
    if not (name_text == "replacement_ratio" or name_text.endswith("replacement_ratio")):
        return value, False
    if not (0 <= float(value) <= 1):
        return value, False

    # A parameter named "replacement_ratio" means the changed/replaced share.
    # Do not infer the opposite merely because an uncertainty note mentions a
    # possible residual grid share. Residual conversion is only valid when the
    # parameter itself is explicitly expressed as a remaining/input factor.
    explicit_residual_name_markers = [
        "residual",
        "remaining",
        "retained",
        "unreplaced",
        "baseline_input_factor",
        "input_factor",
        "input_ratio",
    ]
    if not any(marker in name_text for marker in explicit_residual_name_markers):
        source_basis_text = _blob(
            (value_payload or {}).get("source_basis"),
            assumption.get("source_basis"),
            (value_payload or {}).get("uncertainty_note"),
            assumption.get("uncertainty_note"),
        )
        if not any(
            marker in source_basis_text
            for marker in [
                "residual/input factor",
                "residual input factor",
                "remaining input factor",
                "retained input factor",
                "baseline input factor",
                "input factor",
                "input ratio",
            ]
        ):
            return value, False

    text = _blob(
        name,
        assumption.get("name"),
        assumption.get("unit"),
        assumption.get("source_basis"),
        assumption.get("source_claim"),
        assumption.get("uncertainty_note"),
        assumption.get("values"),
        assumption.get("parameter_set"),
        (value_payload or {}).get("source_basis"),
        (value_payload or {}).get("source_claim"),
        (value_payload or {}).get("uncertainty_note"),
    )
    residual_markers = [
        "input factor",
        "input ratio",
        "residual",
        "remaining input",
        "remaining demand",
        "retained input",
        "retained demand",
        "of baseline",
        "demand reduction",
        "consumption reduction",
        "amount reduction",
    ]
    if not any(marker in text for marker in residual_markers):
        return value, False
    return max(0.0, min(1.0, 1.0 - float(value))), True


def _negative_percent_is_reduction_magnitude(name: Any) -> bool:
    text = str(name or "").lower()
    return _is_percent_reduction_parameter_name(text) or text in {
        "reduction_percent",
        "external_reduction_percent",
        "impact_reduction_percent",
        "relative_impact_reduction_percent",
        "relative_ghg_reduction_percent",
        "ghg_reduction_percent",
    }


def _percent_upper_bound_for_name(name: Any) -> float:
    text = str(name or "").lower()
    if _is_percent_reduction_parameter_name(text) or text in {
        "relative_impact_reduction_percent",
        "impact_reduction_percent",
        "substitute_reduction_percent",
        "replacement_reduction_percent",
        "relative_ghg_reduction_percent",
        "ghg_reduction_percent",
    } or any(
        text.endswith(suffix)
        for suffix in [
            "relative_impact_reduction_percent",
            "impact_reduction_percent",
            "substitute_reduction_percent",
            "replacement_reduction_percent",
            "relative_ghg_reduction_percent",
            "ghg_reduction_percent",
        ]
    ):
        return 200.0
    return 100.0


def _canonical_unit(unit: Any, name: Any) -> str:
    kind = _value_kind_for_name(name)
    if kind == "share":
        return "fraction"
    if kind == "percent":
        return "percent"
    return str(unit or "")


def _coerce_values(values: Any) -> list[float]:
    if not isinstance(values, list):
        return []
    out = []
    for value in values:
        try:
            out.append(float(value))
        except Exception:
            pass
    return out


def _assumption_values(
    assumptions: list[dict[str, Any]],
    name: str,
    *,
    fallback_names: list[str] | None = None,
    fuzzy_suffixes: list[str] | None = None,
    value_kind: str = "raw",
) -> list[float]:
    names = {str(item).lower() for item in {name, *(fallback_names or [])}}
    suffixes = tuple(str(item).lower() for item in (fuzzy_suffixes or []))
    for item in assumptions:
        if not isinstance(item, dict):
            continue
        item_name = str(item.get("name") or "").lower()
        if _parameter_name_matches(item_name, names, suffixes):
            out = []
            for value in _raw_assumption_numeric_values(item):
                try:
                    normalized = _normalize_parameter_value(
                        float(value),
                        item.get("unit"),
                        name=item.get("name"),
                        value_kind=value_kind,
                    )
                    if normalized is not None:
                        out.append(normalized)
                except Exception:
                    pass
            if out:
                return out
    return []


def _parameter_name_matches(item_name: str, names: set[str], suffixes: tuple[str, ...]) -> bool:
    if item_name in names or any(item_name.endswith(suffix) for suffix in suffixes):
        return True
    expects_reduction_percent = any(_is_percent_reduction_parameter_name(name) for name in names)
    expects_reduction_percent = expects_reduction_percent or any(
        _is_percent_reduction_parameter_name(suffix) for suffix in suffixes
    )
    return expects_reduction_percent and _is_percent_reduction_parameter_name(item_name)


def _is_percent_reduction_parameter_name(name: Any) -> bool:
    text = str(name or "").lower().strip()
    if not text:
        return False
    if text in {
        "reduction_percent",
        "external_reduction_percent",
        "impact_reduction_percent",
        "relative_impact_reduction_percent",
        "substitute_reduction_percent",
        "replacement_reduction_percent",
        "relative_ghg_reduction_percent",
        "ghg_reduction_percent",
        "emission_reduction_percent",
        "carbon_reduction_percent",
        "reduction_percentage",
        "external_reduction_percentage",
        "impact_reduction_percentage",
        "relative_impact_reduction_percentage",
        "ghg_reduction_percentage",
        "emission_reduction_percentage",
        "carbon_reduction_percentage",
        "capture_efficiency_percent",
        "direct_capture_efficiency_percent",
        "abatement_efficiency_percent",
        "capture_rate_percent",
    }:
        return True
    reduction_markers = [
        "reduction_percent",
        "reduction_percentage",
        "reduction_pct",
        "percent_reduction",
        "percentage_reduction",
    ]
    return any(marker in text for marker in reduction_markers)


def _raw_assumption_numeric_values(item: dict[str, Any]) -> list[float]:
    values = item.get("values")
    if isinstance(values, list) and values:
        return _coerce_values(values)
    if item.get("parameter_value") is not None:
        coerced = _coerce_values([item.get("parameter_value")])
        if coerced:
            return coerced
    parameter_set = item.get("parameter_set") if isinstance(item.get("parameter_set"), dict) else {}
    out = []
    for interval in ["conservative", "central", "ambitious"]:
        value = parameter_set.get(interval)
        if isinstance(value, dict):
            value = value.get("value") if value.get("value") is not None else value.get("parameter_value")
        out.extend(_coerce_values([value]))
    return out


def _parameter_audit(mode: str, scenario: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    assumptions = [a for a in scenario.get("assumptions") or [] if isinstance(a, dict)]
    parameterized_modes = {
        "amount_scaling": "reduction_percents",
        "ratio_replacement": "replacement_ratios",
        "fuel_switch": "replacement_ratios",
        "transport_switch": "replacement_ratios",
        "external_factor": "external_reduction_percents",
    }
    required_key = parameterized_modes.get(mode)
    missing = bool(required_key and not params.get(required_key))
    if mode == "external_factor" and missing:
        missing = not (
            params.get("replacement_ratios")
            and (
                params.get("relative_impact_reduction_percents")
                or params.get("substitute_intensity_ratios")
                or params.get("substitute_absolute_intensities")
            )
        )
    has_direct_burden_displacement = bool(params.get("direct_burden_displacement_factor"))
    if mode in {"ratio_replacement", "fuel_switch", "transport_switch"} and required_key:
        missing = missing or not (
            params.get("relative_impact_reduction_percents")
            or params.get("substitute_intensity_ratios")
            or params.get("substitute_absolute_intensities")
            or has_direct_burden_displacement
        )
    if mode == "database_replacement" and params.get("replacement_ratios"):
        if _has_missing_substitute_factor_claim(assumptions) and not (
            params.get("relative_impact_reduction_percents")
            or params.get("substitute_intensity_ratios")
            or params.get("substitute_absolute_intensities")
            or has_direct_burden_displacement
        ):
            missing = True
    missing_source = False
    source_types = []
    source_claims = []
    uncertainty_notes = []
    human_review = False
    for assumption in assumptions:
        source_basis_raw = str(assumption.get("source_basis") or assumption.get("source_type") or "").strip()
        source_basis, source_basis_claim = _normalize_parameter_source_basis(source_basis_raw)
        source_claim = str(
            assumption.get("source_claim")
            or assumption.get("citation_or_url")
            or assumption.get("source")
            or ""
        ).strip()
        if (
            source_basis == "assumption_only"
            and not _source_basis_declares_assumption(source_basis_raw)
            and _source_claim_has_specific_reference(source_claim)
        ):
            source_basis = "literature_parameter"
        if source_basis:
            source_types.append(source_basis)
        if source_claim:
            source_claims.append(source_claim)
        elif source_basis_claim:
            source_claims.append(source_basis_claim)
        uncertainty_note = str(assumption.get("uncertainty_note") or "").strip()
        if uncertainty_note:
            uncertainty_notes.append(uncertainty_note)
        if source_basis or source_claim:
            human_review = True
    if required_key:
        missing_source = not source_claims
        missing = missing or missing_source
    if mode == "database_replacement" and not params.get("replacement_ratios"):
        return {
            "missing_required_parameter": False,
            "parameter_source_type": "not_required",
            "parameter_source_claim": "",
            "parameter_verification_status": "not_applicable",
            "human_review_required": False,
            "uncertainty_note": "",
        }
    if mode == "database_replacement":
        return {
            "missing_required_parameter": False,
            "parameter_source_type": _summarize_parameter_source_types(source_types, mode=mode) if source_types else "database_replacement_share",
            "parameter_source_claim": "; ".join(source_claims),
            "parameter_verification_status": "not_performed" if source_claims or source_types else "not_applicable",
            "human_review_required": human_review,
            "uncertainty_note": "; ".join(uncertainty_notes),
        }
    return {
        "missing_required_parameter": missing,
        "parameter_source_type": _summarize_parameter_source_types(source_types, mode=mode),
        "parameter_source_claim": "; ".join(source_claims),
        "parameter_verification_status": "not_performed" if source_claims or source_types else ("missing" if required_key else "not_applicable"),
        "human_review_required": human_review or bool(required_key),
        "uncertainty_note": "; ".join(uncertainty_notes),
    }


def _summarize_parameter_source_types(source_types: list[str], *, mode: str) -> str:
    unique = list(dict.fromkeys(str(item).strip() for item in source_types if str(item).strip()))
    if not unique:
        return "missing" if mode in {
            "amount_scaling",
            "ratio_replacement",
            "fuel_switch",
            "transport_switch",
            "external_factor",
        } else "not_applicable"
    source_backed = [
        item
        for item in unique
        if item not in {"assumption_only", "expert_assumption", "missing", "not_required", "not_applicable"}
    ]
    if source_backed and any(item == "assumption_only" for item in unique):
        return "source_backed_with_assumed_adoption_share:" + "; ".join(source_backed)
    return "; ".join(unique)



def _parameter_source_claim_contains_placeholder(parameter_audit: dict[str, Any]) -> bool:
    claim = _normalize_semantic_text(str(parameter_audit.get("parameter_source_claim") or "")).lower()
    if not claim:
        return False
    placeholder_markers = [
        "(example)",
        "example doi",
        "doi example",
        "placeholder",
        "illustrative",
        "dummy doi",
        "not a real doi",
        "xxxx",
        "123456",
        "110234",
        "117012",
    ]
    return any(marker in claim for marker in placeholder_markers)


def _parameter_source_claim_explicitly_lacks_specific_source(parameter_audit: dict[str, Any]) -> bool:
    claim = _normalize_semantic_text(str(parameter_audit.get("parameter_source_claim") or "")).lower()
    if not claim:
        return False
    lacking_source_markers = [
        "no specific doi/url provided",
        "no specific doi or url provided",
        "no doi/url provided",
        "no doi or url provided",
        "no specific doi provided",
        "no specific url provided",
        "no external source provided",
        "no source provided",
        "source not provided",
        "citation not provided",
        "no citation provided",
        "not provided in payload",
    ]
    return any(marker in claim for marker in lacking_source_markers)


def _parameter_source_claim_is_unsupported_expert_assumption(parameter_audit: dict[str, Any], mode: str) -> bool:
    if mode == "database_replacement":
        return False
    claim = _normalize_semantic_text(str(parameter_audit.get("parameter_source_claim") or "")).lower()
    if not claim:
        return False
    unsupported_markers = [
        "industry expert assumption",
        "expert assumption",
        "expert judgement",
        "expert judgment",
        "engineering judgement",
        "engineering judgment",
    ]
    if not any(marker in claim for marker in unsupported_markers):
        return False
    source_markers = [
        "doi:",
        "https://",
        "http://",
        "journal",
        "report",
        "standard",
        "guideline",
        "dataset",
        "ecoinvent",
    ]
    return not any(marker in claim for marker in source_markers)


def _has_missing_substitute_factor_claim(assumptions: list[dict[str, Any]]) -> bool:
    factor_names = {
        "relative_impact_reduction_percent",
        "impact_reduction_percent",
        "substitute_reduction_percent",
        "replacement_reduction_percent",
        "relative_ghg_reduction_percent",
        "ghg_reduction_percent",
        "substitute_intensity_ratio",
        "relative_intensity_ratio",
        "replacement_intensity_ratio",
        "substitute_unit_impact_ratio",
        "relative_unit_impact_ratio",
        "substitute_absolute_intensity",
        "substitute_impact_factor",
        "substitute_emission_factor",
    }
    missing_markers = [
        "source missing",
        "required but not found",
        "cannot compute",
        "not found",
        "missing source",
        "no source",
        "n/a",
    ]
    for assumption in assumptions:
        if not isinstance(assumption, dict):
            continue
        name = str(assumption.get("name") or "").lower().strip()
        if name not in factor_names and not any(name.endswith(x) for x in factor_names):
            continue
        text = _blob(
            assumption.get("values"),
            assumption.get("parameter_value"),
            assumption.get("source_basis"),
            assumption.get("source_claim"),
            assumption.get("uncertainty_note"),
        )
        if any(marker in text for marker in missing_markers):
            return True
    return False


def _normalize_parameter_source_basis(raw: str) -> tuple[str, str]:
    text = str(raw or "").strip()
    if not text:
        return "", ""
    lowered = text.lower().strip()
    canonical = {
        "database_exact",
        "database_proxy",
        "literature_parameter",
        "literature",
        "literature_or_report",
        "report",
        "standard_or_epd",
        "supplier_data",
        "industry_practice",
        "expert_assumption",
        "assumption_only",
        "not_required",
        "not_applicable",
        "missing",
    }
    typo_aliases = {
        "literature_paramater": "literature_parameter",
        "literature parameter": "literature_parameter",
        "literature/report": "literature_parameter",
        "literature_or_report": "literature_parameter",
        "report": "literature_parameter",
        "standard_or_epd": "literature_parameter",
        "supplier_data": "literature_parameter",
        "industry_practice": "literature_parameter",
        "expert assumption": "assumption_only",
        "expert_assumption": "assumption_only",
        "assumption": "assumption_only",
    }
    if lowered in typo_aliases:
        return typo_aliases[lowered], ""
    if lowered in canonical:
        return "literature_parameter" if lowered in {"literature", "literature_or_report", "report", "standard_or_epd", "supplier_data", "industry_practice"} else lowered, ""
    if any(token in lowered for token in ["doi", "journal", "paper", "literature", "report", "study", "lca", "publication", "source", "url", "http"]):
        return "literature_parameter", text
    if any(token in lowered for token in ["iea", "ipcc", "ademe", "carb", "roadmap", "guideline", "projection", "operator", "et al", "sphera", "mckinsey", "greet"]):
        return "literature_parameter", text
    if any(token in lowered for token in ["supplier", "epd", "standard"]):
        return "literature_parameter", text
    if any(token in lowered for token in ["assumption", "assumed", "expert"]):
        return "assumption_only", text
    if any(token in lowered for token in ["database", "ecoinvent", "candidate"]):
        return "database_proxy", text
    return "assumption_only", text


def _source_basis_declares_assumption(raw: str) -> bool:
    lowered = str(raw or "").lower()
    return any(token in lowered for token in ["assumption", "assumed", "expert", "illustrative", "placeholder"])


def _absolute_substitute_intensity_values(assumptions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in assumptions:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").lower()
        if not _is_absolute_substitute_intensity_name(name):
            continue
        values = _raw_assumption_numeric_values(item)
        if not values:
            continue
        out.append({
            "name": item.get("name") or name,
            "values": values,
            "unit": item.get("unit") or "",
            "source_basis": item.get("source_basis") or item.get("source_type") or "",
            "source_claim": item.get("source_claim") or item.get("citation_or_url") or item.get("source") or "",
            "source_verification": "not_performed" if (item.get("source_claim") or item.get("citation_or_url") or item.get("source")) else "",
            "human_review_required": True,
            "uncertainty_note": item.get("uncertainty_note") or "",
        })
    return out


def _is_absolute_substitute_intensity_name(name: str) -> bool:
    text = str(name or "").lower()
    return (
        "substitute" in text
        or "replacement" in text
        or "alternative" in text
    ) and any(
        token in text
        for token in [
            "gwp",
            "carbon_intensity",
            "emission_factor",
            "impact_factor",
            "unit_impact",
            "intensity_kg_co2",
            "kg_co2e",
            "kg_co2_eq",
            "kgco2",
        ]
    )


def _system_normalization_notes(
    *,
    llm_mode: str,
    normalized_mode: str,
    scenario: dict[str, Any],
    params: dict[str, Any],
    status: str,
    reason: str,
) -> list[str]:
    notes: list[str] = []
    if llm_mode != normalized_mode:
        notes.append(f"calculation_mode_normalized_from_{llm_mode}_to_{normalized_mode}")
    if llm_mode == "not_computable" and normalized_mode != "not_computable":
        notes.append("llm_not_computable_treated_as_initial_claim_not_final_system_status")
    if params.get("substitute_absolute_intensities"):
        notes.append("source_claimed_absolute_substitute_intensity_available")
    if params.get("relative_impact_reduction_percents") or params.get("substitute_intensity_ratios"):
        notes.append("source_claimed_relative_factor_available")
    if params.get("reduction_percents"):
        notes.append("source_claimed_amount_reduction_available")
    if params.get("direct_burden_displacement_factor"):
        notes.append("methodology_claimed_direct_burden_displacement_available")
    if status == "not_computable":
        notes.append(f"system_not_computable_reason:{reason or 'unknown'}")
    return notes


def _has_direct_burden_displacement_claim(scenario: dict[str, Any]) -> bool:
    if _scenario_target_scope(scenario) != "product_composition":
        return False
    text = _normalize_semantic_text(_scenario_text(scenario))
    if not any(x in text for x in ["recycled", "recycling", "secondary", "scrap", "circularity", "closed-loop", "closed loop"]):
        return False
    if not any(x in text for x in ["cut-off", "cut off", "cutoff", "zero burden", "zero-burden", "no virgin", "virgin burden", "reduction equals replacement", "proportional to recycled content"]):
        return False
    if not str(scenario.get("allocation_assumption") or "").strip() and "allocation" not in text and "cut-off" not in text and "cutoff" not in text:
        return False
    if not str(scenario.get("functional_equivalence_claim") or "").strip() and "functional equivalence" not in text and "quality" not in text and "equivalent" not in text:
        return False
    return True


def _normalize_semantic_text(text: str) -> str:
    return (
        str(text or "")
        .replace("\u2010", "-")
        .replace("\u2011", "-")
        .replace("\u2012", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
        .replace("\u2080", "0")
        .replace("\u2081", "1")
        .replace("\u2082", "2")
        .replace("\u2083", "3")
        .replace("\u2084", "4")
        .replace("\u2085", "5")
        .replace("\u2086", "6")
        .replace("\u2087", "7")
        .replace("\u2088", "8")
        .replace("\u2089", "9")
    )


def _scenario_target_scope(scenario: dict[str, Any]) -> str:
    explicit = str(scenario.get("target_scope") or "").strip().lower()
    allowed = {
        "foreground_exchange",
        "intermediate_material",
        "product_composition",
        "production_route",
        "energy_system",
        "transport_service",
        "external_literature_factor",
        "system",
    }
    if explicit in allowed:
        return explicit
    mode = str(scenario.get("calculation_mode") or "").lower()
    text = _scenario_text(scenario)
    if any(x in text for x in ["product-level", "product level", "composition", "recycled content", "circularity", "closed-loop", "closed loop"]):
        return "product_composition"
    if any(x in text for x in ["route", "technology", "membrane", "chlor-alkali", "bio-based", "bio based", "production pathway"]):
        return "production_route"
    if any(x in text for x in ["electricity", "grid", "fuel", "heat", "natural gas", "biomethane", "hydrogen"]):
        return "energy_system"
    if any(x in text for x in ["transport", "freight", "tkm", "mode shift"]):
        return "transport_service"
    if mode == "external_factor":
        return "external_literature_factor"
    return "foreground_exchange"


def _derive_target_scope_records(
    scenario: dict[str, Any],
    *,
    records_by_id: dict[str, dict[str, Any]],
    opportunities_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    family_id = str(scenario.get("opportunity_family_id") or scenario.get("scenario_family_id") or "")
    opportunity = opportunities_by_id.get(family_id, {})
    linked = [str(x) for x in opportunity.get("linked_record_ids") or [] if str(x) in records_by_id]
    target_scope = _scenario_target_scope(scenario)
    mode = str(scenario.get("calculation_mode") or "")
    text = _scenario_text(scenario)
    target_text = _target_text(scenario)
    if linked:
        if target_scope == "energy_system" and _scenario_explicitly_targets_electricity(scenario):
            scoped = [rid for rid in linked if _record_is_foreground_electricity_demand(records_by_id[rid])]
            if scoped:
                return {"affected": scoped, "reason": f"derived_from_opportunity_space_electricity_scope:{family_id}"}
            return {"affected": [], "reason": f"no_electricity_scope_match_for_explicit_electricity_target:{family_id}"}
        if target_scope in {"product_composition", "production_route"}:
            scoped = [
                rid
                for rid in linked
                if (
                    _record_is_material_or_chemical(records_by_id[rid])
                    and _record_matches_product_material_scope(records_by_id[rid], text, target_text)
                )
                or (
                    target_scope == "production_route"
                    and _record_is_production_route_target(scenario, records_by_id[rid])
                )
            ]
            if scoped:
                reason = (
                    f"derived_from_opportunity_space_material_scope:{family_id}"
                    if set(scoped) != set(linked)
                    else f"derived_from_opportunity_space:{family_id}"
                )
                return {"affected": scoped, "reason": reason}
            return {"affected": [], "reason": f"no_product_material_scope_match:{family_id}"}
        return {"affected": linked, "reason": f"derived_from_opportunity_space:{family_id}"}

    records = list(records_by_id.values())
    if target_scope == "product_composition":
        selected = [
            str(r.get("record_id"))
            for r in records
            if _record_is_material_or_chemical(r) and _record_matches_product_material_scope(r, text, target_text)
        ]
        if selected:
            return {"affected": selected, "reason": "derived_product_composition_material_scope"}
        if _specific_product_material_target(text, target_text):
            return {"affected": [], "reason": "no_specific_product_material_scope_match"}
        selected = [str(r.get("record_id")) for r in records if _record_is_material_or_chemical(r)]
        return {"affected": selected, "reason": "derived_product_composition_all_material_hotspots"}

    if target_scope == "production_route":
        if any(x in text for x in ["sodium hydroxide", "naoh", "chlor-alkali", "membrane"]):
            selected = [str(r.get("record_id")) for r in records if _has_any(_record_text(r), ["sodium hydroxide", "naoh", "chlor-alkali"])]
            if selected:
                return {"affected": selected, "reason": "derived_production_route_specific_material"}
        selected = [
            str(r.get("record_id"))
            for r in records
            if _record_is_production_route_target(scenario, r)
        ]
        if selected:
            return {"affected": selected, "reason": "derived_production_route_material_scope"}

    if target_scope == "energy_system":
        if _scenario_explicitly_targets_electricity(scenario):
            selected = [str(r.get("record_id")) for r in records if _record_is_foreground_electricity_demand(r)]
            if selected:
                return {"affected": selected, "reason": "derived_energy_system_electricity_scope"}
            return {"affected": [], "reason": "no_electricity_scope_match_for_explicit_electricity_target"}
        if any(x in text for x in ["electricity", "grid", "power"]):
            selected = [str(r.get("record_id")) for r in records if _record_is_electricity(r)]
            if selected:
                return {"affected": selected, "reason": "derived_energy_system_electricity_scope"}
        selected = [str(r.get("record_id")) for r in records if _record_is_fuel_or_heat(r)]
        if selected:
            return {"affected": selected, "reason": "derived_energy_system_fuel_or_heat_scope"}

    if target_scope == "transport_service":
        selected = [str(r.get("record_id")) for r in records if _record_is_transport(r)]
        if selected:
            return {"affected": selected, "reason": "derived_transport_service_scope"}

    if target_scope == "external_literature_factor" or mode == "external_factor":
        selected = [
            str(r.get("record_id"))
            for r in records
            if _record_is_external_factor_target(scenario, r)
        ]
        if selected:
            return {"affected": selected, "reason": "derived_external_factor_compatible_scope"}

    return {"affected": [], "reason": "no_target_scope_records_derived"}


def _choose_affected_records(
    scenario: dict[str, Any],
    *,
    raw_affected: list[str],
    derived_affected: list[str],
    derived_reason: str,
    records_by_id: dict[str, dict[str, Any]],
) -> list[str]:
    target_scope = _scenario_target_scope(scenario)
    mode = str(scenario.get("calculation_mode") or "")
    if _product_composition_replacement_preserves_explicit_baseline_materials(
        scenario,
        target_scope=target_scope,
        mode=mode,
        raw_affected=raw_affected,
        records_by_id=records_by_id,
    ):
        return _product_composition_displaced_material_records(raw_affected, records_by_id)
    if target_scope in {"product_composition", "production_route"} and raw_affected:
        if (
            target_scope == "production_route"
            and mode == "external_factor"
            and _is_supplier_or_provider_upstream_factor(scenario)
        ):
            upstream_material_rows = [
                rid
                for rid in raw_affected
                if rid in records_by_id
                and _record_is_material_or_chemical(records_by_id[rid])
                and (
                    _record_matches_explicit_target_material(scenario, records_by_id[rid])
                    or _record_matches_product_material_scope(
                        records_by_id[rid], _scenario_text(scenario), _target_text(scenario)
                    )
                    or _scenario_mentions_record_material(scenario, records_by_id[rid])
                )
            ]
            if upstream_material_rows:
                return upstream_material_rows
        explicit_filtered = _filter_records_by_explicit_target_material(
            scenario,
            raw_affected,
            records_by_id,
        )
        if explicit_filtered:
            return explicit_filtered
        if target_scope == "production_route" and mode == "external_factor":
            material_raw = [
                rid
                for rid in raw_affected
                if rid in records_by_id
                and _record_is_material_or_chemical(records_by_id[rid])
                and (
                    _record_matches_explicit_target_material(scenario, records_by_id[rid])
                    or _record_matches_product_material_scope(
                        records_by_id[rid], _scenario_text(scenario), _target_text(scenario)
                    )
                    or _scenario_mentions_record_material(scenario, records_by_id[rid])
                )
            ]
            if material_raw:
                return material_raw
        if (
            target_scope == "production_route"
            and mode == "external_factor"
            and _is_supplier_or_provider_upstream_factor(scenario)
        ):
            material_raw = [
                rid
                for rid in raw_affected
                if rid in records_by_id and _record_is_material_or_chemical(records_by_id[rid])
            ]
            if material_raw:
                return material_raw
        if target_scope == "production_route" and not _has_specific_target_material(scenario):
            material_raw = [
                rid
                for rid in raw_affected
                if rid in records_by_id and _record_is_material_or_chemical(records_by_id[rid])
            ]
            if material_raw:
                return material_raw
        filtered_raw = [
            rid
            for rid in raw_affected
            if rid in records_by_id
            and (
                (
                    _record_is_material_or_chemical(records_by_id[rid])
                    and _record_matches_product_material_scope(records_by_id[rid], _scenario_text(scenario), _target_text(scenario))
                )
                or (
                    target_scope == "production_route"
                    and _record_is_production_route_target(scenario, records_by_id[rid])
                )
            )
        ]
        if filtered_raw:
            return filtered_raw
    if mode in {"fuel_switch", "transport_switch", "amount_scaling"} and raw_affected:
        compatible_raw = _scope_compatible_records(
            scenario,
            target_scope=target_scope,
            mode=mode,
            candidates=raw_affected,
            records_by_id=records_by_id,
        )
        if compatible_raw:
            return compatible_raw
        if _derived_from_physical_opportunity_space(derived_reason):
            compatible_derived = _scope_compatible_records(
                scenario,
                target_scope=target_scope,
                mode=mode,
                candidates=derived_affected,
                records_by_id=records_by_id,
            )
            if compatible_derived:
                return compatible_derived
    if raw_affected and _preserve_explicit_record_binding(
        scenario,
        target_scope=target_scope,
        mode=mode,
        raw_affected=raw_affected,
        records_by_id=records_by_id,
    ):
        return raw_affected
    if target_scope in {"product_composition", "production_route", "energy_system", "transport_service", "external_literature_factor"}:
        if (
            raw_affected
            and mode in {"fuel_switch", "transport_switch", "amount_scaling"}
            and not _derived_from_physical_opportunity_space(derived_reason)
            and not (target_scope == "energy_system" and _scenario_explicitly_targets_electricity(scenario))
        ):
            return raw_affected
        compatible_derived = _scope_compatible_records(
            scenario,
            target_scope=target_scope,
            mode=mode,
            candidates=derived_affected,
            records_by_id=records_by_id,
        )
        if compatible_derived:
            return compatible_derived
        compatible_raw = _scope_compatible_records(
            scenario,
            target_scope=target_scope,
            mode=mode,
            candidates=raw_affected,
            records_by_id=records_by_id,
        )
        if (
            target_scope in {"energy_system", "external_literature_factor"}
            and _scenario_explicitly_targets_electricity(scenario)
        ):
            return compatible_derived or compatible_raw
        return compatible_raw or derived_affected or raw_affected
    if not raw_affected:
        return derived_affected
    if target_scope == "foreground_exchange" and mode in {"ratio_replacement", "external_factor"}:
        raw_records = [records_by_id[rid] for rid in raw_affected if rid in records_by_id]
        if raw_records and not any(_record_is_material_or_chemical(r) for r in raw_records) and derived_affected:
            return derived_affected
    return raw_affected


def _derived_from_physical_opportunity_space(reason: str) -> bool:
    return reason.startswith("derived_from_opportunity_space")


def _filter_records_by_explicit_target_material(
    scenario: dict[str, Any],
    candidates: list[str],
    records_by_id: dict[str, dict[str, Any]],
) -> list[str]:
    if not _has_specific_target_material(scenario):
        return []
    out = []
    seen: set[str] = set()
    for rid in candidates:
        record = records_by_id.get(rid)
        if not record:
            continue
        if _record_is_material_or_chemical(record) and _record_matches_explicit_target_material(scenario, record):
            if rid not in seen:
                out.append(rid)
                seen.add(rid)
    return out


def _has_specific_target_material(scenario: dict[str, Any]) -> bool:
    target = _normalize_semantic_text(str(scenario.get("target_material") or "")).strip().lower()
    if not target:
        return False
    return bool(target) and target not in {
        "material",
        "materials",
        "chemical",
        "chemicals",
        "process chemical",
        "process chemicals",
        "feedstock",
        "triglyceride feedstock",
        "input",
        "inputs",
        "foreground input",
        "foreground inputs",
        "product",
        "process inputs",
    }


def _scope_compatible_records(
    scenario: dict[str, Any],
    *,
    target_scope: str,
    mode: str,
    candidates: list[str],
    records_by_id: dict[str, dict[str, Any]],
) -> list[str]:
    if target_scope == "energy_system" and mode == "external_factor":
        return _energy_system_external_factor_records(
            scenario,
            candidates,
            records_by_id,
            expand_pairs=False,
        )
    out = []
    seen: set[str] = set()
    for raw_rid in candidates:
        if raw_rid not in records_by_id:
            continue
        rid = raw_rid
        record = records_by_id[rid]
        if not _record_is_compatible_with_mode(mode, scenario, record):
            parent_id = _compatible_parent_record_for_generated_combustion(mode, scenario, rid, records_by_id)
            if not parent_id:
                continue
            rid = parent_id
            record = records_by_id[rid]
        if rid in seen:
            continue
        if (
            target_scope in {"energy_system", "external_literature_factor"}
            and _scenario_explicitly_targets_electricity(scenario)
            and not _record_is_foreground_electricity_demand(record)
        ):
            continue
        if target_scope == "transport_service" and not _record_is_transport(record):
            continue
        if target_scope == "energy_system" and not (_record_is_electricity(record) or _record_is_fuel_or_heat(record)):
            continue
        if target_scope in {"product_composition", "production_route"}:
            if target_scope == "production_route":
                if not _record_is_production_route_target(scenario, record):
                    continue
            else:
                if not _record_is_material_or_chemical(record):
                    continue
                if not _product_composition_replacement_uses_substitute_target(scenario) and not _record_matches_product_material_scope(
                    record,
                    _scenario_text(scenario),
                    _target_text(scenario),
                ):
                    continue
        if target_scope == "external_literature_factor" and not _record_is_external_factor_target(scenario, record):
            continue
        out.append(rid)
        seen.add(rid)
    return out


def _compatible_parent_record_for_generated_combustion(
    mode: str,
    scenario: dict[str, Any],
    record_id: str,
    records_by_id: dict[str, dict[str, Any]],
) -> str:
    if mode != "fuel_switch":
        return ""
    parent_id = _combustion_parent_record_id(record_id, records_by_id)
    if not parent_id:
        return ""
    parent = records_by_id.get(parent_id)
    if not parent or not _record_is_compatible_with_mode(mode, scenario, parent):
        return ""
    return parent_id


def _preserve_explicit_record_binding(
    scenario: dict[str, Any],
    *,
    target_scope: str,
    mode: str,
    raw_affected: list[str],
    records_by_id: dict[str, dict[str, Any]],
) -> bool:
    if target_scope == "product_composition":
        return False
    if target_scope in {"energy_system", "transport_service", "external_literature_factor"}:
        return bool(_scope_compatible_records(
            scenario,
            target_scope=target_scope,
            mode=mode,
            candidates=raw_affected,
            records_by_id=records_by_id,
        ))
    if target_scope == "production_route":
        raw_records = [records_by_id[rid] for rid in raw_affected if rid in records_by_id]
        return bool(raw_records) and all(_record_is_production_route_target(scenario, record) for record in raw_records)
    if mode == "database_replacement":
        return True
    return False


def _product_composition_replacement_preserves_explicit_baseline_materials(
    scenario: dict[str, Any],
    *,
    target_scope: str,
    mode: str,
    raw_affected: list[str],
    records_by_id: dict[str, dict[str, Any]],
) -> bool:
    if target_scope != "product_composition" or mode != "ratio_replacement":
        return False
    if not raw_affected or not _product_composition_replacement_uses_substitute_target(scenario):
        return False
    return bool(_product_composition_displaced_material_records(raw_affected, records_by_id))


def _product_composition_displaced_material_records(
    raw_affected: list[str],
    records_by_id: dict[str, dict[str, Any]],
) -> list[str]:
    material_ids = [
        rid
        for rid in raw_affected
        if rid in records_by_id and _record_is_material_or_chemical(records_by_id[rid])
    ]
    if len(material_ids) <= 1:
        return material_ids
    substitute_markers = [
        "recycled",
        "recycling",
        "secondary",
        "scrap",
        "reclaimed",
        "recovered",
        "deinked",
        "deinking",
        "waste paper",
        "waste plastic",
        "rap",
        "reclaimed asphalt pavement",
        "recycled asphalt pavement",
    ]
    baseline_ids = [
        rid for rid in material_ids
        if not _has_any(_record_text(records_by_id[rid]), substitute_markers)
    ]
    return baseline_ids or material_ids


def _product_composition_replacement_uses_substitute_target(scenario: dict[str, Any]) -> bool:
    text = _normalize_semantic_text(
        _blob(
            scenario.get("target_material"),
            scenario.get("name"),
            scenario.get("description"),
            scenario.get("mechanism"),
            scenario.get("scenario_family_id"),
            scenario.get("opportunity_family_id"),
        )
    ).lower()
    substitute_markers = [
        "reclaimed asphalt pavement",
        "rap",
        "recycled",
        "secondary",
        "scrap",
        "bio-based",
        "bio based",
        "bio_binder",
        "substitute",
        "substitution",
        "replacement",
    ]
    displacement_markers = [
        "replace",
        "replaces",
        "replacement",
        "displace",
        "displaces",
        "displacement",
        "substitute",
        "substitution",
    ]
    return any(marker in text for marker in substitute_markers) and any(marker in text for marker in displacement_markers)


def _target_scope_reason(
    *,
    raw_affected: list[str],
    derived_scope: dict[str, Any],
    chosen_affected: list[str],
) -> str:
    raw = set(raw_affected)
    chosen = set(chosen_affected)
    derived = set(derived_scope.get("affected") or [])
    derived_reason = str(derived_scope.get("reason") or "")
    if raw and chosen and chosen.issubset(raw) and chosen != raw:
        return "explicit_affected_record_ids_filtered_to_product_material_scope"
    if raw and chosen == raw:
        return "explicit_affected_record_ids_preserved"
    if raw and chosen and chosen.issubset(raw) and chosen != derived:
        return "explicit_affected_record_ids_preserved_then_filtered"
    if raw and derived and chosen == derived and chosen != raw:
        return f"explicit_affected_record_ids_replaced_by_physical_target_scope:{derived_reason}"
    return derived_reason


def _target_text(scenario: dict[str, Any]) -> str:
    return _blob(
        scenario.get("target_product"),
        scenario.get("target_material"),
        scenario.get("opportunity_family_id"),
        scenario.get("scenario_family_id"),
    )


def _normalized_calculation_mode(
    mode: str,
    scenario: dict[str, Any],
    affected: list[str],
    records_by_id: dict[str, dict[str, Any]],
) -> str:
    normalized = str(mode or "not_computable")
    if normalized == "not_computable":
        inferred = _infer_mode_from_parameter_package(scenario)
        if inferred != "not_computable":
            normalized = inferred
    if normalized == "fuel_switch" and _is_low_carbon_electricity_supply_scenario(scenario):
        affected_records = [records_by_id[rid] for rid in affected if rid in records_by_id]
        if affected_records and all(_record_is_electricity(record) for record in affected_records):
            return "database_replacement"
    if normalized == "database_replacement" and _is_cross_carrier_fuel_substitution(scenario, affected, records_by_id):
        return "fuel_switch"
    return normalized


def _is_cross_carrier_fuel_substitution(
    scenario: dict[str, Any],
    affected: list[str],
    records_by_id: dict[str, dict[str, Any]],
) -> bool:
    target = _blob(
        scenario.get("target_material"),
        scenario.get("target_scope"),
        scenario.get("opportunity_family_id"),
        scenario.get("scenario_family_id"),
        scenario.get("name"),
        scenario.get("description"),
    )
    if _is_low_carbon_electricity_supply_scenario(scenario):
        affected_records = [records_by_id[rid] for rid in affected if rid in records_by_id]
        if affected_records and all(_record_is_electricity(record) for record in affected_records):
            return False
    substitute_tokens = [
        "hydrogen",
        "green h2",
        "green hydrogen",
        "biomethane",
        "biogas",
        "biofuel",
        "renewable gas",
        "rng",
        "wood chips",
        "biomass",
    ]
    if not _has_any(target, substitute_tokens):
        return False
    affected_records = [records_by_id[rid] for rid in affected if rid in records_by_id]
    return bool(affected_records) and any(_record_is_fuel_or_heat(record) for record in affected_records)


def _infer_mode_from_parameter_package(scenario: dict[str, Any]) -> str:
    assumptions = scenario.get("assumptions") if isinstance(scenario.get("assumptions"), list) else []
    names = {
        str(item.get("name") or "").lower()
        for item in assumptions
        if isinstance(item, dict)
    }
    if not names:
        return "not_computable"
    has_replacement = any(
        name == "replacement_ratio"
        or name.endswith("replacement_ratio")
        or name.endswith("replacement_share")
        or name in {"energy_replacement_share", "mode_shift_share", "transport_shift_share", "fuel_replacement_share", "fuel_switch_share"}
        for name in names
    )
    has_factor = any(
        name in {
            "relative_impact_reduction_percent",
            "impact_reduction_percent",
            "substitute_reduction_percent",
            "replacement_reduction_percent",
            "relative_ghg_reduction_percent",
            "ghg_reduction_percent",
            "substitute_intensity_ratio",
            "relative_intensity_ratio",
            "replacement_intensity_ratio",
            "substitute_unit_impact_ratio",
            "relative_unit_impact_ratio",
        }
        or name.endswith("impact_reduction_percent")
        or name.endswith("intensity_reduction_percent")
        or name.endswith("intensity_ratio")
        or name.endswith("unit_impact_ratio")
        or _is_absolute_substitute_intensity_name(name)
        for name in names
    )
    has_external = any(
        name == "external_reduction_percent"
        or name.endswith("external_reduction_percent")
        or name in {
            "capture_efficiency_percent",
            "direct_capture_efficiency_percent",
            "abatement_efficiency_percent",
            "capture_rate_percent",
        }
        for name in names
    )
    has_amount = any(
        name == "reduction_percent"
        or name.endswith("reduction_percent")
        or name in {"consumption_reduction_percent", "emission_reduction_percent"}
        for name in names
    )
    text = _scenario_text(scenario)
    if has_replacement and has_factor:
        if _has_any(text, ["transport", "freight", "lorry", "rail", "ship", "tkm", "mode shift"]):
            return "transport_switch"
        if _has_any(text, ["fuel", "natural gas", "biomethane", "biogas", "hydrogen", "heat", "steam", "coal"]):
            return "fuel_switch"
        return "ratio_replacement"
    if has_external:
        return "external_factor"
    if has_amount:
        if _has_any(text, ["direct emission", "process emission", "capture", "abatement"]):
            return "external_factor"
        return "amount_scaling"
    return "not_computable"


def _is_low_carbon_electricity_supply_scenario(scenario: dict[str, Any]) -> bool:
    text = _blob(
        _scenario_text(scenario),
        " ".join(str(x) for x in scenario.get("database_search_terms") or []),
        scenario.get("opportunity_family_id"),
        scenario.get("scenario_family_id"),
    )
    if _has_any(text, ["not a power", "not power", "not a grid", "not grid", "not a power grid"]):
        return False
    if not any(x in text for x in ["electricity", "grid", "power"]):
        return False
    if any(x in text for x in ["electric boiler", "electrification", "power-to-heat", "power to heat"]):
        return False
    return any(
        x in text
        for x in [
            "low-carbon electricity",
            "low carbon electricity",
            "renewable electricity",
            "green electricity",
            "wind electricity",
            "solar electricity",
            "photovoltaic electricity",
            "hydro electricity",
            "grid decarbon",
        ]
    )


def _specific_product_material_target(text: str, target_text: str) -> bool:
    combined = f"{text} {target_text}"
    return _has_any(combined, [
        "retention aid",
        "additive",
        "sizing agent",
        "filler",
        "process chemical",
        "chemical dosage",
        "starch",
        "polyacrylamide",
        "recycled content",
        "deinked",
        "secondary",
        "scrap",
        "bio-based",
        "bio based",
    ])


def _record_matches_explicit_target_material(scenario: dict[str, Any], record: dict[str, Any]) -> bool:
    target = _normalize_semantic_text(str(scenario.get("target_material") or "")).strip().lower()
    if not target or target in {
        "material",
        "materials",
        "chemical",
        "chemicals",
        "process chemical",
        "feedstock",
        "triglyceride feedstock",
        "input",
        "foreground input",
        "product",
    }:
        return False
    record_text = _normalize_semantic_text(_record_text(record)).lower()
    record_tokens = set(_semantic_tokens(record_text))
    for alias in _target_material_aliases(target):
        alias = _normalize_semantic_text(alias).strip().lower()
        if not alias:
            continue
        if alias in record_text:
            return True
        tokens = [tok for tok in _semantic_tokens(alias) if tok not in _TARGET_MATERIAL_STOPWORDS and len(tok) > 2]
        if len(tokens) >= 2 and all(tok in record_tokens for tok in tokens):
            return True
        if len(tokens) == 1 and len(tokens[0]) >= 4 and tokens[0] in record_tokens:
            return True
    return False


def _scenario_mentions_record_material(scenario: dict[str, Any], record: dict[str, Any]) -> bool:
    scenario_text = _normalize_semantic_text(_scenario_matching_text(scenario)).lower()
    for field in ("reference_product", "flow_name"):
        material = _normalize_semantic_text(str(record.get(field) or "")).strip().lower()
        if len(material) >= 4 and material in scenario_text:
            return True
    return False


_TARGET_MATERIAL_STOPWORDS = {
    "for",
    "from",
    "with",
    "without",
    "the",
    "and",
    "route",
    "production",
    "process",
    "input",
}


def _semantic_tokens(text: str) -> list[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in str(text or ""))
    return [tok for tok in cleaned.split() if tok]


def _target_material_aliases(target: str) -> list[str]:
    aliases = [target]
    cleaned_target = _strip_target_material_modifiers(target)
    if cleaned_target and cleaned_target != target:
        aliases.append(cleaned_target)
    for part in re.split(r"[/;|]+|\b(?:to|with|and)\b", str(target or "")):
        part = part.strip(" ()[]{}")
        if len(part) >= 3:
            aliases.append(part)
    token_text = " ".join(_semantic_tokens(target))
    if "cement" in target or "clinker" in target:
        aliases.extend(["cement", "portland cement", "cement portland", "clinker", "cement clinker", "cementitious binder"])
    if "naoh" in token_text or "sodium hydroxide" in target:
        aliases.extend(["naoh", "sodium hydroxide"])
    if token_text == "pta" or "terephthalic acid" in target:
        aliases.extend(["pta", "terephthalic acid", "purified terephthalic acid"])
    if token_text == "eg" or "ethylene glycol" in target:
        aliases.extend(["eg", "ethylene glycol"])
    if "methanol" in target:
        aliases.extend(["methanol", "methyl alcohol"])
    if "bitumen" in target or "asphalt binder" in target or "binder" in target:
        aliases.extend(["bitumen", "asphalt binder", "virgin asphalt binder"])
    if "sodium methylate" in target or "sodium methoxide" in target:
        aliases.extend(["sodium methylate", "sodium methoxide"])
    if "soda ash" in target or "sodium carbonate" in target or "na2co3" in token_text:
        aliases.extend(["soda ash", "sodium carbonate", "na2co3"])
    if "quicklime" in target or "calcium oxide" in target or "cao" in token_text:
        aliases.extend(["quicklime", "calcium oxide", "cao"])
    if "limestone" in target or "calcium carbonate" in target or "caco3" in token_text:
        aliases.extend(["limestone", "calcium carbonate", "caco3"])
    if "hydrochloric acid" in target or token_text == "hcl":
        aliases.extend(["hydrochloric acid", "hcl"])
    if "sulfuric acid" in target or "sulphuric acid" in target or token_text == "h2so4":
        aliases.extend(["sulfuric acid", "sulphuric acid", "h2so4"])
    if "phosphoric acid" in target or token_text == "h3po4":
        aliases.extend(["phosphoric acid", "h3po4"])
    return list(dict.fromkeys(aliases))


def _strip_target_material_modifiers(target: str) -> str:
    text = _normalize_semantic_text(str(target or "")).lower()
    text = text.replace("_", " ").replace("-", " ")
    modifier_phrases = [
        "low carbon",
        "lower carbon",
        "zero carbon",
        "near zero",
        "renewable",
        "green",
        "clean",
        "bio based",
        "biobased",
        "recycled",
        "secondary",
        "route",
        "substitution",
        "substitute",
        "alternative",
        "production",
        "process",
    ]
    for phrase in modifier_phrases:
        text = re.sub(rf"\b{re.escape(phrase)}\b", " ", text)
    return " ".join(text.split())


def _record_matches_product_material_scope(record: dict[str, Any], scenario_text: str, target_text: str) -> bool:
    text = _record_text(record)
    combined = f"{scenario_text} {target_text}"
    if any(x in combined for x in ["cement", "clinker"]):
        return any(x in text for x in ["cement", "clinker", "binder"])
    if any(x in combined for x in ["natural gas", "biomethane", "biogas", "methane", "smr"]):
        return any(x in text for x in ["natural gas", "biomethane", "biogas", "methane"])
    if any(x in combined for x in ["pet", "polyethylene terephthalate"]):
        return any(x in text for x in ["terephthalic", "ethylene glycol", "isophthalic", "pet", "polyethylene terephthalate"])
    if any(x in combined for x in ["hdpe", "high density polyethylene", "polyethylene"]):
        return any(x in text for x in ["ethylene", "polyethylene", "hdpe", "high density"])
    if any(x in combined for x in ["paper", "pulp", "fiber", "fibre", "board"]):
        generic_chemical = any(
            x in text
            for x in [
                "chemicals, paper production",
                "retention aid",
                "neutralising agent",
                "sodium hydroxide-equivalent",
                "refrigerant",
                "packaging film",
                "plastic wrap",
                "strapping",
                "glue",
                "pallet",
                "ink",
            ]
        )
        fibre_content_target = any(
            x in combined
            for x in [
                "recycled",
                "secondary",
                "fiber content",
                "fibre content",
                "recycled content",
                "pulp content",
                "virgin fiber",
                "virgin fibre",
                "deinked",
            ]
        )
        additive_target = any(
            x in target_text
            for x in ["retention aid", "additive", "sizing agent", "filler", "process chemical", "chemical dosage"]
        )
        if additive_target:
            return any(
                x in text
                for x in ["retention aid", "additive", "sizing agent", "filler", "starch", "process chemical"]
            )
        if fibre_content_target:
            excluded_additives = [
                "chemicals, paper production",
                "retention aid",
                "polyacrylamide",
                "sizing agent",
                "filler",
                "latex",
                "aluminium sulfate",
                "aluminum sulfate",
                "sodium hydroxide",
                "hydrogen peroxide",
                "neutralising agent",
                "refrigerant",
                "packaging film",
                "plastic wrap",
                "strapping",
                "glue",
                "pallet",
                "ink",
            ]
            if any(x in text for x in excluded_additives):
                return False
            return any(
                x in text
                for x in [
                    "pulp",
                    "fibre",
                    "fiber",
                    "wood",
                    "kraft",
                    "bctmp",
                    "mechanical pulp",
                    "thermomechanical",
                    "chemi-thermomechanical",
                    "chemical pulp",
                    "deinked",
                    "recovered paper",
                    "waste paper",
                    "paperboard",
                ]
            )
        if generic_chemical:
            return False
        return any(x in text for x in ["pulp", "paper", "fibre", "fiber", "paperboard", "board"])
    if any(x in combined for x in ["aluminium", "aluminum", "bauxite", "alumina"]):
        recycled_target = any(x in combined for x in ["recycled", "secondary", "scrap", "circular"])
        if recycled_target:
            if any(x in text for x in ["sodium hydroxide", "naoh", "bitumen", "petroleum coke", "pitch"]):
                return False
            return any(x in text for x in ["aluminium", "aluminum", "bauxite", "alumina", "scrap", "secondary"])
        return any(x in text for x in ["aluminium", "aluminum", "bauxite", "alumina", "sodium hydroxide", "bitumen"])
    return True


def _record_is_production_route_target(scenario: dict[str, Any], record: dict[str, Any]) -> bool:
    text = _normalize_semantic_text(_scenario_text(scenario))
    target_text = _normalize_semantic_text(_target_text(scenario))
    combined = f"{text} {target_text}"
    record_text = _record_text(record)

    if _record_is_material_or_chemical(record):
        if _record_matches_explicit_target_material(scenario, record):
            return True
        return _record_matches_product_material_scope(record, text, target_text)

    if _record_is_fuel_or_heat(record):
        if _has_any(combined, ["not fuel", "not a fuel", "not an electricity or fuel", "not an energy"]):
            return False
        if _has_any(combined, ["natural gas", "biomethane", "biogas", "methane", "fuel", "feedstock", "hydrogen", "syngas", "smr", "steam methane"]):
            if _has_any(combined, ["natural gas", "biomethane", "biogas", "methane", "smr"]):
                return _has_any(record_text, ["natural gas", "methane", "biomethane", "biogas"])
            return True
        return False

    if _record_is_direct_emission(record):
        return _has_any(combined, ["co2", "carbon dioxide", "ccs", "carbon capture", "capture", "direct emission", "process emission", "process co2"])

    return False


def _is_pure_geography_provider_scenario(scenario: dict[str, Any]) -> bool:
    if scenario.get("calculation_mode") != "database_replacement":
        return False
    text = _scenario_text(scenario)
    geographic = any(x in text for x in ["regional", "region", "geography", "local", "domestic", "country", "indonesia-specific", "specific indonesia", "ro w", "row", "glo"])
    mechanism = any(x in text for x in ["low-carbon", "low carbon", "renewable", "recycled", "bio", "membrane", "route", "technology", "process", "fuel", "scrap"])
    return geographic and not mechanism


def _is_same_product_geography_only(
    scenario: dict[str, Any],
    affected: list[str],
    records_by_id: dict[str, dict[str, Any]],
) -> bool:
    if scenario.get("calculation_mode") != "database_replacement":
        return False
    text = _scenario_text(scenario)
    route_or_process_terms = [
        "low-carbon",
        "low carbon",
        "renewable",
        "membrane",
        "recycled",
        "scrap",
        "bio",
        "fuel switch",
        "route switch",
        "route-switch",
        "process route",
        "production route",
        "technology route",
        "trona",
        "solvay",
        "electrochemical",
        "electric kiln",
        "biomass",
        "kiln fuel",
    ]
    if any(x in text for x in route_or_process_terms):
        return False
    if _scenario_has_source_claimed_substitute_factor(scenario):
        return False
    if not any(x in text for x in ["same product", "same-product", "provider", "market", "location", "region", "glo", "row"]):
        return False
    baseline_products = " ".join(
        str(records_by_id[rid].get("reference_product") or records_by_id[rid].get("provider_name") or "").lower()
        for rid in affected
        if rid in records_by_id
    )
    search_terms = " ".join(str(x or "").lower() for x in scenario.get("database_search_terms") or [])
    return bool(baseline_products and search_terms and any(part in search_terms for part in baseline_products.split() if len(part) > 4))


def _scenario_has_source_claimed_substitute_factor(scenario: dict[str, Any]) -> bool:
    assumptions = scenario.get("assumptions") if isinstance(scenario.get("assumptions"), list) else []
    factor_names = {
        "relative_impact_reduction_percent",
        "impact_reduction_percent",
        "substitute_reduction_percent",
        "replacement_reduction_percent",
        "relative_ghg_reduction_percent",
        "ghg_reduction_percent",
        "substitute_intensity_ratio",
        "relative_intensity_ratio",
        "replacement_intensity_ratio",
        "substitute_unit_impact_ratio",
        "relative_unit_impact_ratio",
    }
    for assumption in assumptions:
        if not isinstance(assumption, dict):
            continue
        name = str(assumption.get("name") or "").lower()
        if not (name in factor_names or any(name.endswith(suffix) for suffix in factor_names)):
            continue
        values = _raw_assumption_numeric_values(assumption)
        if not values:
            continue
        claim = str(
            assumption.get("source_claim")
            or assumption.get("citation_or_url")
            or assumption.get("source")
            or ""
        ).strip()
        basis = str(assumption.get("source_basis") or assumption.get("source_type") or "").strip()
        basis_type, basis_claim = _normalize_parameter_source_basis(basis)
        if claim or basis_claim:
            return basis_type not in {"", "missing", "not_applicable", "not_required", "assumption_only"}
    return False


def _is_foreground_amount_scaling(
    scenario: dict[str, Any],
    affected: list[str],
    records_by_id: dict[str, dict[str, Any]],
    parameter_audit: dict[str, Any] | None = None,
) -> bool:
    if not affected:
        return False
    text = _scenario_text(scenario)
    records = [records_by_id[rid] for rid in affected if rid in records_by_id]
    if not records:
        return False

    if any(_record_is_fuel_or_heat(record) or _record_is_direct_emission(record) for record in records):
        if _has_any(text, [
            "electrification",
            "electric boiler",
            "electric heating",
            "power-to-heat",
            "power to heat",
            "fuel switch",
            "fuel switching",
            "switch to hydrogen",
            "replace natural gas",
            "replace fuel",
            "hydrogen substitution",
            "hydrogen fuel",
        ]):
            return False

    if any(_record_is_direct_emission(record) for record in records):
        return _has_any(text, ["emission", "capture", "abatement", "destruction", "leak", "vent", "pfc", "methane", "cf4", "c2f6"])
    if any(_record_is_transport(record) for record in records):
        return _has_any(text, ["transport", "freight", "tkm", "tonne-km", "tonne kilometer", "distance", "route", "logistics", "sourcing", "supplier"])

    affected_text = " ".join(_record_text(record) for record in records)
    if _source_backed_process_efficiency_foreground_amount_scaling(
        scenario,
        records=records,
        text=text,
        parameter_audit=parameter_audit or {},
    ):
        return True
    explicitly_foreground = _has_any(text, [
        "foreground",
        "functional unit",
        "per functional unit",
        "per fu",
        "per tonne of product",
        "per ton of product",
        "per unit",
        "specific energy consumption",
        "sec",
        "input amounts",
        "specific consumption",
    ])
    if not explicitly_foreground:
        internal_targets = {
            "electricity": ["electricity", "power", "energy demand", "energy consumption"],
            "fertilizer": ["fertilizer", "fertiliser", "silvicultural", "forestry"],
            "heat": ["heat integration", "pump", "variable speed", "process energy"],
        }
        for target, needles in internal_targets.items():
            if target not in affected_text and _has_any(text, needles):
                return False

    if _has_any(text, ["upstream", "supplier process", "background process", "within the", "inside the"]):
        if not _has_any(text, ["dosage", "amount per", "consumption per", "input per", "per tonne of product", "per functional unit"]):
            return False

    return _has_any(text, [
        "dosage",
        "amount",
        "consumption",
        "input",
        "use",
        "usage",
        "demand",
        "per tonne of product",
        "per functional unit",
        "functional unit",
        "specific energy consumption",
        "specific consumption",
        "reduce",
        "lower",
        "optimize",
        "optimise",
    ])


def _source_backed_process_efficiency_foreground_amount_scaling(
    scenario: dict[str, Any],
    *,
    records: list[dict[str, Any]],
    text: str,
    parameter_audit: dict[str, Any],
) -> bool:
    if not records:
        return False
    family = str(scenario.get("opportunity_family_id") or scenario.get("scenario_family_id") or "").lower()
    if family != "process:efficiency_or_yield":
        return False
    if not _parameter_audit_has_source_backed_claim(parameter_audit):
        return False
    if _has_any(text, [
        "supplier process",
        "background process",
        "provider process",
        "upstream supplier",
        "inside the upstream",
        "within the supplier",
        "within the upstream",
    ]):
        return False
    if not any(
        _record_is_material_or_chemical(record)
        or _record_is_fuel_or_heat(record)
        or _record_is_direct_emission(record)
        for record in records
    ):
        return False
    if not _has_any(text, [
        "functional unit",
        "per functional unit",
        "per fu",
        "per kg",
        "per tonne",
        "per ton",
        "per unit",
        "same product",
        "same output",
        "same functional",
        "foreground",
    ]):
        return False
    return _has_any(text, [
        "efficiency",
        "yield",
        "dosage",
        "amount reduction",
        "consumption reduction",
        "input reduction",
        "reduce the amount",
        "reduce foreground",
        "specific consumption",
        "specific energy consumption",
    ])


def _compatible_affected_records(
    mode: str,
    scenario: dict[str, Any],
    affected: list[str],
    records_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if not affected:
        return {"affected": [], "reason": "no_affected_baseline_record"}
    if mode == "external_factor" and _scenario_target_scope(scenario) == "energy_system":
        kept = _energy_system_external_factor_records(
            scenario,
            affected,
            records_by_id,
            expand_pairs=True,
        )
        if kept:
            rejected = [rid for rid in affected if rid not in set(kept)]
            return {"affected": kept, "reason": "", "rejected": rejected}
        return {
            "affected": [],
            "reason": "external_factor_energy_switch_requires_matching_fuel_or_combustion_record",
            "rejected": affected,
        }
    kept = []
    rejected = []
    for rid in affected:
        record = records_by_id.get(rid)
        if not record:
            continue
        if _record_is_compatible_with_mode(mode, scenario, record):
            kept.append(rid)
        else:
            rejected.append(rid)
    if kept:
        return {"affected": kept, "reason": ""}
    reason = {
        "fuel_switch": "fuel_switch_requires_foreground_fuel_or_heat_exchange",
        "transport_switch": "transport_switch_requires_foreground_transport_exchange",
        "ratio_replacement": "ratio_replacement_requires_material_or_compatible_exchange",
    }.get(mode, "no_physically_compatible_affected_record")
    return {"affected": [], "reason": reason, "rejected": rejected}


def _record_is_compatible_with_mode(mode: str, scenario: dict[str, Any], record: dict[str, Any]) -> bool:
    if mode == "fuel_switch":
        if _scenario_explicitly_targets_electricity(scenario):
            return _record_is_foreground_electricity_demand(record)
        return _record_is_fuel_or_heat(record)
    if mode == "transport_switch":
        return _record_is_transport(record)
    if mode == "external_factor":
        if (
            _scenario_target_scope(scenario) == "production_route"
            and _is_supplier_or_provider_upstream_factor(scenario)
            and _record_is_material_or_chemical(record)
            and _scenario_mentions_record_material(scenario, record)
        ):
            return True
        return _record_is_external_factor_target(scenario, record)
    if mode == "ratio_replacement":
        text = _scenario_text(scenario)
        intervention = str(scenario.get("intervention_level") or "").lower()
        if _scenario_target_scope(scenario) == "production_route":
            if not _has_specific_target_material(scenario):
                return _record_is_material_or_chemical(record)
            return _record_is_production_route_target(scenario, record)
        if intervention in {"material", "circularity", "process", "system"}:
            return _record_is_material_or_chemical(record)
        if intervention == "energy":
            return _record_is_fuel_or_heat(record)
        if intervention == "transport":
            return _record_is_transport(record)
        if _has_any(text, ["material", "feedstock", "chemical", "polymer", "recycled", "recycling", "scrap", "secondary", "pulp"]):
            return _record_is_material_or_chemical(record)
        if _has_any(text, ["fuel", "natural gas", "biomethane", "biogas", "hydrogen", "heat carrier", "boiler"]) and not _has_any(text, ["not a fuel", "not fuel"]):
            return _record_is_fuel_or_heat(record)
        if _has_any(text, ["transport", "freight", "lorry", "rail", "ship", "tkm", "tonne-kilomet", "mode shift"]):
            return _record_is_transport(record)
        return _record_is_material_or_chemical(record)
    return True


def _record_is_direct_emission(record: dict[str, Any]) -> bool:
    return str(record.get("flow_class") or "").lower() == "direct_emission" or str(record.get("exchange_type") or "").lower() == "biosphere"


def _record_is_fuel_or_heat(record: dict[str, Any]) -> bool:
    if _record_is_direct_emission(record):
        return False
    text = _record_text(record)
    if _record_is_water_service(record):
        return False
    return str(record.get("flow_class") or "").lower() == "fuel_or_heat" or is_fuel_inventory_exchange(text, record_unit(record))


def _record_is_material_or_chemical(record: dict[str, Any]) -> bool:
    flow_class = str(record.get("flow_class") or "").lower()
    if _record_is_water_service(record):
        return False
    if _record_is_direct_emission(record):
        return False
    if flow_class in {"chemical_or_material", "material", "chemical", "packaging_material"}:
        return True
    return not (
        _record_is_electricity(record)
        or _record_is_fuel_or_heat(record)
        or _record_is_transport(record)
    )


def _record_is_transport(record: dict[str, Any]) -> bool:
    text = _record_text(record)
    return str(record.get("flow_class") or "").lower() == "transport" or is_transport_service_exchange(text, record_unit(record))


def _energy_system_external_factor_records(
    scenario: dict[str, Any],
    candidates: list[str],
    records_by_id: dict[str, dict[str, Any]],
    *,
    expand_pairs: bool,
) -> list[str]:
    if _scenario_explicitly_targets_electricity(scenario):
        out: list[str] = []
        seen: set[str] = set()
        for rid in candidates:
            record = records_by_id.get(rid)
            if record and rid not in seen and _record_is_foreground_electricity_demand(record):
                out.append(rid)
                seen.add(rid)
        return out
    expanded = _expand_matching_combustion_pairs(scenario, candidates, records_by_id) if expand_pairs else list(candidates)
    fuel_ids: list[str] = []
    direct_ids: list[str] = []
    for rid in expanded:
        record = records_by_id.get(rid)
        if not record:
            continue
        if _record_is_fuel_or_heat(record) and _record_matches_energy_external_factor_fuel_target(scenario, record):
            fuel_ids.append(rid)

    fuel_set = set(fuel_ids)
    for rid in expanded:
        record = records_by_id.get(rid)
        if not record or not _record_is_direct_emission(record):
            continue
        parent_id = _combustion_parent_record_id(rid, records_by_id)
        if (parent_id and parent_id in fuel_set) or _record_is_matching_energy_combustion_emission(scenario, record):
            direct_ids.append(rid)

    allowed = set(fuel_ids) | set(direct_ids)
    out: list[str] = []
    seen: set[str] = set()
    for rid in expanded:
        if rid in allowed and rid not in seen:
            out.append(rid)
            seen.add(rid)
    return out


def _expand_matching_combustion_pairs(
    scenario: dict[str, Any],
    candidates: list[str],
    records_by_id: dict[str, dict[str, Any]],
) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()

    def add(rid: str) -> None:
        if rid in records_by_id and rid not in seen:
            out.append(rid)
            seen.add(rid)

    for rid in candidates:
        add(rid)
        record = records_by_id.get(rid)
        if not record:
            continue
        if _record_is_fuel_or_heat(record) and _record_matches_energy_external_factor_fuel_target(scenario, record):
            for child_id, child in records_by_id.items():
                if _combustion_parent_record_id(str(child_id), records_by_id) == rid and _record_is_matching_energy_combustion_emission(scenario, child):
                    add(str(child_id))
        elif _record_is_matching_energy_combustion_emission(scenario, record):
            parent_id = _combustion_parent_record_id(rid, records_by_id)
            if parent_id:
                parent = records_by_id.get(parent_id)
                if parent and _record_matches_energy_external_factor_fuel_target(scenario, parent):
                    add(parent_id)
    return out


def _combustion_parent_record_id(record_id: str, records_by_id: dict[str, dict[str, Any]]) -> str:
    record = records_by_id.get(record_id)
    if not record or not _record_is_direct_emission(record):
        return ""
    text = _normalized_matching_text(_record_text(record))
    if "combustion" not in text and not _has_any(text, ["co2", "carbon dioxide"]):
        return ""
    for candidate_id in sorted(records_by_id, key=len, reverse=True):
        if candidate_id == record_id:
            continue
        parent = records_by_id[candidate_id]
        if _record_is_fuel_or_heat(parent) and record_id.startswith(f"{candidate_id}_"):
            return candidate_id
    for candidate_id in sorted(records_by_id, key=len, reverse=True):
        if candidate_id == record_id:
            continue
        parent = records_by_id[candidate_id]
        if not _record_is_fuel_or_heat(parent):
            continue
        parent_name = _normalized_matching_text(str(parent.get("flow_name") or ""))
        if _specific_parent_flow_name(parent_name) and parent_name in text:
            return candidate_id
    return ""


def _specific_parent_flow_name(parent_name: str) -> bool:
    if len(parent_name) < 12:
        return False
    generic = {
        "diesel",
        "natural gas",
        "gasoline",
        "petrol",
        "propane",
        "lpg",
        "fuel",
        "fuel oil",
        "coal",
        "coke",
        "hydrogen",
    }
    return parent_name not in generic


def _record_matches_energy_external_factor_fuel_target(scenario: dict[str, Any], record: dict[str, Any]) -> bool:
    if not _record_is_fuel_or_heat(record):
        return False
    if _scenario_explicitly_targets_electricity(scenario):
        return False
    scenario_groups = _fuel_carrier_groups_for_text(_scenario_matching_text(scenario))
    record_groups = _fuel_carrier_groups_for_text(_normalized_matching_text(_record_text(record)))
    if scenario_groups:
        return bool(record_groups & scenario_groups)
    text = _scenario_matching_text(scenario)
    return _has_any(text, ["fuel", "heat", "boiler", "combustion", "thermal energy", "process energy"])


def _record_is_matching_energy_combustion_emission(scenario: dict[str, Any], record: dict[str, Any]) -> bool:
    if not _record_is_direct_emission(record):
        return False
    record_text = _normalized_matching_text(
        _blob(record.get("record_id"), record.get("flow_name"), record.get("flow_class"), record.get("exchange_type"))
    )
    if "combustion" not in record_text and not _has_any(record_text, ["co2", "carbon dioxide"]):
        return False
    scenario_text = _scenario_matching_text(scenario)
    record_id = _normalized_matching_text(str(record.get("record_id") or ""))
    parent_id = record_id.split("_combustion", 1)[0] if "_combustion" in record_id else ""
    if record_id and record_id in scenario_text:
        return True
    if parent_id and parent_id in scenario_text:
        return True
    scenario_groups = _fuel_carrier_groups_for_text(scenario_text)
    record_groups = _fuel_carrier_groups_for_text(record_text)
    return bool(scenario_groups and record_groups and scenario_groups & record_groups)


def _fuel_carrier_groups_for_text(text: str) -> set[str]:
    normalized = _normalized_matching_text(text)
    groups = {
        "natural_gas": ["natural gas", "biomethane", "biogas", "renewable gas", "rng", "methane"],
        "diesel": ["diesel", "renewable diesel", "hvo", "biodiesel"],
        "gasoline": ["gasoline", "petrol"],
        "propane_lpg": ["propane", "lpg", "liquefied petroleum gas"],
        "coal_coke": ["coal", "coke"],
        "fuel_oil": ["fuel oil", "heavy fuel oil", "residual oil"],
        "hydrogen": ["hydrogen", "h2"],
        "biomass": ["biomass", "wood", "wood chips"],
    }
    return {name for name, needles in groups.items() if _has_any(normalized, needles)}


def _scenario_matching_text(scenario: dict[str, Any]) -> str:
    return _normalized_matching_text(
        _blob(
            _scenario_text(scenario),
            scenario.get("selection_rationale"),
            scenario.get("parameter_basis"),
            scenario.get("target_material"),
            scenario.get("target_product"),
        )
    )


def _normalized_matching_text(text: str) -> str:
    return (
        _normalize_semantic_text(str(text or "").lower())
        .replace("co₂", "co2")
        .replace("CO₂".lower(), "co2")
        .replace("‐", "-")
    )


def _has_direct_emission_abatement_intent(text: str) -> bool:
    normalized = _normalized_matching_text(text)
    direct_needles = [
        "direct co2",
        "direct emission",
        "process emission",
        "combustion co2",
        "combustion emission",
        "carbon capture",
        "co2 capture",
        "carbon dioxide capture",
        "capture rate",
        "abatement",
        "flaring",
        "fugitive methane",
        "methane leakage",
        "landfill gas capture",
    ]
    return _has_any(normalized, direct_needles)


def _record_matches_direct_emission_abatement_target(scenario: dict[str, Any], record: dict[str, Any]) -> bool:
    if not _record_is_direct_emission(record):
        return False
    scenario_text = _scenario_matching_text(scenario)
    record_text = _normalized_matching_text(
        _blob(record.get("record_id"), record.get("flow_name"), record.get("flow_class"), record.get("exchange_type"))
    )
    if "fermentation" in scenario_text or "fermenter" in scenario_text:
        return _has_any(record_text, ["fermentation", "fermenter", "biogenic"])
    if _has_any(scenario_text, ["landfill gas", "landfill methane", "fugitive methane"]):
        return _has_any(record_text, ["landfill", "methane"])
    if _has_any(scenario_text, ["flaring", "flare gas", "vent gas"]):
        return _has_any(record_text, ["flaring", "flare", "vent"])
    if _has_any(scenario_text, ["boiler", "dryer", "combustion co2", "combustion emission", "natural gas combustion"]):
        return _has_any(record_text, ["combustion", "boiler", "dryer", "natural gas"])
    record_id = _normalized_matching_text(str(record.get("record_id") or ""))
    if record_id and record_id in scenario_text:
        return True
    return True


def _record_is_external_factor_target(scenario: dict[str, Any], record: dict[str, Any]) -> bool:
    text = _scenario_text(scenario)
    intervention = str(scenario.get("intervention_level") or "").lower()
    if _scenario_explicitly_targets_electricity(scenario):
        return _record_is_foreground_electricity_demand(record)
    if _scenario_target_scope(scenario) == "production_route":
        if _is_supplier_or_provider_upstream_factor(scenario) and _record_is_material_or_chemical(record):
            target_text = _target_text(scenario)
            record_text = _record_text(record)
            if _record_matches_explicit_target_material(scenario, record):
                return True
            if _record_matches_product_material_scope(record, text, target_text):
                return True
            if _has_any(target_text, ["chemical", "inorganic", "supplier", "supply"]) and _has_any(
                record_text,
                ["chemical", "inorganic", "sodium hydroxide", "hydrogen peroxide", "caustic", "additive"],
            ):
                return True
        return _record_is_production_route_target(scenario, record)
    if _scenario_target_scope(scenario) == "energy_system":
        if _record_is_fuel_or_heat(record):
            return _record_matches_energy_external_factor_fuel_target(scenario, record)
        return _record_is_matching_energy_combustion_emission(scenario, record)
    if _has_direct_emission_abatement_intent(text):
        return _record_matches_direct_emission_abatement_target(scenario, record)
    if intervention == "energy":
        if _has_any(text, ["fuel", "natural gas", "biomethane", "biogas", "hydrogen", "coal", "boiler", "heat", "steam"]):
            return _record_is_fuel_or_heat(record)
        if _has_any(text, ["electricity", "renewable", "grid", "power"]):
            return _record_is_electricity(record)
        return _record_is_electricity(record) or _record_is_fuel_or_heat(record)
    if intervention == "transport":
        return _record_is_transport(record)
    if intervention in {"material", "process", "circularity", "system"}:
        return _record_is_material_or_chemical(record) or _record_is_direct_emission(record)
    if _has_any(text, ["electricity", "renewable", "grid"]) and not _has_any(text, ["not a power", "not power", "not a grid", "not grid"]):
        return _record_is_electricity(record)
    if _has_any(text, ["fuel", "natural gas", "biomethane", "biogas", "hydrogen", "coal", "boiler", "heat"]):
        return _record_is_fuel_or_heat(record)
    if _has_any(text, ["transport", "freight", "lorry", "rail", "ship", "tkm", "tonne-kilomet", "mode shift"]):
        return _record_is_transport(record)
    if _has_any(text, ["methane", "pfc", "cf4", "c2f6", "leakage"]):
        return _record_is_direct_emission(record)
    if _has_any(text, ["material", "feedstock", "route", "yield", "recycled", "recycling", "bio-based", "bio based", "scrap", "secondary", "inert anode", "smelting", "cell", "process"]):
        return _record_is_material_or_chemical(record) or _record_is_direct_emission(record)
    return not _record_is_electricity(record)


def _direct_co2_ccs_external_literature_factor_requires_structured_boundary_model(
    mode: str,
    scenario: dict[str, Any],
    affected: list[str],
    records_by_id: dict[str, dict[str, Any]],
) -> bool:
    if mode != "external_factor":
        return False
    explicit_scope = str(scenario.get("target_scope") or "").strip().lower()
    if explicit_scope != "external_literature_factor":
        return False
    text = _scenario_matching_text(scenario)
    if not _has_any(text, ["ccs", "carbon capture", "co2 capture", "carbon dioxide capture", "capture storage", "capture and storage"]):
        return False
    affected_records = [records_by_id[rid] for rid in affected if rid in records_by_id]
    if not affected_records or not all(_record_is_direct_emission(record) for record in affected_records):
        return False
    affected_text = _normalized_matching_text(" ".join(_record_text(record) for record in affected_records))
    if not _has_any(affected_text, ["co2", "carbon dioxide"]):
        return False
    return True


def _direct_co2_ccs_requires_structured_boundary_model(
    mode: str,
    scenario: dict[str, Any],
    affected: list[str],
    records_by_id: dict[str, dict[str, Any]],
) -> bool:
    if mode not in {"amount_scaling", "external_factor"}:
        return False
    text = _scenario_matching_text(scenario)
    if not _has_any(text, ["ccs", "carbon capture", "co2 capture", "carbon dioxide capture", "capture storage", "capture and storage"]):
        return False
    affected_records = [records_by_id[rid] for rid in affected if rid in records_by_id]
    if not affected_records or not all(_record_is_direct_emission(record) for record in affected_records):
        return False
    affected_text = _normalized_matching_text(" ".join(_record_text(record) for record in affected_records))
    if not _has_any(affected_text, ["co2", "carbon dioxide"]):
        return False
    return not _ccs_has_structured_energy_and_storage_boundary(scenario)


def _ccs_has_structured_energy_and_storage_boundary(scenario: dict[str, Any]) -> bool:
    text = _normalized_matching_text(
        _blob(
            scenario.get("scenario_id"),
            scenario.get("name"),
            scenario.get("description"),
            scenario.get("mechanism"),
            scenario.get("parameter_basis"),
            scenario.get("uncertainty_note"),
            scenario.get("evidence_gaps"),
            scenario.get("source_requirements"),
            scenario.get("assumptions"),
            scenario.get("parameter_set"),
            scenario.get("methodology_claims"),
            scenario.get("expected_boundary_change"),
        )
    )
    if _has_any(text, ["not modeled", "not included", "excluded", "missing", "requires", "require"]) and _has_any(
        text,
        ["energy penalty", "electricity", "heat", "compression", "transport", "storage", "sequestration"],
    ):
        return False
    parameter_names = _scenario_parameter_names(scenario)
    has_capture = bool(parameter_names & {
        "capture_rate_percent",
        "capture_efficiency_percent",
        "direct_capture_efficiency_percent",
        "abatement_efficiency_percent",
        "reduction_percent",
        "external_reduction_percent",
        "net_reduction_percent",
        "net_gwp_reduction_percent",
    })
    has_energy = bool(parameter_names & {
        "energy_penalty",
        "energy_penalty_mj_per_kg_co2",
        "electricity_penalty",
        "electricity_penalty_kwh_per_kg_co2",
        "heat_penalty",
        "steam_penalty",
        "compression_energy",
        "capture_energy",
        "additional_electricity",
        "additional_heat",
    })
    has_storage = bool(parameter_names & {
        "transport_storage_emission_factor",
        "storage_emission_factor",
        "co2_transport_distance",
        "co2_transport_storage_factor",
        "compression_transport_storage_factor",
    }) or (
        _has_any(text, ["transport and storage included", "storage boundary included", "compression and storage included"])
        and not _has_any(text, ["not included", "excluded", "missing"])
    )
    has_net_boundary_factor = bool(parameter_names & {"net_reduction_percent", "net_gwp_reduction_percent"}) and _has_any(
        text,
        ["net cradle-to-gate", "net cradle to gate", "including energy", "including compression", "including storage"],
    )
    return has_capture and ((has_energy and has_storage) or has_net_boundary_factor)


def _scenario_parameter_names(scenario: dict[str, Any]) -> set[str]:
    names: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                key_text = str(key or "").strip().lower()
                if key_text in {"name", "parameter_name"} and item:
                    names.add(str(item).strip().lower())
                elif key_text:
                    names.add(key_text)
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(scenario.get("assumptions"))
    visit(scenario.get("parameter_set"))
    return {name for name in names if name}


def _scope_factor_without_affected_records_allowed(
    *,
    mode: str,
    scenario: dict[str, Any],
    params: dict[str, Any],
    parameter_audit: dict[str, Any],
    case_model: dict[str, Any],
) -> bool:
    if _scenario_target_scope(scenario) not in {"product_composition", "production_route"}:
        return False
    if mode not in {"ratio_replacement", "external_factor"}:
        return False
    try:
        if float(case_model.get("baseline_total_impact") or 0.0) <= 0:
            return False
    except Exception:
        return False
    if parameter_audit.get("missing_required_parameter"):
        return False
    if not _parameter_audit_has_source_backed_claim(parameter_audit):
        return False
    if mode == "ratio_replacement" and not (
        params.get("replacement_ratios")
        and (
            params.get("relative_impact_reduction_percents")
            or params.get("substitute_intensity_ratios")
            or params.get("substitute_absolute_intensities")
            or params.get("direct_burden_displacement_factor")
        )
    ):
        return False
    if mode == "external_factor" and not (
        params.get("external_reduction_percents")
        or (
            params.get("replacement_ratios")
            and (
                params.get("relative_impact_reduction_percents")
                or params.get("substitute_intensity_ratios")
                or params.get("substitute_absolute_intensities")
            )
        )
    ):
        return False
    text = _normalize_semantic_text(
        _blob(
            _scenario_text(scenario),
            scenario.get("functional_equivalence_claim"),
            scenario.get("allocation_assumption"),
            scenario.get("expected_boundary_change"),
            scenario.get("methodology_claims"),
            parameter_audit.get("parameter_source_claim"),
        )
    ).lower()
    if not _has_scope_boundary_claim(text):
        return False
    if _scenario_target_scope(scenario) in {"product_composition", "production_route"} and not _has_product_functional_equivalence_claim(text):
        return False
    return True


def _parameter_audit_has_source_backed_claim(parameter_audit: dict[str, Any]) -> bool:
    source_type = str(parameter_audit.get("parameter_source_type") or "").lower()
    source_claim = str(parameter_audit.get("parameter_source_claim") or "").strip()
    if not source_claim:
        return False
    if _parameter_source_claim_contains_placeholder(parameter_audit):
        return False
    if _parameter_source_claim_explicitly_lacks_specific_source(parameter_audit):
        return False
    if not _source_claim_has_specific_reference(source_claim):
        return False
    if source_type in {"", "missing", "not_applicable", "not_required", "assumption_only", "expert_assumption"}:
        return False
    if "assumption_only" in source_type and "source_backed" not in source_type:
        return False
    return any(
        token in source_type
        for token in [
            "source_backed",
            "literature_parameter",
            "database_exact",
            "database_proxy",
            "supplier",
            "report",
            "standard",
            "epd",
        ]
    )


def _source_claim_has_specific_reference(source_claim: str) -> bool:
    claim = _normalize_semantic_text(str(source_claim or "")).lower()
    if not claim:
        return False
    if re.search(r"https?://|www\.|doi\s*:|10\.\d{4,9}/", claim):
        return True
    return _has_any(claim, [
        "environmental product declaration",
        " epd",
        "report",
        "standard",
        "iso ",
        "astm",
        "supplier data",
        "supplier datasheet",
        "datasheet",
        "white paper",
        "journal",
        "article",
        "study",
        "published",
        "literature",
        "patent",
        " et al",
        "policy",
        "roadmap",
        "guideline",
        "projection",
        "proceedings",
        "conference",
        "iea",
        "ipcc",
        "ieaghg",
        "ademe",
        "carb",
        "ree",
        "red electrica",
        "arasto",
        "chisalita",
        "sphera",
        "avantium",
        "mckinsey",
        "greet",
        "ind. eng. chem. res",
        "tappi",
        "ecoinvent",
    ])


def _is_supplier_or_provider_upstream_factor(scenario: dict[str, Any]) -> bool:
    text = _scenario_text(scenario)
    return _has_any(text, [
        "supplier",
        "provider",
        "upstream",
        "cradle-to-gate",
        "cradle to gate",
        "supply chain",
        "decarbonized supply",
        "decarbonized supplier",
        "supplier-side",
        "supplier side",
    ])


def _has_scope_boundary_claim(text: str) -> bool:
    return _has_any(text, [
        "cradle-to-gate",
        "cradle to gate",
        "functional unit",
        "system boundary",
        "cut-off",
        "cutoff",
        "cut off",
        "allocation",
        "no credit",
        "no avoided",
        "product-level",
        "product level",
        "route-level",
        "route level",
        "provider process",
        "background provider",
        "baseline system",
        "baseline cradle",
    ])


def _has_product_functional_equivalence_claim(text: str) -> bool:
    return _has_any(text, [
        "functional equivalence",
        "functional_equivalence",
        "functionally equivalent",
        "equivalent function",
        "same function",
        "same application",
        "drop-in",
        "drop in",
        "identical",
        "quality",
        "food-grade",
        "food grade",
        "substitution ratio",
        "displaces",
        "replace a fraction",
        "replace a share",
        "replacement ratio",
    ])


def _explicit_target_material_conflicts_with_affected_records(
    scenario: dict[str, Any],
    affected: list[str],
    records_by_id: dict[str, dict[str, Any]],
) -> bool:
    if not affected or not _has_specific_target_material(scenario):
        return False
    target = _normalize_semantic_text(str(scenario.get("target_material") or "")).strip().lower()
    generic_targets = {
        "electricity_grid",
        "electricity grid",
        "grid electricity",
        "electricity",
        "fuel",
        "fuels",
        "process fuel",
        "process heat",
        "heat",
        "steam",
        "thermal energy",
        "energy",
        "transport",
        "freight",
        "foreground co2 emissions",
        "foreground co2 emission",
        "direct co2 emissions",
        "direct co2 emission",
        "process co2 emissions",
        "process co2 emission",
        "foreground carbon dioxide emissions",
        "direct carbon dioxide emissions",
        "process carbon dioxide emissions",
        "direct emissions",
        "direct emission",
        "process emissions",
        "process emission",
        "pfc emissions",
        "pfc emission",
        "perfluorocarbon emissions",
        "perfluorocarbon emission",
        "co2",
        "carbon dioxide",
    }
    if target in generic_targets:
        return False
    target_scope = _scenario_target_scope(scenario)
    if target_scope == "product_composition":
        return False
    if target_scope == "production_route" and str(scenario.get("calculation_mode") or "") == "external_factor":
        return False
    if target_scope in {"energy_system", "transport_service"}:
        return False
    affected_records = [records_by_id[rid] for rid in affected if rid in records_by_id]
    if not affected_records:
        return False
    if str(scenario.get("calculation_mode") or "") == "amount_scaling":
        material_records = [record for record in affected_records if _record_is_material_or_chemical(record)]
        if not material_records:
            return False
        affected_records = material_records
    return not any(_record_matches_explicit_target_material(scenario, record) for record in affected_records)


def _assumption_only_external_factor_is_not_formally_computable(
    mode: str,
    scenario: dict[str, Any],
    parameter_audit: dict[str, Any],
) -> bool:
    if mode != "external_factor":
        return False
    source_type = str(parameter_audit.get("parameter_source_type") or "").lower()
    if "assumption_only" not in source_type:
        return False
    text = _scenario_text(scenario)
    if _scenario_target_scope(scenario) == "energy_system" and _has_any(text, ["fuel switch", "biomethane", "biogas", "renewable diesel", "hvo"]):
        return False
    return True


def _high_risk_production_route_external_factor_is_not_formally_computable(
    mode: str,
    scenario: dict[str, Any],
    parameter_audit: dict[str, Any],
) -> bool:
    if mode != "external_factor":
        return False
    if _scenario_target_scope(scenario) != "production_route":
        return False
    if str(scenario.get("boundary_risk") or "").lower() != "high":
        return False
    if _parameter_audit_has_source_backed_claim(parameter_audit):
        return False
    text = _scenario_text(scenario)
    if _has_any(text, ["upstream", "refinery", "supplier", "background", "provider", "allocation", "allocated"]):
        return True
    return False


def _record_is_electricity(record: dict[str, Any]) -> bool:
    text = _record_text(record)
    return str(record.get("flow_class") or "").lower() == "electricity" or "electricity" in text or "power" in text


def _record_is_foreground_electricity_demand(record: dict[str, Any]) -> bool:
    return _record_is_electricity(record) and not _record_is_source_credit_or_avoided_burden(record)


def _record_is_source_credit_or_avoided_burden(record: dict[str, Any]) -> bool:
    text = _record_text(record)
    rid = str(record.get("record_id") or "").lower()
    if "source_credit" in rid:
        return True
    if _has_any(text, ["avoided", "credit", "exported", "export credit", "displacement credit"]):
        return True
    try:
        if float(record.get("amount")) < 0:
            return True
    except Exception:
        pass
    try:
        if float(record.get("impact")) < 0:
            return True
    except Exception:
        pass
    return False


def _scenario_explicitly_targets_electricity(scenario: dict[str, Any]) -> bool:
    explicit_material = _blob(scenario.get("target_material"))
    if explicit_material and not _has_any(explicit_material, ["electricity", "grid electricity", "power supply"]):
        return False
    explicit_target = _blob(
        scenario.get("target_material"),
        scenario.get("target_product"),
    )
    if explicit_target and not _has_any(explicit_target, ["electricity", "grid electricity", "power supply"]):
        non_electric_carriers = [
            "hydrogen",
            "natural gas",
            "biomethane",
            "biogas",
            "renewable gas",
            "rng",
            "diesel",
            "biodiesel",
            "gasoline",
            "fuel",
            "heat",
            "steam",
            "coal",
            "coke",
            "wood",
            "biomass",
        ]
        if _has_any(explicit_target, non_electric_carriers):
            return False
    target = _blob(
        scenario.get("target_material"),
        scenario.get("target_product"),
        scenario.get("target_scope"),
        scenario.get("opportunity_family_id"),
        scenario.get("scenario_family_id"),
    )
    if any(x in target for x in ["electric boiler", "electrification", "power-to-heat", "power to heat"]):
        return False
    if _has_any(target, ["electricity", "grid electricity", "power supply", "energy:electricity"]):
        return True
    return _is_low_carbon_electricity_supply_scenario(scenario)


def _record_text(record: dict[str, Any]) -> str:
    return " ".join(
        str(record.get(k) or "").lower()
        for k in ["flow_name", "flow_class", "provider_name", "reference_product", "unit"]
    )


def _record_is_water_service(record: dict[str, Any]) -> bool:
    flow_class = str(record.get("flow_class") or "").lower()
    if flow_class in {"water_input", "water"}:
        return True
    flow = str(record.get("flow_name") or "").lower()
    provider = str(record.get("provider_name") or "").lower()
    ref = str(record.get("reference_product") or "").lower()
    if any(x in flow for x in ["cooling water", "demineralized water", "demineralised water", "process water", "tap water"]):
        return True
    if provider in {"market for tap water", "market for water, decarbonised"}:
        return True
    if ref in {"tap water", "water, decarbonised", "water"}:
        return True
    return False


def _has_any(text: str, needles: list[str]) -> bool:
    return any(needle in text for needle in needles)


def _scenario_text(scenario: dict[str, Any]) -> str:
    return " ".join(
        str(scenario.get(k) or "").lower()
        for k in [
            "name",
            "description",
            "mechanism",
            "scenario_id",
            "technical_feasibility_rationale",
            "parameter_basis",
            "hotspot_basis",
            "functional_equivalence_claim",
            "target_material",
            "target_scope",
        ]
    )


def _blob(*values: Any) -> str:
    return " ".join(str(v or "").lower() for v in values)

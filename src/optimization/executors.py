from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from .io import write_json


def run_executors(
    *,
    contracts_doc: dict[str, Any],
    mapping_doc: dict[str, Any],
    case_model: dict[str, Any],
    output_dir: Path,
    project: str | None,
    database: str | None,
) -> dict[str, Any]:
    mappings = {m.get("contract_id"): m for m in mapping_doc.get("mappings") or [] if isinstance(m, dict)}
    records = {r.get("record_id"): r for r in case_model.get("records") or [] if isinstance(r, dict)}
    baseline_total = float(case_model.get("baseline_total_impact") or 0)
    resolved_database = database or str(mapping_doc.get("brightway_database") or "") or _infer_database(case_model, list(records.values()))
    results = []
    for contract in contracts_doc.get("contracts") or []:
        if not isinstance(contract, dict):
            continue
        result = _execute_one(
            contract,
            mapping=mappings.get(contract.get("contract_id"), {}),
            records=records,
            case_model=case_model,
            baseline_total=baseline_total,
            impact_method=case_model.get("impact_method") or [],
            project=project,
            database=resolved_database,
        )
        results.append(result)
    doc = {
        "schema_version": "baseline_driven_optimization_lcia_results_v1",
        "case_id": case_model.get("case_id"),
        "baseline_total_impact": baseline_total,
        "impact_unit": case_model.get("impact_unit"),
        "method_name": case_model.get("method_name"),
        "impact_method": case_model.get("impact_method") or [],
        "result_count": len(results),
        "results": results,
    }
    write_json(output_dir / "05_lcia" / "computed_results.json", doc)
    return doc


def _execute_one(
    contract: dict[str, Any],
    *,
    mapping: dict[str, Any],
    records: dict[str, dict[str, Any]],
    case_model: dict[str, Any],
    baseline_total: float,
    impact_method: Any,
    project: str | None,
    database: str | None,
) -> dict[str, Any]:
    base = _base_result(contract, baseline_total, impact_method=impact_method)
    if contract.get("computability_status") != "computable":
        return {**base, "calculation_status": "not_computed", "not_computed_reason": contract.get("not_computable_reason") or "contract_not_computable"}
    mode = contract.get("calculation_mode")
    if mode == 'coupled_energy_balance':
        from .coupled_energy import execute_coupled_contract
        return execute_coupled_contract(contract, base=base, mapping=mapping,
            case_model=case_model, project=project, database=database)
    if mode == "amount_scaling":
        return _execute_amount(contract, base=base, records=records, baseline_total=baseline_total)
    if mapping.get("status") == "parameter_mapped" and mode in {"database_replacement", "ratio_replacement", "fuel_switch", "transport_switch"}:
        if _has_literature_factor_parameters(contract):
            return _execute_literature_factor_replacement(
                contract,
                base=base,
                records=records,
                baseline_total=baseline_total,
                mapping=mapping,
            )
    if mapping.get("status") not in {"mapped", "parameter_mapped"} and mode != "external_factor":
        if mode in {"database_replacement", "ratio_replacement", "fuel_switch", "transport_switch"} and _has_literature_factor_parameters(contract):
            return _execute_literature_factor_replacement(
                contract,
                base=base,
                records=records,
                baseline_total=baseline_total,
                mapping=mapping,
            )
        return {**base, "calculation_status": "not_computed", "not_computed_reason": mapping.get("reason") or "no_database_candidate"}
    if mode in {"database_replacement", "ratio_replacement", "fuel_switch", "transport_switch"}:
        return _execute_replacement(
            contract,
            mapping=mapping,
            base=base,
            records=records,
            case_model=case_model,
            baseline_total=baseline_total,
            project=project,
            database=database,
            method=base.get("impact_method"),
        )
    if mode == "external_factor":
        return _execute_external_factor(contract, base=base, records=records, baseline_total=baseline_total)
    return {**base, "calculation_status": "not_computed", "not_computed_reason": "unsupported_calculation_mode"}


def _base_result(contract: dict[str, Any], baseline_total: float, *, impact_method: Any) -> dict[str, Any]:
    return {
        "scenario_id": contract.get("scenario_id"),
        "contract_id": contract.get("contract_id"),
        "contract_type": contract.get("contract_type"),
        "calculation_mode": contract.get("calculation_mode"),
        "affected_record_ids": contract.get("affected_record_ids") or [],
        "baseline_record_ids": contract.get("baseline_record_ids") or [],
        "result_layer": contract.get("result_layer"),
        "evidence_level": contract.get("evidence_level"),
        "boundary_risk": contract.get("boundary_risk"),
        "baseline_total_impact": baseline_total,
        "impact_method": _method_key(impact_method),
        "assumptions": contract.get("assumptions") or [],
        "parameter_source_type": contract.get("parameter_source_type"),
        "parameter_source_claim": contract.get("parameter_source_claim"),
        "parameter_verification_status": contract.get("parameter_verification_status"),
        "human_review_required": contract.get("human_review_required"),
        "uncertainty_note": contract.get("uncertainty_note"),
        "parameter_intervals": (contract.get("parameters") or {}).get("parameter_intervals") or {},
        "target_scope": contract.get("target_scope"),
        "target_product": contract.get("target_product"),
        "target_material": contract.get("target_material"),
        "opportunity_family_id": contract.get("opportunity_family_id"),
        "target_scope_reason": contract.get("target_scope_reason"),
        "product_scope_baseline_impact": (contract.get("parameters") or {}).get("product_scope_baseline_impact"),
        "product_scope_factor_basis": (contract.get("parameters") or {}).get("product_scope_factor_basis"),
    }


def _execute_amount(contract: dict[str, Any], *, base: dict[str, Any], records: dict[str, dict[str, Any]], baseline_total: float) -> dict[str, Any]:
    impacts = _affected_impact(contract, records)
    levels_in = _amount_level_inputs(contract)
    if not levels_in:
        return {**base, "calculation_status": "not_computed", "not_computed_reason": "not_computable_missing_parameter"}
    scenarios = []
    for interval, pct, bundle in levels_in:
        reduction = impacts * pct / 100.0
        scenarios.append(_level_result(
            label=f"{pct:g}% reduction",
            reduction=reduction,
            baseline_total=baseline_total,
            parameter_value=pct,
            parameter_multiplier=1.0 - pct / 100.0,
            interval=interval,
            parameter_bundle=bundle,
        ))
    best = max(scenarios, key=lambda r: r["impact_reduction_percent"], default=None)
    return {
        **base,
        "calculation_status": "computed",
        "calculation_basis": "baseline_contribution_scaled_by_foreground_amount_reduction",
        "affected_baseline_impact": impacts,
        "levels": scenarios,
        **_best_fields(best),
    }


def _execute_replacement(
    contract: dict[str, Any],
    *,
    mapping: dict[str, Any],
    base: dict[str, Any],
    records: dict[str, dict[str, Any]],
    case_model: dict[str, Any],
    baseline_total: float,
    project: str | None,
    database: str | None,
    method: Any,
) -> dict[str, Any]:
    affected_records = [records[rid] for rid in contract.get("affected_record_ids") or [] if rid in records]
    candidates = mapping.get("accepted_candidates") or []
    if not affected_records:
        if (
            str(contract.get("target_scope") or "") == "product_composition"
            and contract.get("calculation_mode") == "ratio_replacement"
            and _affected_impact(contract, records) > 0
            and candidates
        ):
            candidate_results = []
            for cand in candidates[:8]:
                intensity = _activity_intensity(cand, project=project, database=database, method=method)
                if intensity is None:
                    continue
                candidate_results.append({**cand, "unit_impact": intensity})
            if candidate_results:
                candidate = min(candidate_results, key=lambda c: float(c.get("unit_impact") or 0))
                product_result = _execute_product_composition_replacement(
                    contract,
                    base=base,
                    records=records,
                    case_model=case_model,
                    baseline_total=baseline_total,
                    candidate=candidate,
                    candidate_results=candidate_results,
                )
                if product_result.get("calculation_status") == "computed":
                    return product_result
        if contract.get("calculation_mode") in {"database_replacement", "ratio_replacement", "fuel_switch", "transport_switch"} and _has_literature_factor_parameters(contract):
            return _execute_literature_factor_replacement(
                contract,
                base=base,
                records=records,
                baseline_total=baseline_total,
                mapping={
                    **mapping,
                    "status": "parameter_mapped",
                    "reason": (
                        mapping.get("reason")
                        or "source-backed product_or_route_scope_factor_without_row_binding"
                    ),
                },
            )
        return {**base, "calculation_status": "not_computed", "not_computed_reason": "no_affected_baseline_record"}
    baseline_intensity = _weighted_baseline_intensity(affected_records, project=project, database=database, method=method)
    candidate_results = []
    for cand in candidates[:8]:
        intensity = _activity_intensity(cand, project=project, database=database, method=method)
        if intensity is None or baseline_intensity is None:
            continue
        improvement = max(0.0, (baseline_intensity - intensity) / baseline_intensity)
        candidate_results.append({**cand, "unit_impact": intensity, "baseline_unit_impact": baseline_intensity, "improvement_ratio": improvement})
    if not candidate_results:
        if contract.get("calculation_mode") in {"database_replacement", "ratio_replacement", "fuel_switch", "transport_switch"} and _has_literature_factor_parameters(contract):
            return _execute_literature_factor_replacement(
                contract,
                base=base,
                records=records,
                baseline_total=baseline_total,
                mapping={
                    **mapping,
                    "status": "parameter_mapped",
                    "reason": "candidate_lcia_failed; using source-claimed replacement ratio and relative impact parameter",
                },
            )
        return {**base, "calculation_status": "not_computed", "not_computed_reason": "candidate_lcia_failed_or_not_lower_impact"}
    candidate = max(candidate_results, key=lambda c: float(c.get("improvement_ratio") or 0))
    if (
        contract.get("calculation_mode") in {"fuel_switch", "transport_switch"}
        and not _candidate_unit_compatible_with_records(contract, candidate, affected_records)
    ):
        if _has_literature_factor_parameters(contract):
            return _execute_literature_factor_replacement(
                contract,
                base=base,
                records=records,
                baseline_total=baseline_total,
                mapping={
                    **mapping,
                    "status": "parameter_mapped",
                    "reason": (
                        "database_candidate_unit_or_service_incompatible_with_foreground_exchange; "
                        "using source-claimed replacement ratio and relative impact parameter"
                    ),
                    "candidate_results": candidate_results[:8],
                },
            )
        return {
            **base,
            "calculation_status": "not_computed",
            "not_computed_reason": "candidate_unit_or_service_incompatible_without_conversion_parameter",
        }
    if str(contract.get("target_scope") or "") == "product_composition" and contract.get("calculation_mode") == "ratio_replacement":
        product_result = _execute_product_composition_replacement(
            contract,
            base=base,
            records=records,
            case_model=case_model,
            baseline_total=baseline_total,
            candidate=candidate,
            candidate_results=candidate_results,
        )
        if product_result.get("calculation_status") == "computed":
            return product_result
    if float(candidate.get("improvement_ratio") or 0) <= 0:
        if contract.get("calculation_mode") in {"database_replacement", "ratio_replacement", "fuel_switch", "transport_switch"} and _has_literature_factor_parameters(contract):
            fallback_mapping = {
                **mapping,
                "status": "parameter_mapped",
                "reason": "database_candidate_not_lower_than_baseline; using source-claimed replacement ratio and relative impact parameter",
                "candidate_results": candidate_results[:8],
            }
            return _execute_literature_factor_replacement(
                contract,
                base=base,
                records=records,
                baseline_total=baseline_total,
                mapping=fallback_mapping,
            )
        return {**base, "calculation_status": "not_computed", "not_computed_reason": "candidate_not_lower_than_baseline"}
    ratio_levels = _replacement_ratio_level_inputs(contract)
    impacted = _affected_impact(contract, records)
    levels = []
    for interval, ratio, bundle in ratio_levels:
        reduction = impacted * float(candidate.get("improvement_ratio") or 0) * ratio
        improvement = float(candidate.get("improvement_ratio") or 0)
        levels.append(_level_result(
            label=f"{ratio:g} replacement ratio",
            reduction=reduction,
            baseline_total=baseline_total,
            parameter_value=ratio,
            parameter_multiplier=1.0 - improvement * ratio,
            interval=interval,
            parameter_bundle=bundle,
        ))
    best = max(levels, key=lambda r: r["impact_reduction_percent"], default=None)
    return {
        **base,
        "calculation_status": "computed",
        "calculation_basis": "candidate_unit_lcia_compared_to_baseline_provider_unit_lcia",
        "affected_baseline_impact": impacted,
        "selected_candidate": candidate,
        "levels": levels,
        **_best_fields(best),
    }


def _execute_product_composition_replacement(
    contract: dict[str, Any],
    *,
    base: dict[str, Any],
    records: dict[str, dict[str, Any]],
    case_model: dict[str, Any],
    baseline_total: float,
    candidate: dict[str, Any],
    candidate_results: list[dict[str, Any]],
) -> dict[str, Any]:
    impacted = _affected_impact(contract, records)
    candidate_intensity = _candidate_unit_impact(candidate)
    product_quantity = _functional_unit_quantity_for_candidate(case_model, candidate)
    if candidate_intensity is None or product_quantity is None or product_quantity <= 0 or impacted <= 0:
        return {**base, "calculation_status": "not_computed", "not_computed_reason": "product_composition_quantity_or_candidate_intensity_missing"}
    baseline_scope_intensity = impacted / product_quantity
    improvement = max(0.0, (baseline_scope_intensity - candidate_intensity) / baseline_scope_intensity) if baseline_scope_intensity > 0 else 0.0
    if improvement <= 0:
        return {**base, "calculation_status": "not_computed", "not_computed_reason": "product_composition_candidate_not_lower_than_baseline_scope"}
    levels = []
    for interval, ratio, bundle in _replacement_ratio_level_inputs(contract):
        baseline_replaced_impact = impacted * ratio
        substitute_impact = candidate_intensity * product_quantity * ratio
        reduction = max(0.0, baseline_replaced_impact - substitute_impact)
        levels.append(_level_result(
            label=f"{ratio:g} product composition replacement",
            reduction=reduction,
            baseline_total=baseline_total,
            parameter_value=ratio,
            parameter_multiplier=1.0 - (reduction / impacted if impacted else 0.0),
            interval=interval,
            parameter_bundle=bundle,
        ) | {
            "replacement_ratio": ratio,
            "product_quantity": product_quantity,
            "candidate_unit_impact": candidate_intensity,
            "baseline_scope_unit_impact": baseline_scope_intensity,
            "baseline_replaced_impact": baseline_replaced_impact,
            "substitute_impact": substitute_impact,
        })
    best = max(levels, key=lambda r: r["impact_reduction_percent"], default=None)
    return {
        **base,
        "calculation_status": "computed",
        "calculation_basis": "product_composition_database_candidate_compared_to_baseline_material_scope_per_functional_unit",
        "affected_baseline_impact": impacted,
        "selected_candidate": candidate,
        "candidate_results": candidate_results[:8],
        "product_quantity_for_candidate_unit": product_quantity,
        "levels": levels,
        **_best_fields(best),
    }


def _execute_external_factor(contract: dict[str, Any], *, base: dict[str, Any], records: dict[str, dict[str, Any]], baseline_total: float) -> dict[str, Any]:
    impacted = _affected_impact(contract, records)
    paired = _literature_factor_level_inputs(contract)
    if paired:
        levels = []
        for interval, ratio, factor, bundle in paired:
            reduction = impacted * ratio * factor
            levels.append(_level_result(
                label=f"{ratio:g} external replacement share; {factor * 100:g}% relative impact reduction",
                reduction=reduction,
                baseline_total=baseline_total,
                parameter_value=ratio,
                parameter_multiplier=1.0 - ratio * factor,
                interval=interval,
                parameter_bundle=bundle,
            ) | {
                "replacement_ratio": ratio,
                "relative_impact_reduction_percent": factor * 100.0,
                "literature_factor_multiplier": 1.0 - ratio * factor,
            })
        best = max(levels, key=lambda r: r["impact_reduction_percent"], default=None)
        return {
            **base,
            "calculation_status": "computed",
            "calculation_basis": "external_or_literature_relative_factor_applied_to_baseline_contribution",
            "affected_baseline_impact": impacted,
            "levels": levels,
            "human_review_required": True,
            **_best_fields(best),
        }
    factors = _external_factor_level_inputs(contract)
    if not factors:
        return {**base, "calculation_status": "not_computed", "not_computed_reason": "not_computable_missing_parameter"}
    levels = [
        _level_result(
            label=f"{pct:g}% external factor",
            reduction=impacted * pct / 100.0,
            baseline_total=baseline_total,
            parameter_value=pct,
            parameter_multiplier=1.0 - pct / 100.0,
            interval=interval,
            parameter_bundle=bundle,
        )
        for interval, pct, bundle in factors
    ]
    best = max(levels, key=lambda r: r["impact_reduction_percent"], default=None)
    return {
        **base,
        "calculation_status": "computed",
        "calculation_basis": "external_or_literature_reduction_factor_applied_to_baseline_contribution",
        "affected_baseline_impact": impacted,
        "levels": levels,
        **_best_fields(best),
    }


def _execute_literature_factor_replacement(
    contract: dict[str, Any],
    *,
    base: dict[str, Any],
    records: dict[str, dict[str, Any]],
    baseline_total: float,
    mapping: dict[str, Any],
) -> dict[str, Any]:
    affected_ids = _literature_factor_affected_record_ids(contract, records)
    impacted = _affected_impact({**contract, "affected_record_ids": affected_ids}, records)
    paired = _literature_factor_level_inputs(contract)
    ratios = [row[1] for row in paired]
    factors = [row[2] for row in paired]
    if not ratios:
        return {**base, "calculation_status": "not_computed", "not_computed_reason": "not_computable_missing_replacement_ratio"}
    if not factors:
        return {**base, "calculation_status": "not_computed", "not_computed_reason": "not_computable_missing_relative_impact_factor"}
    levels = []
    for interval, ratio, factor, bundle in paired:
        reduction = impacted * ratio * factor
        levels.append(_level_result(
            label=f"{ratio:g} replacement ratio; {factor * 100:g}% relative impact reduction",
            reduction=reduction,
            baseline_total=baseline_total,
            parameter_value=ratio,
            parameter_multiplier=1.0 - ratio * factor,
            interval=interval,
            parameter_bundle=bundle,
        ) | {
            "replacement_ratio": ratio,
            "relative_impact_reduction_percent": factor * 100.0,
            "literature_factor_multiplier": 1.0 - ratio * factor,
        })
    best = max(levels, key=lambda r: r["impact_reduction_percent"], default=None)
    return {
        **base,
        "affected_record_ids": affected_ids,
        "baseline_record_ids": affected_ids,
        "calculation_status": "computed",
        "calculation_basis": "literature_relative_impact_factor_applied_to_baseline_contribution_without_database_substitute",
        "mapping_status": mapping.get("status") or "no_database_candidate",
        "mapping_reason": mapping.get("reason") or "no accepted database candidate; used source-claimed relative impact factor",
        "affected_baseline_impact": impacted,
        "levels": levels,
        "human_review_required": True,
        **_best_fields(best),
    }


def _replacement_ratios(contract: dict[str, Any]) -> list[float]:
    if contract.get("calculation_mode") == "database_replacement":
        ratios = [float(x) for x in contract.get("parameters", {}).get("replacement_ratios") or []]
        return ratios or [1.0]
    return [float(x) for x in contract.get("parameters", {}).get("replacement_ratios") or []]


def _literature_factor_affected_record_ids(contract: dict[str, Any], records: dict[str, dict[str, Any]]) -> list[str]:
    ids = [str(rid) for rid in contract.get("affected_record_ids") or [] if str(rid) in records]
    if str(contract.get("calculation_mode") or "") != "fuel_switch":
        return ids
    out = list(ids)
    for rid, record in records.items():
        if not _is_generated_combustion_emission_for_any_parent(str(rid), ids, record):
            continue
        if rid not in out:
            out.append(rid)
    return out


def _is_generated_combustion_emission_for_any_parent(
    record_id: str,
    parent_ids: list[str],
    record: dict[str, Any],
) -> bool:
    if not any(record_id.startswith(f"{parent}_") for parent in parent_ids):
        return False
    text = " ".join(str(record.get(key) or "").lower() for key in ["flow_name", "flow_type", "flow_class", "exchange_type"])
    if "combustion" not in text:
        return False
    return "co2" in text or "carbon dioxide" in text or str(record.get("exchange_type") or "").lower() == "biosphere"


def _amount_level_inputs(contract: dict[str, Any]) -> list[tuple[str, float, dict[str, Any]]]:
    bundled = []
    for interval, bundle in _parameter_interval_bundles(contract).items():
        value = _bundle_parameter_value(bundle, ["reduction_percent", "emission_reduction_percent", "consumption_reduction_percent"])
        if value is not None:
            bundled.append((interval, value, bundle))
    if bundled:
        return bundled
    return [(f"level_{i+1}", float(x), {}) for i, x in enumerate(contract.get("parameters", {}).get("reduction_percents") or [])]


def _external_factor_level_inputs(contract: dict[str, Any]) -> list[tuple[str, float, dict[str, Any]]]:
    bundled = []
    for interval, bundle in _parameter_interval_bundles(contract).items():
        value = _bundle_parameter_value(bundle, ["external_reduction_percent", "reduction_percent"])
        if value is not None:
            bundled.append((interval, value, bundle))
    if bundled:
        return bundled
    return [(f"level_{i+1}", float(x), {}) for i, x in enumerate(contract.get("parameters", {}).get("external_reduction_percents") or [])]


def _replacement_ratio_level_inputs(contract: dict[str, Any]) -> list[tuple[str, float, dict[str, Any]]]:
    bundled = []
    for interval, bundle in _parameter_interval_bundles(contract).items():
        value = _bundle_parameter_value(bundle, ["replacement_ratio", "energy_replacement_share", "mode_shift_share"])
        if value is not None:
            bundled.append((interval, value, bundle))
    if bundled:
        return bundled
    if contract.get("calculation_mode") == "database_replacement":
        return [("all", 1.0, {})]
    return [(f"level_{i+1}", float(x), {}) for i, x in enumerate(contract.get("parameters", {}).get("replacement_ratios") or [])]


def _literature_factor_level_inputs(contract: dict[str, Any]) -> list[tuple[str, float, float, dict[str, Any]]]:
    bundled = []
    for interval, bundle in _parameter_interval_bundles(contract).items():
        ratio = _bundle_parameter_value(bundle, ["replacement_ratio", "energy_replacement_share", "mode_shift_share"])
        factor_pct = _bundle_parameter_value(bundle, [
            "relative_impact_reduction_percent",
            "impact_reduction_percent",
            "substitute_reduction_percent",
            "replacement_reduction_percent",
            "relative_ghg_reduction_percent",
            "ghg_reduction_percent",
        ])
        intensity_ratio = _bundle_parameter_value(bundle, [
            "substitute_intensity_ratio",
            "relative_intensity_ratio",
            "replacement_intensity_ratio",
            "substitute_unit_impact_ratio",
            "relative_unit_impact_ratio",
        ])
        factor = None
        if factor_pct is not None:
            factor = min(1.0, factor_pct / 100.0)
        elif intensity_ratio is not None:
            factor = max(0.0, 1.0 - intensity_ratio)
        elif _has_direct_burden_displacement_factor(contract):
            factor = 1.0
        if ratio is not None and factor is not None:
            bundled.append((interval, ratio, factor, bundle))
    if bundled:
        return bundled

    ratios = _replacement_ratios(contract)
    factors = _relative_reduction_factors(contract)
    if not factors:
        factors = _absolute_intensity_reduction_factors(contract)
    if not factors and _has_direct_burden_displacement_factor(contract):
        factors = [1.0]
    out = []
    for idx, ratio in enumerate(ratios):
        factor = factors[idx] if idx < len(factors) else (factors[-1] if factors else None)
        if factor is not None:
            out.append((f"level_{idx+1}", ratio, factor, {}))
    return out


def _parameter_interval_bundles(contract: dict[str, Any]) -> dict[str, dict[str, Any]]:
    params = contract.get("parameters") if isinstance(contract.get("parameters"), dict) else {}
    intervals = params.get("parameter_intervals") if isinstance(params.get("parameter_intervals"), dict) else {}
    return {
        str(interval): bundle
        for interval, bundle in intervals.items()
        if isinstance(bundle, dict)
    }


def _bundle_parameter_value(bundle: dict[str, Any], names: list[str]) -> float | None:
    params = bundle.get("parameters") if isinstance(bundle.get("parameters"), dict) else {}
    wanted = {name.lower() for name in names}
    for key, payload in params.items():
        key_text = str(key or "").lower()
        if _parameter_name_matches(key_text, wanted):
            if isinstance(payload, dict):
                try:
                    return float(payload.get("value"))
                except Exception:
                    return None
    top_name = str(bundle.get("parameter_name") or "").lower()
    if _parameter_name_matches(top_name, wanted):
        try:
            return float(bundle.get("value"))
        except Exception:
            return None
    return None


def _parameter_name_matches(item_name: str, wanted: set[str]) -> bool:
    if item_name in wanted or any(item_name.endswith(name) for name in wanted):
        return True
    return any(_is_percent_reduction_parameter_name(name) for name in wanted) and _is_percent_reduction_parameter_name(item_name)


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


def _has_literature_factor_parameters(contract: dict[str, Any]) -> bool:
    return bool(
        _relative_reduction_factors(contract)
        or _absolute_intensity_reduction_factors(contract)
        or _has_direct_burden_displacement_factor(contract)
    )


def _has_direct_burden_displacement_factor(contract: dict[str, Any]) -> bool:
    params = contract.get("parameters", {}) if isinstance(contract.get("parameters"), dict) else {}
    try:
        return float(params.get("direct_burden_displacement_factor") or 0) > 0
    except Exception:
        return False


def _relative_reduction_factors(contract: dict[str, Any]) -> list[float]:
    params = contract.get("parameters", {}) if isinstance(contract.get("parameters"), dict) else {}
    out: list[float] = []
    for pct in params.get("relative_impact_reduction_percents") or []:
        try:
            value = float(pct)
        except Exception:
            continue
        if 0 <= value <= 200:
            out.append(min(1.0, value / 100.0))
    if out:
        return out
    for ratio in params.get("substitute_intensity_ratios") or []:
        try:
            value = float(ratio)
        except Exception:
            continue
        if 0 <= value <= 1:
            out.append(max(0.0, 1.0 - value))
    return out


def _absolute_intensity_reduction_factors(contract: dict[str, Any]) -> list[float]:
    params = contract.get("parameters", {}) if isinstance(contract.get("parameters"), dict) else {}
    intensity_rows = params.get("substitute_absolute_intensities") or []
    if not intensity_rows:
        return []
    impacted = _contract_affected_impact_from_params(contract)
    amount = _contract_affected_amount_from_params(contract)
    if impacted is None or amount is None or amount <= 0:
        return []
    baseline_intensity = impacted / amount
    if baseline_intensity <= 0:
        return []
    values: list[float] = []
    for row in intensity_rows:
        if not isinstance(row, dict):
            continue
        unit = str(row.get("unit") or "").lower()
        for raw in row.get("values") or []:
            try:
                substitute = _normalize_absolute_intensity_to_record_unit(float(raw), unit)
            except Exception:
                continue
            factor = (baseline_intensity - substitute) / baseline_intensity
            values.append(min(1.0, max(0.0, factor)))
    return values


def _contract_affected_impact_from_params(contract: dict[str, Any]) -> float | None:
    flows = ((contract.get("parameters") or {}).get("baseline_flows") or [])
    impacts = []
    for row in flows:
        if not isinstance(row, dict):
            continue
        try:
            impacts.append(float(row.get("impact") or 0))
        except Exception:
            pass
    return sum(impacts) if impacts else None


def _contract_affected_amount_from_params(contract: dict[str, Any]) -> float | None:
    flows = ((contract.get("parameters") or {}).get("baseline_flows") or [])
    amounts = []
    for row in flows:
        if not isinstance(row, dict):
            continue
        try:
            value = row.get("amount")
            if value is None:
                value = row.get("converted_amount")
            amounts.append(abs(float(value)))
        except Exception:
            pass
    return sum(amounts) if amounts else None


def _normalize_absolute_intensity_to_record_unit(value: float, unit: str) -> float:
    # The baseline scope intensity is impact per foreground exchange amount.
    # Most LLM/source claims arrive as kg CO2-eq per kg or per tonne. Convert
    # common tonne claims to per kg; otherwise keep the numeric unit as stated.
    text = unit.lower()
    if "/t" in text or "per tonne" in text or "per metric ton" in text or "kg co2e/t" in text or "kg co2-eq/t" in text:
        return value / 1000.0
    return value


def _affected_impact(contract: dict[str, Any], records: dict[str, dict[str, Any]]) -> float:
    ids = [str(rid) for rid in contract.get("affected_record_ids") or [] if str(rid) in records]
    if ids:
        return sum(float(records[rid].get("impact") or 0) for rid in ids)
    params = contract.get("parameters") if isinstance(contract.get("parameters"), dict) else {}
    for key in ["product_scope_baseline_impact", "scope_baseline_impact"]:
        try:
            value = float(params.get(key) or contract.get(key) or 0.0)
        except Exception:
            value = 0.0
        if value > 0:
            return value
    return 0.0


def _candidate_unit_compatible_with_records(
    contract: dict[str, Any],
    candidate: dict[str, Any],
    records: list[dict[str, Any]],
) -> bool:
    mode = str(contract.get("calculation_mode") or "")
    if mode not in {"fuel_switch", "transport_switch"}:
        return True
    candidate_dim = _unit_dimension(candidate.get("unit") or candidate.get("reference_unit") or candidate.get("provider_unit"))
    record_dims = [
        _unit_dimension(record.get("provider_unit") or record.get("unit") or record.get("units"))
        for record in records
    ]
    record_dims = [dim for dim in record_dims if dim]
    if not candidate_dim or not record_dims:
        return False
    if mode == "transport_switch":
        return candidate_dim == "transport" and all(dim == "transport" for dim in record_dims)
    if mode == "fuel_switch":
        # Brightway foreground rebuilding can safely swap only service-compatible
        # exchanges. Energy-equivalent fuel switches across mass/volume/energy
        # units need an explicit LHV/intensity parameter and are handled by the
        # literature-factor executor instead of a raw provider swap.
        return all(dim == candidate_dim for dim in record_dims)
    return True


def _unit_dimension(unit: Any) -> str:
    text = str(unit or "").strip().lower().replace("_", " ").replace("-", " ")
    if not text:
        return ""
    if any(token in text for token in ["ton kilometer", "tonne kilometer", "tkm", "t km"]):
        return "transport"
    if text in {"kilogram", "kg", "gram", "g", "ton", "tonne", "metric ton", "metric tonne"}:
        return "mass"
    if text in {"megajoule", "mj", "gigajoule", "gj", "kilowatt hour", "kilowatt-hour", "kwh", "mwh", "megawatt hour"}:
        return "energy"
    if text in {"cubic meter", "cubic metre", "m3", "m^3", "nm3", "normal cubic meter"}:
        return "volume"
    if "kilometer" in text or "kilometre" in text:
        return "distance"
    return text


def _weighted_baseline_intensity(records: list[dict[str, Any]], *, project: str | None, database: str | None, method: Any) -> float | None:
    intensities = []
    weights = []
    for record in records:
        intensity = _activity_intensity({
            "database": database,
            "activity_id": record.get("provider_id"),
            "name": record.get("provider_name"),
            "reference_product": record.get("reference_product"),
            "location": record.get("provider_location"),
        }, project=project, database=database, method=method)
        if intensity is None:
            continue
        weight = abs(float(record.get("impact") or 0)) or 1.0
        intensities.append(intensity * weight)
        weights.append(weight)
    if not intensities or not weights:
        return None
    return sum(intensities) / sum(weights)


@lru_cache(maxsize=4096)
def _activity_intensity_cached(project: str, database: str, activity_id: str, name: str, ref: str, location: str, method_key: tuple[str, ...]) -> float | None:
    try:
        import bw2calc as bc
        import bw2data as bd

        if project:
            bd.projects.set_current(project)
        method = method_key or ("IPCC 2021", "climate change", "global warming potential (GWP100)")
        db = bd.Database(database)
        act = None
        if activity_id:
            try:
                act = bd.get_activity((database, activity_id))
            except Exception:
                act = None
        if act is None:
            for candidate in db:
                if name and candidate.get("name") != name:
                    continue
                if ref and candidate.get("reference product") != ref:
                    continue
                if location and candidate.get("location") != location:
                    continue
                act = candidate
                break
        if act is None:
            return None
        lca = bc.LCA({act: 1}, method)
        lca.lci()
        lca.lcia()
        return float(lca.score)
    except Exception:
        return None


def _activity_intensity(candidate: dict[str, Any], *, project: str | None, database: str | None, method: Any) -> float | None:
    db = str(candidate.get("database") or database or "")
    if not db:
        return None
    return _activity_intensity_cached(
        str(project or ""),
        db,
        str(candidate.get("activity_id") or candidate.get("code") or ""),
        str(candidate.get("name") or ""),
        str(candidate.get("reference_product") or ""),
        str(candidate.get("location") or ""),
        _method_key(method),
    )


def _candidate_unit_impact(candidate: dict[str, Any]) -> float | None:
    for key in ["unit_impact", "impact"]:
        try:
            value = candidate.get(key)
            if value not in (None, ""):
                return float(value)
        except Exception:
            continue
    return None


def _functional_unit_quantity_for_candidate(case_model: dict[str, Any], candidate: dict[str, Any]) -> float | None:
    amount, unit = _parse_functional_unit(case_model.get("functional_unit"))
    if amount is None:
        return None
    candidate_unit = str(candidate.get("unit") or "").lower()
    if candidate_unit in {"kilogram", "kg"}:
        if unit in {"kilogram", "kg"}:
            return amount
        if unit in {"tonne", "ton", "metric ton", "metric tonne"}:
            return amount * 1000.0
    if candidate_unit in {"tonne", "ton", "metric ton", "metric tonne"}:
        if unit in {"kilogram", "kg"}:
            return amount / 1000.0
        if unit in {"tonne", "ton", "metric ton", "metric tonne"}:
            return amount
    if candidate_unit in {"megajoule", "mj", "kilowatt hour", "kilowatt-hour", "kwh"}:
        return amount
    return amount


def _parse_functional_unit(value: Any) -> tuple[float | None, str]:
    import re

    text = str(value or "").strip().lower()
    match = re.search(r"([-+]?\d+(?:\.\d+)?)\s*([a-zA-Z]+)", text)
    if not match:
        return None, ""
    amount = float(match.group(1))
    unit = match.group(2)
    aliases = {
        "kg": "kilogram",
        "kilograms": "kilogram",
        "kilogram": "kilogram",
        "t": "tonne",
        "ton": "tonne",
        "tons": "tonne",
        "tonne": "tonne",
        "tonnes": "tonne",
        "mwh": "megawatt hour",
        "kwh": "kilowatt hour",
    }
    return amount, aliases.get(unit, unit)


def _method_key(method: Any) -> tuple[str, ...]:
    if isinstance(method, (list, tuple)):
        parts = tuple(str(x) for x in method if str(x))
        if parts:
            return parts
    return ("IPCC 2021", "climate change", "global warming potential (GWP100)")


def _infer_database(case_model: dict[str, Any], records: list[dict[str, Any]]) -> str:
    for record in records:
        key = record.get("input_key")
        if isinstance(key, list) and len(key) >= 2 and str(key[0]).strip():
            return str(key[0])
    copied = ((case_model.get("baseline_artifacts") or {}).get("copied") or {})
    for meta in copied.values():
        text = str(meta)
        if "ecoinvent-3.9.1-cutoff" in text:
            return "ecoinvent-3.9.1-cutoff"
    return "ecoinvent-3.9.1-cutoff"


def _level_result(
    *,
    label: str,
    reduction: float,
    baseline_total: float,
    parameter_value: float,
    parameter_multiplier: float,
    interval: str = "",
    parameter_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    optimized = baseline_total - reduction
    pct = _impact_reduction_percent(reduction, baseline_total)
    return {
        "label": label,
        "interval": interval,
        "parameter_value": parameter_value,
        "parameter_multiplier": max(0.0, parameter_multiplier),
        "parameter_bundle": parameter_bundle or {},
        "impact_reduction": reduction,
        "optimized_total_impact": optimized,
        "impact_reduction_percent": pct,
        "net_improvement": reduction > 1e-12,
    }


def _impact_reduction_percent(reduction: float, baseline_total: float) -> float:
    denom = abs(float(baseline_total or 0.0))
    if denom <= 1e-12:
        return 0.0
    return float(reduction or 0.0) / denom * 100.0


def _best_fields(best: dict[str, Any] | None) -> dict[str, Any]:
    if not best:
        return {}
    return {
        "selected_level": best.get("label"),
        "impact_reduction": best.get("impact_reduction"),
        "optimized_total_impact": best.get("optimized_total_impact"),
        "impact_reduction_percent": best.get("impact_reduction_percent"),
    }

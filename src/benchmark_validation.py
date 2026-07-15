from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover - PyYAML is available in normal runtime
    yaml = None


MASS_TO_KG = {
    "g": 0.001,
    "gram": 0.001,
    "grams": 0.001,
    "kg": 1.0,
    "kilogram": 1.0,
    "kilograms": 1.0,
    "t": 1000.0,
    "tonne": 1000.0,
    "tonnes": 1000.0,
    "metric ton": 1000.0,
    "metric tons": 1000.0,
    "kt": 1_000_000.0,
}

ENERGY_TO_MJ = {
    "j": 1.0e-6,
    "kj": 0.001,
    "mj": 1.0,
    "gj": 1000.0,
    "kwh": 3.6,
    "mwh": 3600.0,
}


def load_yaml_config(path: Path) -> dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to read benchmark YAML configs.")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _first_mapping(*values: Any) -> dict[str, Any]:
    for value in values:
        if isinstance(value, dict):
            return value
    return {}


def _first_text(*values: Any) -> str:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def case_id_from_config(config: dict[str, Any], fallback: str = "") -> str:
    runtime = _first_mapping(config.get("runtime_config"))
    benchmark = _first_mapping(config.get("benchmark_case"))
    return _first_text(
        runtime.get("case_id"),
        benchmark.get("case_id"),
        config.get("case_id"),
        config.get("experiment_name"),
        fallback,
    )


def functional_unit_from_config(config: dict[str, Any]) -> str:
    runtime = _first_mapping(config.get("runtime_config"))
    benchmark = _first_mapping(config.get("benchmark_case"))
    return _first_text(runtime.get("functional_unit"), benchmark.get("functional_unit"))


def parse_quantity_unit(text: str) -> tuple[float | None, str]:
    match = re.search(r"([-+]?\d+(?:\.\d+)?)\s*([A-Za-z][A-Za-z /_-]*)", text.strip())
    if not match:
        return None, ""
    unit = match.group(2).strip().lower()
    unit = re.split(r"[,;()]", unit)[0].strip()
    unit = unit.replace("_", " ")
    first = unit.split()[0] if unit else ""
    return float(match.group(1)), first


def functional_unit_mass_kg(config: dict[str, Any]) -> float | None:
    amount, unit = parse_quantity_unit(functional_unit_from_config(config))
    if amount is None:
        return None
    factor = MASS_TO_KG.get(unit)
    return amount * factor if factor is not None else None


def functional_unit_energy_mj(config: dict[str, Any]) -> float | None:
    amount, unit = parse_quantity_unit(functional_unit_from_config(config))
    if amount is None:
        return None
    factor = ENERGY_TO_MJ.get(unit)
    return amount * factor if factor is not None else None


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _normalize_unit(unit: str) -> str:
    text = unit.lower().strip()
    text = text.replace("co2-eq", "co2e").replace("co2 eq", "co2e").replace("co2-e", "co2e")
    text = text.replace("co₂", "co2")
    text = re.sub(r"\s+", " ", text)
    return text


def _co2_numerator_factor_to_kg(unit: str) -> float:
    first = re.split(r"[\s/]", unit.strip(), maxsplit=1)[0]
    if first in {"g", "gram", "grams"} or first.startswith("gco2"):
        return 0.001
    if first in {"t", "tonne", "tonnes"} or first.startswith("tco2"):
        return 1000.0
    return 1.0


def _lhv_mj_per_kg(config: dict[str, Any], source_ref: dict[str, Any]) -> float | None:
    for container in (
        source_ref,
        _first_mapping(config.get("validation")),
        _first_mapping(_first_mapping(config.get("validation")).get("fu_conversion")),
        _first_mapping(config.get("source_alignment_profile")).get("functional_unit"),
    ):
        if isinstance(container, dict):
            for key in ("lhv_mj_per_kg", "lower_heating_value_mj_per_kg", "energy_content_mj_per_kg"):
                out = _as_float(container.get(key))
                if out is not None:
                    return out
    return None


def convert_source_value_to_model_fu(
    source_ref: dict[str, Any],
    config: dict[str, Any],
) -> tuple[float | None, str, str]:
    value = _as_float(source_ref.get("value"))
    unit = _normalize_unit(str(source_ref.get("unit") or ""))
    if value is None:
        return None, "", "source_value_missing"
    if "%" in unit or "percent" in unit:
        return value, "%", "ok"

    fu_mass_kg = functional_unit_mass_kg(config)
    fu_energy_mj = functional_unit_energy_mj(config)

    # Carbon-intensity references on an energy basis.
    if "/mj" in unit or "per mj" in unit:
        per_mj_kg = value * _co2_numerator_factor_to_kg(unit)
        if fu_energy_mj is not None:
            return per_mj_kg * fu_energy_mj, "kg CO2-Eq per model FU", "ok"
        lhv = _lhv_mj_per_kg(config, source_ref)
        if fu_mass_kg is not None and lhv is not None:
            return per_mj_kg * lhv * fu_mass_kg, "kg CO2-Eq per model FU", "ok"
        return None, "", "missing_energy_basis_conversion"

    # Product-mass references.
    if "/1000 kg" in unit or "per 1000 kg" in unit:
        if fu_mass_kg is None:
            return None, "", "missing_model_mass_basis"
        return value * fu_mass_kg / 1000.0, "kg CO2-Eq per model FU", "ok"
    if "/kt" in unit or "per kt" in unit:
        if fu_mass_kg is None:
            return None, "", "missing_model_mass_basis"
        numerator_factor = _co2_numerator_factor_to_kg(unit)
        return value * numerator_factor * fu_mass_kg / 1_000_000.0, "kg CO2-Eq per model FU", "ok"
    if "/kg" in unit or "per kg" in unit:
        if fu_mass_kg is None:
            return None, "", "missing_model_mass_basis"
        factor = _co2_numerator_factor_to_kg(unit)
        return value * factor * fu_mass_kg, "kg CO2-Eq per model FU", "ok"
    if "/t" in unit or "/tonne" in unit or "per t" in unit or "per tonne" in unit:
        if fu_mass_kg is None:
            return None, "", "missing_model_mass_basis"
        numerator_factor = _co2_numerator_factor_to_kg(unit)
        return value * numerator_factor * fu_mass_kg / 1000.0, "kg CO2-Eq per model FU", "ok"

    if "/fu" in unit or "per fu" in unit:
        return value, "kg CO2-Eq per model FU", "ok"
    if unit.startswith("kg co2"):
        return value, "kg CO2-Eq per model FU", "ok"
    if unit.startswith("t co2"):
        return value * 1000.0, "kg CO2-Eq per model FU", "ok"
    return None, "", "unsupported_source_unit"


def _text_matches_any(text: str, patterns: list[Any]) -> bool:
    haystack = text.lower()
    return any(str(pattern).lower() in haystack for pattern in patterns)


def direct_co2_mass_from_result(result: dict[str, Any], source_ref: dict[str, Any]) -> tuple[float, list[dict[str, Any]]]:
    include_ids = {
        str(x)
        for x in (source_ref.get("include_record_ids") or source_ref.get("record_ids") or [])
    }
    exclude_ids = {str(x) for x in source_ref.get("exclude_record_ids") or []}
    include_patterns = list(source_ref.get("include_name_patterns") or [])
    exclude_patterns = list(source_ref.get("exclude_name_patterns") or [])
    rows: list[dict[str, Any]] = []
    total = 0.0

    for flow in result.get("flow_contributions") or []:
        if not isinstance(flow, dict):
            continue
        metadata = flow.get("metadata") if isinstance(flow.get("metadata"), dict) else {}
        record_id = str(metadata.get("record_id") or "")
        name = _first_text(flow.get("name"), metadata.get("provider_name"), metadata.get("biosphere_flow_name"))
        name_l = name.lower()
        if include_ids and record_id not in include_ids:
            continue
        if record_id in exclude_ids:
            continue
        if include_patterns and not _text_matches_any(name, include_patterns):
            continue
        if exclude_patterns and _text_matches_any(name, exclude_patterns):
            continue
        if not include_ids and not include_patterns:
            if "carbon dioxide" not in name_l or "carbon monoxide" in name_l:
                continue
            if str(metadata.get("exchange_type") or "").lower() != "biosphere":
                continue

        amount = _as_float(metadata.get("converted_amount"))
        unit = str(metadata.get("provider_unit") or metadata.get("unit") or flow.get("unit") or "").lower()
        if amount is None:
            amount = _as_float(flow.get("contribution_value"))
            unit = "kilogram"
        if amount is None:
            continue
        if unit in {"gram", "grams", "g"}:
            amount *= 0.001
        elif unit in {"tonne", "tonnes", "t"}:
            amount *= 1000.0
        rows.append({"record_id": record_id, "name": name, "amount_kg": amount})
        total += amount
    return total, rows


def direct_ghg_gwp100_from_result(result: dict[str, Any], source_ref: dict[str, Any]) -> tuple[float, list[dict[str, Any]]]:
    """Sum selected direct GHG contribution values from model LCIA output."""
    include_ids = {
        str(x)
        for x in (source_ref.get("include_record_ids") or source_ref.get("record_ids") or [])
    }
    exclude_ids = {str(x) for x in source_ref.get("exclude_record_ids") or []}
    include_patterns = list(source_ref.get("include_name_patterns") or [])
    exclude_patterns = list(source_ref.get("exclude_name_patterns") or [])
    default_names = ("carbon dioxide", "methane", "nitrous oxide", "dinitrogen monoxide")
    rows: list[dict[str, Any]] = []
    total = 0.0

    for flow in result.get("flow_contributions") or []:
        if not isinstance(flow, dict):
            continue
        metadata = flow.get("metadata") if isinstance(flow.get("metadata"), dict) else {}
        record_id = str(metadata.get("record_id") or "")
        name = _first_text(flow.get("name"), metadata.get("provider_name"), metadata.get("biosphere_flow_name"))
        name_l = name.lower()
        if include_ids and record_id not in include_ids:
            continue
        if record_id in exclude_ids:
            continue
        if include_patterns and not _text_matches_any(name, include_patterns):
            continue
        if exclude_patterns and _text_matches_any(name, exclude_patterns):
            continue
        if not include_ids and not include_patterns:
            if not any(term in name_l for term in default_names):
                continue
            if str(metadata.get("exchange_type") or "").lower() != "biosphere":
                continue

        contribution = _as_float(flow.get("contribution_value"))
        if contribution is None:
            continue
        rows.append(
            {
                "record_id": record_id,
                "name": name,
                "gwp100_contribution_kg_co2e": contribution,
                "amount": metadata.get("converted_amount"),
                "amount_unit": metadata.get("provider_unit") or metadata.get("unit"),
            }
        )
        total += contribution
    return total, rows


def partial_inventory_metric_result(repo: Path, case_id: str) -> tuple[dict[str, Any], str]:
    """Expose normalized foreground records for partial-inventory validation only."""
    bundle_path = repo / "artifacts" / "input" / f"pipeline_result_bundle_{case_id}.json"
    bundle = load_json(bundle_path)
    structured_lci = _first_mapping(bundle.get("structured_lci"))
    records = structured_lci.get("records") or []
    if not isinstance(records, list):
        return {}, ""

    flows: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        amount = _as_float(record.get("amount"))
        if amount is None:
            continue
        metadata = _first_mapping(record.get("metadata"))
        semantic_contract = _first_mapping(record.get("semantic_contract"), metadata.get("semantic_contract"))
        record_role = _first_text(record.get("record_role"), semantic_contract.get("record_role"))
        direction = _first_text(record.get("direction"), record.get("flow_type"))
        exchange_type = "biosphere" if record_role == "biosphere_emission" or direction == "emission" else "technosphere"
        flows.append(
            {
                "name": record.get("flow_name"),
                "contribution_value": amount,
                "metadata": {
                    "record_id": record.get("record_id"),
                    "exchange_type": exchange_type,
                    "converted_amount": amount,
                    "provider_unit": record.get("unit"),
                    "partial_inventory_metric_source": "normalized_foreground_inventory",
                },
            }
        )
    if not flows:
        return {}, ""
    return {
        "schema_version": "benchmark_partial_inventory_metric_result_v1",
        "partial_inventory_metric_only": True,
        "flow_contributions": flows,
    }, str(bundle_path)


def _model_intensity_per_kg(config: dict[str, Any], total_impact: float) -> float | None:
    mass = functional_unit_mass_kg(config)
    if mass and mass > 0:
        return total_impact / mass
    return None


def paired_comparison_compatibility(
    *,
    config: dict[str, Any],
    source_ref: dict[str, Any],
    baseline_config: dict[str, Any],
) -> dict[str, Any]:
    """Require an explicit full-LCIA boundary contract before pair arithmetic."""
    validation = _first_mapping(config.get("validation"))
    contract = _first_mapping(
        source_ref.get("paired_comparison_contract"),
        validation.get("paired_comparison_contract"),
    )
    if not contract:
        return {
            "status": "paired_comparison_contract_missing",
            "reason": "relative reduction requires an explicit same-boundary full-LCIA paired-comparison contract",
        }

    execution_status = _first_text(contract.get("execution_status"), contract.get("status")).lower()
    if execution_status not in {"executable", "approved", "pass"}:
        return {
            "status": "paired_comparison_boundary_contract_missing",
            "reason": "paired-comparison contract is not executable",
            "paired_comparison_contract": contract,
        }

    current_basis = _first_text(contract.get("current_result_basis")).lower()
    baseline_basis = _first_text(contract.get("baseline_result_basis")).lower()
    required_scope = _first_text(contract.get("required_metric_scope"), contract.get("comparison_scope")).lower()
    alignment = _first_text(contract.get("source_alignment_assertion")).lower()
    accepted_alignments = {
        "same_source_same_boundary",
        "harmonized_boundary_explicitly_reviewed",
    }
    if (
        required_scope != "full_lcia"
        or current_basis != "full_lcia"
        or baseline_basis != "full_lcia"
        or alignment not in accepted_alignments
    ):
        return {
            "status": "paired_comparison_boundary_contract_missing",
            "reason": "paired comparison must assert full LCIA on both sides and a reviewed source/boundary alignment",
            "paired_comparison_contract": contract,
        }

    baseline_validation = _first_mapping(baseline_config.get("validation"))
    baseline_primary_field = _first_text(
        _first_mapping(baseline_validation.get("source_reference_value")).get("comparison_field"),
        baseline_validation.get("comparison_output_field"),
    )
    baseline_declared_basis = _first_text(baseline_validation.get("model_result_basis")).lower()
    if baseline_primary_field and baseline_primary_field != "total_gwp100" and baseline_declared_basis != "full_lcia":
        return {
            "status": "paired_baseline_metric_not_full_lcia",
            "reason": "paired baseline is configured as a partial/direct metric rather than a full-LCIA result",
            "baseline_primary_comparison_field": baseline_primary_field,
            "paired_comparison_contract": contract,
        }

    return {
        "status": "ok",
        "paired_comparison_contract": contract,
    }


def relative_reduction_from_pair(
    *,
    repo: Path,
    config: dict[str, Any],
    case_id: str,
    source_ref: dict[str, Any],
    result: dict[str, Any],
) -> tuple[float | None, dict[str, Any]]:
    validation = _first_mapping(config.get("validation"))
    contract = _first_mapping(
        source_ref.get("paired_comparison_contract"),
        validation.get("paired_comparison_contract"),
    )
    baseline_case = _first_text(
        source_ref.get("baseline_case_id"),
        source_ref.get("paired_baseline_case_id"),
        contract.get("baseline_case_id"),
        _first_mapping(config.get("benchmark_case")).get("paired_case_id"),
    )
    if not baseline_case:
        return None, {"status": "missing_baseline_case_id"}

    baseline_config_path = repo / "benchmark_suite" / "configs" / f"{baseline_case}.yaml"
    baseline_config = load_yaml_config(baseline_config_path) if baseline_config_path.exists() else {}
    compatibility = paired_comparison_compatibility(
        config=config,
        source_ref=source_ref,
        baseline_config=baseline_config,
    )
    if compatibility.get("status") != "ok":
        return None, {
            **compatibility,
            "baseline_case_id": baseline_case,
            "baseline_config_path": str(baseline_config_path),
        }

    baseline_result_path = repo / "artifacts" / "results" / f"bw2_result_{baseline_case}_auditfixed.json"
    baseline_result = load_json(baseline_result_path)
    if not baseline_result:
        return None, {"status": "paired_result_missing", "baseline_case_id": baseline_case, "path": str(baseline_result_path)}

    current_total = _as_float(result.get("total_impact"))
    baseline_total = _as_float(baseline_result.get("total_impact"))
    if current_total is None or baseline_total is None:
        return None, {"status": "missing_model_totals", "baseline_case_id": baseline_case}

    current_intensity = _model_intensity_per_kg(config, current_total)
    baseline_intensity = _model_intensity_per_kg(baseline_config, baseline_total)
    if current_intensity is None or baseline_intensity is None or baseline_intensity == 0:
        return None, {"status": "missing_mass_normalized_intensity", "baseline_case_id": baseline_case}
    reduction = (baseline_intensity - current_intensity) / baseline_intensity * 100.0
    return reduction, {
        "status": "ok",
        "baseline_case_id": baseline_case,
        "baseline_result_path": str(baseline_result_path),
        "baseline_total_kg_co2e_per_fu": baseline_total,
        "current_total_kg_co2e_per_fu": current_total,
        "baseline_intensity_kg_co2e_per_kg": baseline_intensity,
        "current_intensity_kg_co2e_per_kg": current_intensity,
        "paired_comparison_contract": compatibility.get("paired_comparison_contract"),
    }


def contribution_share_checks(result: dict[str, Any], config: dict[str, Any]) -> list[dict[str, Any]]:
    validation = _first_mapping(config.get("validation"))
    checks = validation.get("flow_contribution_references") or []
    if not isinstance(checks, list):
        return []
    flows = [f for f in (result.get("flow_contributions") or []) if isinstance(f, dict)]
    out: list[dict[str, Any]] = []
    for check in checks:
        if not isinstance(check, dict):
            continue
        record_ids = {str(x) for x in check.get("record_ids") or []}
        name_patterns = list(check.get("name_patterns") or [])
        matched = []
        share = 0.0
        for flow in flows:
            meta = flow.get("metadata") if isinstance(flow.get("metadata"), dict) else {}
            rid = str(meta.get("record_id") or "")
            name = _first_text(flow.get("name"), meta.get("provider_name"))
            if record_ids and rid not in record_ids:
                continue
            if name_patterns and not _text_matches_any(name, name_patterns):
                continue
            flow_share = _as_float(flow.get("contribution_share")) or 0.0
            share += flow_share
            matched.append({"record_id": rid, "name": name, "share_percent": flow_share * 100.0})
        source_share = _as_float(check.get("source_share_percent"))
        error = abs(share * 100.0 - source_share) if source_share is not None else None
        out.append(
            {
                "label": check.get("label"),
                "model_share_percent": share * 100.0,
                "source_share_percent": source_share,
                "absolute_error_percent_points": error,
                "matched_flows": matched,
            }
        )
    return out


def stage_contribution_share_checks(result: dict[str, Any], config: dict[str, Any]) -> list[dict[str, Any]]:
    validation = _first_mapping(config.get("validation"))
    checks = validation.get("stage_contribution_references") or []
    if not isinstance(checks, list):
        return []
    stages = [row for row in (result.get("stage_contributions") or []) if isinstance(row, dict)]
    out: list[dict[str, Any]] = []
    for check in checks:
        if not isinstance(check, dict):
            continue
        stage_names = {str(x).lower() for x in check.get("stage_names") or []}
        name_patterns = list(check.get("name_patterns") or [])
        matched = []
        share = 0.0
        for stage in stages:
            name = _first_text(stage.get("name"), _first_mapping(stage.get("metadata")).get("stage"))
            if stage_names and name.lower() not in stage_names:
                continue
            if name_patterns and not _text_matches_any(name, name_patterns):
                continue
            stage_share = _as_float(stage.get("contribution_share")) or 0.0
            share += stage_share
            matched.append({"name": name, "share_percent": stage_share * 100.0})
        source_share = _as_float(check.get("source_share_percent"))
        error = abs(share * 100.0 - source_share) if source_share is not None else None
        out.append(
            {
                "label": check.get("label"),
                "model_share_percent": share * 100.0,
                "source_share_percent": source_share,
                "absolute_error_percent_points": error,
                "matched_stages": matched,
            }
        )
    return out


def _comparison_contract_summary(config: dict[str, Any]) -> dict[str, Any]:
    validation = _first_mapping(config.get("validation"))
    runtime = _first_mapping(config.get("runtime_config"))
    source_ref = _first_mapping(validation.get("source_reference_value"))
    mode = _first_text(
        validation.get("benchmark_comparison_mode"),
        config.get("benchmark_comparison_mode"),
        "unspecified",
    )
    runtime_status = _first_text(runtime.get("runtime_status"), "unspecified")
    comparison_field = _first_text(
        source_ref.get("comparison_field"),
        validation.get("comparison_output_field"),
    )
    paired_contract = _first_mapping(
        source_ref.get("paired_comparison_contract"),
        validation.get("paired_comparison_contract"),
    )
    paired_contract_status = _first_text(
        paired_contract.get("execution_status"),
        paired_contract.get("status"),
    )
    if mode == "exclude_from_direct_numeric_benchmark":
        readiness = "excluded_from_direct_numeric_benchmark"
    elif validation.get("direct_numeric_comparison_allowed") is False and comparison_field != "relative_reduction_percent":
        readiness = "direct_numeric_comparison_blocked_by_contract"
    elif runtime_status.startswith("blocked"):
        readiness = "blocked_by_runtime_or_allocation_contract"
    elif comparison_field == "relative_reduction_percent" and paired_contract_status.lower() not in {"executable", "approved", "pass"}:
        readiness = "paired_comparison_contract_blocked"
    elif source_ref and _first_text(source_ref.get("comparison_field"), validation.get("comparison_output_field")):
        readiness = "primary_numeric_comparison_configured"
    else:
        readiness = "needs_metric_or_contract_fix"
    return {
        "benchmark_comparison_mode": mode,
        "comparison_readiness": readiness,
        "runtime_status": runtime_status,
        "source_method_family": runtime.get("source_method_family"),
        "direct_numeric_comparison_allowed": validation.get("direct_numeric_comparison_allowed"),
        "target_selection_required": validation.get("target_selection_required"),
        "primary_comparison_field": comparison_field,
        "paired_comparison_contract_status": paired_contract_status,
        "additional_reference_count": len(_first_mapping(validation.get("additional_reference_results"))),
        "flow_contribution_reference_count": len(validation.get("flow_contribution_references") or []),
        "stage_contribution_reference_count": len(validation.get("stage_contribution_references") or []),
    }


def _reference_error_status(
    model_value: float | None,
    source_value: float | None,
    tolerance: dict[str, Any],
) -> tuple[float | None, str]:
    if model_value is None or source_value in (None, 0):
        return None, "not_computed"
    relative_error = abs(model_value - source_value) / abs(source_value) * 100.0
    return relative_error, comparison_status(relative_error, tolerance)


def _additional_reference_checks(
    *,
    repo: Path,
    config: dict[str, Any],
    case_id: str,
    result: dict[str, Any],
) -> list[dict[str, Any]]:
    validation = _first_mapping(config.get("validation"))
    refs = _first_mapping(validation.get("additional_reference_results"))
    tolerance = _first_mapping(validation.get("default_tolerance_policy"))
    checks: list[dict[str, Any]] = []
    for label, raw_ref in refs.items():
        if not isinstance(raw_ref, dict):
            continue
        ref = dict(raw_ref)
        field = _first_text(ref.get("comparison_field"))
        row: dict[str, Any] = {
            "label": label,
            "metric": ref.get("metric"),
            "comparison_output_field": field,
            "configured_status": ref.get("status"),
            "source_value": ref.get("value"),
            "source_value_unit": ref.get("unit"),
        }
        model_value: float | None = None
        model_unit = ""
        source_value_converted: float | None = None
        source_unit = ""
        calc_status = ""
        details: dict[str, Any] = {}
        if field == "direct_co2_mass":
            model_value, matched = direct_co2_mass_from_result(result, ref)
            model_unit = "kg CO2 per model FU"
            source_value_converted, source_unit, calc_status = convert_source_value_to_model_fu(ref, config)
            details["direct_co2_matched_rows"] = matched
        elif field == "direct_ghg_gwp100":
            model_value, matched = direct_ghg_gwp100_from_result(result, ref)
            model_unit = "kg CO2-Eq per model FU"
            source_value_converted, source_unit, calc_status = convert_source_value_to_model_fu(ref, config)
            details["direct_ghg_gwp100_matched_rows"] = matched
        elif field == "total_gwp100":
            model_value = _as_float(result.get("total_impact"))
            model_unit = _first_text(result.get("impact_unit"), "kg CO2-Eq") + " per model FU"
            source_value_converted, source_unit, calc_status = convert_source_value_to_model_fu(ref, config)
        elif field == "relative_reduction_percent":
            model_value, pair_details = relative_reduction_from_pair(
                repo=repo,
                config=config,
                case_id=case_id,
                source_ref=ref,
                result=result,
            )
            model_unit = "%"
            source_value_converted, source_unit, calc_status = convert_source_value_to_model_fu(ref, config)
            details["paired_case_comparison"] = pair_details
        else:
            calc_status = "declared_reference_no_model_adapter"
        relative_error, check_status = _reference_error_status(model_value, source_value_converted, tolerance)
        row.update(
            {
                "model_value": model_value,
                "model_value_unit": model_unit,
                "source_value_converted": source_value_converted,
                "source_value_converted_unit": source_unit,
                "relative_error_percent": relative_error,
                "comparison_status": check_status if relative_error is not None else calc_status,
                "calculation_details": details,
            }
        )
        checks.append(row)
    return checks


def comparison_status(relative_error_percent: float | None, tolerance: dict[str, Any]) -> str:
    if relative_error_percent is None:
        return "not_computed"
    warning = _as_float(tolerance.get("warning_threshold_percent")) or 30.0
    high = _as_float(tolerance.get("high_risk_threshold_percent")) or 50.0
    if relative_error_percent <= warning:
        return "within_warning_tolerance"
    if relative_error_percent <= high:
        return "outside_warning_within_high_risk_tolerance"
    return "outside_high_risk_tolerance"


def build_validation_report(
    *,
    repo: Path,
    config_path: Path,
    result_path: Path,
    run_label: str,
    case_id: str | None = None,
) -> dict[str, Any]:
    config = load_yaml_config(config_path)
    cid = case_id or case_id_from_config(config, config_path.stem)
    validation = _first_mapping(config.get("validation"))
    source_ref = validation.get("source_reference_value")
    source_ref = source_ref if isinstance(source_ref, dict) else {}
    selected_source_result = validation.get("selected_source_result") or config.get("selected_source_result")
    selected_source_result = selected_source_result if isinstance(selected_source_result, dict) else {}
    result = load_json(result_path)
    full_lcia_result_available = bool(result)

    model_value: float | None = None
    model_value_unit = ""
    source_value_converted: float | None = None
    source_value_converted_unit = ""
    conversion_status = ""
    comparison_field = _first_text(source_ref.get("comparison_field"), validation.get("comparison_output_field"))
    metric = _first_text(source_ref.get("metric"), comparison_field)
    calculation_details: dict[str, Any] = {}
    validation_input_basis = "bw2_lcia_result" if result else "missing"
    direct_numeric_allowed = validation.get("direct_numeric_comparison_allowed")

    # A direct or partial inventory benchmark remains auditable even when an
    # unrelated unresolved technosphere input prevents complete BW2 LCIA.
    # Never use this fallback for total GWP or relative-reduction comparisons.
    if not result and comparison_field == "direct_co2_mass":
        result, partial_inventory_path = partial_inventory_metric_result(repo, cid)
        if result:
            validation_input_basis = "normalized_foreground_inventory"
            calculation_details["partial_inventory_metric_source_path"] = partial_inventory_path

    if direct_numeric_allowed is False and comparison_field != "relative_reduction_percent":
        comp_status = "direct_numeric_comparison_not_allowed"
        calculation_details["blocked_by_validation_contract"] = {
            "direct_numeric_comparison_allowed": False,
            "reason": _first_text(
                selected_source_result.get("comparison_status"),
                validation.get("comparison_basis"),
                "YAML contract blocks direct numeric interpretation for this source result.",
            ),
        }
    elif not result:
        comp_status = "missing_result"
    elif comparison_field == "direct_co2_mass":
        model_value, matched_rows = direct_co2_mass_from_result(result, source_ref)
        model_value_unit = "kg CO2 per model FU"
        source_value_converted, source_value_converted_unit, conversion_status = convert_source_value_to_model_fu(
            source_ref, config
        )
        calculation_details["direct_co2_matched_rows"] = matched_rows
        comp_status = conversion_status if conversion_status != "ok" else "computed"
    elif comparison_field == "direct_ghg_gwp100":
        model_value, matched_rows = direct_ghg_gwp100_from_result(result, source_ref)
        model_value_unit = "kg CO2-Eq per model FU"
        source_value_converted, source_value_converted_unit, conversion_status = convert_source_value_to_model_fu(
            source_ref, config
        )
        calculation_details["direct_ghg_gwp100_matched_rows"] = matched_rows
        comp_status = conversion_status if conversion_status != "ok" else "computed"
    elif comparison_field == "relative_reduction_percent":
        model_value, pair_details = relative_reduction_from_pair(
            repo=repo,
            config=config,
            case_id=cid,
            source_ref=source_ref,
            result=result,
        )
        model_value_unit = "%"
        source_value_converted, source_value_converted_unit, conversion_status = convert_source_value_to_model_fu(
            source_ref, config
        )
        source_value_converted_unit = "%"
        calculation_details["paired_case_comparison"] = pair_details
        comp_status = conversion_status if pair_details.get("status") == "ok" else pair_details.get("status", "not_computed")
    elif comparison_field == "total_gwp100":
        model_value = _as_float(result.get("total_impact"))
        model_value_unit = _first_text(result.get("impact_unit"), "kg CO2-Eq") + " per model FU"
        source_value_converted, source_value_converted_unit, conversion_status = convert_source_value_to_model_fu(
            source_ref, config
        )
        comp_status = conversion_status if conversion_status != "ok" else "computed"
    elif source_ref:
        comp_status = "unsupported_comparison_field"
    elif selected_source_result:
        comp_status = _first_text(selected_source_result.get("comparison_status"), "source_result_selected_no_scalar_comparison")
    else:
        comp_status = "source_reference_missing"

    rel_error = None
    if model_value is not None and source_value_converted not in (None, 0):
        rel_error = abs(model_value - source_value_converted) / abs(source_value_converted) * 100.0
        comp_status = comparison_status(rel_error, _first_mapping(validation.get("default_tolerance_policy")))

    report_status = "ok"
    if comp_status in {
        "missing_result",
        "source_reference_missing",
        "unsupported_comparison_field",
        "missing_energy_basis_conversion",
        "missing_model_mass_basis",
        "unsupported_source_unit",
        "paired_result_missing",
        "missing_baseline_case_id",
        "missing_model_totals",
        "missing_mass_normalized_intensity",
        "paired_comparison_contract_missing",
        "paired_comparison_boundary_contract_missing",
        "paired_baseline_metric_not_full_lcia",
        "direct_numeric_comparison_not_allowed",
    }:
        report_status = "needs_review"

    return {
        "schema_version": "benchmark_case_validation_v3",
        "status": report_status,
        "comparison_status": comp_status,
        "case_id": cid,
        "run_label": run_label,
        "config_path": str(config_path),
        "result_path": str(result_path),
        "validation_type": validation.get("validation_type"),
        "comparison_output_field": comparison_field,
        "metric": metric,
        "functional_unit": functional_unit_from_config(config),
        "model_value": model_value,
        "model_value_unit": model_value_unit,
        "source_value": source_ref.get("value"),
        "source_value_unit": source_ref.get("unit"),
        "source_value_converted": source_value_converted,
        "source_value_converted_to_model_unit_basis": source_value_converted,
        "source_value_converted_unit": source_value_converted_unit,
        "relative_error_percent": rel_error,
        "source_reference": _first_mapping(config.get("source_reference")).get("reference"),
        "source_region_or_context": _first_mapping(config.get("geography")).get("source_region_or_context"),
        "known_mismatch_sources": validation.get("known_mismatch_sources") or [],
        "selected_source_result": selected_source_result,
        "comparison_contract": _comparison_contract_summary(config),
        "validation_input_basis": validation_input_basis,
        "full_lcia_result_available": full_lcia_result_available,
        "calculation_details": calculation_details,
        "flow_contribution_checks": contribution_share_checks(result, config) if result else [],
        "stage_contribution_checks": stage_contribution_share_checks(result, config) if result else [],
        "additional_reference_checks": _additional_reference_checks(
            repo=repo,
            config=config,
            case_id=cid,
            result=result,
        ) if result else [],
    }


def write_validation_outputs(report: dict[str, Any], json_path: Path, csv_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "case_id",
        "run_label",
        "status",
        "comparison_status",
        "comparison_output_field",
        "metric",
        "model_value",
        "model_value_unit",
        "source_value",
        "source_value_unit",
        "source_value_converted",
        "source_value_converted_unit",
        "relative_error_percent",
        "benchmark_comparison_mode",
        "comparison_readiness",
        "runtime_status",
        "source_reference",
        "source_region_or_context",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        row = {key: report.get(key) for key in fields}
        contract = _first_mapping(report.get("comparison_contract"))
        row["benchmark_comparison_mode"] = contract.get("benchmark_comparison_mode")
        row["comparison_readiness"] = contract.get("comparison_readiness")
        row["runtime_status"] = contract.get("runtime_status")
        writer.writerow(row)

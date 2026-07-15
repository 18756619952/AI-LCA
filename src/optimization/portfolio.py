from __future__ import annotations

from pathlib import Path
from typing import Any

from .io import write_json


def build_portfolios(*, results_doc: dict[str, Any], scenario_doc: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    scenarios = {s.get("scenario_id"): s for s in scenario_doc.get("scenarios") or [] if isinstance(s, dict)}
    results = results_doc.get("results") or []
    computed = [r for r in results if isinstance(r, dict) and r.get("calculation_status") == "computed"]
    portfolios = [
        _portfolio("strict_portfolio", "Strict executable portfolio", computed, scenarios, layer="strict", allow_proxy=False),
        _portfolio("scenario_portfolio", "Scenario-computable portfolio", computed, scenarios, layer="scenario", allow_proxy=True),
        _exploratory_portfolio(results, scenarios),
    ]
    doc = {
        "schema_version": "baseline_driven_optimization_portfolios_v1",
        "case_id": results_doc.get("case_id"),
        "baseline_total_impact": results_doc.get("baseline_total_impact"),
        "impact_unit": results_doc.get("impact_unit"),
        "portfolios": portfolios,
    }
    write_json(output_dir / "06_portfolios" / "portfolios.json", doc)
    return doc


def _portfolio(
    portfolio_id: str,
    name: str,
    results: list[dict[str, Any]],
    scenarios: dict[str, dict[str, Any]],
    *,
    layer: str,
    allow_proxy: bool,
) -> dict[str, Any]:
    selected = []
    seen_records: set[str] = set()
    for result in sorted(results, key=lambda r: float(r.get("impact_reduction_percent") or 0), reverse=True):
        scenario = scenarios.get(result.get("scenario_id"), {})
        if result.get("result_layer") != layer:
            continue
        if not allow_proxy and result.get("evidence_level") != "database_exact":
            continue
        if not allow_proxy and result.get("boundary_risk") != "low":
            continue
        record_ids = tuple(scenario.get("affected_record_ids") or [])
        if record_ids and any(rid in seen_records for rid in record_ids):
            continue
        selected.append(result)
        seen_records.update(record_ids)
    total_reduction_pct = sum(float(r.get("impact_reduction_percent") or 0) for r in selected)
    return {
        "portfolio_id": portfolio_id,
        "name": name,
        "result_layer": layer,
        "item_count": len(selected),
        "impact_reduction_percent_additive_estimate": total_reduction_pct,
        "items": [_item_summary(r, scenarios.get(r.get("scenario_id"), {})) for r in selected],
        "calculation_note": "Portfolio reduction is additive with record-overlap avoidance; use scenario assumptions for interpretation.",
    }


def _exploratory_portfolio(results: list[dict[str, Any]], scenarios: dict[str, dict[str, Any]]) -> dict[str, Any]:
    items = []
    for result in results:
        if not isinstance(result, dict):
            continue
        scenario = scenarios.get(result.get("scenario_id"), {})
        if result.get("calculation_status") == "computed" and result.get("result_layer") != "exploratory":
            continue
        if result.get("result_layer") == "strict":
            continue
        items.append({
            **_item_summary(result, scenario),
            "not_computed_reason": result.get("not_computed_reason") or "",
        })
    return {
        "portfolio_id": "exploratory_opportunity_portfolio",
        "name": "Exploratory opportunity portfolio",
        "result_layer": "exploratory",
        "item_count": len(items),
        "impact_reduction_percent_additive_estimate": None,
        "items": items,
        "calculation_note": "Exploratory items are not rolled into a quantified total unless computed with explicit assumptions.",
    }


def _item_summary(result: dict[str, Any], scenario: dict[str, Any]) -> dict[str, Any]:
    return {
        "scenario_id": result.get("scenario_id"),
        "name": scenario.get("name") or result.get("scenario_id"),
        "intervention_level": scenario.get("intervention_level"),
        "mechanism": scenario.get("mechanism"),
        "calculation_mode": result.get("calculation_mode"),
        "evidence_level": result.get("evidence_level"),
        "boundary_risk": result.get("boundary_risk"),
        "calculation_status": result.get("calculation_status"),
        "selected_level": result.get("selected_level"),
        "impact_reduction_percent": result.get("impact_reduction_percent"),
        "impact_reduction": result.get("impact_reduction"),
    }


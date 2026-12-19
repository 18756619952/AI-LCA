from __future__ import annotations

from pathlib import Path
import math
from typing import Any

from .flow_semantics import is_electricity_text, is_fuel_inventory_exchange, is_transport_service_exchange
from .io import verbose_report_outputs_enabled, write_csv, write_json


INTERVALS = ["conservative", "central", "ambitious"]


def build_optimization_intervals(
    *,
    case_model: dict[str, Any],
    scenario_doc: dict[str, Any],
    results_doc: dict[str, Any],
    compliance_doc: dict[str, Any],
    relationships_doc: dict[str, Any],
    output_dir: Path,
    project: str | None = None,
    database: str | None = None,
) -> dict[str, Any]:
    scenarios_by_sid = {
        s.get("scenario_id"): s for s in scenario_doc.get("scenarios") or [] if isinstance(s, dict)
    }
    results_by_sid = {
        r.get("scenario_id"): r for r in results_doc.get("results") or [] if isinstance(r, dict)
    }
    compliance_by_sid = {
        r.get("scenario_id"): r for r in compliance_doc.get("rows") or [] if isinstance(r, dict)
    }
    relationship_by_sid = {
        r.get("scenario_id"): r for r in relationships_doc.get("rows") or [] if isinstance(r, dict)
    }
    baseline_total = float(case_model.get("baseline_total_impact") or results_doc.get("baseline_total_impact") or 0)
    baseline_record_impacts = {
        str(r.get("record_id") or ""): float(r.get("impact") or 0)
        for r in case_model.get("records") or []
        if isinstance(r, dict) and r.get("record_id")
    }
    mapping_by_sid = _mapping_by_scenario(results_doc)
    interval_rows = []
    item_rows = []
    record_application_rows = []
    combined_pathways = []
    branch_rows = []
    for interval in INTERVALS:
        selected, branches = _select_interval_pathway(
            interval=interval,
            scenarios_by_sid=scenarios_by_sid,
            results_by_sid=results_by_sid,
            compliance_by_sid=compliance_by_sid,
            relationship_by_sid=relationship_by_sid,
            case_model=case_model,
            mapping_by_sid=mapping_by_sid,
            baseline_total=baseline_total,
            baseline_record_impacts=baseline_record_impacts,
            project=project,
            database=database,
        )
        combined = branches[0] if branches else _empty_combined_pathway(interval, baseline_total)
        reduction = combined["impact_reduction"]
        reduction_pct = combined["impact_reduction_percent"]
        optimized = combined["optimized_total_impact"]
        interval_rows.append({
            "interval": interval,
            "baseline_total_impact": baseline_total,
            "optimized_total_impact": optimized,
            "impact_reduction": reduction,
            "impact_reduction_percent": reduction_pct,
            "item_count": len(selected),
            "calculation_basis": combined.get("calculation_basis"),
            "calculation_status": combined.get("calculation_status"),
            "fallback_reason": combined.get("fallback_reason"),
            "selected_branch_id": combined.get("branch_id") or f"{interval}_default",
            "branch_count": len(branches),
        })
        combined_pathways.append(combined)
        for item in _dedupe_interval_items(combined.get("selected_items") or []):
            item_rows.append({"interval": interval, **item})
        for item in combined.get("applications") or []:
            record_application_rows.append({"interval": interval, **item})
        for branch in branches:
            branch_rows.append({
                "interval": interval,
                "branch_id": branch.get("branch_id"),
                "branch_type": branch.get("branch_type"),
                "branch_scenario_id": branch.get("branch_scenario_id"),
                "branch_scenario_name": branch.get("branch_scenario_name"),
                "item_count": len(branch.get("selected_items") or []),
                "impact_reduction_percent": branch.get("impact_reduction_percent"),
                "optimized_total_impact": branch.get("optimized_total_impact"),
                "calculation_status": branch.get("calculation_status"),
                "calculation_basis": branch.get("calculation_basis"),
                "fallback_reason": branch.get("fallback_reason"),
            })
    application_rows = _aggregate_application_rows(record_application_rows)
    exploratory = _exploratory_items(
        scenarios_by_sid=scenarios_by_sid,
        results_by_sid=results_by_sid,
        compliance_by_sid=compliance_by_sid,
        relationship_by_sid=relationship_by_sid,
    )
    computed_but_not_headline = _computed_but_not_headline_items(
        scenarios_by_sid=scenarios_by_sid,
        results_by_sid=results_by_sid,
        compliance_by_sid=compliance_by_sid,
        relationship_by_sid=relationship_by_sid,
        selected_scenario_ids={
            str(row.get("scenario_id") or "")
            for row in item_rows
            if isinstance(row, dict) and row.get("scenario_id")
        },
        selected_items=item_rows,
    )
    doc = {
        "schema_version": "baseline_driven_optimization_intervals_v1",
        "case_id": case_model.get("case_id"),
        "baseline_total_impact": baseline_total,
        "impact_unit": case_model.get("impact_unit"),
        "calculation_note": (
            "Headline results use conservative/central/ambitious pathway intervals. "
            "The conservative interval is the source-backed lower-implementation bound for computed scenarios, not a database-exact-only strict subset. "
            "Items are selected by methodology eligibility and relationship graph, then applied to a rebuilt Brightway foreground process for combined LCIA recalculation where possible. "
            "If Brightway recalculation is unavailable, a diagnostic fallback uses baseline foreground contribution multipliers and is labelled as fallback. "
            "Mutually exclusive and nested branches are not double-counted; sequential strategies are applied in pathway order."
        ),
        "intervals": interval_rows,
        "items": item_rows,
        "application_items": application_rows,
        "record_application_items": record_application_rows,
        "pathway_branches": branch_rows,
        "combined_pathways": combined_pathways,
        "exploratory_items": exploratory,
        "computed_but_not_headline_items": computed_but_not_headline,
    }
    report_dir = output_dir / "07_report"
    write_json(output_dir / "08_intervals" / "optimization_intervals.json", doc)
    write_json(output_dir / "05_lcia" / "combined_pathway_results.json", {"case_id": case_model.get("case_id"), "combined_pathways": combined_pathways})
    if verbose_report_outputs_enabled():
        write_json(report_dir / "optimization_intervals.json", doc)
        write_json(report_dir / "combined_pathway_results.json", {"case_id": case_model.get("case_id"), "combined_pathways": combined_pathways})
        write_csv(report_dir / "optimization_intervals.csv", interval_rows)
        write_csv(report_dir / "optimization_interval_items.csv", item_rows)
        write_csv(report_dir / "optimization_interval_application_items.csv", application_rows)
        write_csv(report_dir / "optimization_interval_record_applications.csv", record_application_rows)
        write_csv(report_dir / "optimization_pathway_branches.csv", branch_rows)
        write_csv(report_dir / "optimization_exploratory_items.csv", exploratory)
        write_csv(report_dir / "optimization_computed_but_not_headline_items.csv", computed_but_not_headline)
    return doc


def _aggregate_application_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        key = (str(row.get("interval") or ""), str(row.get("scenario_id") or row.get("name") or ""))
        if key not in grouped:
            grouped[key] = dict(row)
            grouped[key]["application_record_ids"] = []
            grouped[key]["application_record_count"] = 0
            grouped[key]["combined_application_statuses"] = []
        out = grouped[key]
        rid = str(row.get("record_id") or "")
        if rid and rid not in out["application_record_ids"]:
            out["application_record_ids"].append(rid)
        status = str(row.get("combined_application_status") or "")
        if status and status not in out["combined_application_statuses"]:
            out["combined_application_statuses"].append(status)
        out["application_record_count"] = len(out["application_record_ids"])
        for source_key, target_key in [
            ("combined_before_amount", "combined_before_amount_total"),
            ("combined_after_amount", "combined_after_amount_total"),
            ("combined_before_impact", "combined_before_impact_total"),
            ("combined_after_impact", "combined_after_impact_total"),
            ("combined_impact_reduction", "combined_impact_reduction_total"),
        ]:
            try:
                value = float(row.get(source_key))
            except Exception:
                continue
            out[target_key] = float(out.get(target_key) or 0.0) + value
    for out in grouped.values():
        out["application_record_ids"] = "; ".join(out.get("application_record_ids") or [])
        out["combined_application_statuses"] = "; ".join(out.get("combined_application_statuses") or [])
    return list(grouped.values())


def _select_interval_pathway(
    *,
    interval: str,
    scenarios_by_sid: dict[str, dict[str, Any]],
    results_by_sid: dict[str, dict[str, Any]],
    compliance_by_sid: dict[str, dict[str, Any]],
    relationship_by_sid: dict[str, dict[str, Any]],
    case_model: dict[str, Any],
    mapping_by_sid: dict[str, dict[str, Any]],
    baseline_total: float,
    baseline_record_impacts: dict[str, float],
    project: str | None,
    database: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidates = _interval_candidates(
        interval=interval,
        scenarios_by_sid=scenarios_by_sid,
        results_by_sid=results_by_sid,
        compliance_by_sid=compliance_by_sid,
        relationship_by_sid=relationship_by_sid,
    )
    branch_item_sets = _branch_item_sets(candidates, interval=interval)
    branches = []
    for branch_id, branch_type, branch_scenario, selected in branch_item_sets:
        combined = _recalculate_combined_pathway(
            interval=interval,
            selected=selected,
            case_model=case_model,
            mapping_by_sid=mapping_by_sid,
            baseline_total=baseline_total,
            baseline_record_impacts=baseline_record_impacts,
            project=project,
            database=database,
        )
        combined["branch_id"] = branch_id
        combined["branch_type"] = branch_type
        combined["branch_scenario_id"] = branch_scenario.get("scenario_id") if branch_scenario else ""
        combined["branch_scenario_name"] = branch_scenario.get("name") if branch_scenario else ""
        combined["selected_items"] = selected
        branches.append(combined)
    branches = [branch for branch in branches if _combined_pathway_is_net_improving(branch)]
    branches.sort(key=_branch_selection_key, reverse=True)
    selected = branches[0].get("selected_items") if branches else []
    return selected, branches


def _interval_candidates(
    *,
    interval: str,
    scenarios_by_sid: dict[str, dict[str, Any]],
    results_by_sid: dict[str, dict[str, Any]],
    compliance_by_sid: dict[str, dict[str, Any]],
    relationship_by_sid: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    candidates = []
    for sid, result in results_by_sid.items():
        if result.get("calculation_status") != "computed":
            continue
        compliance = compliance_by_sid.get(sid, {})
        if not _eligible_for_interval(interval, compliance, result):
            continue
        level = _level_for_interval(result, interval)
        if not level or not _level_has_positive_reduction(level, result):
            continue
        item = _item(sid, scenarios_by_sid, results_by_sid, compliance_by_sid, relationship_by_sid, interval=interval)
        if _headline_exclusion_reason(item, interval=interval):
            continue
        candidates.append(item)
    return candidates


def _branch_item_sets(candidates: list[dict[str, Any]], *, interval: str) -> list[tuple[str, str, dict[str, Any] | None, list[dict[str, Any]]]]:
    mutually_exclusive = sorted(
        [item for item in candidates if item.get("relationship_type") == "mutually_exclusive"],
        key=lambda r: _selection_key(r, interval),
        reverse=True,
    )
    non_branch_candidates = [item for item in candidates if item.get("relationship_type") != "mutually_exclusive"]
    branches: list[tuple[str, str, dict[str, Any] | None, list[dict[str, Any]]]] = []
    seen_branch_item_sets: set[tuple[str, ...]] = set()

    def append_branch(
        branch_id: str,
        branch_type: str,
        branch_scenario: dict[str, Any] | None,
        selected: list[dict[str, Any]],
    ) -> None:
        key = tuple(sorted(str(item.get("scenario_id") or "") for item in selected))
        if key in seen_branch_item_sets:
            return
        seen_branch_item_sets.add(key)
        branches.append((branch_id, branch_type, branch_scenario, selected))

    default_selected = _select_compatible_items(non_branch_candidates, interval=interval)
    append_branch(f"{interval}_default", "default", None, default_selected)

    for branch_item in mutually_exclusive:
        branch_items = [branch_item]
        for other in mutually_exclusive:
            if other is branch_item:
                continue
            if _item_compatible_with_selected_branch_items(other, branch_items):
                branch_items.append(other)
        compatible_pool = [
            item for item in non_branch_candidates
            if all(_items_compatible_with_branch(item, branch) for branch in branch_items)
        ]
        occupied_records = set().union(*(set(item.get("affected_record_ids") or []) for item in branch_items))
        selected = branch_items + _select_compatible_items(
            compatible_pool,
            interval=interval,
            occupied_records=occupied_records,
        )
        branch_id = f"{interval}_branch_{branch_item.get('scenario_id')}"
        append_branch(branch_id, "mutually_exclusive_pathway", branch_item, _pathway_order(selected))
    return branches


def _dedupe_interval_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        sid = str(item.get("scenario_id") or "")
        if not sid or sid in seen:
            continue
        seen.add(sid)
        rows.append(item)
    return rows


def _select_compatible_items(
    candidates: list[dict[str, Any]],
    *,
    interval: str,
    occupied_records: set[str] | None = None,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    occupied_nested_records: set[str] = set()
    occupied_nonsequential_records: set[str] = set(occupied_records or set())
    occupied_route_clusters: set[str] = set()
    for item in sorted(candidates, key=lambda r: _selection_key(r, interval), reverse=True):
        relationship = item.get("relationship_type")
        route_cluster = str(item.get("route_cluster_id") or "").strip()
        records = set(item.get("affected_record_ids") or [])
        if any(_items_route_or_product_conflict(item, other) for other in selected):
            continue
        if interval == "ambitious" and route_cluster and _is_route_level_literature_factor_item(item):
            if route_cluster in occupied_route_clusters:
                continue
            occupied_route_clusters.add(route_cluster)
        if relationship == "nested":
            if records & occupied_nested_records:
                continue
            occupied_nested_records.update(records)
        if relationship == "sequential" and not _sequential_item_compatible_with_selected(item, selected):
            continue
        if relationship != "sequential" and records & occupied_nonsequential_records:
            continue
        if relationship != "sequential":
            occupied_nonsequential_records.update(records)
        selected.append(item)
    return _pathway_order(selected)


def _items_compatible_with_branch(item: dict[str, Any], branch_item: dict[str, Any]) -> bool:
    if _items_route_or_product_conflict(item, branch_item):
        return False
    item_records = set(item.get("affected_record_ids") or [])
    branch_records = set(branch_item.get("affected_record_ids") or [])
    if not item_records & branch_records:
        return True
    return str(item.get("relationship_type") or "") == "sequential"


def _item_compatible_with_selected_branch_items(item: dict[str, Any], selected: list[dict[str, Any]]) -> bool:
    item_records = set(item.get("affected_record_ids") or [])
    if not item_records:
        return False
    for branch_item in selected:
        if _items_route_or_product_conflict(item, branch_item):
            return False
        branch_records = set(branch_item.get("affected_record_ids") or [])
        if not branch_records or item_records & branch_records:
            return False
    return True


def _sequential_item_compatible_with_selected(item: dict[str, Any], selected: list[dict[str, Any]]) -> bool:
    item_records = set(item.get("affected_record_ids") or [])
    for other in selected:
        if _items_route_or_product_conflict(item, other):
            return False
    if not item_records:
        return True
    for other in selected:
        other_records = set(other.get("affected_record_ids") or [])
        if not item_records & other_records:
            continue
        if 'coupled_energy_balance' in {item.get('calculation_mode'), other.get('calculation_mode')}:
            # No implicit ordering with an additional intervention on the same
            # carriers; coupled balance is compiled against explicit amounts.
            return False
        if _both_intensity_scaling_items(item, other):
            return False
        if not (_is_intensity_scaling_item(item) or _is_intensity_scaling_item(other)):
            return False
    return True


def _both_intensity_scaling_items(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return _is_intensity_scaling_item(left) and _is_intensity_scaling_item(right)


def _is_intensity_scaling_item(item: dict[str, Any]) -> bool:
    return str(item.get("calculation_mode") or "") in {"amount_scaling", "external_factor"}


def _items_route_or_product_conflict(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if _is_product_scope_factor_without_record_binding(left) or _is_product_scope_factor_without_record_binding(right):
        return True
    if not (_is_material_route_transform_item(left) and _is_material_route_transform_item(right)):
        return False
    left_scope = str(left.get("target_scope") or "")
    right_scope = str(right.get("target_scope") or "")
    if "product_composition" in {left_scope, right_scope}:
        left_product = str(left.get("target_product") or "").lower().strip()
        right_product = str(right.get("target_product") or "").lower().strip()
        return not (left_product and right_product and left_product != right_product)
    if not _same_product_or_material_scope(left, right):
        return False
    left_cluster = str(left.get("route_cluster_id") or "").strip()
    right_cluster = str(right.get("route_cluster_id") or "").strip()
    if left_cluster and right_cluster and left_cluster == right_cluster:
        return True
    return bool(set(left.get("affected_record_ids") or []) & set(right.get("affected_record_ids") or []))


def _is_material_route_transform_item(item: dict[str, Any]) -> bool:
    target_scope = str(item.get("target_scope") or "")
    if target_scope in {"product_composition", "production_route"}:
        return True
    text = _blob(
        item.get("scenario_family_id"),
        item.get("route_cluster_id"),
        item.get("opportunity_family_id"),
        item.get("calculation_mode"),
    )
    return any(token in text for token in ["product_composition", "production_route", "material_route"])


def _same_product_or_material_scope(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_product = str(left.get("target_product") or "").lower().strip()
    right_product = str(right.get("target_product") or "").lower().strip()
    if left_product and right_product and left_product != right_product:
        return False
    left_material = str(left.get("target_material") or "").lower().strip()
    right_material = str(right.get("target_material") or "").lower().strip()
    if left_material and right_material:
        return left_material == right_material
    return bool(left_product and right_product)


def _branch_selection_key(branch: dict[str, Any]) -> tuple[float, float, int, str]:
    status_score = 1.0 if branch.get("calculation_status") in {"computed", "fallback_computed"} and _combined_pathway_is_net_improving(branch) else 0.0
    reduction = float(branch.get("impact_reduction_percent") or 0)
    item_count = len(branch.get("selected_items") or [])
    branch_id = str(branch.get("branch_id") or "")
    return (status_score, reduction, item_count, branch_id)


def _combined_pathway_is_net_improving(branch: dict[str, Any]) -> bool:
    try:
        return float(branch.get("impact_reduction") or 0.0) > 1e-12
    except Exception:
        return False


def _impact_reduction_percent(reduction: float, baseline_total: float) -> float:
    denom = abs(float(baseline_total or 0.0))
    if denom <= 1e-12:
        return 0.0
    return float(reduction or 0.0) / denom * 100.0


def _empty_combined_pathway(interval: str, baseline_total: float) -> dict[str, Any]:
    return {
        "interval": interval,
        "baseline_total_impact": baseline_total,
        "optimized_total_impact": baseline_total,
        "impact_reduction": 0.0,
        "impact_reduction_percent": 0.0,
        "calculation_basis": "no_eligible_pathway_items",
        "calculation_status": "not_computed",
        "applications": [],
        "selected_items": [],
    }


def _select_interval_items(
    *,
    interval: str,
    scenarios_by_sid: dict[str, dict[str, Any]],
    results_by_sid: dict[str, dict[str, Any]],
    compliance_by_sid: dict[str, dict[str, Any]],
    relationship_by_sid: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    candidates = []
    for sid, result in results_by_sid.items():
        if result.get("calculation_status") != "computed":
            continue
        compliance = compliance_by_sid.get(sid, {})
        if not _eligible_for_interval(interval, compliance, result):
            continue
        level = _level_for_interval(result, interval)
        if not level or not _level_has_positive_reduction(level, result):
            continue
        candidates.append(_item(sid, scenarios_by_sid, results_by_sid, compliance_by_sid, relationship_by_sid, interval=interval))
    selected: list[dict[str, Any]] = []
    occupied_branches: set[str] = set()
    occupied_nested_records: set[str] = set()
    occupied_nonsequential_records: set[str] = set()
    occupied_route_clusters: set[str] = set()
    for item in sorted(candidates, key=lambda r: _selection_key(r, interval), reverse=True):
        relationship = item.get("relationship_type")
        branch_key = item.get("pathway_id") or item.get("scenario_family_id") or item.get("scenario_id")
        route_cluster = str(item.get("route_cluster_id") or "").strip()
        records = set(item.get("affected_record_ids") or [])
        if interval == "ambitious" and route_cluster and _is_route_level_literature_factor_item(item):
            if route_cluster in occupied_route_clusters:
                continue
            occupied_route_clusters.add(route_cluster)
        if relationship == "mutually_exclusive":
            family = item.get("scenario_family_id") or branch_key
            if family in occupied_branches:
                continue
            occupied_branches.add(family)
        if relationship == "nested":
            if records & occupied_nested_records:
                continue
            occupied_nested_records.update(records)
        if relationship == "sequential" and not _sequential_item_compatible_with_selected(item, selected):
            continue
        if relationship != "sequential" and records & occupied_nonsequential_records:
            continue
        if relationship != "sequential":
            occupied_nonsequential_records.update(records)
        selected.append(item)
    return _pathway_order(selected)


def _eligible_for_interval(interval: str, compliance: dict[str, Any], result: dict[str, Any]) -> bool:
    headline = compliance.get("headline_eligibility")
    if headline == "exploratory_only":
        return False
    if interval == "conservative":
        return (
            headline in {"conservative_bound", "central_interval", "ambitious_interval"}
            and result.get("evidence_level") != "assumption_only"
            and result.get("boundary_risk") != "high"
            and compliance.get("functional_unit_consistency") != "fail"
            and compliance.get("system_boundary_consistency") != "fail"
        )
    if interval == "central":
        return (
            headline in {"conservative_bound", "central_interval", "ambitious_interval"}
            and result.get("evidence_level") != "assumption_only"
            and result.get("boundary_risk") != "high"
            and compliance.get("functional_unit_consistency") != "fail"
            and compliance.get("system_boundary_consistency") != "fail"
        )
    if interval == "ambitious":
        return headline in {"conservative_bound", "central_interval", "ambitious_interval"}
    return False


def _level_has_positive_reduction(level: dict[str, Any], result: dict[str, Any]) -> bool:
    try:
        return float(level.get("impact_reduction_percent")) > 0
    except Exception:
        pass
    try:
        return float(result.get("impact_reduction_percent")) > 0
    except Exception:
        return False


def _exploratory_items(
    *,
    scenarios_by_sid: dict[str, dict[str, Any]],
    results_by_sid: dict[str, dict[str, Any]],
    compliance_by_sid: dict[str, dict[str, Any]],
    relationship_by_sid: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for sid, scenario in scenarios_by_sid.items():
        result = results_by_sid.get(sid, {})
        compliance = compliance_by_sid.get(sid, {})
        if compliance.get("headline_eligibility") != "exploratory_only" and result.get("calculation_status") == "computed":
            continue
        rows.append(_item(sid, scenarios_by_sid, results_by_sid, compliance_by_sid, relationship_by_sid))
    return rows


def _computed_but_not_headline_items(
    *,
    scenarios_by_sid: dict[str, dict[str, Any]],
    results_by_sid: dict[str, dict[str, Any]],
    compliance_by_sid: dict[str, dict[str, Any]],
    relationship_by_sid: dict[str, dict[str, Any]],
    selected_scenario_ids: set[str],
    selected_items: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rows = []
    selected_items = [row for row in selected_items or [] if isinstance(row, dict)]
    for sid, result in results_by_sid.items():
        sid_text = str(sid or "")
        if not sid_text or sid_text in selected_scenario_ids:
            continue
        if result.get("calculation_status") != "computed":
            continue
        item = _item(sid_text, scenarios_by_sid, results_by_sid, compliance_by_sid, relationship_by_sid)
        reason, explanation, competing = _computed_not_headline_diagnostic(
            item=item,
            result=result,
            compliance=compliance_by_sid.get(sid_text, {}),
            selected_items=selected_items,
        )
        item["headline_exclusion_reason"] = reason
        item["headline_exclusion_explanation"] = explanation
        item["single_scenario_reduction_percent"] = result.get("impact_reduction_percent")
        item["competing_headline_scenario_id"] = competing.get("scenario_id") if competing else ""
        item["competing_headline_name"] = competing.get("name") if competing else ""
        item["competing_headline_interval"] = competing.get("interval") if competing else ""
        item["competing_headline_reduction_percent"] = competing.get("impact_reduction_percent") if competing else None
        rows.append(item)
    return rows


def _computed_not_headline_diagnostic(
    *,
    item: dict[str, Any],
    result: dict[str, Any],
    compliance: dict[str, Any],
    selected_items: list[dict[str, Any]],
) -> tuple[str, str, dict[str, Any]]:
    competing = _best_competing_headline_item(item, selected_items)
    if str(item.get("boundary_risk") or "") == "high":
        reason = "not_selected_high_boundary_risk_or_lower_reduction"
        return reason, _headline_exclusion_explanation(item, reason, competing), competing or {}
    if competing and _items_route_or_product_conflict(item, competing):
        reason = "not_selected_route_or_product_scope_conflict"
        if (
            item.get("relationship_type") == "mutually_exclusive"
            or competing.get("relationship_type") == "mutually_exclusive"
        ):
            reason = "not_selected_lower_reduction_mutually_exclusive_pathway"
        return reason, _headline_exclusion_explanation(item, reason, competing), competing
    if competing and _shares_route_cluster_or_family(item, competing):
        reason = "not_selected_lower_reduction_same_route_cluster"
        return reason, _headline_exclusion_explanation(item, reason, competing), competing
    if competing and _shares_affected_record(item, competing):
        reason = "not_selected_overlapping_foreground_hotspot"
        return reason, _headline_exclusion_explanation(item, reason, competing), competing

    if compliance.get("headline_eligibility") == "exploratory_only":
        reason = "methodology_compliance_exploratory_only"
    elif not any(_eligible_for_interval(interval, compliance, result) for interval in INTERVALS):
        reason = "interval_eligibility_failed"
    elif not any(
        (level := _level_for_interval(result, interval)) and _level_has_positive_reduction(level, result)
        for interval in INTERVALS
    ):
        reason = "no_positive_reduction_level"
    else:
        reason = _headline_exclusion_reason(item) or "not_selected_by_pathway_compatibility_or_interval_branching"
    return reason, _headline_exclusion_explanation(item, reason, competing), competing or {}


def _best_competing_headline_item(item: dict[str, Any], selected_items: list[dict[str, Any]]) -> dict[str, Any]:
    scored: list[tuple[float, float, str, dict[str, Any]]] = []
    sid = str(item.get("scenario_id") or "")
    for selected in selected_items:
        if str(selected.get("scenario_id") or "") == sid:
            continue
        score = 0.0
        if _items_route_or_product_conflict(item, selected):
            score = 5.0
        elif _shares_route_cluster_or_family(item, selected):
            score = 4.0
        elif _shares_affected_record(item, selected):
            score = 3.0
        elif str(item.get("boundary_risk") or "") == "high":
            score = 1.0
        if score <= 0:
            continue
        try:
            reduction = float(selected.get("impact_reduction_percent") or 0.0)
        except Exception:
            reduction = 0.0
        scored.append((score, reduction, str(selected.get("scenario_id") or ""), selected))
    if not scored:
        return {}
    scored.sort(key=lambda row: (row[0], row[1], row[2]), reverse=True)
    return scored[0][3]


def _shares_route_cluster_or_family(left: dict[str, Any], right: dict[str, Any]) -> bool:
    for key in ["route_cluster_id", "scenario_family_id", "opportunity_family_id"]:
        left_value = str(left.get(key) or "").strip()
        right_value = str(right.get(key) or "").strip()
        if left_value and right_value and left_value == right_value:
            return True
    return False


def _shares_affected_record(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return bool(set(left.get("affected_record_ids") or []) & set(right.get("affected_record_ids") or []))


def _headline_exclusion_explanation(item: dict[str, Any], reason: str, competing: dict[str, Any] | None = None) -> str:
    competing = competing or {}
    competing_text = _competing_item_text(competing)
    if reason == "not_selected_lower_reduction_mutually_exclusive_pathway":
        if competing_text:
            return (
                f"Computed individually, but it shares a mutually exclusive product or route pathway with "
                f"the selected headline strategy {competing_text}; excluded from the headline interval to avoid double counting alternative pathway choices."
            )
        return "Computed individually, but another mutually exclusive product or route pathway was selected for the headline interval."
    if reason == "not_selected_route_or_product_scope_conflict":
        if competing_text:
            return (
                f"Computed individually, but it modifies the same product or production-route scope as "
                f"the selected headline strategy {competing_text}; excluded to avoid stacking a route that has already been replaced or transformed."
            )
        return "Computed individually, but it conflicts with a selected product- or production-route transformation."
    if reason == "not_selected_lower_reduction_same_route_cluster":
        if competing_text:
            return (
                f"Computed individually, but it belongs to the same route cluster as the selected headline strategy "
                f"{competing_text} and gives a lower headline-pathway reduction."
            )
        return "Computed individually, but a higher-reduction strategy in the same route cluster was selected."
    if reason == "not_selected_overlapping_foreground_hotspot":
        if competing_text:
            return (
                f"Computed individually, but it acts on foreground records already modified by the selected headline strategy "
                f"{competing_text}; excluded to avoid overlapping hotspot adjustments."
            )
        return "Computed individually, but it overlaps with foreground records already modified by the headline pathway."
    if reason == "methodology_compliance_exploratory_only":
        return "Computed individually but retained only as exploratory because it did not pass the methodology gate for headline reporting."
    if reason == "interval_eligibility_failed":
        return "Computed individually but did not meet the conservative, central, or ambitious interval eligibility rules for headline reporting."
    if reason == "no_positive_reduction_level":
        return "Computed individually but no positive conservative, central, or ambitious parameter level was available for the headline interval."
    if reason == "high_leverage_dominant_unverified_source_claim":
        return "Computed individually but relies on a high-leverage source claim that remains unverified; retained for review rather than headline aggregation."
    if reason == "not_selected_high_boundary_risk_or_lower_reduction":
        if competing_text:
            return (
                f"Computed individually, but it has high boundary risk and was not selected over the headline strategy "
                f"{competing_text}; retained as an individual sensitivity rather than being stacked into the headline pathway."
            )
        return "Computed individually, but it has high boundary risk and was retained as an individual sensitivity rather than stacked into the headline pathway."
    if str(item.get("boundary_risk") or "") == "high":
        return "Computed individually but has high boundary risk and was not selected by the compatible headline pathway."
    if competing_text:
        return f"Computed individually but not selected by pathway compatibility and interval branching; the selected headline pathway used {competing_text}."
    return "Computed individually but not selected by pathway compatibility and interval branching."


def _competing_item_text(item: dict[str, Any]) -> str:
    if not item:
        return ""
    name = str(item.get("name") or item.get("scenario_id") or "").strip()
    sid = str(item.get("scenario_id") or "").strip()
    interval = str(item.get("interval") or "").strip()
    pct = item.get("impact_reduction_percent")
    pct_text = ""
    try:
        pct_text = f"{float(pct):.2f}%"
    except Exception:
        pct_text = ""
    label = name or sid
    details = ", ".join(part for part in [interval, pct_text] if part)
    return f"`{sid}` ({label}; {details})" if sid and details else (f"`{sid}` ({label})" if sid else label)


def _item(
    sid: str,
    scenarios_by_sid: dict[str, dict[str, Any]],
    results_by_sid: dict[str, dict[str, Any]],
    compliance_by_sid: dict[str, dict[str, Any]],
    relationship_by_sid: dict[str, dict[str, Any]],
    interval: str = "central",
) -> dict[str, Any]:
    scenario = scenarios_by_sid.get(sid, {})
    result = results_by_sid.get(sid, {})
    compliance = compliance_by_sid.get(sid, {})
    relationship = relationship_by_sid.get(sid, {})
    level = _level_for_interval(result, interval) or _best_level(result)
    affected_record_ids = result.get("affected_record_ids", scenario.get("affected_record_ids") or [])
    return {
        "scenario_id": sid,
        "name": scenario.get("name") or sid,
        "description": scenario.get("description") or "",
        "mechanism": scenario.get("mechanism") or "",
        "calculation_mode": result.get("calculation_mode") or scenario.get("calculation_mode"),
        "evidence_level": result.get("evidence_level") or scenario.get("evidence_level"),
        "boundary_risk": result.get("boundary_risk") or scenario.get("boundary_risk"),
        "calculation_status": result.get("calculation_status") or "not_computed",
        "impact_reduction": level.get("impact_reduction") if level else result.get("impact_reduction"),
        "impact_reduction_percent": level.get("impact_reduction_percent") if level else result.get("impact_reduction_percent"),
        "affected_baseline_impact": result.get("affected_baseline_impact"),
        "baseline_total_impact": result.get("baseline_total_impact"),
        "selected_parameter_value": level.get("parameter_value") if level else None,
        "selected_parameter_multiplier": level.get("parameter_multiplier") if level else None,
        **({'coupled_exchange_deltas': level.get('coupled_exchange_deltas'),
            'energy_balance': level.get('energy_balance')} if result.get('calculation_mode') == 'coupled_energy_balance' else {}),
        "selected_level": level.get("label") if level else result.get("selected_level"),
        "not_computed_reason": result.get("not_computed_reason") or "",
        "calculation_basis": result.get("calculation_basis") or "",
        "mapping_status": result.get("mapping_status") or "",
        "mapping_reason": result.get("mapping_reason") or "",
        "headline_eligibility": compliance.get("headline_eligibility"),
        "functional_unit_consistency": compliance.get("functional_unit_consistency"),
        "system_boundary_consistency": compliance.get("system_boundary_consistency"),
        "allocation_consistency": compliance.get("allocation_consistency"),
        "functional_equivalence": compliance.get("functional_equivalence"),
        "relationship_type": relationship.get("relationship_type"),
        "scenario_family_id": relationship.get("scenario_family_id"),
        "pathway_id": relationship.get("pathway_id"),
        "route_cluster_id": relationship.get("route_cluster_id"),
        "affected_record_ids": affected_record_ids,
        "parameter_source_type": result.get("parameter_source_type") or compliance.get("parameter_source_type"),
        "parameter_source_claim": result.get("parameter_source_claim") or compliance.get("parameter_source_claim"),
        "parameter_verification_status": result.get("parameter_verification_status") or compliance.get("parameter_verification_status"),
        "human_review_required": result.get("human_review_required") or compliance.get("human_review_required"),
        "uncertainty_note": result.get("uncertainty_note") or compliance.get("uncertainty_note"),
        "parameter_intervals": result.get("parameter_intervals") or {},
        "product_scope_baseline_impact": result.get("product_scope_baseline_impact"),
        "product_scope_factor_basis": result.get("product_scope_factor_basis"),
        "product_quantity_for_candidate_unit": result.get("product_quantity_for_candidate_unit"),
        "target_scope": scenario.get("target_scope") or result.get("target_scope"),
        "target_product": scenario.get("target_product") or result.get("target_product"),
        "target_material": scenario.get("target_material") or result.get("target_material"),
        "opportunity_family_id": scenario.get("opportunity_family_id") or result.get("opportunity_family_id"),
        "high_leverage_flags": _high_leverage_flags(scenario, result, compliance, level),
    }


def _headline_exclusion_reason(item: dict[str, Any], *, interval: str | None = None) -> str:
    flags = {str(flag) for flag in item.get("high_leverage_flags") or []}
    if "dominant_unverified_source_claim" not in flags:
        return ""
    mode = str(item.get("calculation_mode") or "")
    source_sensitive_modes = {
        "external_factor",
        "fuel_switch",
        "ratio_replacement",
        "transport_switch",
    }
    if mode not in source_sensitive_modes:
        return ""
    if _source_backed_factor_allowed_for_interval(item, interval):
        return ""
    if interval == "ambitious" and _source_backed_factor_allowed_for_ambitious(item):
        return ""
    source_type = str(item.get("parameter_source_type") or "").lower()
    if mode == "external_factor":
        return "high_leverage_dominant_unverified_source_claim"
    if "assumed_adoption_share" in source_type:
        return "high_leverage_dominant_unverified_source_claim"
    if str(item.get("boundary_risk") or "") == "high":
        return "high_leverage_dominant_unverified_source_claim"
    if mode == "external_factor" and "boundary_sensitive_transformational_pathway" in flags:
        return "high_leverage_dominant_unverified_source_claim"
    if (
        mode == "external_factor"
        and str(item.get("evidence_level") or "") not in {"literature_parameter", "database_exact"}
        and bool(item.get("human_review_required"))
    ):
        return "high_leverage_dominant_unverified_source_claim"
    return ""


def _source_backed_factor_allowed_for_interval(item: dict[str, Any], interval: str | None) -> bool:
    if interval == "ambitious":
        return _source_backed_factor_allowed_for_ambitious(item)
    if interval not in {"conservative", "central"}:
        return False
    if _high_leverage_route_external_factor_is_ambitious_only(item):
        return False
    if not _source_backed_factor_allowed_for_ambitious(item):
        return False
    if str(item.get("boundary_risk") or "") == "high":
        return False
    if str(item.get("evidence_level") or "") == "assumption_only":
        return False
    return True


def _source_backed_factor_allowed_for_ambitious(item: dict[str, Any]) -> bool:
    if _share_semantics_energy_external_factor_lacks_share_parameter(item):
        return False
    if str(item.get("evidence_level") or "") == "assumption_only":
        return False
    source_type = str(item.get("parameter_source_type") or "").lower().strip()
    if source_type in {"", "missing", "not_applicable", "assumption_only"}:
        return False
    source_claim = str(item.get("parameter_source_claim") or "").lower().strip()
    if not source_claim:
        return False
    placeholder_markers = [
        "placeholder",
        "not found",
        "no source",
        "expert assumption only",
        "unsupported expert assumption",
        "assumption-only",
        "assumption only",
    ]
    if any(marker in source_claim for marker in placeholder_markers):
        return False
    return True


def _high_leverage_route_external_factor_is_ambitious_only(item: dict[str, Any]) -> bool:
    return (
        str(item.get("calculation_mode") or "") == "external_factor"
        and str(item.get("target_scope") or "") == "production_route"
    )


def _share_semantics_energy_external_factor_lacks_share_parameter(item: dict[str, Any]) -> bool:
    if str(item.get("calculation_mode") or "") != "external_factor":
        return False
    if str(item.get("target_scope") or "") != "energy_system":
        return False
    parameter_names = _item_parameter_names(item)
    if not parameter_names:
        return False
    has_direct_factor = any(
        name in parameter_names
        for name in {
            "external_reduction_percent",
            "reduction_percent",
            "capture_efficiency_percent",
            "abatement_efficiency_percent",
            "capture_rate_percent",
        }
    )
    has_share = any(
        name in parameter_names
        for name in {
            "replacement_ratio",
            "energy_replacement_share",
            "fuel_replacement_share",
            "fuel_switch_share",
            "mode_shift_share",
            "transport_shift_share",
        }
    )
    has_relative_factor = any(
        name in parameter_names
        for name in {
            "relative_impact_reduction_percent",
            "impact_reduction_percent",
            "substitute_reduction_percent",
            "replacement_reduction_percent",
            "relative_ghg_reduction_percent",
            "ghg_reduction_percent",
            "substitute_intensity_ratio",
            "relative_intensity_ratio",
            "replacement_intensity_ratio",
        }
    )
    has_factor = has_direct_factor or has_relative_factor
    if not has_factor or has_share:
        return False
    text = _blob(
        item.get("scenario_id"),
        item.get("name"),
        item.get("description"),
        item.get("mechanism"),
        item.get("target_product"),
        item.get("target_material"),
    )
    return any(
        token in text
        for token in [
            "thermal substitution",
            "substitution rate",
            "tsr",
            "rdf",
            "alternative fuel",
            "fuel switch",
            "biomethane",
            "biogas",
            "renewable diesel",
            "hvo",
            "mode shift",
        ]
    )


def _item_parameter_names(item: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    intervals = item.get("parameter_intervals")
    if not isinstance(intervals, dict):
        return names
    for bundle in intervals.values():
        if not isinstance(bundle, dict):
            continue
        params = bundle.get("parameters")
        if isinstance(params, dict):
            for key in params:
                key_text = str(key or "").strip().lower()
                if key_text:
                    names.add(key_text)
        top_name = str(bundle.get("parameter_name") or "").strip().lower()
        if top_name:
            names.add(top_name)
    return names


def _recalculate_combined_pathway(
    *,
    interval: str,
    selected: list[dict[str, Any]],
    case_model: dict[str, Any],
    mapping_by_sid: dict[str, dict[str, Any]],
    baseline_total: float,
    baseline_record_impacts: dict[str, float],
    project: str | None,
    database: str | None,
) -> dict[str, Any]:
    unbound = [item for item in selected if not item.get("affected_record_ids")
               and not _is_product_scope_factor_without_record_binding(item)
               and not _is_database_product_composition_without_record_binding(item)]
    if unbound:
        return _unapplied_pathway(interval, baseline_total, [str(i.get("scenario_id")) for i in unbound],
                                  "selected_strategy_has_no_executable_record_or_product_scope")
    record_bound_external_factors = [
        item
        for item in selected
        if str(item.get("calculation_mode") or "") == "external_factor"
        and item.get("affected_record_ids")
        and not (mapping_by_sid.get(str(item.get("scenario_id") or "")) or {}).get("activity_id")
        and str(item.get("calculation_basis") or "").startswith(
            ("external_or_literature_", "literature_relative_impact_factor_")
        )
    ]
    if record_bound_external_factors and len(record_bound_external_factors) == len(selected):
        return _recalculate_contribution_factor_pathway(
            interval=interval,
            selected=selected,
            baseline_record_impacts=baseline_record_impacts,
            baseline_total=baseline_total,
        )

    bw2_result = _run_combined_brightway_pathway(
        interval=interval,
        selected=selected,
        case_model=case_model,
        mapping_by_sid=mapping_by_sid,
        baseline_total=baseline_total,
        project=project,
        database=database,
    )
    if any(i.get('calculation_mode') == 'coupled_energy_balance' for i in selected):
        # Never disguise a failed physical balance/LCIA as percentage fallback.
        if bw2_result.get('calculation_status') != 'computed':
            return _unapplied_pathway(interval, baseline_total,
                [str(i.get('scenario_id')) for i in selected],
                bw2_result.get('reason') or 'coupled_energy_lcia_failed')
        missing = _unapplied_strategy_ids(selected, bw2_result.get('applications') or [])
        return _unapplied_pathway(interval, baseline_total, missing, 'coupled_energy_not_fully_applied') if missing else bw2_result
    if any(_is_database_product_composition_without_record_binding(item) for item in selected):
        # This intervention needs an actual product mix demand. Never replace a
        # failed/no-op mix with an unlabelled baseline percentage calculation.
        if bw2_result.get("calculation_status") != "computed":
            return _unapplied_pathway(interval, baseline_total,
                [str(i.get("scenario_id")) for i in selected],
                bw2_result.get("reason") or "product_composition_recalculation_failed")
        missing = _unapplied_strategy_ids(selected, bw2_result.get("applications") or [])
        return _unapplied_pathway(interval, baseline_total, missing, "combined_strategy_not_applied") if missing else bw2_result
    has_product_scope_factor = any(_is_product_scope_factor_without_record_binding(item) for item in selected)
    if (
        bw2_result.get("calculation_status") == "computed" or bw2_result.get("status") == "computed"
    ) and not has_product_scope_factor:
        missing = _unapplied_strategy_ids(selected, bw2_result.get("applications") or [])
        return _unapplied_pathway(interval, baseline_total, missing, "combined_strategy_not_applied") if missing else bw2_result

    current = dict(baseline_record_impacts)
    non_hotspot_remainder = baseline_total - sum(baseline_record_impacts.values())
    applications = []
    for item in _pathway_order(selected):
        records = [str(rid) for rid in item.get("affected_record_ids") or [] if str(rid) in current]
        if not records:
            if _is_product_scope_factor_without_record_binding(item):
                before_total = sum(current.values()) + non_hotspot_remainder
                multiplier = _combined_multiplier(item)
                for rid in list(current):
                    current[rid] = current.get(rid, 0.0) * multiplier
                non_hotspot_remainder *= multiplier
                after_total = sum(current.values()) + non_hotspot_remainder
                reduction = before_total - after_total
                applications.append({
                    **item,
                    "interval": interval,
                    "record_id": "",
                    "combined_application_status": "applied_as_product_or_route_scope_factor",
                    "combined_application_reason": (
                        "No foreground row was falsely bound; the source-backed product/route-level "
                        "factor was applied to the current whole-baseline impact scope."
                    ),
                    "combined_before_impact": before_total,
                    "combined_after_impact": after_total,
                    "combined_multiplier": multiplier,
                    "combined_impact_reduction": reduction,
                    "combined_impact_reduction_percent": _impact_reduction_percent(reduction, baseline_total),
                })
                continue
            applications.append({
                **item,
                "interval": interval,
                "combined_application_status": "not_applied",
                "combined_application_reason": "no_affected_record_in_baseline_vector",
            })
            continue
        before = sum(current.get(rid, 0.0) for rid in records)
        multiplier = _combined_multiplier(item)
        for rid in records:
            current[rid] = current.get(rid, 0.0) * multiplier
        after = sum(current.get(rid, 0.0) for rid in records)
        reduction = before - after
        status = "applied_as_literature_factor_to_baseline_exchange" if _is_literature_factor_item(item) else "applied"
        applications.append({
            **item,
            "interval": interval,
            "combined_application_status": status,
            "record_id": ",".join(records),
            "combined_before_impact": before,
            "combined_after_impact": after,
            "combined_multiplier": multiplier,
            "combined_impact_reduction": reduction,
            "combined_impact_reduction_percent": _impact_reduction_percent(reduction, baseline_total),
        })
    final_record_total = sum(current.values())
    missing = _unapplied_strategy_ids(selected, applications)
    if missing:
        return _unapplied_pathway(interval, baseline_total, missing, "combined_strategy_not_applied")
    optimized_total = final_record_total + non_hotspot_remainder
    reduction = baseline_total - optimized_total
    return {
        "interval": interval,
        "baseline_total_impact": baseline_total,
        "optimized_total_impact": optimized_total,
        "impact_reduction": reduction,
        "impact_reduction_percent": _impact_reduction_percent(reduction, baseline_total),
        "calculation_basis": "fallback_baseline_foreground_record_impact_vector_with_contract_level_multipliers",
        "calculation_status": "fallback_computed",
        "fallback_reason": bw2_result.get("reason") or "combined_brightway_pathway_not_available",
        "baseline_record_impacts": baseline_record_impacts,
        "optimized_record_impacts": current,
        "non_hotspot_remainder": non_hotspot_remainder,
        "applications": applications,
    }


def _mapping_by_scenario(results_doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    for result in results_doc.get("results") or []:
        if isinstance(result, dict) and result.get("scenario_id"):
            candidate = result.get("selected_candidate")
            if isinstance(candidate, dict):
                out[str(result.get("scenario_id"))] = candidate
    return out


def _recalculate_contribution_factor_pathway(
    *,
    interval: str,
    selected: list[dict[str, Any]],
    baseline_record_impacts: dict[str, float],
    baseline_total: float,
) -> dict[str, Any]:
    current = dict(baseline_record_impacts)
    applications = []
    for item in _pathway_order(selected):
        record_ids = [
            str(rid)
            for rid in item.get("affected_record_ids") or []
            if str(rid) in current
        ]
        if not record_ids:
            return {
                "interval": interval,
                "baseline_total_impact": baseline_total,
                "calculation_status": "not_computed",
                "calculation_basis": "record_bound_contribution_factor_estimate",
                "not_computed_reason": "contribution_factor_target_record_missing_from_baseline",
            }
        before = sum(current[rid] for rid in record_ids)
        multiplier = _combined_multiplier(item)
        for record_id in record_ids:
            current[record_id] *= multiplier
        after = sum(current[rid] for rid in record_ids)
        applications.append({
            **item,
            "interval": interval,
            "record_id": ",".join(record_ids),
            "combined_application_status": "applied_to_target_record_lcia_contribution",
            "combined_before_impact": before,
            "combined_after_impact": after,
            "combined_multiplier": multiplier,
            "combined_impact_reduction": before - after,
            "combined_impact_reduction_percent": _impact_reduction_percent(
                before - after, baseline_total
            ),
        })
    optimized_total = baseline_total - sum(
        float(row.get("combined_impact_reduction") or 0.0)
        for row in applications
    )
    return {
        "interval": interval,
        "baseline_total_impact": baseline_total,
        "optimized_total_impact": optimized_total,
        "impact_reduction": baseline_total - optimized_total,
        "impact_reduction_percent": _impact_reduction_percent(
            baseline_total - optimized_total, baseline_total
        ),
        "calculation_basis": "record_bound_external_factor_on_existing_lcia_contributions",
        "calculation_status": "computed",
        "inventory_recalculation_performed": False,
        "applications": applications,
        "optimized_record_impacts": current,
    }


def _is_product_scope_factor_without_record_binding(item: dict[str, Any]) -> bool:
    if item.get("affected_record_ids"):
        return False
    if not item.get("product_scope_baseline_impact"):
        return False
    if str(item.get("target_scope") or "") not in {"product_composition", "production_route"}:
        return False
    return str(item.get("calculation_basis") or "") in {
        "external_or_literature_relative_factor_applied_to_baseline_contribution",
        "external_or_literature_reduction_factor_applied_to_baseline_contribution",
        "literature_relative_impact_factor_applied_to_baseline_contribution_without_database_substitute",
    }


def _is_database_product_composition_without_record_binding(item: dict[str, Any]) -> bool:
    return (not item.get("affected_record_ids")
            and item.get("target_scope") == "product_composition"
            and item.get("calculation_mode") == "ratio_replacement"
            and item.get("calculation_basis") ==
                "product_composition_database_candidate_compared_to_baseline_material_scope_per_functional_unit")


def _unapplied_strategy_ids(selected: list[dict[str, Any]], applications: list[dict[str, Any]]) -> list[str]:
    applied = {str(app.get("scenario_id")) for app in applications
               if str(app.get("combined_application_status") or "").startswith("applied")}
    failed = {str(app.get("scenario_id")) for app in applications
              if app.get("combined_application_status") == "not_applied"}
    for item in selected:
        sid = str(item.get('scenario_id'))
        expected_records = {str(rid) for rid in item.get('affected_record_ids') or []}
        applied_records = {rid for app in applications if str(app.get('scenario_id')) == sid
                           and str(app.get('combined_application_status') or '').startswith('applied')
                           for rid in str(app.get('record_id') or '').split(',') if rid}
        if expected_records - applied_records:
            failed.add(sid)
    return sorted({str(item.get("scenario_id")) for item in selected} - applied | failed)


def _unapplied_pathway(interval: str, baseline: float, ids: list[str], reason: str) -> dict[str, Any]:
    return {"interval": interval, "baseline_total_impact": baseline,
            "calculation_status": "not_computed", "status": "not_computed",
            "not_computed_reason": reason, "reason": reason,
            "unapplied_strategy_ids": ids, "applications": [],
            "impact_reduction": None, "impact_reduction_percent": None, "optimized_total_impact": None}


def _run_combined_brightway_pathway(
    *,
    interval: str,
    selected: list[dict[str, Any]],
    case_model: dict[str, Any],
    mapping_by_sid: dict[str, dict[str, Any]],
    baseline_total: float,
    project: str | None,
    database: str | None,
) -> dict[str, Any]:
    product_mix = [item for item in selected if _is_database_product_composition_without_record_binding(item)]
    mix_share = 0.0
    mix_quantity = 0.0
    mix_candidate_key: list[str] = []
    if product_mix:
        if len(product_mix) != 1 or len(selected) != 1:
            return {"status": "not_computed", "reason": "whole_product_mix_conflicts_with_other_interventions"}
        item = product_mix[0]
        candidate = mapping_by_sid.get(str(item.get("scenario_id"))) or {}
        mix_candidate_key = _candidate_key(candidate, default_database=database or "")
        try:
            mix_share = float(item["selected_parameter_value"])
            mix_quantity = float(item["product_quantity_for_candidate_unit"])
            scope = float(item["product_scope_baseline_impact"])
        except (KeyError, TypeError, ValueError):
            return {"status": "not_computed", "reason": "product_mix_quantity_share_or_scope_missing"}
        if not (math.isfinite(mix_share) and 0 <= mix_share <= 1 and math.isfinite(mix_quantity)
                and mix_quantity > 0 and math.isfinite(scope)
                and math.isclose(scope, baseline_total, rel_tol=1e-8, abs_tol=1e-7) and len(mix_candidate_key) == 2):
            return {"status": "not_computed", "reason": "product_mix_invalid_share_quantity_candidate_or_partial_scope"}
    try:
        import bw2calc as bc
        import bw2data as bd
    except Exception as exc:
        return {"status": "not_computed", "reason": f"brightway_import_failed:{type(exc).__name__}:{exc}"}

    records = [r for r in case_model.get("records") or [] if isinstance(r, dict)]
    method = _method_key(case_model.get("impact_method") or case_model.get("method_name"))
    project = project or _infer_project()
    database = database or _infer_database(case_model, records)
    if not database:
        return {"status": "not_computed", "reason": "missing_background_database"}
    try:
        if project:
            bd.projects.set_current(project)
        if database not in bd.databases:
            return {"status": "not_computed", "reason": f"background_database_not_registered:{database}"}
        if method not in bd.methods:
            method = _resolve_method(method, bd)
    except Exception as exc:
        return {"status": "not_computed", "reason": f"brightway_setup_failed:{type(exc).__name__}:{exc}"}

    selected_by_record: dict[str, list[dict[str, Any]]] = {}
    for item in _pathway_order(selected):
        for rid in item.get("affected_record_ids") or []:
            selected_by_record.setdefault(str(rid), []).append(item)

    process_key = ("llm_lca_optimization_foreground", _slug(f"{case_model.get('case_id')}_{interval}"))
    exchanges = [{
        "input": process_key,
        "amount": 1.0,
        "type": "production",
        "name": f"{case_model.get('product_name') or case_model.get('case_id')} optimized {interval}",
        "unit": case_model.get("functional_unit") or "unit",
    }]
    applications = []
    additive_impact_total = 0.0
    for record in records:
        rid = str(record.get("record_id") or "")
        record_items = _items_for_record_and_generated_contributions(record, selected_by_record)
        input_key = _record_input_key(record, database=database)
        if not input_key:
            preserved, additive_apps = _preserve_additive_baseline_contribution(
                record=record,
                record_items=record_items,
                interval=interval,
            )
            additive_impact_total += preserved
            applications.extend(additive_apps)
            continue
        exchange_type = str(record.get("exchange_type") or "technosphere")
        amount = _record_amount(record)
        if amount is None:
            preserved, additive_apps = _preserve_additive_baseline_contribution(
                record=record,
                record_items=record_items,
                interval=interval,
                reason="record_amount_missing_for_brightway_exchange",
            )
            additive_impact_total += preserved
            applications.extend(additive_apps)
            continue
        exchange_parts = [{
            "amount": amount,
            "input_key": input_key,
            "exchange_type": exchange_type,
            "name": record.get("flow_name"),
            "unit": record.get("provider_unit") or record.get("unit") or "",
            "flow_class": record.get("flow_class"),
            "provider_name": record.get("provider_name"),
            "reference_product": record.get("reference_product"),
        }]
        for item in record_items:
            exchange_parts, item_apps = _apply_item_to_exchange_parts(
                parts=exchange_parts,
                item=item,
                mapping_by_sid=mapping_by_sid,
                default_database=database,
                record_id=rid,
            )
            for application in item_apps:
                applications.append({
                    **item,
                    "interval": interval,
                    "record_id": rid,
                    **application,
                })
        for part in exchange_parts:
            if float(part.get("amount") or 0) == 0:
                continue
            part_type = str(part.get("exchange_type") or exchange_type)
            exchanges.append({
                "input": tuple(part.get("input_key") or input_key),
                "amount": float(part.get("amount") or 0),
                "type": "biosphere" if part_type == "biosphere" else "technosphere",
                "name": record.get("flow_name"),
                "unit": record.get("provider_unit") or record.get("unit") or "",
                "record_id": rid,
            })

    if product_mix:
        # The existing single executor compares rPET per functional-unit mass
        # against the whole virgin product scope. Rebuild that SAME physical
        # mix: residual virgin inventory plus secondary product demand.
        for exchange in exchanges[1:]:
            exchange["amount"] *= 1.0 - mix_share
        additive_impact_total *= 1.0 - mix_share
        exchanges.append({"input": tuple(mix_candidate_key), "amount": mix_quantity * mix_share,
                          "type": "technosphere", "name": "secondary product content",
                          "record_id": "product_scope"})
        applications.append({**product_mix[0], "interval": interval, "record_id": "product_scope",
            "combined_application_status": "applied_as_product_composition_demand_mix",
            "replacement_ratio": mix_share, "remaining_virgin_fraction": 1.0 - mix_share,
            "candidate_key": mix_candidate_key, "candidate_amount": mix_quantity * mix_share,
            "product_quantity": mix_quantity,
            "combined_application_reason": "Residual whole-product virgin inventory and secondary product demand rebuilt per functional unit, using the single-executor scope."})
    missing = _unapplied_strategy_ids(selected, applications)
    if missing:
        return {"status": "not_computed", "reason": "combined_strategy_not_applied", "unapplied_strategy_ids": missing}
    if len(exchanges) <= 1:
        return {"status": "not_computed", "reason": "no_foreground_exchanges_rebuilt"}
    try:
        fg_db = bd.Database(process_key[0])
        if process_key[0] not in bd.databases:
            fg_db.register()
        fg_db.write({
            process_key: {
                "name": f"{case_model.get('product_name') or case_model.get('case_id')} optimized {interval}",
                "reference product": case_model.get("product_name") or case_model.get("case_id") or "optimized product",
                "unit": case_model.get("functional_unit") or "unit",
                "location": "GLO",
                "database": process_key[0],
                "code": process_key[1],
                "type": "process",
                "exchanges": exchanges,
            }
        })
        lca = bc.LCA({process_key: 1.0}, method)
        lca.lci()
        lca.lcia()
        optimized = float(lca.score) + additive_impact_total
    except Exception as exc:
        return {"status": "not_computed", "reason": f"combined_brightway_lcia_failed:{type(exc).__name__}:{exc}"}

    reduction = baseline_total - optimized
    for app in applications:
        app["combined_application_status"] = app.get("combined_application_status") or "applied_to_brightway_foreground"
    return {
        "interval": interval,
        "baseline_total_impact": baseline_total,
        "optimized_total_impact": optimized,
        "impact_reduction": reduction,
        "impact_reduction_percent": _impact_reduction_percent(reduction, baseline_total),
        "calculation_basis": "combined_brightway_foreground_lcia_recalculation",
        "calculation_status": "computed",
        "foreground_process_key": list(process_key),
        "method": list(method),
        "additive_baseline_contribution_total": additive_impact_total,
        "applications": applications,
        "inventory_recalculation_performed": True,
        **({'rebuilt_foreground_exchanges': exchanges} if any(
            i.get('calculation_mode') == 'coupled_energy_balance' for i in selected) else {}),
    }


def _items_for_record_and_generated_contributions(
    record: dict[str, Any],
    selected_by_record: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    rid = str(record.get("record_id") or "")
    direct = list(selected_by_record.get(rid) or [])
    parent = _parent_record_id_for_generated_contribution(rid)
    if not parent or parent == rid:
        return direct
    inherited = []
    for item in selected_by_record.get(parent) or []:
        if str(item.get("calculation_mode") or "") == "database_replacement":
            continue
        inherited.append(item)
    seen: set[str] = set()
    out = []
    for item in direct + inherited:
        sid = str(item.get("scenario_id") or "")
        if sid in seen:
            continue
        seen.add(sid)
        out.append(item)
    return out


def _parent_record_id_for_generated_contribution(record_id: str) -> str:
    import re

    m = re.match(r"^(row_\d+)_", str(record_id or ""))
    return m.group(1) if m else ""


def _preserve_additive_baseline_contribution(
    *,
    record: dict[str, Any],
    record_items: list[dict[str, Any]],
    interval: str,
    reason: str = "no_brightway_input_key_preserved_as_baseline_additive_contribution",
) -> tuple[float, list[dict[str, Any]]]:
    baseline_impact = _float(record.get("impact"))
    if abs(baseline_impact) <= 1e-12:
        return 0.0, []
    current = baseline_impact
    applications: list[dict[str, Any]] = []
    for item in _pathway_order(record_items):
        if item.get('calculation_mode') == 'coupled_energy_balance':
            applications.append({**item,'interval':interval,'record_id':record.get('record_id'),
                'combined_application_status':'not_applied',
                'reason':'coupled_energy_requires_actual_mapped_exchange'})
            continue
        before = current
        multiplier = _combined_multiplier(item)
        current = current * multiplier
        applications.append({
            **item,
            "interval": interval,
            "record_id": record.get("record_id"),
            "combined_application_status": "applied_to_additive_baseline_contribution",
            "combined_application_reason": reason,
            "combined_before_impact": before,
            "combined_after_impact": current,
            "combined_multiplier": multiplier,
            "combined_impact_reduction": before - current,
            "combined_impact_reduction_percent": _impact_reduction_percent(
                before - current,
                float(item.get("baseline_total_impact") or 0),
            ),
        })
    if not applications:
        applications.append({
            "interval": interval,
            "record_id": record.get("record_id"),
            "scenario_id": "",
            "name": "Preserved additive baseline contribution",
            "combined_application_status": "preserved_additive_baseline_contribution",
            "combined_application_reason": reason,
            "combined_before_impact": baseline_impact,
            "combined_after_impact": current,
            "combined_multiplier": 1.0,
            "combined_impact_reduction": 0.0,
            "combined_impact_reduction_percent": 0.0,
        })
    return current, applications


def _apply_item_to_exchange_parts(
    *,
    parts: list[dict[str, Any]],
    item: dict[str, Any],
    mapping_by_sid: dict[str, dict[str, Any]],
    default_database: str,
    record_id: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    mode = item.get("calculation_mode")
    if mode == 'coupled_energy_balance':
        from .coupled_energy import apply_coupled_delta
        return apply_coupled_delta(parts, item, record_id)
    multiplier = _combined_multiplier(item)
    if mode in {"amount_scaling", "external_factor"}:
        out = [{**part, "amount": float(part.get("amount") or 0) * multiplier} for part in parts]
        before = sum(float(part.get("amount") or 0) for part in parts)
        after = sum(float(part.get("amount") or 0) for part in out)
        return out, [{
            "combined_application_status": "applied_to_amount",
            "combined_before_amount": before,
            "combined_after_amount": after,
            "combined_multiplier": multiplier,
        }]
    if mode in {"database_replacement", "ratio_replacement", "fuel_switch", "transport_switch"}:
        candidate = mapping_by_sid.get(str(item.get("scenario_id"))) or {}
        candidate_key = _candidate_key(candidate, default_database=default_database)
        if any(_part_is_direct_emission(part) for part in parts):
            before = sum(float(part.get("amount") or 0) for part in parts)
            if _is_literature_factor_item(item):
                out = [
                    (
                        {**part, "amount": float(part.get("amount") or 0) * multiplier}
                        if _part_is_direct_emission(part)
                        else part
                    )
                    for part in parts
                ]
                return out, [{
                    "combined_application_status": "applied_as_direct_emission_factor",
                    "combined_before_amount": before,
                    "combined_after_amount": sum(float(part.get("amount") or 0) for part in out),
                    "combined_multiplier": multiplier,
                    "combined_application_reason": (
                        "Direct biosphere emissions cannot be replaced by technosphere providers; "
                        "the source-claimed emission or intensity factor was applied to the emission amount."
                    ),
                }]
            return parts, [{
                "combined_application_status": "preserved_direct_emission_not_provider_replaced",
                "combined_before_amount": before,
                "combined_after_amount": before,
                "combined_multiplier": 1.0,
                "combined_application_reason": (
                    "Direct biosphere emissions cannot be replaced by technosphere providers; "
                    "no explicit emission-factor multiplier was available for this pathway item."
                ),
            }]
        if str(item.get("target_scope") or "") == "product_composition":
            out = [{**part, "amount": float(part.get("amount") or 0) * multiplier} for part in parts]
            before = sum(float(part.get("amount") or 0) for part in parts)
            after = sum(float(part.get("amount") or 0) for part in out)
            return out, [{
                "combined_application_status": "applied_as_product_composition_factor_to_material_scope",
                "combined_before_amount": before,
                "combined_after_amount": after,
                "combined_multiplier": multiplier,
                "combined_application_reason": (
                    "Product-level composition replacements are not applied as row-level provider swaps; "
                    "the audited product-scope multiplier is applied to the linked material impact scope."
                ),
            }]
        if mode == "database_replacement" and candidate_key:
            replacement_ratio = _replacement_ratio_from_item(item)
            if replacement_ratio >= 0.999999:
                out = [{**part, "input_key": candidate_key} for part in parts]
                return out, [{
                    "combined_application_status": "applied_to_provider",
                    "combined_before_input_key": parts[0].get("input_key") if parts else [],
                    "combined_after_input_key": candidate_key,
                    "combined_multiplier": 1.0,
                }]
            out = []
            before = sum(float(part.get("amount") or 0) for part in parts)
            for part in parts:
                part_amount = float(part.get("amount") or 0)
                baseline_amount = part_amount * max(0.0, 1.0 - replacement_ratio)
                replacement_amount = part_amount * replacement_ratio
                if baseline_amount:
                    out.append({**part, "amount": baseline_amount})
                if replacement_amount:
                    out.append({**part, "amount": replacement_amount, "input_key": candidate_key})
            return out, [{
                "combined_application_status": "applied_as_split_provider_replacement",
                "combined_before_amount": before,
                "combined_after_amount": sum(float(part.get("amount") or 0) for part in out),
                "combined_before_input_key": parts[0].get("input_key") if parts else [],
                "combined_after_input_key": candidate_key,
                "combined_multiplier": 1.0,
                "replacement_ratio": replacement_ratio,
            }]
        if candidate_key:
            replacement_ratio = _replacement_ratio_from_item(item)
            out = []
            before = sum(float(part.get("amount") or 0) for part in parts)
            for part in parts:
                part_amount = float(part.get("amount") or 0)
                if not _candidate_compatible_with_part(candidate, part):
                    if _is_literature_or_parameterized_replacement_item(item):
                        scaled = part_amount * multiplier
                        if scaled:
                            out.append({**part, "amount": scaled})
                        continue
                    out.append(part)
                    continue
                baseline_amount = part_amount * max(0.0, 1.0 - replacement_ratio)
                replacement_amount = part_amount * replacement_ratio
                if baseline_amount:
                    out.append({**part, "amount": baseline_amount})
                if replacement_amount:
                    out.append({**part, "amount": replacement_amount, "input_key": candidate_key})
            return out, [{
                "combined_application_status": "applied_as_split_provider_replacement",
                "combined_before_amount": before,
                "combined_after_amount": sum(float(part.get("amount") or 0) for part in out),
                "combined_before_input_key": parts[0].get("input_key") if parts else [],
                "combined_after_input_key": candidate_key,
                "combined_multiplier": multiplier if any(not _candidate_compatible_with_part(candidate, part) for part in parts) else 1.0,
                "replacement_ratio": replacement_ratio,
                "combined_application_reason": (
                    "Compatible exchanges were split to the mapped provider; incompatible exchanges used the source-claimed literature factor."
                    if any(not _candidate_compatible_with_part(candidate, part) for part in parts)
                    else ""
                ),
            }]
        if _is_literature_factor_item(item):
            out = [{**part, "amount": float(part.get("amount") or 0) * multiplier} for part in parts]
            before = sum(float(part.get("amount") or 0) for part in parts)
            after = sum(float(part.get("amount") or 0) for part in out)
            return out, [{
                "combined_application_status": "applied_as_literature_factor_to_baseline_exchange",
                "combined_before_amount": before,
                "combined_after_amount": after,
                "combined_multiplier": multiplier,
                "combined_application_reason": "No accepted database substitute; source-claimed relative impact factor was applied to the baseline exchange.",
            }]
    return parts, [{
        "combined_application_status": "not_applied",
        "combined_application_reason": "unsupported_combined_application_mode",
    }]


def _apply_item_to_exchange(
    *,
    amount: float,
    input_key: list[str],
    exchange_type: str,
    item: dict[str, Any],
    mapping_by_sid: dict[str, dict[str, Any]],
    default_database: str,
) -> tuple[float, list[str], dict[str, Any]]:
    parts, applications = _apply_item_to_exchange_parts(
        parts=[{"amount": amount, "input_key": input_key, "exchange_type": exchange_type}],
        item=item,
        mapping_by_sid=mapping_by_sid,
        default_database=default_database,
    )
    if len(parts) == 1:
        part = parts[0]
        return float(part.get("amount") or 0), list(part.get("input_key") or input_key), (applications[0] if applications else {})
    return amount * _combined_multiplier(item), input_key, {
        **(applications[0] if applications else {}),
        "combined_application_status": "applied_as_split_provider_replacement_in_brightway_pathway",
    }


def _replacement_ratio_from_item(item: dict[str, Any]) -> float:
    try:
        value = float(item.get("selected_parameter_value"))
        if 0 <= value <= 1:
            return value
        if 1 < value <= 100:
            return value / 100.0
    except Exception:
        pass
    if item.get("calculation_mode") == "database_replacement":
        return 1.0
    return 1.0


def _candidate_key(candidate: dict[str, Any], *, default_database: str) -> list[str]:
    code = str(candidate.get("activity_id") or candidate.get("code") or "").strip()
    db = str(candidate.get("database") or default_database or "").strip()
    return [db, code] if db and code else []


def _is_literature_factor_result(result: dict[str, Any]) -> bool:
    return str(result.get("calculation_basis") or "").startswith("literature_relative_impact_factor_")


def _is_literature_factor_item(item: dict[str, Any]) -> bool:
    return str(item.get("calculation_basis") or "").startswith("literature_relative_impact_factor_")


def _is_literature_or_parameterized_replacement_item(item: dict[str, Any]) -> bool:
    return _is_literature_factor_item(item) or str(item.get("evidence_level") or "") in {
        "literature_parameter",
        "assumption_only",
    }


def _is_route_level_literature_factor_item(item: dict[str, Any]) -> bool:
    if not _is_literature_factor_item(item):
        return False
    return str(item.get("calculation_mode") or "") in {"ratio_replacement", "fuel_switch", "transport_switch"}


def _candidate_compatible_with_part(candidate: dict[str, Any], part: dict[str, Any]) -> bool:
    candidate_text = _blob(candidate.get("name"), candidate.get("reference_product"), candidate.get("unit"))
    input_key = part.get("input_key")
    if not input_key:
        return False
    if _part_is_direct_emission(part):
        return False
    part_text = _blob(
        part.get("name"),
        part.get("unit"),
        part.get("flow_class"),
        part.get("provider_name"),
        part.get("reference_product"),
    )
    if _text_is_electricity(part_text):
        return _text_is_electricity(candidate_text)
    if _text_is_transport(part_text):
        return _text_is_transport(candidate_text)
    if _text_is_fuel_or_heat(part_text):
        return _text_is_fuel_or_heat(candidate_text)
    if _text_is_material_like(part_text):
        return not (
            _text_is_electricity(candidate_text)
            or _text_is_transport(candidate_text)
            or _text_is_fuel_or_heat(candidate_text)
        )
    return True


def _part_is_direct_emission(part: dict[str, Any]) -> bool:
    exchange_type = str(part.get("exchange_type") or "").lower()
    flow_class = str(part.get("flow_class") or "").lower()
    input_key = part.get("input_key") or []
    if exchange_type == "biosphere" or flow_class == "direct_emission":
        return True
    return isinstance(input_key, (list, tuple)) and bool(input_key) and str(input_key[0]) == "biosphere3"


def _blob(*values: Any) -> str:
    return " ".join(str(v or "").lower() for v in values)


def _text_is_electricity(text: str) -> bool:
    return is_electricity_text(text)


def _text_is_transport(text: str) -> bool:
    return is_transport_service_exchange(text, text)


def _text_is_fuel_or_heat(text: str) -> bool:
    return is_fuel_inventory_exchange(text, text)


def _text_is_material_like(text: str) -> bool:
    return not (_text_is_electricity(text) or _text_is_transport(text) or _text_is_fuel_or_heat(text))


def _record_input_key(record: dict[str, Any], *, database: str) -> list[str]:
    key = record.get("input_key")
    if isinstance(key, list) and len(key) >= 2 and key[0] and key[1]:
        return [str(key[0]), str(key[1])]
    return []


def _record_amount(record: dict[str, Any]) -> float | None:
    value = record.get("converted_amount")
    if value in (None, "", 0):
        value = record.get("amount")
    try:
        return float(value)
    except Exception:
        return None


def _infer_project() -> str:
    return "llm_lca_bw2_clean"


def _infer_database(case_model: dict[str, Any], records: list[dict[str, Any]]) -> str:
    for record in records:
        key = record.get("input_key")
        if isinstance(key, list) and len(key) >= 2 and str(key[0]).startswith("ecoinvent"):
            return str(key[0])
    copied = ((case_model.get("baseline_artifacts") or {}).get("copied") or {})
    for meta in copied.values():
        text = str(meta)
        if "ecoinvent-3.9.1-cutoff" in text:
            return "ecoinvent-3.9.1-cutoff"
    return "ecoinvent-3.9.1-cutoff"


def _resolve_method(method: tuple[str, ...], bd: Any) -> tuple[str, ...]:
    target = " ".join(method).lower()
    for candidate in bd.methods:
        text = " ".join(str(x).lower() for x in candidate)
        if text == target or all(part.lower() in text for part in method):
            return tuple(candidate)
    return tuple(method)


def _method_key(method: Any) -> tuple[str, ...]:
    if isinstance(method, (list, tuple)):
        parts = tuple(str(x) for x in method if str(x))
        if parts:
            return parts
    text = str(method or "")
    if "/" in text:
        return tuple(part.strip() for part in text.split("/") if part.strip())
    return ("IPCC 2021", "climate change", "global warming potential (GWP100)")


def _slug(text: Any) -> str:
    import re

    return re.sub(r"[^a-zA-Z0-9_]+", "_", str(text or "").lower()).strip("_")[:180] or "optimized_pathway"


def _selection_key(item: dict[str, Any], interval: str) -> tuple[float, float, float, str]:
    evidence_score = {
        "database_exact": 4.0,
        "literature_parameter": 3.0,
        "database_proxy": 2.0,
        "assumption_only": 0.0,
    }.get(str(item.get("evidence_level") or ""), 1.0)
    risk_score = {"low": 3.0, "medium": 2.0, "high": 0.0}.get(str(item.get("boundary_risk") or ""), 1.0)
    headline_score = {
        "conservative_bound": 4.0,
        "central_interval": 3.0,
        "ambitious_interval": 2.0,
    }.get(str(item.get("headline_eligibility") or ""), 0.0)
    reduction = float(item.get("impact_reduction_percent") or 0)
    high_leverage_penalty = 1.0 if item.get("high_leverage_flags") else 0.0
    if interval == "ambitious":
        return (headline_score - high_leverage_penalty, evidence_score, reduction, str(item.get("scenario_id") or ""))
    return (evidence_score, risk_score - high_leverage_penalty, headline_score, str(item.get("scenario_id") or ""))


def _combined_multiplier(item: dict[str, Any]) -> float:
    multiplier = item.get("selected_parameter_multiplier")
    try:
        value = float(multiplier)
        if 0 <= value <= 1:
            return value
    except Exception:
        pass
    affected = item.get("impact_reduction")
    baseline_impact = item.get("affected_baseline_impact")
    try:
        if float(baseline_impact) > 0:
            return max(0.0, 1.0 - float(affected or 0) / float(baseline_impact))
    except Exception:
        pass
    try:
        pct = float(item.get("impact_reduction_percent") or 0)
        total = float(item.get("baseline_total_impact") or 0)
        affected_records = item.get("affected_record_ids") or []
        if total > 0 and affected_records:
            return max(0.0, 1.0 - pct / 100.0)
    except Exception:
        pass
    return 1.0


def _pathway_order(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    order = {
        "mutually_exclusive": 0,
        "additive": 1,
        "sequential": 2,
        "nested": 3,
        "sensitivity": 9,
    }
    mode_order = {
        "database_replacement": 0,
        "ratio_replacement": 1,
        "fuel_switch": 2,
        "transport_switch": 3,
        "amount_scaling": 4,
        "external_factor": 5,
    }
    return sorted(
        items,
        key=lambda item: (
            order.get(str(item.get("relationship_type") or ""), 5),
            mode_order.get(str(item.get("calculation_mode") or ""), 8),
            str(item.get("scenario_id") or ""),
        ),
    )


def _level_for_interval(result: dict[str, Any], interval: str) -> dict[str, Any]:
    levels = [l for l in result.get("levels") or [] if isinstance(l, dict)]
    if result.get("calculation_mode") == "database_replacement":
        for level in levels:
            if str(level.get("interval") or "").lower() == interval:
                return level
        return _best_level(result)
    for level in levels:
        if str(level.get("interval") or "").lower() == interval:
            return level
    intervals = result.get("parameter_intervals") if isinstance(result.get("parameter_intervals"), dict) else {}
    wanted = intervals.get(interval) if isinstance(intervals.get(interval), dict) else {}
    wanted_params = wanted.get("parameters") if isinstance(wanted.get("parameters"), dict) else {}
    if wanted_params:
        for level in levels:
            bundle = level.get("parameter_bundle") if isinstance(level.get("parameter_bundle"), dict) else {}
            level_params = bundle.get("parameters") if isinstance(bundle.get("parameters"), dict) else {}
            if _parameter_bundles_match(wanted_params, level_params):
                return level
    wanted_value = wanted.get("value")
    if wanted_value is not None:
        try:
            target = float(wanted_value)
            for level in levels:
                if abs(float(level.get("parameter_value") or 0) - target) < 1e-9:
                    return level
        except Exception:
            pass
    if interval in {"central", "ambitious"}:
        return _best_level(result)
    return {}


def _parameter_bundles_match(wanted: dict[str, Any], actual: dict[str, Any]) -> bool:
    if not wanted or not actual:
        return False
    matched = 0
    for key, wanted_payload in wanted.items():
        actual_payload = actual.get(key)
        if not isinstance(wanted_payload, dict) or not isinstance(actual_payload, dict):
            continue
        try:
            if abs(float(wanted_payload.get("value")) - float(actual_payload.get("value"))) < 1e-9:
                matched += 1
        except Exception:
            continue
    return matched == len(wanted)


def _high_leverage_flags(
    scenario: dict[str, Any],
    result: dict[str, Any],
    compliance: dict[str, Any],
    level: dict[str, Any],
) -> list[str]:
    flags: list[str] = []
    reduction_pct = _float(level.get("impact_reduction_percent"), result.get("impact_reduction_percent"))
    affected_impact = _float(result.get("affected_baseline_impact"))
    baseline_total = _float(result.get("baseline_total_impact"))
    affected_share = affected_impact / baseline_total if baseline_total else 0.0
    text = _blob(
        scenario.get("scenario_id"),
        scenario.get("name"),
        scenario.get("description"),
        scenario.get("mechanism"),
        scenario.get("target_scope"),
        scenario.get("expected_boundary_change"),
    )
    mode = str(result.get("calculation_mode") or scenario.get("calculation_mode") or "")
    evidence = str(result.get("evidence_level") or scenario.get("evidence_level") or "")
    source_type = str(result.get("parameter_source_type") or compliance.get("parameter_source_type") or "").lower()
    source_claim = str(result.get("parameter_source_claim") or compliance.get("parameter_source_claim") or "")
    source_unverified = str(result.get("parameter_verification_status") or compliance.get("parameter_verification_status") or "") == "not_performed"
    source_claim_dependent = (
        mode in {"external_factor", "fuel_switch", "ratio_replacement", "transport_switch", "amount_scaling"}
        or any(token in source_type for token in ["literature", "source_backed", "assumed", "supplier", "external"])
        or bool(source_claim.strip())
    )
    boundary_sensitive = str(result.get("boundary_risk") or scenario.get("boundary_risk") or "") == "high" or str(compliance.get("system_boundary_consistency") or "") == "qualified"
    if reduction_pct >= 30.0 or affected_share >= 0.5:
        flags.append("high_leverage_route_branch")
    if source_unverified and source_claim_dependent and evidence != "database_exact" and flags:
        flags.append("dominant_unverified_source_claim")
    if boundary_sensitive and any(x in text for x in ["bio-based", "bio based", "chemical recycling", "route", "product_composition", "production_route", "system expansion", "avoided burden"]):
        flags.append("boundary_sensitive_transformational_pathway")
    return flags


def _float(*values: Any) -> float:
    for value in values:
        try:
            return float(value)
        except Exception:
            continue
    return 0.0


def _best_level(result: dict[str, Any]) -> dict[str, Any]:
    levels = [l for l in result.get("levels") or [] if isinstance(l, dict)]
    if levels:
        return max(levels, key=lambda row: float(row.get("impact_reduction_percent") or 0))
    if result.get("impact_reduction") not in (None, ""):
        return {
            "label": result.get("selected_level"),
            "parameter_value": result.get("selected_parameter_value"),
            "parameter_multiplier": result.get("selected_parameter_multiplier"),
            "impact_reduction": result.get("impact_reduction"),
            "optimized_total_impact": result.get("optimized_total_impact"),
            "impact_reduction_percent": result.get("impact_reduction_percent"),
        }
    return {}

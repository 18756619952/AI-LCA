from __future__ import annotations

"""Exploratory HITL bundles kept separate from strict headline portfolios."""

from itertools import combinations
from pathlib import Path
from typing import Any

from .io import write_json


def _maximal_compatible_groups(items: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    from src.optimization.intervals import _sequential_item_compatible_with_selected

    if len(items) > 12:
        raise ValueError("too many HITL candidates for exhaustive compatibility grouping")
    compatible: list[tuple[str, ...]] = []
    by_id = {str(item.get("scenario_id")): item for item in items}
    ids = sorted(by_id)
    for size in range(1, len(ids) + 1):
        for group in combinations(ids, size):
            chosen: list[dict[str, Any]] = []
            valid = True
            for sid in group:
                item = by_id[sid]
                if any(not _sequential_item_compatible_with_selected(item, [other]) for other in chosen):
                    valid = False
                    break
                chosen.append(item)
            if valid:
                compatible.append(group)
    maximal = [group for group in compatible if not any(set(group) < set(other) for other in compatible)]
    return [[by_id[sid] for sid in group] for group in maximal]


def build_exploratory_compatible_combinations(
    *,
    case_model: dict[str, Any],
    scenario_doc: dict[str, Any],
    results_doc: dict[str, Any],
    compliance_doc: dict[str, Any],
    output_dir: Path,
    project: str,
    database: str,
) -> dict[str, Any]:
    """Recompute maximal compatible groups without promoting them to headline results."""
    from src.optimization.intervals import (
        INTERVALS,
        _item,
        _level_for_interval,
        _level_has_positive_reduction,
        _mapping_by_scenario,
        _recalculate_combined_pathway,
    )
    from src.optimization.relationships import build_strategy_relationships

    if not project.startswith(("hitl_isolated_", "TEST_FIXTURE")):
        raise ValueError("HITL exploratory combinations require an isolated Brightway project")
    scenarios = {s["scenario_id"]: s for s in scenario_doc.get("scenarios") or []}
    results = {r["scenario_id"]: r for r in results_doc.get("results") or []}
    compliance = {r["scenario_id"]: r for r in compliance_doc.get("rows") or []}
    relationships_doc = build_strategy_relationships(
        scenario_doc=scenario_doc,
        compliance_doc=compliance_doc,
        output_dir=output_dir / "relationships",
    )
    relationships = {r["scenario_id"]: r for r in relationships_doc.get("rows") or []}
    mapping_by_sid = _mapping_by_scenario(results_doc)
    baseline = float(case_model.get("baseline_total_impact") or results_doc.get("baseline_total_impact") or 0)
    baseline_rows = {
        str(r.get("record_id")): float(r.get("impact") or 0)
        for r in case_model.get("records") or []
        if r.get("record_id")
    }
    level_groups: dict[str, list[dict[str, Any]]] = {}
    for interval in INTERVALS:
        candidates = []
        for sid, result in results.items():
            if result.get("calculation_status") != "computed":
                continue
            level = _level_for_interval(result, interval)
            if not level or not _level_has_positive_reduction(level, result):
                continue
            candidates.append(_item(sid, scenarios, results, compliance, relationships, interval=interval))
        groups = _maximal_compatible_groups(candidates)
        computed = []
        seen: set[tuple[str, ...]] = set()
        for selected in groups:
            selected_ids = tuple(sorted(str(item["scenario_id"]) for item in selected))
            if selected_ids in seen:
                continue
            seen.add(selected_ids)
            result = _recalculate_combined_pathway(
                interval=interval,
                selected=selected,
                case_model=case_model,
                mapping_by_sid=mapping_by_sid,
                baseline_total=baseline,
                baseline_record_impacts=baseline_rows,
                project=project,
                database=database,
            )
            computed.append({
                **result,
                "interval": interval,
                "selected_strategy_ids": list(selected_ids),
                "approval_status": "EXPLORATORY_PENDING_EXPERT_CONFIRMATION",
                "headline_eligible": False,
                "manual_percentage_addition": False,
                "source_verification_inherited_from_strategy_records": True,
            })
        level_groups[interval] = computed
    doc = {
        "case_id": case_model.get("case_id"),
        "status": "EXPLORATORY_COMPATIBLE_GROUPS_RECALCULATED",
        "strict_headline_gate_unchanged": True,
        "all_inputs_are_previously_computed_strategies": True,
        "no_new_llm_planning": True,
        "intervals": level_groups,
    }
    write_json(output_dir / "exploratory_compatible_combinations.json", doc, overwrite=False)
    return doc

from __future__ import annotations

"""Execute each expert's decisions, without optimizing them away by benefit."""

import math
from itertools import combinations
from pathlib import Path
from typing import Any

from .io import write_json


def _compatible(left: dict[str, Any], right: dict[str, Any]) -> bool:
    from src.optimization.intervals import _sequential_item_compatible_with_selected
    return (_sequential_item_compatible_with_selected(left, [right])
            and _sequential_item_compatible_with_selected(right, [left]))


def _decision_groups(items: list[dict[str, Any]]) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    """Keep all maximal expert choices, then all compatible unchanged accepts.

    A revision and a new proposal have equal authority. Their conflicts remain
    explicit alternatives; numerical reduction is never a selection key.
    """
    if len(items) > 16:
        raise ValueError("too many strategies for exhaustive expert decision grouping")
    by_id = {i["scenario_id"]: i for i in items}
    if len(by_id) != len(items):
        raise ValueError("duplicate executable strategy version")
    conflicts = []
    for left, right in combinations(items, 2):
        if not _compatible(left, right):
            conflicts.append({"strategy_ids": [left["scenario_id"], right["scenario_id"]],
                "decisions": [left["expert_decision"], right["expert_decision"]],
                "reason": "incompatible_inventory_or_alternative_pathway",
                "resolution": "EXPERT_ALTERNATIVES_REQUIRE_SELECTION" if
                    (left["expert_decision"] != "ACCEPT") == (right["expert_decision"] != "ACCEPT")
                    else "EXPERT_CHANGED_VERSION_PRECEDES_UNCHANGED_SYSTEM_STRATEGY"})

    def maximal(pool: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        units: dict[str, list[dict[str, Any]]] = {}
        for item in pool:
            units.setdefault(item.get("parent_strategy_id") or item["scenario_id"], []).append(item)
        ids = sorted(units)
        valid = []
        for size in range(len(ids) + 1):
            for ids_group in combinations(ids, size):
                if all(_compatible(a, b) for left, right in combinations(ids_group, 2)
                       for a in units[left] for b in units[right]):
                    valid.append(frozenset(ids_group))
        return [[item for uid in sorted(group) for item in units[uid]] for group in valid
                if not any(group < other for other in valid)]

    changed = [i for i in items if i["expert_decision"] in {"REVISE", "SUPPLEMENT"}]
    unchanged = [i for i in items if i["expert_decision"] == "ACCEPT"]
    groups = []
    for expert_group in maximal(changed):
        remaining = [i for i in unchanged if all(_compatible(i, x) for x in expert_group)]
        for system_group in maximal(remaining):
            groups.append(expert_group + system_group)
    return groups, conflicts


def build_expert_directed_combinations(
    *, case_model: dict[str, Any], scenario_doc: dict[str, Any], results_doc: dict[str, Any],
    compliance_doc: dict[str, Any], decisions: list[dict[str, Any]], expert_id: str,
    output_dir: Path, project: str, database: str,
) -> dict[str, Any]:
    from src.optimization.intervals import (INTERVALS, _item, _mapping_by_scenario,
        _level_for_interval, _recalculate_combined_pathway, _unapplied_strategy_ids)
    from src.optimization.relationships import build_strategy_relationships

    if not project.startswith(("hitl_isolated_", "TEST_FIXTURE")):
        raise ValueError("expert-directed execution requires an isolated Brightway project")
    if not expert_id or any(r.get("expert_id") != expert_id for r in decisions):
        raise ValueError("one explicit expert identity per independent branch is required")
    ss = {r["scenario_id"]: r for r in scenario_doc.get("scenarios") or []}
    rr = {r["scenario_id"]: r for r in results_doc.get("results") or []}
    cc = {r["scenario_id"]: r for r in compliance_doc.get("rows") or []}
    by_version = {}
    excluded_parent_ids = set()
    intake_blocks = []
    for decision in decisions:
        action = decision.get("decision") or decision.get("final_decision")
        if action not in {"ACCEPT", "REVISE", "SUPPLEMENT", "REJECT", "INSUFFICIENT_EVIDENCE"}:
            raise ValueError("unsupported expert decision")
        parent = decision["strategy_id"]
        if action in {"REJECT", "INSUFFICIENT_EVIDENCE"}:
            excluded_parent_ids.add(parent)
            continue
        # Explicit [] means an unsuccessful revision: NEVER restore its parent.
        versions = decision.get("child_ids", [parent])
        if not versions:
            intake_blocks.append({"strategy_id": parent,
                "reason": "no_computable_expert_version_no_original_fallback",
                "execution_issues": decision.get("execution_issues") or []})
        for sid in versions:
            if sid in by_version:
                raise ValueError("duplicate strategy version in expert decisions")
            by_version[sid] = {**decision, "decision": action}
    if excluded_parent_ids.intersection(ss):
        raise ValueError("rejected or insufficient-evidence strategy entered executable input")
    if set(ss) - set(by_version):
        raise ValueError("executable strategy has no explicit expert decision")
    relationships = build_strategy_relationships(scenario_doc=scenario_doc,
        compliance_doc=compliance_doc, output_dir=output_dir)
    rel = {r["scenario_id"]: r for r in relationships["rows"]}
    baseline = float(case_model["baseline_total_impact"])
    impacts = {r["record_id"]: float(r.get("impact") or 0) for r in case_model.get("records") or []}
    intervals = {}
    all_conflicts = []
    for interval in INTERVALS:
        items, blocked = [], []
        for sid, scenario in ss.items():
            r, c = rr.get(sid, {}), cc.get(sid, {})
            level = _level_for_interval(r, interval)
            reason = None
            if r.get("calculation_status") != "computed":
                reason = r.get("not_computed_reason") or "individual_not_computed"
            elif any(k not in c for k in ("functional_unit_consistency", "system_boundary_consistency",
                                          "allocation_consistency", "functional_equivalence")):
                reason = "validated_methodology_execution_state_missing"
            elif any(c.get(k) == "fail" for k in ("functional_unit_consistency", "system_boundary_consistency",
                                                 "allocation_consistency", "functional_equivalence")):
                reason = "unresolved_executable_methodology_failure"
            elif not level or level.get("interval") != interval:
                reason = "explicit_interval_result_missing_no_best_level_substitution"
            elif not all(isinstance(level.get(k), (float, int)) and math.isfinite(level[k])
                         for k in ("impact_reduction", "impact_reduction_percent")):
                reason = "nonfinite_or_missing_interval_result"
            if reason:
                blocked.append({"strategy_id": sid, "reason": reason})
                continue
            item = _item(sid, ss, rr, cc, rel, interval=interval)
            item.update(expert_id=expert_id, expert_decision=by_version[sid]["decision"],
                        parent_strategy_id=by_version[sid]["strategy_id"])
            # Record evidence and risk, but do not repeat automatic headline gates.
            items.append(item)
        # A planner may split ONE requested intervention (e.g. recovered EG AND
        # PTA). Do not silently execute only half of that request.
        for decision in decisions:
            children = decision.get("child_ids") or []
            if len(children) <= 1:
                continue
            present_items = [item for item in items if item["scenario_id"] in children]
            if len(present_items) != len(children) or any(not _compatible(a, b) for a, b in combinations(present_items, 2)):
                items = [item for item in items if item["scenario_id"] not in children]
                blocked.append({"strategy_id": decision["strategy_id"], "reason": "atomic_expert_request_children_missing_or_incompatible"})
        groups, conflicts = _decision_groups(items)
        all_conflicts.extend({"interval": interval, **conflict} for conflict in conflicts)
        branches = []
        for index, chosen in enumerate(groups, 1):
            if not chosen:
                continue
            result = _recalculate_combined_pathway(interval=interval, selected=chosen,
                case_model=case_model, mapping_by_sid=_mapping_by_scenario(results_doc),
                baseline_total=baseline, baseline_record_impacts=impacts, project=project, database=database)
            # Failed/zero/increasing branches are retained, never optimized away.
            if result.get("calculation_status") in {"computed", "fallback_computed"}:
                missing = _unapplied_strategy_ids(chosen, result.get("applications") or [])
                if missing:
                    raise AssertionError(f"successful branch contains unapplied interventions: {missing}")
            selected_ids = sorted(i["scenario_id"] for i in chosen)
            omitted = []
            for item in items:
                if item["scenario_id"] in selected_ids:
                    continue
                opposing = [i["scenario_id"] for i in chosen if not _compatible(item, i)]
                omitted.append({"strategy_id": item["scenario_id"], "conflicts_with": opposing,
                                "reason": "explicit_compatibility_alternative_or_expert_priority"})
            branches.append({**result, "branch_id": f"{interval}_expert_alternative_{index:02d}",
                "selected_strategy_ids": selected_ids, "item_count": len(chosen), "selected_items": chosen,
                "omitted_strategy_records": omitted, "selected_by_reduction": False,
                "scientific_approval": "NOT_CREATED_BY_EXECUTION"})
        intervals[interval] = {"branches": branches, "blocked_strategies": blocked,
            "selection_status": "REQUIRES_EXPERT_ALTERNATIVE_SELECTION" if len(branches) > 1 else
                                "SINGLE_COMPATIBLE_EXECUTION" if branches else "NO_EXECUTABLE_STRATEGIES",
            "final_branch_id": branches[0]["branch_id"] if len(branches) == 1 and not blocked and not intake_blocks
                and branches[0].get('calculation_status') in {'computed','fallback_computed'} else None}
    doc = {"schema_version": "hitl_expert_directed_combinations_v1", "case_id": case_model["case_id"],
        "expert_id": expert_id, "selection_policy": "EXPERT_DECISIONS_NOT_MAXIMUM_REDUCTION",
        "evidence_and_risk_retained_without_second_headline_veto": True,
        "no_cross_expert_merge": True, "new_expert_approvals_created": 0,
        "manual_percentage_addition": False, "source_decisions": decisions,
        "intake_blocks": intake_blocks, "conflicts": all_conflicts, "intervals": intervals}
    write_json(output_dir / "expert_directed_combinations.json", doc, overwrite=False)
    write_interval_summary(doc, output_dir)
    return doc


def write_interval_summary(doc: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """Existing report consumers get no invented winner for unresolved choices."""
    rows, finalized, items, alternatives = [], [], [], []
    for level, value in doc['intervals'].items():
        chosen = next((b for b in value['branches'] if b['branch_id'] == value['final_branch_id']), None)
        for branch in value['branches']:
            alternatives.append({'interval':level, **branch})
        if chosen:
            finalized.append({'interval':level, **chosen})
            items.extend({'interval':level, **item} for item in chosen['selected_items'])
        rows.append({'interval':level, 'baseline_total_impact':chosen.get('baseline_total_impact') if chosen else None,
            'optimized_total_impact':chosen.get('optimized_total_impact') if chosen else None,
            'impact_reduction':chosen.get('impact_reduction') if chosen else None,
            'impact_reduction_percent':chosen.get('impact_reduction_percent') if chosen else None,
            'item_count':chosen['item_count'] if chosen else None,
            'calculation_status':chosen['calculation_status'] if chosen else
                'requires_expert_selection' if len(value['branches']) > 1 else 'incomplete_expert_execution',
            'calculation_basis':chosen.get('calculation_basis') if chosen else None,
            'selected_branch_id':value['final_branch_id'], 'branch_count':len(value['branches'])})
    summary = {'schema_version':'hitl_expert_directed_interval_summary_v1', 'case_id':doc['case_id'],
        'expert_id':doc['expert_id'], 'selection_policy':doc['selection_policy'], 'intervals':rows,
        'combined_pathways':finalized, 'items':items, 'pathway_branches':alternatives,
        'alternative_selection_required':any(len(v['branches']) > 1 for v in doc['intervals'].values()),
        'intake_blocks':doc['intake_blocks'], 'conflicts':doc['conflicts'],
        'note':'All expert alternatives are retained in pathway_branches. No numerical winner is invented.'}
    write_json(output_dir/'08_intervals/optimization_intervals.json',summary)
    write_json(output_dir/'05_lcia/combined_pathway_results.json',{'case_id':doc['case_id'],
        'combined_pathways':finalized, 'alternative_pathways':alternatives})
    return summary

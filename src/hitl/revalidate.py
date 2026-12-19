from __future__ import annotations

"""Revalidate approved strategy versions through the existing optimization chain."""

from pathlib import Path
from typing import Any
from datetime import datetime
import json
import os
import shutil
import inspect
from dataclasses import fields

from .io import read_json, read_state, write_json, write_csv, write_state, add_event
from .schema import ValidationError, sha256_file, utc_now
from .versions import load_latest_versions
from .evidence_retrieval import EvidenceSearcher, retrieve_evidence_for_mapping_gaps


def _approved_consensus(run_dir: Path) -> dict[str, dict[str, Any]]:
    branch_path = run_dir / "branch_decisions.json"
    if branch_path.exists():
        rows = read_json(branch_path)
        return {str(row.get("strategy_id")): row for row in rows if isinstance(row, dict)}
    path = run_dir / "consensus_decisions.json"
    if not path.exists():
        raise ValidationError("consensus_decisions.json is required before revalidation")
    rows = read_json(path)
    return {str(row.get("strategy_id")): row for row in rows if isinstance(row, dict)}


def _active_scenarios(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    snapshot = read_json(run_dir / "system_strategy_snapshot.json")
    decisions = _approved_consensus(run_dir)
    versions = load_latest_versions(run_dir)
    active: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    scenario_by_id = {str(row.get("scenario_id")): row for row in snapshot.get("scenarios") or [] if isinstance(row, dict)}
    for sid, scenario in scenario_by_id.items():
        decision = decisions.get(sid)
        if not decision:
            blocked.append({"strategy_id": sid, "status": "RECOMPUTATION_BLOCKED", "reason": "missing_explicit_consensus_decision"})
            continue
        if decision.get("status") == "REJECTED":
            blocked.append({"strategy_id": sid, "status": "REJECTED", "reason": "explicit_consensus_exclusion"})
            continue
        if decision.get("status") == "REVISION_BLOCKED":
            blocked.append({"strategy_id": sid, "status": "RECOMPUTATION_BLOCKED", "reason": decision.get("block_reason") or "expert_revision_not_executable", "expert_id": decision.get("expert_id"), "review_id": decision.get("review_id")})
            continue
        if decision.get("status") != "ACCEPTED":
            blocked.append({"strategy_id": sid, "status": "FINAL_REVIEW_REQUIRED", "reason": decision.get("block_reason") or "expert_review_unresolved", "expert_id": decision.get("expert_id"), "review_id": decision.get("review_id")})
            continue
        version = versions.get(sid)
        if version:
            if version.get("change_class") in {"structural_change", "unsupported_change"}:
                blocked.append({"strategy_id": sid, "status": "RECOMPUTATION_BLOCKED", "reason": version.get("change_class"), "version": version.get("child_version")})
                continue
            scenario = version.get("strategy") if isinstance(version.get("strategy"), dict) else scenario
            version_number = version.get("child_version")
        else:
            version_number = 1
        active.append({**scenario, "hitl_strategy_version": version_number, "hitl_consensus_status": "ACCEPTED"})
    return snapshot, active, blocked


def _resolve_case_model(run_dir: Path) -> dict[str, Any]:
    return read_json(run_dir / "case_model_snapshot.json")


def _parameterize_expert_revisions(
    *,
    active: list[dict[str, Any]],
    versions: dict[str, dict[str, Any]],
    case_model: dict[str, Any],
    opportunity_space: list[dict[str, Any]],
    model: str | None,
    project: str | None,
    database: str | None,
    output_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the same database-presearch/LLM parameterization used by the planner.

    Only revised expert versions are sent through this pass; untouched accepted
    strategies are left byte-for-byte as supplied to revalidation.
    """
    if not model:
        return active, {"requested": False, "reason": "model_not_configured"}
    revised_ids = {
        sid for sid, version in versions.items()
        if version.get("change_class") in {"quantifiable_parameter", "mapping_change"}
    }
    selected = [row for row in active if str(row.get("scenario_id") or "") in revised_ids]
    if not selected:
        return active, {"requested": False, "reason": "no_active_expert_revisions"}

    from src.optimization.scenario_planner import _parameterize_incomplete_strategies
    from src.optimization.schema import OptimizationScenario

    known_fields = {item.name for item in fields(OptimizationScenario)}
    scenario_models = []
    for row in selected:
        source = {key: value for key, value in row.items() if key in known_fields}
        # Force a fresh pass through the planner's database-presearch and
        # parameterization stage. This is an internal draft marker only; the
        # expert's saved parent/child version remains immutable. If the LLM
        # cannot support the revision, its returned not_computable state is
        # preserved and the regular contract gate will block execution.
        source["calculation_mode"] = "not_computable"
        source["not_computable_reason"] = "expert_revision_requires_fresh_strategy_parameterization"
        source["evidence_gaps"] = list(dict.fromkeys([
            *(source.get("evidence_gaps") or []),
            "Expert revision must be re-parameterized from current database pre-search and source evidence.",
        ]))
        scenario_models.append(OptimizationScenario(**source))
    trace_path = output_dir / "02_scenarios" / "expert_revision_planner_trace.jsonl"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    previous_trace = os.environ.get("OPTIMIZATION_PLANNER_TRACE_PATH")
    os.environ["OPTIMIZATION_PLANNER_TRACE_PATH"] = str(trace_path)
    try:
        parameterized, audit = _parameterize_incomplete_strategies(
            case_model=case_model,
            opportunity_space=opportunity_space,
            scenarios=scenario_models,
            model=model,
            llm_enabled=True,
            project=project,
            database=database,
        )
    except Exception as exc:
        audit = {"requested": True, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
        parameterized = scenario_models
    finally:
        if previous_trace is None:
            os.environ.pop("OPTIMIZATION_PLANNER_TRACE_PATH", None)
        else:
            os.environ["OPTIMIZATION_PLANNER_TRACE_PATH"] = previous_trace

    by_id = {str(row.scenario_id): row.to_dict() for row in parameterized}
    def apply_change(target: dict[str, Any], path: str, value: Any) -> None:
        parts = [int(item) if item.isdigit() else item
                 for item in path.replace("]", "").replace("[", ".").split(".") if item]
        cursor: Any = target
        for index, part in enumerate(parts[:-1]):
            next_part = parts[index + 1]
            if isinstance(cursor, dict):
                cursor = cursor.setdefault(part, [] if isinstance(next_part, int) else {})
            elif isinstance(cursor, list) and isinstance(part, int) and 0 <= part < len(cursor):
                cursor = cursor[part]
            else:
                return
        if not parts:
            return
        last = parts[-1]
        if isinstance(cursor, dict) and isinstance(last, str):
            cursor[last] = value
        elif isinstance(cursor, list) and isinstance(last, int) and 0 <= last < len(cursor):
            cursor[last] = value

    # The planner may fill missing fields, but must never erase or silently
    # change a value explicitly supplied and versioned by an expert.
    for sid in revised_ids:
        if sid in by_id:
            for change in (versions.get(sid) or {}).get("changes") or []:
                if isinstance(change, dict) and "field" in change and "after" in change:
                    apply_change(by_id[sid], str(change["field"]), change["after"])
    merged: list[dict[str, Any]] = []
    for row in active:
        replacement = by_id.get(str(row.get("scenario_id") or ""))
        if replacement is None:
            merged.append(row)
        else:
            merged.append({**replacement, **{
                key: row[key] for key in ("hitl_strategy_version", "hitl_consensus_status") if key in row
            }})
    audit.update({
        "source": "existing_optimization_strategy_parameterizer",
        "expert_revision_strategy_ids": sorted(revised_ids),
        "trace_path": str(trace_path),
        "trace_sha256": sha256_file(trace_path) if trace_path.exists() else None,
    })
    write_json(output_dir / "02_scenarios" / "expert_revision_parameterization.json", audit)
    return merged, audit


def _apply_expert_reporting_selection(
    *,
    results_doc: dict[str, Any],
    active_scenarios: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select a previously computed interval as the expert-branch headline.

    This is result selection only: it never changes any LCIA level or its
    impact values. The complete interval rows remain available for audit.
    """
    selections = {
        str(row.get("scenario_id")): str((row.get("reporting_selection") or {}).get("primary_level") or "").strip().lower()
        for row in active_scenarios
        if isinstance(row, dict) and isinstance(row.get("reporting_selection"), dict)
    }
    applied: list[dict[str, str]] = []
    for result in results_doc.get("results") or []:
        if not isinstance(result, dict):
            continue
        sid = str(result.get("scenario_id") or "")
        selected = selections.get(sid)
        if not selected or result.get("calculation_status") != "computed":
            continue
        levels = result.get("levels") or []
        level = next((item for item in levels if isinstance(item, dict) and str(item.get("interval") or "").lower() == selected), None)
        if level is None:
            applied.append({"scenario_id": sid, "requested_level": selected, "status": "selection_unavailable"})
            continue
        result["selected_level"] = level.get("label") or str(level.get("interval") or selected)
        for key in ("selected_level", "impact_reduction", "optimized_total_impact", "impact_reduction_percent"):
            if key in level and key != "selected_level":
                result[key] = level[key]
        applied.append({"scenario_id": sid, "requested_level": selected, "status": "selected"})
    results_doc["hitl_reporting_selections"] = applied
    return results_doc


def revalidate_run(
    run_dir: Path,
    *,
    project: str | None = None,
    database: str | None = None,
    actor: str = "hitl_cli",
    model: str | None = None,
    evidence_searcher: EvidenceSearcher | None = None,
    enable_evidence_search: bool = False,
) -> dict[str, Any]:
    """Recompute accepted versions in a new directory; never overwrite source outputs."""
    state = read_state(run_dir)
    snapshot, active, blocked = _active_scenarios(run_dir)
    active_version_records = load_latest_versions(run_dir)
    attempt = 1
    while (run_dir / f"recomputed_{attempt:02d}").exists():
        attempt += 1
    output_dir = run_dir / f"recomputed_{attempt:02d}"
    output_dir.mkdir(parents=True, exist_ok=False)
    case_model = _resolve_case_model(run_dir)
    active, expert_parameterization_audit = _parameterize_expert_revisions(
        active=active,
        versions=active_version_records,
        case_model=case_model,
        opportunity_space=snapshot.get("opportunity_space") or [],
        model=model,
        project=project,
        database=database,
        output_dir=output_dir,
    )
    snapshot_path = run_dir / "system_strategy_snapshot.json"
    decision_path = run_dir / ("branch_decisions.json" if (run_dir / "branch_decisions.json").exists() else "consensus_decisions.json")
    version_path = run_dir / "strategy_versions.json"
    scenario_doc = {
        "schema_version": "hitl_approved_scenario_doc_v1",
        "case_id": case_model.get("case_id"),
        "planner_policy": "HITL approved strategy versions only",
        "opportunity_space": [],
        "opportunity_reviews": [],
        "scenarios": active,
        "scenario_count": len(active),
    }
    write_json(output_dir / "input_scenario_doc.json", scenario_doc)
    write_json(output_dir / "input_case_model.json", case_model)
    version_audit_rows = []
    for scenario in active:
        sid = str(scenario.get("scenario_id") or "")
        version = active_version_records.get(sid)
        if not version:
            continue
        version_file_path = run_dir / "strategy_versions" / sid / f"v{int(version.get('child_version') or 0)}.json"
        version_audit_rows.append({
            "strategy_id": sid,
            "parent_version": version.get("parent_version"),
            "child_version": version.get("child_version"),
            "parent_hash": version.get("parent_hash"),
            "child_hash": version.get("child_hash"),
            "version_file_sha256": sha256_file(version_file_path),
            "source_review_id": version.get("source_review_id"),
            "source_review_hash": version.get("source_review_hash"),
            "modified_by": version.get("modified_by"),
            "change_class": version.get("change_class"),
            "changes": version.get("changes") or [],
            "revision_context": version.get("revision_context") or {},
        })
    version_audit_path = output_dir / "strategy_version_audit.json"
    write_json(version_audit_path, {
        "schema_version": "hitl_strategy_version_audit_v1",
        "case_id": case_model.get("case_id"),
        "active_strategy_versions": version_audit_rows,
        "note": "This audit preserves reviewer-supplied rationale and evidence claims; it does not independently verify cited sources.",
    }, overwrite=False)
    run_record: dict[str, Any] = {
        "schema_version": "hitl_revalidation_v1",
        "run_id": run_dir.name,
        "case_id": case_model.get("case_id"),
        "attempt": attempt,
        "created_at": utc_now(),
        "project": project,
        "database": database,
        "active_strategy_count": len(active),
        "expert_revision_parameterization": expert_parameterization_audit,
        "blocked_strategies": blocked,
        "expert_branch_isolation": bool((run_dir / "branch_decisions.json").exists()),
        "input_sha256": {
            "case_model_snapshot": sha256_file(run_dir / "case_model_snapshot.json"),
            "system_strategy_snapshot": sha256_file(snapshot_path),
            "decisions": sha256_file(decision_path),
            "strategy_versions": sha256_file(version_path) if version_path.exists() else None,
            "active_strategy_version_files": {row["strategy_id"]: row["version_file_sha256"] for row in version_audit_rows},
            "strategy_version_audit": sha256_file(version_audit_path),
        },
        "engine_code_sha256": {
            "contracts": sha256_file(Path(inspect.getfile(__import__("src.optimization.contracts", fromlist=["build_contracts"])) )) ,
            "compliance": sha256_file(Path(inspect.getfile(__import__("src.optimization.compliance", fromlist=["build_methodology_compliance"])) )) ,
            "mapping": sha256_file(Path(inspect.getfile(__import__("src.optimization.mapping", fromlist=["map_contracts"])) )) ,
            "executors": sha256_file(Path(inspect.getfile(__import__("src.optimization.executors", fromlist=["run_executors"])) )) ,
        },
        "status": "STARTED",
        "output_dir": str(output_dir),
    }
    write_json(output_dir / "revalidation_status.json", run_record)
    try:
        from src.optimization.contracts import build_contracts
        from src.optimization.compliance import build_methodology_compliance
        from src.optimization.mapping import map_contracts
        from src.optimization.executors import run_executors
        from src.optimization.portfolio import build_portfolios
        from src.optimization.relationships import build_strategy_relationships
        from src.optimization.intervals import build_optimization_intervals
        from src.optimization.evidence import build_evidence_rationale
        from src.optimization.reporting import write_reports

        contracts = build_contracts(scenario_doc=scenario_doc, case_model=case_model, output_dir=output_dir)
        compliance = build_methodology_compliance(case_model=case_model, scenario_doc=scenario_doc, contracts_doc=contracts, output_dir=output_dir)
        mapping = map_contracts(contracts_doc=contracts, case_model=case_model, output_dir=output_dir, project=project, database=database)
        evidence_retrieval = retrieve_evidence_for_mapping_gaps(
            case_model=case_model,
            contracts_doc=contracts,
            mapping_doc=mapping,
            model=model,
            searcher=evidence_searcher,
            enabled=enable_evidence_search,
        )
        write_json(output_dir / "07_evidence_retrieval" / "external_evidence_leads.json", evidence_retrieval)
        results = run_executors(contracts_doc=contracts, mapping_doc=mapping, case_model=case_model, output_dir=output_dir, project=project, database=database)
        results = _apply_expert_reporting_selection(results_doc=results, active_scenarios=active)
        write_json(output_dir / "05_lcia" / "computed_results.json", results)
        portfolios = build_portfolios(results_doc=results, scenario_doc=scenario_doc, output_dir=output_dir)
        relationships = build_strategy_relationships(scenario_doc=scenario_doc, compliance_doc=compliance, output_dir=output_dir)
        if (run_dir / "branch_decisions.json").exists():
            from .directed_combinations import build_expert_directed_combinations, write_interval_summary
            from .isolation import copy_brightway_project
            branch_rows = read_json(run_dir / "branch_decisions.json")
            expert_ids = {row.get("expert_id") for row in branch_rows}
            if len(expert_ids) != 1 or None in expert_ids:
                raise ValueError("independent expert branch requires one explicit expert identity")
            active_ids = {row["scenario_id"] for row in active}
            directed_decisions = []
            for row in branch_rows:
                action = row.get("final_decision") or row.get("decision")
                entry = {**row, "decision": action}
                if action == "REVISE":
                    entry["child_ids"] = [row["strategy_id"]] if row["strategy_id"] in active_ids else []
                    entry["execution_issues"] = [row["block_reason"]] if row.get("block_reason") else []
                directed_decisions.append(entry)
            execution_project = project
            if not execution_project and str(case_model.get('case_id') or '').startswith('TEST_FIXTURE'):
                execution_project = 'TEST_FIXTURE_no_production_project'
            if not str(execution_project or "").startswith(("hitl_isolated_", "TEST_FIXTURE")):
                from src.optimization.intervals import _infer_project
                execution_project = copy_brightway_project(project or _infer_project(), output_dir / "combination_isolation")
            directed = build_expert_directed_combinations(case_model=case_model, scenario_doc=scenario_doc,
                results_doc=results, compliance_doc=compliance, decisions=directed_decisions,
                expert_id=next(iter(expert_ids)), output_dir=output_dir,
                project=execution_project, database=database)
            intervals = write_interval_summary(directed, output_dir)
        else:
            intervals = build_optimization_intervals(case_model=case_model, scenario_doc=scenario_doc, results_doc=results, compliance_doc=compliance, relationships_doc=relationships, output_dir=output_dir, project=project, database=database)
        evidence = build_evidence_rationale(case_model=case_model, scenario_doc=scenario_doc, contracts_doc=contracts, mapping_doc=mapping, results_doc=results, portfolio_doc=portfolios, compliance_doc=compliance, relationships_doc=relationships, interval_doc=intervals, output_dir=output_dir)
        reports = write_reports(case_model=case_model, scenario_doc=scenario_doc, contracts_doc=contracts, mapping_doc=mapping, results_doc=results, portfolio_doc=portfolios, evidence_doc=evidence, compliance_doc=compliance, relationships_doc=relationships, interval_doc=intervals, output_dir=output_dir, write_paper_audit=False)
    except Exception as exc:
        run_record.update({"status": "RECOMPUTATION_BLOCKED", "blocked_reason": f"{type(exc).__name__}: {exc}"})
        write_json(output_dir / "revalidation_status.json", run_record)
        state["state"] = "RECOMPUTATION_BLOCKED"
        write_state(run_dir, state)
        add_event(run_dir, entity_id=run_dir.name, new_state=state["state"], actor=actor, reason=run_record["blocked_reason"])
        return run_record

    original_results = {str(row.get("scenario_id")): row for row in snapshot.get("results") or [] if isinstance(row, dict)}
    new_results = {str(row.get("scenario_id")): row for row in results.get("results") or [] if isinstance(row, dict)}
    comparison = []
    for sid in sorted(set(original_results) | set(new_results)):
        old = original_results.get(sid, {})
        new = new_results.get(sid, {})
        comparison.append({
            "strategy_id": sid,
            "original_calculation_status": old.get("calculation_status"),
            "new_calculation_status": new.get("calculation_status"),
            "original_impact_reduction_percent": old.get("impact_reduction_percent"),
            "new_impact_reduction_percent": new.get("impact_reduction_percent"),
            "original_optimized_total_impact": old.get("optimized_total_impact"),
            "new_optimized_total_impact": new.get("optimized_total_impact"),
            "original_levels": old.get("levels") or [],
            "new_levels": new.get("levels") or [],
            "new_not_computed_reason": new.get("not_computed_reason"),
        })
    write_json(output_dir / "before_after_strategy_results.json", comparison)
    write_csv(output_dir / "before_after_strategy_results.csv", comparison)
    computed = [row for row in new_results.values() if row.get("calculation_status") == "computed"]
    blocked.extend({"strategy_id": sid, "status": "RECOMPUTATION_BLOCKED", "reason": row.get("not_computed_reason") or "not_computed"} for sid, row in new_results.items() if row.get("calculation_status") != "computed")
    run_record.update({
        "status": "RECOMPUTED" if not blocked else "RECOMPUTED_WITH_BLOCKS",
        "computed_strategy_count": len(computed),
        "blocked_strategy_count": len(blocked),
        "blocked_strategies": blocked,
        "external_evidence_retrieval_count": evidence_retrieval.get("retrieval_count", 0),
        "external_evidence_policy": "unverified leads only; never passed to the calculation executor",
        "outputs": {
            "contracts": str(output_dir / "03_contracts" / "calculation_contracts.json"),
            "compliance": str(output_dir / "04_methodology" / "methodology_compliance.json"),
            "mapping": str(output_dir / "04_mapping" / "mapping_audit.json"),
            "results": str(output_dir / "05_lcia" / "computed_results.json"),
            "relationships": str(output_dir / "06_relationships" / "strategy_relationships.json"),
            "intervals": str(output_dir / "08_intervals" / "optimization_intervals.json"),
            "comparison": str(output_dir / "before_after_strategy_results.json"),
            "external_evidence_leads": str(output_dir / "07_evidence_retrieval" / "external_evidence_leads.json"),
            "strategy_version_audit": str(version_audit_path),
        },
        "output_sha256": {
            "scenario_doc": sha256_file(output_dir / "input_scenario_doc.json"),
            "contracts": sha256_file(output_dir / "03_contracts" / "calculation_contracts.json"),
            "compliance": sha256_file(output_dir / "04_methodology" / "methodology_compliance.json"),
            "mapping": sha256_file(output_dir / "04_mapping" / "mapping_audit.json"),
            "results": sha256_file(output_dir / "05_lcia" / "computed_results.json"),
            "portfolios": sha256_file(output_dir / "06_portfolios" / "portfolios.json"),
            "relationships": sha256_file(output_dir / "06_relationships" / "strategy_relationships.json"),
            "external_evidence_leads": sha256_file(output_dir / "07_evidence_retrieval" / "external_evidence_leads.json"),
            "strategy_version_audit": sha256_file(version_audit_path),
        },
    })
    write_json(output_dir / "revalidation_status.json", run_record)
    state["state"] = "RECOMPUTED" if not blocked else "RECOMPUTATION_BLOCKED"
    write_state(run_dir, state)
    add_event(run_dir, entity_id=run_dir.name, new_state=state["state"], actor=actor, reason=run_record["status"])
    return run_record

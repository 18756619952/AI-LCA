from __future__ import annotations

"""Task generation, blind-stage locking, and immutable expert submissions."""

from pathlib import Path
from typing import Any
import shutil

from .io import append_index, read_json, write_csv, write_json, read_state, write_state, add_event
from .schema import (
    ValidationError,
    canonical_hash,
    require_text,
    scan_forbidden_independent_leakage,
    sha256_file,
    utc_now,
    validate_assignments,
    validate_case_model_for_independent,
    validate_completion_record,
    validate_independent_proposal,
    validate_roster,
)


class FrozenPhaseError(RuntimeError):
    pass


def _load_doc(path: Path) -> Any:
    return read_json(path)


def _case_record(case_model: dict[str, Any], record_id: str) -> dict[str, Any]:
    for record in case_model.get("records") or []:
        if isinstance(record, dict) and str(record.get("record_id")) == str(record_id):
            return record
    raise ValidationError(f"hotspot record is absent from case_model.records: {record_id}")


def _independent_hotspot(case_model: dict[str, Any], hotspot: dict[str, Any]) -> dict[str, Any]:
    """Return a minimal, strategy-blind view of one hotspot."""
    record = _case_record(case_model, str(hotspot.get("record_id")))
    allowed = (
        "record_id", "flow_name", "flow_type", "flow_class", "stage", "amount", "unit",
        "provider_name", "reference_product", "provider_location", "impact", "impact_share",
        "exchange_type",
    )
    return {key: record.get(key) for key in allowed if key in record} | {
        "hotspot_impact": hotspot.get("impact"),
        "hotspot_impact_share": hotspot.get("impact_share"),
    }


def _task_payload(case_model: dict[str, Any], assignment: dict[str, str], *, task_id: str) -> dict[str, Any]:
    hotspots = [
        _independent_hotspot(case_model, h)
        for h in case_model.get("hotspots") or []
        if isinstance(h, dict)
    ]
    payload = {
        "schema_version": "hitl_independent_task_v1",
        "task_id": task_id,
        "expert_id": assignment["expert_id"],
        "case_id": assignment["case_id"],
        "task_type": "independent_strategy_proposal",
        "blind_phase": True,
        "case_context": {
            "product_name": case_model.get("product_name"),
            "functional_unit": case_model.get("functional_unit"),
            "system_boundary": case_model.get("system_boundary"),
            "impact_method": case_model.get("impact_method"),
            "impact_unit": case_model.get("impact_unit"),
        },
        "hotspots": hotspots,
        "technical_constraints": [
            "Preserve the stated functional unit unless explicitly documenting a change.",
            "State any product identity, allocation, or system-boundary change.",
            "Provide parameter units, ranges, and evidence when proposing a quantifiable strategy.",
            "Do not assume that a percentage estimate will be accepted as an LCA result.",
        ],
        "submission_fields": {
            "strategy_description": "",
            "hotspot_record_ids": [],
            "mechanism": "",
            "target_material_or_process": "",
            "applicability_conditions": "",
            "parameter_suggestions": [],
            "evidence": [],
            "functional_or_boundary_change_note": "",
        },
    }
    hits = scan_forbidden_independent_leakage(payload)
    if hits:
        raise ValidationError("independent task contains system-strategy leakage: " + ", ".join(hits))
    return payload


def create_run(
    *,
    run_dir: Path,
    case_model_path: Path,
    roster_path: Path,
    assignments_path: Path,
    actor: str = "hitl_cli",
    workflow_mode: str = "independent_then_system",
) -> dict[str, Any]:
    if workflow_mode not in {"independent_then_system", "system_first"}:
        raise ValidationError("workflow_mode must be independent_then_system or system_first")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"HITL run directory is not empty: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    case_model = validate_case_model_for_independent(_load_doc(case_model_path))
    roster = validate_roster(_load_doc(roster_path))
    assignments = validate_assignments(_load_doc(assignments_path), [x["expert_id"] for x in roster])
    case_id = str(case_model["case_id"])
    if any(row["case_id"] != case_id for row in assignments):
        raise ValidationError("all assignments must target the case_model case_id")
    write_json(run_dir / "case_model_snapshot.json", case_model, overwrite=False)
    write_json(run_dir / "expert_roster.json", roster, overwrite=False)
    write_json(run_dir / "task_assignments.json", assignments, overwrite=False)
    state = {
        "schema_version": "hitl_state_v1",
        "workflow_mode": workflow_mode,
        "run_id": run_dir.name,
        "case_id": case_id,
        "state": "PENDING_EXPERT_REVIEW",
        "independent_phase_locked": False,
        "created_at": utc_now(),
        "source_case_model": str(case_model_path),
        "source_case_model_sha256": sha256_file(case_model_path),
        "expert_count": len(roster),
        "assignment_count": len(assignments),
    }
    write_state(run_dir, state)
    add_event(run_dir, entity_id=run_dir.name, new_state=state["state"], actor=actor, reason="HITL run created")
    return state


def export_independent_tasks(run_dir: Path, *, actor: str = "hitl_cli") -> dict[str, Any]:
    state = read_state(run_dir)
    if state.get("independent_phase_locked"):
        raise FrozenPhaseError("independent phase is already locked")
    case_model = validate_case_model_for_independent(read_json(run_dir / "case_model_snapshot.json"))
    assignments = validate_assignments(
        read_json(run_dir / "task_assignments.json"),
        [x["expert_id"] for x in validate_roster(read_json(run_dir / "expert_roster.json"))],
    )
    manifest: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for assignment in assignments:
        task_id = f"independent_{assignment['expert_id']}_{assignment['case_id']}"
        payload = _task_payload(case_model, assignment, task_id=task_id)
        out = run_dir / "independent_tasks" / assignment["expert_id"] / f"{assignment['case_id']}.json"
        write_json(out, payload, overwrite=False)
        manifest.append({"task_id": task_id, "expert_id": assignment["expert_id"], "case_id": assignment["case_id"], "path": str(out.relative_to(run_dir)), "sha256": sha256_file(out)})
        for hotspot in payload["hotspots"]:
            csv_rows.append({"task_id": task_id, "expert_id": assignment["expert_id"], "case_id": assignment["case_id"], **hotspot})
    write_json(run_dir / "independent_task_manifest.json", manifest, overwrite=False)
    write_csv(run_dir / "independent_hotspots.csv", csv_rows)
    state["state"] = "PENDING_EXPERT_REVIEW"
    state["independent_task_exported"] = True
    write_state(run_dir, state)
    add_event(run_dir, entity_id=run_dir.name, new_state=state["state"], actor=actor, reason="independent expert tasks exported")
    return {"task_count": len(manifest), "manifest": str(run_dir / "independent_task_manifest.json")}


def _submission_for_assignment(run_dir: Path, expert_id: str, case_id: str) -> list[Path]:
    return sorted((run_dir / "independent_submissions" / expert_id / case_id).glob("*.json"))


def import_independent_submission(run_dir: Path, submission_path: Path, *, allow_late: bool = False, actor: str = "hitl_cli") -> dict[str, Any]:
    state = read_state(run_dir)
    proposal = validate_independent_proposal(read_json(submission_path))
    expert_id = str(proposal["expert_id"])
    case_id = str(proposal["case_id"])
    task_path = run_dir / "independent_tasks" / expert_id / f"{case_id}.json"
    if not task_path.exists():
        raise ValidationError(f"no exported independent task for {expert_id}/{case_id}")
    task = read_json(task_path)
    if state.get("independent_phase_locked"):
        if not allow_late:
            raise FrozenPhaseError("independent phase is locked; use allow_late to retain a late submission separately")
        destination = run_dir / "late_submissions" / expert_id / case_id / f"{proposal['proposal_id']}.json"
        write_json(destination, {"proposal": proposal, "source_sha256": sha256_file(submission_path), "received_at": utc_now(), "late": True}, overwrite=False)
        return {"status": "LATE_SUBMISSION_RETAINED", "path": str(destination)}
    expected = {str(task.get("expert_id")), str(task.get("case_id"))}
    if {expert_id, case_id} != expected:
        raise ValidationError("submission expert_id/case_id does not match task")
    if any(path.stem == str(proposal["proposal_id"]) for path in _submission_for_assignment(run_dir, expert_id, case_id)):
        raise FileExistsError(f"proposal_id already exists: {proposal['proposal_id']}")
    destination = run_dir / "independent_submissions" / expert_id / case_id / f"{proposal['proposal_id']}.json"
    write_json(destination, {"proposal": proposal, "source_sha256": sha256_file(submission_path), "received_at": utc_now(), "late": False}, overwrite=False)
    append_index(run_dir / "independent_submissions_index.json", {"proposal_id": proposal["proposal_id"], "expert_id": expert_id, "case_id": case_id, "path": str(destination.relative_to(run_dir)), "sha256": sha256_file(destination)}, unique_key="proposal_id")
    state["state"] = "INDEPENDENT_PROPOSAL_SUBMITTED"
    write_state(run_dir, state)
    add_event(run_dir, entity_id=proposal["proposal_id"], new_state=state["state"], actor=actor, reason="independent proposal imported")
    return {"status": "SUBMITTED", "path": str(destination)}


def freeze_independent(run_dir: Path, completion_path: Path, *, actor: str = "hitl_cli") -> dict[str, Any]:
    state = read_state(run_dir)
    if state.get("independent_phase_locked"):
        raise FrozenPhaseError("independent phase is already locked")
    roster = validate_roster(read_json(run_dir / "expert_roster.json"))
    assignments = validate_assignments(read_json(run_dir / "task_assignments.json"), [x["expert_id"] for x in roster])
    raw = read_json(completion_path)
    if isinstance(raw, dict):
        raw = raw.get("completion_records")
    records = [validate_completion_record(row) for row in (raw or [])]
    expected = {(row["expert_id"], row["case_id"]) for row in assignments}
    actual = {(row["expert_id"], row["case_id"]) for row in records}
    if expected != actual:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValidationError(f"completion records do not exactly cover assignments; missing={missing}, extra={extra}")
    for row in records:
        submissions = _submission_for_assignment(run_dir, row["expert_id"], row["case_id"])
        if row["status"] == "submitted" and not submissions:
            raise ValidationError(f"assignment marked submitted without a proposal: {row['expert_id']}/{row['case_id']}")
        if row["status"] == "not_submitted" and submissions:
            raise ValidationError(f"assignment marked not_submitted but has proposal files: {row['expert_id']}/{row['case_id']}")
    write_json(run_dir / "completion_records.json", records, overwrite=False)
    frozen_index = []
    files = [run_dir / "completion_records.json", run_dir / "case_model_snapshot.json", run_dir / "expert_roster.json", run_dir / "task_assignments.json"]
    for row in records:
        for path in _submission_for_assignment(run_dir, row["expert_id"], row["case_id"]):
            frozen_index.append({"path": str(path.relative_to(run_dir)), "sha256": sha256_file(path), "expert_id": row["expert_id"], "case_id": row["case_id"]})
            files.append(path)
    lock = {"schema_version": "hitl_independent_lock_v1", "locked_at": utc_now(), "completion_records_sha256": sha256_file(run_dir / "completion_records.json"), "files": frozen_index, "completion_count": len(records), "submitted_count": sum(row["status"] == "submitted" for row in records), "not_submitted_count": sum(row["status"] == "not_submitted" for row in records)}
    write_json(run_dir / "independent_lock.json", lock, overwrite=False)
    state["independent_phase_locked"] = True
    state["state"] = "INDEPENDENT_PHASE_LOCKED"
    write_state(run_dir, state)
    add_event(run_dir, entity_id=run_dir.name, new_state=state["state"], actor=actor, reason="all assignments accounted for and independent phase frozen")
    return lock


def _strategy_review_row(scenario: dict[str, Any], contract: dict[str, Any], compliance: dict[str, Any], mapping: dict[str, Any], result: dict[str, Any], *, run_dir: Path) -> dict[str, Any]:
    row = {
        "strategy_id": scenario.get("scenario_id"),
        "strategy_version": 1,
        "case_id": scenario.get("case_id"),
        "hotspot_record_ids": scenario.get("affected_record_ids") or [],
        "strategy_description": scenario.get("description"),
        "mechanism": scenario.get("mechanism"),
        "intervention_level": scenario.get("intervention_level"),
        "target_scope": scenario.get("target_scope"),
        "target_product": scenario.get("target_product"),
        "target_material": scenario.get("target_material"),
        "original_background_process": [{"record_id": r, "provider": ""} for r in scenario.get("affected_record_ids") or []],
        "proposed_process_or_parameter": {"database_search_terms": scenario.get("database_search_terms") or [], "parameter_set": scenario.get("parameter_set") or {}, "assumptions": scenario.get("assumptions") or []},
        "calculation_mode": contract.get("calculation_mode"),
        "parameter_source": {"source_type": contract.get("parameter_source_type"), "claim": contract.get("parameter_source_claim"), "verification_status": contract.get("parameter_verification_status")},
        "computed_effect": {"calculation_status": result.get("calculation_status"), "not_computed_reason": result.get("not_computed_reason"), "impact_reduction_percent": result.get("impact_reduction_percent"), "baseline_total_impact": result.get("baseline_total_impact"), "levels": result.get("levels") or []},
        "risk_and_boundary": {"boundary_risk": scenario.get("boundary_risk"), "expected_boundary_change": scenario.get("expected_boundary_change"), "allocation_assumption": scenario.get("allocation_assumption"), "functional_equivalence_claim": scenario.get("functional_equivalence_claim"), "compliance": compliance},
        "compatibility": {"scenario_family_id": scenario.get("scenario_family_id"), "pathway_id": scenario.get("pathway_id")},
        "evidence": scenario.get("evidence_packets") or [],
    }
    if scenario.get("hitl_origin") == "independent_expert_proposal":
        proposal = _frozen_proposal_for_review(run_dir, scenario)
        row["proposal_origin"] = "independent_expert_proposal"
        row["independent_proposal"] = {
            "proposal_id": proposal.get("proposal_id"),
            "hotspot_record_ids": proposal.get("hotspot_record_ids") or [],
            "strategy_description": proposal.get("strategy_description"),
            "mechanism": proposal.get("mechanism"),
            "target_material_or_process": proposal.get("target_material_or_process"),
            "applicability_conditions": proposal.get("applicability_conditions"),
            "parameter_suggestions": proposal.get("parameter_suggestions") or [],
            "evidence": proposal.get("evidence") or [],
            "functional_or_boundary_change_note": proposal.get("functional_or_boundary_change_note"),
        }
    return row


def _frozen_proposal_for_review(run_dir: Path, scenario: dict[str, Any]) -> dict[str, Any]:
    proposal_id = str(scenario.get("hitl_source_proposal_id") or "")
    for index_row in read_json(run_dir / "independent_submissions_index.json"):
        if str(index_row.get("proposal_id")) == proposal_id:
            wrapper = read_json(run_dir / str(index_row["path"]))
            return wrapper["proposal"]
    raise ValidationError(f"source independent proposal is not in frozen submissions: {proposal_id}")


def export_system_review_tasks(
    run_dir: Path,
    *,
    scenario_doc_path: Path,
    contracts_path: Path,
    compliance_path: Path,
    mapping_path: Path,
    results_path: Path,
    actor: str = "hitl_cli",
) -> dict[str, Any]:
    state = read_state(run_dir)
    if state.get("workflow_mode") != "system_first" and not state.get("independent_phase_locked"):
        raise FrozenPhaseError("system review tasks require a locked independent phase")
    scenarios_doc = read_json(scenario_doc_path)
    contracts_doc = read_json(contracts_path)
    compliance_doc = read_json(compliance_path)
    mapping_doc = read_json(mapping_path)
    results_doc = read_json(results_path)
    contracts = {str(x.get("scenario_id")): x for x in contracts_doc.get("contracts") or [] if isinstance(x, dict)}
    compliance = {str(x.get("scenario_id")): x for x in compliance_doc.get("rows") or [] if isinstance(x, dict)}
    mappings = {str(x.get("scenario_id")): x for x in mapping_doc.get("mappings") or [] if isinstance(x, dict)}
    results = {str(x.get("scenario_id")): x for x in results_doc.get("results") or [] if isinstance(x, dict)}
    rows = []
    for scenario in scenarios_doc.get("scenarios") or []:
        if not isinstance(scenario, dict):
            continue
        sid = str(scenario.get("scenario_id") or "")
        if not sid:
            continue
        row = _strategy_review_row(scenario, contracts.get(sid, {}), compliance.get(sid, {}), mappings.get(sid, {}), results.get(sid, {}), run_dir=run_dir)
        row["case_id"] = state.get("case_id")
        if scenario.get("hitl_origin") == "independent_expert_proposal":
            row["proposer_expert_id"] = str(scenario.get("hitl_proposer_expert_id") or "")
        rows.append(row)
    tasks = []
    roster = validate_roster(read_json(run_dir / "expert_roster.json"))
    for expert in roster:
        for row in rows:
            if row.get("proposal_origin") == "independent_expert_proposal" and row.get("proposer_expert_id") == expert["expert_id"]:
                continue
            review_row = {key: value for key, value in row.items() if key != "proposer_expert_id"}
            task = {"schema_version": "hitl_system_review_task_v1", "task_id": f"review_{expert['expert_id']}_{row['strategy_id']}_v1", "expert_id": expert["expert_id"], "case_id": state.get("case_id"), "task_type": "system_strategy_review", "blind_phase": False, "strategy": review_row, "rating_options": {"dimensions": ["PASS", "CONDITIONAL", "FAIL", "INSUFFICIENT_EVIDENCE"], "final_decision": ["ACCEPT", "REVISE", "REJECT", "INSUFFICIENT_EVIDENCE"]}}
            out = run_dir / "system_review_tasks" / expert["expert_id"] / f"{row['strategy_id']}_v1.json"
            tasks.append({"task_id": task["task_id"], "expert_id": expert["expert_id"], "strategy_id": row["strategy_id"], "path": str(out.relative_to(run_dir))})
    proposal_rows = [row for row in rows if row.get("proposal_origin") == "independent_expert_proposal"]
    for row in proposal_rows:
        if not any(task["strategy_id"] == row["strategy_id"] for task in tasks):
            raise ValidationError(f"no independent reviewer is available for proposal {row['strategy_id']}")
    snapshot = {"schema_version": "hitl_system_strategy_snapshot_v1", "source_hashes": {"scenario_doc": sha256_file(scenario_doc_path), "contracts": sha256_file(contracts_path), "compliance": sha256_file(compliance_path), "mapping": sha256_file(mapping_path), "results": sha256_file(results_path)}, "scenarios": scenarios_doc.get("scenarios") or [], "contracts": contracts_doc.get("contracts") or [], "compliance": compliance_doc.get("rows") or [], "mappings": mapping_doc.get("mappings") or [], "results": results_doc.get("results") or [], "review_rows": [{key: value for key, value in row.items() if key != "proposer_expert_id"} for row in rows]}
    write_json(run_dir / "system_strategy_snapshot.json", snapshot, overwrite=False)
    for task_row, roster_row in ((item, next(x for x in roster if x["expert_id"] == item["expert_id"])) for item in tasks):
        review_row = next(row for row in rows if row["strategy_id"] == task_row["strategy_id"])
        review_row = {key: value for key, value in review_row.items() if key != "proposer_expert_id"}
        task = {"schema_version": "hitl_system_review_task_v1", "task_id": task_row["task_id"], "expert_id": roster_row["expert_id"], "case_id": state.get("case_id"), "task_type": "system_strategy_review", "blind_phase": False, "strategy": review_row, "rating_options": {"dimensions": ["PASS", "CONDITIONAL", "FAIL", "INSUFFICIENT_EVIDENCE"], "final_decision": ["ACCEPT", "REVISE", "REJECT", "INSUFFICIENT_EVIDENCE"]}}
        write_json(run_dir / task_row["path"], task, overwrite=False)
    tasks = [{"task_id": item["task_id"], "expert_id": item["expert_id"], "strategy_id": item["strategy_id"], "path": item["path"], "sha256": sha256_file(run_dir / item["path"])} for item in tasks]
    write_json(run_dir / "system_review_task_manifest.json", tasks, overwrite=False)
    state["state"] = "SYSTEM_REVIEW_TASK_EXPORTED"
    write_state(run_dir, state)
    add_event(run_dir, entity_id=run_dir.name, new_state=state["state"], actor=actor, reason="system strategy review tasks exported after independent lock")
    return {"strategy_count": len(rows), "task_count": len(tasks), "manifest": str(run_dir / "system_review_task_manifest.json")}

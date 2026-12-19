from __future__ import annotations

"""Evaluate frozen independent proposals through the existing optimization engine."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any

from .io import read_json, write_json
from .schema import ValidationError, sha256_file, utc_now
from .tasks import export_system_review_tasks
from .evidence_retrieval import EvidenceSearcher, retrieve_evidence_for_mapping_gaps


def evaluate_independent_proposals(
    run_dir: Path,
    *,
    proposal_specs_path: Path,
    scenario_doc_path: Path,
    contracts_path: Path,
    compliance_path: Path,
    mapping_path: Path,
    results_path: Path,
    project: str | None = None,
    database: str | None = None,
    actor: str = "hitl_cli",
    model: str | None = None,
    evidence_searcher: EvidenceSearcher | None = None,
    enable_evidence_search: bool = False,
) -> dict[str, Any]:
    """Evaluate every frozen proposal and export it for five-dimension review.

    Natural-language proposals are never converted directly into numeric
    assumptions. A researcher may provide an explicit scenario spec, mark the
    proposal not_quantifiable, or request ``planner_parameterization``. The
    latter creates a non-computable draft from the frozen expert text and runs
    it through the same database-presearch/LLM parameterizer used by the system
    planner before contracts, methodology checks, database mapping and LCIA.
    The parameterizer's output remains subject to those downstream gates.
    """
    state = read_json(run_dir / "state.json")
    if not state.get("independent_phase_locked"):
        raise ValidationError("independent proposals must be frozen before evaluation")
    if state.get("workflow_mode") == "system_first":
        raise ValidationError("independent proposal evaluation is not available in system_first mode")
    if (run_dir / "system_strategy_snapshot.json").exists() or (run_dir / "system_review_task_manifest.json").exists():
        raise ValidationError("system review tasks already exist; proposal candidates must be added before review export")

    case_model = read_json(run_dir / "case_model_snapshot.json")
    base_scenario_doc = read_json(scenario_doc_path)
    base_contracts = read_json(contracts_path)
    base_compliance = read_json(compliance_path)
    base_mapping = read_json(mapping_path)
    base_results = read_json(results_path)
    case_id = str(state.get("case_id") or "")
    for label, doc in (
        ("scenario_doc", base_scenario_doc),
        ("contracts", base_contracts),
        ("compliance", base_compliance),
        ("mapping", base_mapping),
        ("results", base_results),
    ):
        source_case = str(doc.get("case_id") or "")
        if source_case and source_case != case_id:
            raise ValidationError(f"{label} case_id does not match HITL run: {source_case}")

    proposals = _frozen_proposals(run_dir)
    spec_doc = read_json(proposal_specs_path)
    if not isinstance(spec_doc, dict) or str(spec_doc.get("case_id") or "") != case_id:
        raise ValidationError("proposal spec file must be an object for this HITL case_id")
    specs = spec_doc.get("proposals")
    if not isinstance(specs, list):
        raise ValidationError("proposal spec file must contain a proposals array")
    specs_by_id: dict[str, dict[str, Any]] = {}
    for row in specs:
        if not isinstance(row, dict) or not str(row.get("proposal_id") or "").strip():
            raise ValidationError("each proposal spec must include proposal_id")
        proposal_id = str(row["proposal_id"])
        if proposal_id in specs_by_id:
            raise ValidationError(f"duplicate proposal spec: {proposal_id}")
        specs_by_id[proposal_id] = row
    if set(specs_by_id) != set(proposals):
        raise ValidationError(
            "proposal specs must account for every frozen submission exactly once; "
            f"missing={sorted(set(proposals) - set(specs_by_id))}, "
            f"extra={sorted(set(specs_by_id) - set(proposals))}"
        )

    records = {
        str(row.get("record_id")): row
        for row in case_model.get("records") or []
        if isinstance(row, dict) and row.get("record_id")
    }
    candidate_scenarios = []
    dispositions: dict[str, str] = {}
    for proposal_id, wrapper in proposals.items():
        proposal = wrapper["proposal"]
        spec = specs_by_id[proposal_id]
        disposition = str(spec.get("disposition") or "").strip().lower()
        if disposition not in {"quantifiable", "not_quantifiable", "planner_parameterization"}:
            raise ValidationError(
                f"{proposal_id}: disposition must be quantifiable, not_quantifiable, "
                "or planner_parameterization"
            )
        scenario_id = "independent_proposal_" + sha256(proposal_id.encode("utf-8")).hexdigest()[:16]
        hotspot_ids = [str(item) for item in proposal.get("hotspot_record_ids") or []]
        missing_hotspots = sorted(set(hotspot_ids) - set(records))
        if missing_hotspots:
            raise ValidationError(f"{proposal_id}: proposal references unknown hotspot records {missing_hotspots}")

        if disposition in {"quantifiable", "planner_parameterization"}:
            raw_scenario = spec.get("scenario")
            if disposition == "quantifiable" and not isinstance(raw_scenario, dict):
                raise ValidationError(f"{proposal_id}: quantifiable disposition requires a scenario object")
            if disposition == "planner_parameterization" and raw_scenario is None:
                # This is an intentionally incomplete draft. It carries the
                # expert's text and hotspot links, but no fabricated values.
                raw_scenario = {
                    "calculation_mode": "not_computable",
                    "not_computable_reason": "frozen independent expert proposal requires system-planner parameterization",
                    "target_scope": "foreground_exchange",
                    "intervention_level": "material",
                    "target_product": case_model.get("product_name") or "",
                    "target_material": case_model.get("product_name") or "",
                    "evidence_level": "screening",
                    "result_layer": "exploratory",
                    "boundary_risk": "medium",
                    "assumptions": deepcopy(proposal.get("parameter_suggestions") or []),
                    "database_search_terms": deepcopy(proposal.get("database_search_terms") or []),
                    "evidence_packets": deepcopy(proposal.get("evidence") or []),
                    "source_requirements": deepcopy(proposal.get("source_requirements") or []),
                }
            if not isinstance(raw_scenario, dict):
                raise ValidationError(f"{proposal_id}: scenario must be an object when supplied")
            scenario = deepcopy(raw_scenario)
            for fixed in ("scenario_id", "case_id", "generated_by", "hitl_source_proposal_id"):
                scenario.pop(fixed, None)
            mode = str(scenario.get("calculation_mode") or "").strip()
            if not mode or (disposition == "quantifiable" and mode == "not_computable"):
                raise ValidationError(f"{proposal_id}: a quantifiable attempt requires an explicit calculation_mode")
            affected = [str(item) for item in scenario.get("affected_record_ids") or hotspot_ids]
            missing_affected = sorted(set(affected) - set(records))
            if missing_affected:
                raise ValidationError(f"{proposal_id}: scenario references unknown baseline records {missing_affected}")
            if not set(hotspot_ids).intersection(affected):
                raise ValidationError(f"{proposal_id}: scenario must remain linked to at least one proposed hotspot")
            scenario.update({
                "scenario_id": scenario_id,
                "case_id": case_id,
                "name": scenario.get("name") or proposal["strategy_description"][:160],
                "description": scenario.get("description") or proposal["strategy_description"],
                "mechanism": scenario.get("mechanism") or proposal.get("mechanism") or "",
                "intervention_level": scenario.get("intervention_level") or "material",
                "affected_record_ids": affected,
                "evidence_packets": scenario.get("evidence_packets") or proposal.get("evidence") or [],
                "generated_by": (
                    "hitl_independent_proposal_draft"
                    if disposition == "planner_parameterization"
                    else "hitl_independent_proposal_adapter"
                ),
                "hitl_origin": "independent_expert_proposal",
                "hitl_source_proposal_id": proposal_id,
                "hitl_proposer_expert_id": str(proposal.get("expert_id") or ""),
            })
        else:
            reason = str(spec.get("not_quantifiable_reason") or "").strip()
            if not reason:
                raise ValidationError(f"{proposal_id}: not_quantifiable requires not_quantifiable_reason")
            scenario = {
                "scenario_id": scenario_id,
                "case_id": case_id,
                "name": proposal["strategy_description"][:160],
                "description": proposal["strategy_description"],
                "mechanism": proposal.get("mechanism") or "",
                "affected_record_ids": hotspot_ids,
                "calculation_mode": "not_computable",
                "not_computable_reason": reason,
                "evidence_level": "insufficient_evidence",
                "result_layer": "exploratory",
                "boundary_risk": "high",
                "evidence_packets": proposal.get("evidence") or [],
                "generated_by": "hitl_independent_proposal_adapter",
                "hitl_origin": "independent_expert_proposal",
                "hitl_source_proposal_id": proposal_id,
                "hitl_proposer_expert_id": str(proposal.get("expert_id") or ""),
            }
        candidate_scenarios.append(scenario)
        dispositions[scenario_id] = disposition

    existing_ids = {
        str(row.get("scenario_id"))
        for row in base_scenario_doc.get("scenarios") or []
        if isinstance(row, dict) and row.get("scenario_id")
    }
    candidate_ids = {str(row["scenario_id"]) for row in candidate_scenarios}
    duplicates = existing_ids & candidate_ids
    if duplicates:
        raise ValidationError(f"proposal scenario id collision: {sorted(duplicates)}")

    attempt = 1
    while (run_dir / f"proposal_evaluation_{attempt:02d}").exists():
        attempt += 1
    output_dir = run_dir / f"proposal_evaluation_{attempt:02d}"
    output_dir.mkdir(parents=True, exist_ok=False)
    candidate_doc = {
        "schema_version": "hitl_independent_proposal_scenarios_v1",
        "case_id": case_id,
        "opportunity_space": base_scenario_doc.get("opportunity_space") or [],
        "opportunity_reviews": base_scenario_doc.get("opportunity_reviews") or [],
        "scenarios": candidate_scenarios,
        "scenario_count": len(candidate_scenarios),
    }
    write_json(output_dir / "input_proposal_scenarios.json", candidate_doc, overwrite=False)
    write_json(output_dir / "input_case_model.json", case_model, overwrite=False)

    planner_rows = [
        row for row in candidate_scenarios
        if dispositions.get(str(row.get("scenario_id"))) == "planner_parameterization"
    ]
    parameterization_audit: dict[str, Any] = {
        "requested": bool(planner_rows),
        "status": "not_requested",
        "strategy_ids": [str(row.get("scenario_id")) for row in planner_rows],
        "source": "existing_optimization_strategy_parameterizer",
    }
    if planner_rows:
        import os
        from dataclasses import fields
        from src.optimization.schema import OptimizationScenario
        from src.optimization.scenario_planner import _parameterize_incomplete_strategies

        known_fields = {field.name for field in fields(OptimizationScenario)}
        planner_scenarios = [
            OptimizationScenario(**{key: value for key, value in row.items() if key in known_fields})
            for row in planner_rows
        ]
        trace_path = output_dir / "02_scenarios" / "independent_proposal_planner_trace.jsonl"
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        previous_trace = os.environ.get("OPTIMIZATION_PLANNER_TRACE_PATH")
        os.environ["OPTIMIZATION_PLANNER_TRACE_PATH"] = str(trace_path)
        try:
            parameterized, parameterization_audit = _parameterize_incomplete_strategies(
                case_model=case_model,
                opportunity_space=base_scenario_doc.get("opportunity_space") or [],
                scenarios=planner_scenarios,
                model=model,
                llm_enabled=bool(model),
                project=project,
                database=database,
            )
        finally:
            if previous_trace is None:
                os.environ.pop("OPTIMIZATION_PLANNER_TRACE_PATH", None)
            else:
                os.environ["OPTIMIZATION_PLANNER_TRACE_PATH"] = previous_trace
        parameterized_by_id = {str(row.scenario_id): row.to_dict() for row in parameterized}
        for index, row in enumerate(candidate_scenarios):
            if dispositions.get(str(row.get("scenario_id"))) != "planner_parameterization":
                continue
            result = parameterized_by_id.get(str(row["scenario_id"]))
            if result is not None:
                # Keep provenance and proposal/hotspot identity from the
                # frozen submission while taking only planner-produced engine
                # fields from the existing strategy parameterizer.
                for key, value in result.items():
                    if key not in {"scenario_id", "case_id", "hitl_source_proposal_id", "hitl_proposer_expert_id"}:
                        row[key] = value
                row["scenario_id"] = result["scenario_id"]
                row["case_id"] = case_id
                row["hitl_source_proposal_id"] = str(row["hitl_source_proposal_id"])
                row["hitl_proposer_expert_id"] = str(row.get("hitl_proposer_expert_id") or "")
                row["affected_record_ids"] = list(dict.fromkeys([
                    *[str(item) for item in result.get("affected_record_ids") or []],
                    *[str(item) for item in row.get("affected_record_ids") or []],
                ]))
        candidate_doc["scenarios"] = candidate_scenarios
        write_json(output_dir / "input_proposal_scenarios.json", candidate_doc)
        parameterization_audit = {
            **parameterization_audit,
            "requested": True,
            "source": "existing_optimization_strategy_parameterizer",
            "trace_path": str(trace_path),
            "trace_sha256": sha256_file(trace_path) if trace_path.exists() else None,
            "expert_proposal_ids": [str(row.get("hitl_source_proposal_id") or "") for row in planner_rows],
        }
        write_json(output_dir / "proposal_parameterization_audit.json", parameterization_audit, overwrite=False)

    from src.optimization.contracts import build_contracts
    from src.optimization.compliance import build_methodology_compliance
    from src.optimization.mapping import map_contracts
    from src.optimization.executors import run_executors

    candidate_contracts = build_contracts(scenario_doc=candidate_doc, case_model=case_model, output_dir=output_dir)
    candidate_compliance = build_methodology_compliance(case_model=case_model, scenario_doc=candidate_doc, contracts_doc=candidate_contracts, output_dir=output_dir)
    candidate_mapping = map_contracts(contracts_doc=candidate_contracts, case_model=case_model, output_dir=output_dir, project=project, database=database)
    evidence_retrieval = retrieve_evidence_for_mapping_gaps(
        case_model=case_model,
        contracts_doc=candidate_contracts,
        mapping_doc=candidate_mapping,
        model=model,
        searcher=evidence_searcher,
        enabled=enable_evidence_search,
    )
    evidence_path = output_dir / "07_evidence_retrieval" / "external_evidence_leads.json"
    write_json(evidence_path, evidence_retrieval, overwrite=False)
    candidate_results = run_executors(contracts_doc=candidate_contracts, mapping_doc=candidate_mapping, case_model=case_model, output_dir=output_dir, project=project, database=database)

    combined = {
        "scenario_doc": _merge_doc(base_scenario_doc, candidate_doc, "scenarios", "scenario_count"),
        "contracts": _merge_doc(base_contracts, candidate_contracts, "contracts", "contract_count"),
        "compliance": _merge_doc(base_compliance, candidate_compliance, "rows", None),
        "mapping": _merge_doc(base_mapping, candidate_mapping, "mappings", "mapping_count"),
        "results": _merge_doc(base_results, candidate_results, "results", "result_count"),
    }
    review_inputs = {}
    for key, doc in combined.items():
        filename = {
            "scenario_doc": "scenario_doc.json",
            "contracts": "contracts.json",
            "compliance": "compliance.json",
            "mapping": "mapping.json",
            "results": "results.json",
        }[key]
        path = output_dir / "review_inputs" / filename
        write_json(path, doc, overwrite=False)
        review_inputs[key] = str(path)

    by_result = {str(row.get("scenario_id")): row for row in candidate_results.get("results") or [] if isinstance(row, dict)}
    contract_by_id = {str(row.get("scenario_id")): row for row in candidate_contracts.get("contracts") or [] if isinstance(row, dict)}
    evaluation_rows = []
    for scenario in candidate_scenarios:
        sid = str(scenario["scenario_id"])
        result = by_result.get(sid, {})
        contract = contract_by_id.get(sid, {})
        evaluation_rows.append({
            "proposal_id": scenario["hitl_source_proposal_id"],
            "scenario_id": sid,
            "requested_disposition": dispositions[sid],
            "calculation_mode": contract.get("calculation_mode"),
            "contract_status": contract.get("computability_status"),
            "calculation_status": result.get("calculation_status"),
            "not_computed_reason": result.get("not_computed_reason") or contract.get("not_computable_reason"),
            "impact_reduction_percent": result.get("impact_reduction_percent"),
            "source_proposal_sha256": proposals[str(scenario["hitl_source_proposal_id"])]["sha256"],
        })
    evaluation = {
        "schema_version": "hitl_independent_proposal_evaluation_v1",
        "created_at": utc_now(),
        "run_id": run_dir.name,
        "case_id": case_id,
        "attempt": attempt,
        "output_dir": str(output_dir),
        "status": "EVALUATED_FOR_EXPERT_REVIEW",
        "proposal_count": len(candidate_scenarios),
        "planner_parameterization_count": len(planner_rows),
        "planner_parameterization": parameterization_audit,
        "computed_count": sum(row["calculation_status"] == "computed" for row in evaluation_rows),
        "not_computed_count": sum(row["calculation_status"] != "computed" for row in evaluation_rows),
        "input_hashes": {
            "proposal_specs": sha256_file(proposal_specs_path),
            "source_scenario_doc": sha256_file(scenario_doc_path),
            "source_contracts": sha256_file(contracts_path),
            "source_compliance": sha256_file(compliance_path),
            "source_mapping": sha256_file(mapping_path),
            "source_results": sha256_file(results_path),
        },
        "proposal_results": evaluation_rows,
        "engine_outputs": {
            "contracts": str(output_dir / "03_contracts" / "calculation_contracts.json"),
            "compliance": str(output_dir / "04_methodology" / "methodology_compliance.json"),
            "mapping": str(output_dir / "04_mapping" / "mapping_audit.json"),
            "results": str(output_dir / "05_lcia" / "computed_results.json"),
            "external_evidence_leads": str(evidence_path),
        },
        "engine_output_hashes": {
            "contracts": sha256_file(output_dir / "03_contracts" / "calculation_contracts.json"),
            "compliance": sha256_file(output_dir / "04_methodology" / "methodology_compliance.json"),
            "mapping": sha256_file(output_dir / "04_mapping" / "mapping_audit.json"),
            "results": sha256_file(output_dir / "05_lcia" / "computed_results.json"),
            "external_evidence_leads": sha256_file(evidence_path),
        },
        "review_inputs": review_inputs,
    }
    write_json(output_dir / "evaluation_status.json", evaluation, overwrite=False)
    review = export_system_review_tasks(
        run_dir,
        scenario_doc_path=Path(review_inputs["scenario_doc"]),
        contracts_path=Path(review_inputs["contracts"]),
        compliance_path=Path(review_inputs["compliance"]),
        mapping_path=Path(review_inputs["mapping"]),
        results_path=Path(review_inputs["results"]),
        actor=actor,
    )
    evaluation["review_export"] = review
    write_json(output_dir / "evaluation_status.json", evaluation)
    return evaluation


def _frozen_proposals(run_dir: Path) -> dict[str, dict[str, Any]]:
    lock_path = run_dir / "independent_lock.json"
    index_path = run_dir / "independent_submissions_index.json"
    if not lock_path.exists() or not index_path.exists():
        raise ValidationError("frozen independent submissions and lock are required")
    lock = read_json(lock_path)
    locked = {str(row.get("path")): str(row.get("sha256")) for row in lock.get("files") or [] if isinstance(row, dict)}
    out: dict[str, dict[str, Any]] = {}
    for row in read_json(index_path):
        proposal_id = str(row.get("proposal_id") or "")
        relative = str(row.get("path") or "")
        path = run_dir / relative
        expected_hash = locked.get(relative)
        if not expected_hash or not path.exists() or sha256_file(path) != expected_hash or expected_hash != str(row.get("sha256")):
            raise ValidationError(f"frozen proposal hash check failed: {proposal_id}")
        wrapper = read_json(path)
        proposal = wrapper.get("proposal") if isinstance(wrapper, dict) else None
        if not isinstance(proposal, dict) or str(proposal.get("proposal_id") or "") != proposal_id or wrapper.get("late"):
            raise ValidationError(f"invalid or late frozen proposal: {proposal_id}")
        if proposal_id in out:
            raise ValidationError(f"duplicate frozen proposal id: {proposal_id}")
        out[proposal_id] = {"proposal": proposal, "path": relative, "sha256": expected_hash}
    return out


def _merge_doc(base: dict[str, Any], addition: dict[str, Any], key: str, count_key: str | None) -> dict[str, Any]:
    merged = deepcopy(base)
    original_rows = [row for row in merged.get(key) or [] if isinstance(row, dict)]
    added_rows = [row for row in addition.get(key) or [] if isinstance(row, dict)]
    original_ids = {str(row.get("scenario_id")) for row in original_rows}
    added_ids = [str(row.get("scenario_id")) for row in added_rows]
    if len(added_ids) != len(set(added_ids)) or original_ids.intersection(added_ids):
        raise ValidationError(f"duplicate scenario identifiers in merged {key}")
    merged[key] = original_rows + added_rows
    if count_key:
        merged[count_key] = len(merged[key])
    merged.setdefault("case_id", addition.get("case_id"))
    return merged

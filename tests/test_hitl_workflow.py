from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.hitl.reporting import export_audit_report
from src.hitl.revalidate import revalidate_run
from src.hitl.reviews import build_consensus, import_review
from src.hitl.schema import ValidationError, validate_review
from src.hitl.tasks import (
    FrozenPhaseError,
    create_run,
    export_independent_tasks,
    export_system_review_tasks,
    freeze_independent,
    import_independent_submission,
)
from src.hitl.versions import create_revision


def _write(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _case_model() -> dict:
    return {
        "schema_version": "fixture",
        "case_id": "TEST_FIXTURE_PP",
        "product_name": "fixture product",
        "functional_unit": "1 kg product",
        "system_boundary": "cradle-to-gate",
        "impact_unit": "kg CO2-eq",
        "impact_method": ["TEST", "GWP100"],
        "baseline_total_impact": 100.0,
        "records": [{
            "record_id": "row_001",
            "flow_name": "virgin polymer",
            "flow_type": "technosphere",
            "flow_class": "material",
            "stage": "production",
            "amount": 1.0,
            "unit": "kg",
            "provider_name": "fixture polymer production",
            "reference_product": "polymer",
            "provider_location": "GLO",
            "impact": 80.0,
            "impact_share": 0.8,
            "exchange_type": "technosphere",
        }],
        "hotspots": [{"record_id": "row_001", "flow_name": "virgin polymer", "impact": 80.0, "impact_share": 0.8}],
    }


def _scenario_docs() -> tuple[dict, dict, dict, dict, dict]:
    scenario = {
        "scenario_id": "fixture_recycled_content",
        "name": "Fixture recycled content",
        "description": "Replace a fraction of virgin polymer.",
        "intervention_level": "circularity",
        "affected_record_ids": ["row_001"],
        "mechanism": "mass replacement",
        "calculation_mode": "external_factor",
        "evidence_level": "literature_parameter",
        "result_layer": "scenario",
        "boundary_risk": "low",
        "assumptions": [{"name": "replacement_ratio", "values": [0.1, 0.2, 0.3], "parameter_set": {"conservative": 0.1, "central": 0.2, "ambitious": 0.3}, "unit": "fraction", "human_review_required": True}],
        "parameter_set": {"conservative": {"parameter_name": "replacement_ratio", "value": 0.1, "unit": "fraction"}, "central": {"parameter_name": "replacement_ratio", "value": 0.2, "unit": "fraction"}, "ambitious": {"parameter_name": "replacement_ratio", "value": 0.3, "unit": "fraction"}},
        "database_search_terms": [],
        "target_scope": "product_composition",
        "target_product": "virgin polymer",
        "target_material": "polymer",
        "scenario_family_id": "fixture",
        "pathway_id": "recycled_content",
        "functional_equivalence_claim": "same product function",
        "allocation_assumption": "cut-off",
        "generated_by": "TEST_FIXTURE",
        "evidence_packets": [],
    }
    return (
        {"case_id": "TEST_FIXTURE_PP", "scenarios": [scenario]},
        {"contracts": [{"scenario_id": scenario["scenario_id"], "contract_id": scenario["scenario_id"] + "_contract", "calculation_mode": "external_factor", "parameter_source_type": "fixture", "parameter_source_claim": "fixture", "parameter_verification_status": "not_performed", "computability_status": "computable", "target_scope": "product_composition", "human_review_required": True}]},
        {"rows": [{"scenario_id": scenario["scenario_id"], "functional_unit_consistency": "pass", "system_boundary_consistency": "qualified", "functional_equivalence": "qualified", "headline_eligibility": "scenario"}]},
        {"mappings": [{"scenario_id": scenario["scenario_id"], "contract_id": scenario["scenario_id"] + "_contract", "status": "parameter_mapped"}]},
        {"results": [{"scenario_id": scenario["scenario_id"], "calculation_status": "computed", "impact_reduction_percent": 8.0, "baseline_total_impact": 100.0, "levels": []}]},
    )


def _review(review_id: str, expert_id: str, decision: str = "REVISE") -> dict:
    rating = {"rating": "PASS", "reason": "checked", "conditions": ""}
    dimensions = {name: dict(rating) for name in ("technical_validity", "functional_equivalence", "boundary_consistency", "parameter_credibility", "practical_feasibility")}
    return {"review_id": review_id, "expert_id": expert_id, "case_id": "TEST_FIXTURE_PP", "strategy_id": "fixture_recycled_content", "strategy_version": 1, "dimensions": dimensions, "final_decision": decision, "final_reason": "revision requested" if decision != "ACCEPT" else "accepted"}


def test_explicit_decision_is_independent_of_dimension_ratings() -> None:
    review = _review("blocking", "e1", "ACCEPT")
    review["dimensions"]["technical_validity"] = {
        "rating": "FAIL",
        "reason": "TEST_FIXTURE blocking evidence",
        "conditions": "",
    }
    review["dimensions"]["boundary_consistency"] = {
        "rating": "CONDITIONAL",
        "reason": "TEST_FIXTURE conditional rating without a separate conditions cell",
        "conditions": "",
    }
    validated = validate_review(review)
    assert validated["final_decision"] == "ACCEPT"
    assert validated["dimensions"]["technical_validity"]["rating"] == "FAIL"
    assert validated["dimensions"]["boundary_consistency"]["rating"] == "CONDITIONAL"


def test_expert_disagreement_requires_explicit_review_resolution(tmp_path: Path) -> None:
    case = _write(tmp_path / "case.json", _case_model())
    roster = _write(tmp_path / "roster.json", [{"expert_id": "e1"}, {"expert_id": "e2"}])
    assignments = _write(tmp_path / "assignments.json", [{"expert_id": "e1", "case_id": "TEST_FIXTURE_PP"}, {"expert_id": "e2", "case_id": "TEST_FIXTURE_PP"}])
    run = tmp_path / "run"
    create_run(run_dir=run, case_model_path=case, roster_path=roster, assignments_path=assignments)
    export_independent_tasks(run)
    for expert in ("e1", "e2"):
        proposal = _write(tmp_path / f"{expert}.json", {"proposal_id": f"p-{expert}", "expert_id": expert, "case_id": "TEST_FIXTURE_PP", "hotspot_record_ids": ["row_001"], "strategy_description": "TEST_FIXTURE idea", "parameter_suggestions": [], "evidence": []})
        import_independent_submission(run, proposal)
    freeze_independent(run, _write(tmp_path / "completion.json", [{"expert_id": x, "case_id": "TEST_FIXTURE_PP", "status": "submitted"} for x in ("e1", "e2")]))
    docs = _scenario_docs()
    paths = [_write(tmp_path / f"{name}.json", doc) for name, doc in zip(("scenarios", "contracts", "compliance", "mapping", "results"), docs)]
    export_system_review_tasks(run, scenario_doc_path=paths[0], contracts_path=paths[1], compliance_path=paths[2], mapping_path=paths[3], results_path=paths[4])
    review_ids = []
    for expert, decision in (("e1", "ACCEPT"), ("e2", "REVISE")):
        review_id = f"review-{expert}"
        review_ids.append(review_id)
        import_review(run, _write(tmp_path / f"{review_id}.json", _review(review_id, expert, decision)))
    unresolved = build_consensus(run, _write(tmp_path / "consensus_unresolved.json", [{"strategy_id": "fixture_recycled_content", "operator_id": "operator", "outcome": "INCLUDE", "rationale": "TEST_FIXTURE explicit outcome", "resolved_review_ids": []}]), actor="operator")
    assert unresolved["final_review_required"] == 1
    assert unresolved["accepted"] == 0
    resolved = build_consensus(run, _write(tmp_path / "consensus_resolved.json", [{"strategy_id": "fixture_recycled_content", "operator_id": "operator", "outcome": "INCLUDE", "rationale": "TEST_FIXTURE reviewed both positions and documented resolution", "resolved_review_ids": review_ids}]), actor="operator")
    assert resolved["accepted"] == 1


def test_blind_lock_and_versioned_reviews(tmp_path: Path) -> None:
    case = _write(tmp_path / "case.json", _case_model())
    roster = _write(tmp_path / "roster.json", [{"expert_id": "e1"}, {"expert_id": "e2"}])
    assignments = _write(tmp_path / "assignments.json", [{"expert_id": "e1", "case_id": "TEST_FIXTURE_PP"}, {"expert_id": "e2", "case_id": "TEST_FIXTURE_PP"}])
    run = tmp_path / "run"
    create_run(run_dir=run, case_model_path=case, roster_path=roster, assignments_path=assignments)
    export_independent_tasks(run)
    blind_text = (run / "independent_tasks/e1/TEST_FIXTURE_PP.json").read_text()
    assert "fixture_recycled_content" not in blind_text
    p1 = _write(tmp_path / "p1.json", {"proposal_id": "p1", "expert_id": "e1", "case_id": "TEST_FIXTURE_PP", "hotspot_record_ids": ["row_001"], "strategy_description": "independent idea", "parameter_suggestions": [], "evidence": []})
    p2 = _write(tmp_path / "p2.json", {"proposal_id": "p2", "expert_id": "e2", "case_id": "TEST_FIXTURE_PP", "hotspot_record_ids": ["row_001"], "strategy_description": "second idea", "parameter_suggestions": [], "evidence": []})
    import_independent_submission(run, p1)
    import_independent_submission(run, p2)
    completion = _write(tmp_path / "completion.json", [{"expert_id": "e1", "case_id": "TEST_FIXTURE_PP", "status": "submitted"}, {"expert_id": "e2", "case_id": "TEST_FIXTURE_PP", "status": "submitted"}])
    freeze_independent(run, completion)
    with pytest.raises(FrozenPhaseError):
        import_independent_submission(run, p1)
    sdoc, contracts, compliance, mapping, results = _scenario_docs()
    paths = []
    for name, doc in [("scenarios", sdoc), ("contracts", contracts), ("compliance", compliance), ("mapping", mapping), ("results", results)]:
        paths.append(_write(tmp_path / f"{name}.json", doc))
    export_system_review_tasks(run, scenario_doc_path=paths[0], contracts_path=paths[1], compliance_path=paths[2], mapping_path=paths[3], results_path=paths[4])
    review_path = _write(tmp_path / "review.json", _review("r1", "e1"))
    import_review(run, review_path)
    changes = [{"field": "parameter_set.central.value", "after": 0.15, "unit": "fraction"}]
    _write(tmp_path / "changes.json", changes)
    record = create_revision(run, strategy_id="fixture_recycled_content", changes=changes, modified_by="e1", source_review_id="r1")
    assert record["change_class"] == "quantifiable_parameter"
    assert record["status"] == "REVALIDATION_REQUIRED"
    second = create_revision(run, strategy_id="fixture_recycled_content", changes=[{"field": "parameter_set.ambitious.value", "after": 0.25, "unit": "fraction"}], modified_by="e1", source_review_id="r1")
    assert second["child_version"] == 3
    assert len(json.loads((run / "strategy_versions.json").read_text(encoding="utf-8"))) == 2


def test_consensus_does_not_majority_auto_accept_and_revalidation_uses_existing_engine(tmp_path: Path) -> None:
    case = _write(tmp_path / "case.json", _case_model())
    roster = _write(tmp_path / "roster.json", [{"expert_id": "e1"}])
    assignments = _write(tmp_path / "assignments.json", [{"expert_id": "e1", "case_id": "TEST_FIXTURE_PP"}])
    run = tmp_path / "run"
    create_run(run_dir=run, case_model_path=case, roster_path=roster, assignments_path=assignments)
    export_independent_tasks(run)
    proposal = _write(tmp_path / "p.json", {"proposal_id": "p", "expert_id": "e1", "case_id": "TEST_FIXTURE_PP", "hotspot_record_ids": ["row_001"], "strategy_description": "idea", "parameter_suggestions": [], "evidence": []})
    import_independent_submission(run, proposal)
    freeze_independent(run, _write(tmp_path / "completion.json", [{"expert_id": "e1", "case_id": "TEST_FIXTURE_PP", "status": "submitted"}]))
    docs = _scenario_docs()
    paths = [_write(tmp_path / f"{name}.json", doc) for name, doc in zip(("scenarios", "contracts", "compliance", "mapping", "results"), docs)]
    export_system_review_tasks(run, scenario_doc_path=paths[0], contracts_path=paths[1], compliance_path=paths[2], mapping_path=paths[3], results_path=paths[4])
    import_review(run, _write(tmp_path / "review.json", _review("r", "e1", "ACCEPT")))
    summary = build_consensus(run, _write(tmp_path / "consensus.json", [{"strategy_id": "fixture_recycled_content", "operator_id": "operator", "outcome": "INCLUDE", "rationale": "explicit review", "resolved_review_ids": []}]), actor="operator")
    assert summary["accepted"] == 1
    result = revalidate_run(run)
    assert result["status"] in {"RECOMPUTED", "RECOMPUTED_WITH_BLOCKS", "RECOMPUTATION_BLOCKED"}
    assert (run / "recomputed_01" / "03_contracts/calculation_contracts.json").exists()
    assert (run / "recomputed_01" / "05_lcia/computed_results.json").exists()
    report = export_audit_report(run)
    assert report["counts"]["reviews"] == 1
    assert (run / "independent_proposals.csv").exists()
    assert (run / "system_strategy_review_tasks.csv").exists()
    assert (run / "expert_quantified_results.json").exists()
    assert (run / "hitl_audit_manifest.json").exists()


def test_single_expert_branch_decision_revalidates_without_cross_expert_consensus(tmp_path: Path) -> None:
    case = _write(tmp_path / "case.json", _case_model())
    roster = _write(tmp_path / "roster.json", [{"expert_id": "e1"}])
    assignments = _write(tmp_path / "assignments.json", [{"expert_id": "e1", "case_id": "TEST_FIXTURE_PP"}])
    run = tmp_path / "branch"
    create_run(run_dir=run, case_model_path=case, roster_path=roster, assignments_path=assignments, workflow_mode="system_first")
    docs = _scenario_docs()
    paths = [_write(tmp_path / f"branch_{name}.json", doc) for name, doc in zip(("scenarios", "contracts", "compliance", "mapping", "results"), docs)]
    export_system_review_tasks(run, scenario_doc_path=paths[0], contracts_path=paths[1], compliance_path=paths[2], mapping_path=paths[3], results_path=paths[4])
    review = _review("branch-review", "e1", "ACCEPT")
    review["dimensions"]["technical_validity"] = {"rating": "CONDITIONAL", "reason": "TEST_FIXTURE reason", "conditions": ""}
    import_review(run, _write(tmp_path / "branch_review.json", review))
    _write(run / "branch_decisions.json", [{"strategy_id": "fixture_recycled_content", "expert_id": "e1", "review_id": "branch-review", "final_decision": "ACCEPT", "status": "ACCEPTED"}])

    result = revalidate_run(run)
    assert not (run / "consensus_decisions.json").exists()
    assert result["status"] in {"RECOMPUTED", "RECOMPUTED_WITH_BLOCKS"}
    assert (Path(result["output_dir"]) / "05_lcia/computed_results.json").exists()


def test_mapping_change_reenters_mapping_and_structural_change_is_blocked(tmp_path: Path) -> None:
    case = _write(tmp_path / "case.json", _case_model())
    roster = _write(tmp_path / "roster.json", [{"expert_id": "e1"}])
    assignments = _write(tmp_path / "assignments.json", [{"expert_id": "e1", "case_id": "TEST_FIXTURE_PP"}])
    run = tmp_path / "run"
    create_run(run_dir=run, case_model_path=case, roster_path=roster, assignments_path=assignments)
    export_independent_tasks(run)
    proposal = _write(tmp_path / "proposal.json", {"proposal_id": "p", "expert_id": "e1", "case_id": "TEST_FIXTURE_PP", "hotspot_record_ids": ["row_001"], "strategy_description": "idea", "parameter_suggestions": [], "evidence": []})
    import_independent_submission(run, proposal)
    freeze_independent(run, _write(tmp_path / "completion.json", [{"expert_id": "e1", "case_id": "TEST_FIXTURE_PP", "status": "submitted"}]))
    docs = _scenario_docs()
    paths = [_write(tmp_path / f"{name}.json", doc) for name, doc in zip(("scenarios", "contracts", "compliance", "mapping", "results"), docs)]
    export_system_review_tasks(run, scenario_doc_path=paths[0], contracts_path=paths[1], compliance_path=paths[2], mapping_path=paths[3], results_path=paths[4])
    import_review(run, _write(tmp_path / "review.json", _review("r", "e1")))
    create_revision(run, strategy_id="fixture_recycled_content", changes=[{"field": "target_material", "after": "recycled polymer"}], modified_by="e1", source_review_id="r")
    build_consensus(run, _write(tmp_path / "consensus.json", [{"strategy_id": "fixture_recycled_content", "operator_id": "op", "outcome": "INCLUDE", "rationale": "explicit", "resolved_review_ids": []}]), actor="op")
    result = revalidate_run(run)
    assert (Path(result["output_dir"]) / "04_mapping/mapping_audit.json").exists()
    assert result["status"] in {"RECOMPUTED", "RECOMPUTED_WITH_BLOCKS", "RECOMPUTATION_BLOCKED"}

    structural_run = tmp_path / "structural_run"
    create_run(run_dir=structural_run, case_model_path=case, roster_path=roster, assignments_path=assignments)
    export_independent_tasks(structural_run)
    import_independent_submission(structural_run, proposal)
    freeze_independent(structural_run, _write(tmp_path / "completion_structural.json", [{"expert_id": "e1", "case_id": "TEST_FIXTURE_PP", "status": "submitted"}]))
    export_system_review_tasks(structural_run, scenario_doc_path=paths[0], contracts_path=paths[1], compliance_path=paths[2], mapping_path=paths[3], results_path=paths[4])
    import_review(structural_run, _write(tmp_path / "review_structural.json", _review("r_structural", "e1")))
    create_revision(structural_run, strategy_id="fixture_recycled_content", changes=[{"field": "system_boundary", "after": "cradle-to-grave"}], modified_by="e1", source_review_id="r_structural")
    build_consensus(structural_run, _write(tmp_path / "consensus_structural.json", [{"strategy_id": "fixture_recycled_content", "operator_id": "op", "outcome": "INCLUDE", "rationale": "explicit", "resolved_review_ids": []}]), actor="op")
    blocked = revalidate_run(structural_run)
    assert any(row["reason"] == "structural_change" for row in blocked["blocked_strategies"])

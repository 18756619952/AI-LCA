from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.hitl.proposal_pipeline import evaluate_independent_proposals
from src.hitl.revalidate import revalidate_run
from src.hitl.reviews import build_consensus, import_review
from src.hitl.schema import ValidationError
from src.hitl.tasks import create_run, export_independent_tasks, freeze_independent, import_independent_submission


def _write(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _case_model() -> dict:
    return {
        "schema_version": "TEST_FIXTURE",
        "case_id": "TEST_FIXTURE_PP",
        "product_name": "TEST_FIXTURE polypropylene resin",
        "functional_unit": "1 kg resin",
        "system_boundary": "cradle-to-gate",
        "impact_unit": "kg CO2-eq",
        "impact_method": ["TEST_FIXTURE", "GWP100"],
        "baseline_total_impact": 100.0,
        "records": [{
            "record_id": "fixture_row_1",
            "flow_name": "virgin polypropylene resin",
            "flow_type": "technosphere",
            "flow_class": "material",
            "stage": "production",
            "amount": 1.0,
            "unit": "kg",
            "provider_name": "TEST_FIXTURE polymer producer",
            "reference_product": "polypropylene resin",
            "provider_location": "GLO",
            "impact": 80.0,
            "impact_share": 0.8,
            "exchange_type": "technosphere",
        }],
        "hotspots": [{
            "record_id": "fixture_row_1",
            "flow_name": "virgin polypropylene resin",
            "impact": 80.0,
            "impact_share": 0.8,
        }],
    }


def _proposal(proposal_id: str, expert_id: str) -> dict:
    return {
        "proposal_id": proposal_id,
        "expert_id": expert_id,
        "case_id": "TEST_FIXTURE_PP",
        "hotspot_record_ids": ["fixture_row_1"],
        "strategy_description": f"TEST_FIXTURE proposal {proposal_id}",
        "mechanism": "TEST_FIXTURE mechanism for an isolated software test",
        "parameter_suggestions": [],
        "evidence": [],
    }


def _review(review_id: str, expert_id: str, strategy_id: str) -> dict:
    dimensions = {
        "technical_validity": {
            "rating": "PASS",
            "reason": "TEST_FIXTURE code-path check: the explicit external_factor mode reached the existing executor and returned a computed row.",
            "conditions": "",
        },
        "functional_equivalence": {
            "rating": "PASS",
            "reason": "TEST_FIXTURE scenario carries the unchanged 1 kg resin functional unit and the test's same-function assertion.",
            "conditions": "",
        },
        "boundary_consistency": {
            "rating": "PASS",
            "reason": "TEST_FIXTURE scenario retains the cradle-to-gate boundary and does not add a life-cycle stage.",
            "conditions": "",
        },
        "parameter_credibility": {
            "rating": "CONDITIONAL",
            "reason": "TEST_FIXTURE interval values and placeholder citation exercise contract parsing only; they are not evidence for a real reduction factor.",
            "conditions": "Use only to test import and consensus handling; replace with a traceable source before any real calculation.",
        },
        "practical_feasibility": {
            "rating": "CONDITIONAL",
            "reason": "TEST_FIXTURE contains no plant, supplier, cost, or operating data from which implementation feasibility could be assessed.",
            "conditions": "This is a workflow fixture, not an engineering feasibility assessment.",
        },
    }
    return {
        "review_id": review_id,
        "expert_id": expert_id,
        "case_id": "TEST_FIXTURE_PP",
        "strategy_id": strategy_id,
        "strategy_version": 1,
        "dimensions": dimensions,
        "final_decision": "ACCEPT",
        "final_reason": "TEST_FIXTURE explicit decision for a software integration test.",
    }


def test_frozen_independent_proposal_runs_engine_and_revalidates_after_consensus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The engine is exercised end to end while database availability is held
    # unavailable, so this fixture never depends on a local Brightway project.
    monkeypatch.setattr(
        "src.optimization.mapping._database_status",
        lambda *, project, database: {"available": False, "reason": "TEST_FIXTURE database unavailable"},
    )
    parameterizer_calls = {}

    def fixture_parameterizer(**kwargs):
        parameterizer_calls.update(kwargs)
        rows = kwargs["scenarios"]
        assert len(rows) == 1
        assert rows[0].calculation_mode == "not_computable"
        assert rows[0].scenario_id.startswith("independent_proposal_")
        assert rows[0].affected_record_ids == ["fixture_row_1"]
        rows[0].calculation_mode = "external_factor"
        rows[0].assumptions = [{
            "name": "external_reduction_percent",
            "values": [5, 10, 15],
            "parameter_set": {"conservative": 5, "central": 10, "ambitious": 15},
            "parameter_value": 10,
            "unit": "percent",
            "source_basis": "literature_parameter",
            "source_claim": "TEST_FIXTURE parameterizer result; never scientific evidence",
            "human_review_required": True,
        }]
        rows[0].generated_by = "llm_strategy_parameterizer"
        return rows, {"requested": True, "status": "TEST_FIXTURE_parameterized"}

    monkeypatch.setattr(
        "src.optimization.scenario_planner._parameterize_incomplete_strategies",
        fixture_parameterizer,
    )
    case_path = _write(tmp_path / "case_model.json", _case_model())
    roster_path = _write(tmp_path / "roster.json", [{"expert_id": "fixture_e1"}, {"expert_id": "fixture_e2"}])
    assignments_path = _write(tmp_path / "assignments.json", [
        {"expert_id": "fixture_e1", "case_id": "TEST_FIXTURE_PP"},
        {"expert_id": "fixture_e2", "case_id": "TEST_FIXTURE_PP"},
    ])
    run_dir = tmp_path / "hitl_run"
    create_run(run_dir=run_dir, case_model_path=case_path, roster_path=roster_path, assignments_path=assignments_path)
    export_independent_tasks(run_dir)
    import_independent_submission(run_dir, _write(tmp_path / "p1.json", _proposal("fixture_p1", "fixture_e1")))
    import_independent_submission(run_dir, _write(tmp_path / "p2.json", _proposal("fixture_p2", "fixture_e2")))
    import_independent_submission(run_dir, _write(tmp_path / "p3.json", _proposal("fixture_p3", "fixture_e1")))
    freeze_independent(run_dir, _write(tmp_path / "completion.json", [
        {"expert_id": expert_id, "case_id": "TEST_FIXTURE_PP", "status": "submitted"}
        for expert_id in ("fixture_e1", "fixture_e2")
    ]))

    original_scenarios = _write(tmp_path / "scenarios.json", {
        "case_id": "TEST_FIXTURE_PP", "opportunity_space": [], "opportunity_reviews": [], "scenarios": [], "scenario_count": 0,
    })
    original_contracts = _write(tmp_path / "contracts.json", {"case_id": "TEST_FIXTURE_PP", "contracts": [], "contract_count": 0})
    original_compliance = _write(tmp_path / "compliance.json", {"case_id": "TEST_FIXTURE_PP", "rows": []})
    original_mapping = _write(tmp_path / "mapping.json", {"case_id": "TEST_FIXTURE_PP", "mappings": [], "mapping_count": 0})
    original_results = _write(tmp_path / "results.json", {"case_id": "TEST_FIXTURE_PP", "baseline_total_impact": 100.0, "results": [], "result_count": 0})
    proposal_specs = _write(tmp_path / "proposal_specs.json", {
        "case_id": "TEST_FIXTURE_PP",
        "proposals": [
            {
                "proposal_id": "fixture_p1",
                "disposition": "quantifiable",
                "scenario": {
                    "calculation_mode": "external_factor",
                    "target_scope": "foreground_exchange",
                    "target_product": "polypropylene resin",
                    "target_material": "polymer",
                    "evidence_level": "literature_parameter",
                    "result_layer": "exploratory",
                    "boundary_risk": "low",
                    "functional_equivalence_claim": "TEST_FIXTURE: same 1 kg resin function and cradle-to-gate boundary",
                    "assumptions": [{
                        "name": "external_reduction_percent",
                        "values": [10, 20, 30],
                        "unit": "percent",
                        "source_basis": "literature_parameter",
                        "source_claim": "TEST_FIXTURE source citation used only to exercise the input schema",
                        "uncertainty_note": "TEST_FIXTURE interval for software verification only",
                    }],
                },
            },
            {
                "proposal_id": "fixture_p2",
                "disposition": "planner_parameterization",
            },
            {
                "proposal_id": "fixture_p3",
                "disposition": "not_quantifiable",
                "not_quantifiable_reason": "TEST_FIXTURE: proposal has no evidence-backed parameter set yet.",
            },
        ],
    })

    evaluation = evaluate_independent_proposals(
        run_dir,
        proposal_specs_path=proposal_specs,
        scenario_doc_path=original_scenarios,
        contracts_path=original_contracts,
        compliance_path=original_compliance,
        mapping_path=original_mapping,
        results_path=original_results,
    )
    assert evaluation["proposal_count"] == 3
    assert evaluation["computed_count"] == 2
    assert evaluation["not_computed_count"] == 1
    assert evaluation["planner_parameterization_count"] == 1
    assert parameterizer_calls["project"] is None
    assert parameterizer_calls["database"] is None
    computed = next(row for row in evaluation["proposal_results"] if row["proposal_id"] == "fixture_p1")
    assert computed["calculation_status"] == "computed"
    assert computed["impact_reduction_percent"] == pytest.approx(24.0)

    scenario_id = computed["scenario_id"]
    eval_dir = run_dir / "proposal_evaluation_01"
    candidate_result = json.loads((eval_dir / "05_lcia" / "computed_results.json").read_text(encoding="utf-8"))
    assert candidate_result["results"][0]["calculation_status"] == "computed"
    assert candidate_result["results"][0]["impact_reduction"] == pytest.approx(24.0)
    assert (run_dir / "system_review_tasks" / "fixture_e2" / f"{scenario_id}_v1.json").exists()
    assert not (run_dir / "system_review_tasks" / "fixture_e1" / f"{scenario_id}_v1.json").exists()

    import_review(run_dir, _write(tmp_path / "review.json", _review("fixture_review_p1", "fixture_e2", scenario_id)))
    consensus_path = _write(tmp_path / "consensus.json", [{
        "strategy_id": scenario_id,
        "operator_id": "fixture_operator",
        "outcome": "INCLUDE",
        "rationale": "TEST_FIXTURE: explicit integration-test approval",
        "resolved_review_ids": [],
    }])
    assert build_consensus(run_dir, consensus_path, actor="fixture_operator")["accepted"] == 1

    recomputed = revalidate_run(run_dir)
    assert recomputed["status"] == "RECOMPUTED_WITH_BLOCKS"
    final_results = json.loads(Path(recomputed["outputs"]["results"]).read_text(encoding="utf-8"))
    final = next(row for row in final_results["results"] if row["scenario_id"] == scenario_id)
    assert final["calculation_status"] == "computed"
    assert final["impact_reduction_percent"] == pytest.approx(24.0)


def test_proposal_specs_must_explicitly_cover_every_frozen_proposal(tmp_path: Path) -> None:
    # Fail early on spec omissions; this guards against silently dropping a
    # submitted proposal from evaluation.
    run_dir = tmp_path / "not_a_run"
    case_path = _write(tmp_path / "case_model.json", _case_model())
    roster_path = _write(tmp_path / "roster.json", [{"expert_id": "fixture_e1"}])
    assignments_path = _write(tmp_path / "assignments.json", [{"expert_id": "fixture_e1", "case_id": "TEST_FIXTURE_PP"}])
    create_run(run_dir=run_dir, case_model_path=case_path, roster_path=roster_path, assignments_path=assignments_path)
    export_independent_tasks(run_dir)
    import_independent_submission(run_dir, _write(tmp_path / "proposal.json", _proposal("fixture_p1", "fixture_e1")))
    freeze_independent(run_dir, _write(tmp_path / "completion.json", [
        {"expert_id": "fixture_e1", "case_id": "TEST_FIXTURE_PP", "status": "submitted"},
    ]))
    docs = [
        _write(tmp_path / "scenarios.json", {"case_id": "TEST_FIXTURE_PP", "scenarios": []}),
        _write(tmp_path / "contracts.json", {"case_id": "TEST_FIXTURE_PP", "contracts": []}),
        _write(tmp_path / "compliance.json", {"case_id": "TEST_FIXTURE_PP", "rows": []}),
        _write(tmp_path / "mapping.json", {"case_id": "TEST_FIXTURE_PP", "mappings": []}),
        _write(tmp_path / "results.json", {"case_id": "TEST_FIXTURE_PP", "results": []}),
    ]
    specs = _write(tmp_path / "proposal_specs.json", {"case_id": "TEST_FIXTURE_PP", "proposals": []})
    with pytest.raises(ValidationError, match="proposal specs must account for every frozen submission exactly once"):
        evaluate_independent_proposals(
            run_dir,
            proposal_specs_path=specs,
            scenario_doc_path=docs[0],
            contracts_path=docs[1],
            compliance_path=docs[2],
            mapping_path=docs[3],
            results_path=docs[4],
        )

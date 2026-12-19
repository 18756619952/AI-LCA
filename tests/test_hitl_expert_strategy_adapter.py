from __future__ import annotations

import pytest

from src.hitl import expert_strategy_adapter as adapter
from src.hitl.expert_branches import _plan_expert_revision
from src.hitl import revalidate
from src.optimization.schema import OptimizationScenario


def _scenario() -> dict:
    return {
        "scenario_id": "system_strategy_1",
        "case_id": "PP_Virgin",
        "name": "Bio-based polymer route",
        "description": "Replace fossil feedstock with bio-based feedstock.",
        "intervention_level": "foreground_process",
        "affected_record_ids": ["row_002"],
        "mechanism": "database_replacement",
        "calculation_mode": "database_replacement",
        "evidence_level": "screening",
        "result_layer": "exploratory",
        "boundary_risk": "medium",
        "assumptions": [{
            "name": "relative_impact_reduction_percent",
            "unit": "percent",
            "parameter_set": {"conservative": 50, "central": 70, "ambitious": 85},
            "values": [50, 70, 85],
            "parameter_value": 70,
        }],
        "parameter_set": {},
        "database_search_terms": ["polypropylene production"],
        "target_material": "polypropylene",
        "target_product": "polypropylene",
        "pathway_id": "fossil_pp",
        "scenario_family_id": "pp_feedstock",
        "functional_equivalence_claim": "same polymer function",
        "expected_boundary_change": "",
        "allocation_assumption": "cut-off",
        "target_scope": "foreground_exchange",
    }


def test_adapter_normalizes_explicit_expert_values_to_engine_field(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {}

    def fake_call(**kwargs):
        calls.update(kwargs)
        return {
            "status": "ready",
            "changes": [{
                "field": "assumptions[0].parameter_set",
                "after": {"conservative": 40, "central": 60, "ambitious": 70},
                "unit": "percent",
            }],
            "unresolved_items": [],
            "interpretation": "Use the expert's explicitly provided interval.",
        }

    monkeypatch.setattr(adapter, "call_llm_json", fake_call)
    result = adapter.normalize_expert_revision(
        review={
            "final_decision": "REVISE",
            "final_reason": "Tighten the range.",
            "revision_changes": [{"new_value": "conservative 40 / central 60 / ambitious 70", "unit": "percent"}],
        },
        parent_strategy=_scenario(),
        case_model={"case_id": "PP_Virgin", "records": [], "hotspots": []},
        model="fixture-model",
    )

    assert result["status"] == "ready"
    assert result["change_class"] == "quantifiable_parameter"
    assert result["changes"][0]["after"] == {"conservative": 40, "central": 60, "ambitious": 70}
    assert calls["enable_search"] is False
    assert "do not invent numeric values" in calls["user_prompt"].lower()


def test_adapter_audits_and_blocks_numeric_values_not_in_expert_or_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapter, "call_llm_json", lambda **_: {
        "status": "ready",
        "changes": [{"field": "assumptions[0].parameter_set", "after": {"conservative": 10, "central": 20, "ambitious": 30}}],
    })

    result = adapter.normalize_expert_revision(
        review={"final_decision": "REVISE", "revision_changes": [{"new_value": "find a better source"}]},
        parent_strategy=_scenario(),
        case_model={"case_id": "PP_Virgin", "records": [], "hotspots": []},
        model="fixture-model",
    )
    assert result["status"] == "error"
    assert "introduced unsupported numeric" in result["error"]
    assert result["request"]["expert_review"]["final_decision"] == "REVISE"
    assert "changes" in result["response"]


def test_adapter_search_mode_uses_retrieved_sources_and_requires_human_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {}

    def fake_call(**kwargs):
        calls.update(kwargs)
        return {
            "status": "ready",
            "changes": [{"field": "assumptions[0].parameter_value", "after": 42, "unit": "percent"}],
            "evidence_candidates": [{
                "title": "TEST_FIXTURE source",
                "url": "https://example.invalid/report",
                "claim": "TEST_FIXTURE supports a 42 percent parameter",
                "limitations": "TEST_FIXTURE only",
            }],
            "_search_info": {"search_results": [{
                "title": "TEST_FIXTURE reports 42 percent",
                "url": "https://example.invalid/report#page=2",
                "snippet": "TEST_FIXTURE 42 percent",
            }]},
        }

    monkeypatch.setattr(adapter, "call_llm_json", fake_call)
    result = adapter.normalize_expert_revision(
        review={"final_decision": "REVISE", "revision_changes": [{"new_value": "find sourced value"}]},
        parent_strategy=_scenario(),
        case_model={"case_id": "PP_Virgin", "records": [], "hotspots": []},
        model="fixture-model",
        enable_search=True,
        require_web_sources=True,
    )
    assert calls["enable_search"] is True
    assert calls["require_web_sources"] is True
    request = __import__("json").loads(calls["user_prompt"])
    assert request["search_policy"]["must_search_when_needed"] is True
    assert "MUST invoke web search" in calls["system_prompt"]
    assert result["status"] == "ready"
    assert result["numeric_source_mode"] == "searched_candidate_pending_human_verification"
    assert result["human_review_required"] is True


def test_adapter_does_not_accept_model_claim_number_without_number_in_retrieved_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapter, "call_llm_json", lambda **_: {
        "status": "ready",
        "changes": [{"field": "assumptions[0].parameter_value", "after": 42, "unit": "percent"}],
        "evidence_candidates": [{
            "title": "TEST_FIXTURE source",
            "url": "https://example.invalid/report",
            "claim": "TEST_FIXTURE supports a 42 percent parameter",
        }],
        "_search_info": {"search_results": [{
            "title": "TEST_FIXTURE source",
            "url": "https://example.invalid/report",
            "snippet": "TEST_FIXTURE no numeric value",
        }]},
    })
    result = adapter.normalize_expert_revision(
        review={"final_decision": "REVISE", "revision_changes": [{"new_value": "find sourced value"}]},
        parent_strategy=_scenario(),
        case_model={"case_id": "PP_Virgin", "records": [], "hotspots": []},
        model="fixture-model",
        enable_search=True,
        require_web_sources=True,
    )
    assert result["status"] == "error"
    assert "unsupported numeric" in result["error"]


def test_adapter_audits_non_object_model_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapter, "call_llm_json", lambda **_: ["invalid", "shape"])
    result = adapter.normalize_expert_revision(
        review={"final_decision": "REVISE", "revision_changes": [{"new_value": "keep the same boundary"}]},
        parent_strategy=_scenario(),
        case_model={"case_id": "PP_Virgin", "records": [], "hotspots": []},
        model="fixture-model",
    )
    assert result["status"] == "error"
    assert "JSON object" in result["error"]
    assert result["response"] == ["invalid", "shape"]


def test_needs_clarification_without_changes_is_a_valid_audited_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(adapter, "call_llm_json", lambda **_: {
        "status": "needs_clarification",
        "unresolved_items": ["Confirm supplier region."],
    })
    result = adapter.normalize_expert_revision(
        review={"final_decision": "REVISE", "revision_changes": [{"new_value": "confirm region"}]},
        parent_strategy=_scenario(),
        case_model={"case_id": "PP_Virgin", "records": [], "hotspots": []},
        model="fixture-model",
    )
    assert result["status"] == "needs_clarification"
    assert result["changes"] == []


def test_explicit_expert_values_survive_adapter_error_without_inference() -> None:
    strategy = _scenario()
    review = {
        "final_decision": "REVISE",
        "revision_changes": [{
            "target_field": "relative_impact_reduction_percent",
            "new_value": "conservative 40 / central 60 / ambitious 70",
            "unit": "percent",
        }],
    }
    planned, reason, route = _plan_expert_revision(
        review,
        strategy,
        {"status": "error", "error": "fixture adapter output error", "unresolved_items": []},
    )
    assert reason is None
    assert route == "explicit_expert_payload_fallback"
    assert planned == [{
        "field": "assumptions[0].parameter_set",
        "after": {"conservative": 40.0, "central": 60.0, "ambitious": 70.0},
        "unit": "percent",
    }]


def test_adapter_preserves_unresolved_request_instead_of_guessing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapter, "call_llm_json", lambda **_: {
        "status": "needs_clarification",
        "changes": [],
        "unresolved_items": ["Provide the RER-specific supplier factor."],
        "interpretation": "The review requests a geographically suitable factor but supplies no value.",
    })

    result = adapter.normalize_expert_revision(
        review={"final_decision": "REVISE", "revision_changes": [{"new_value": "use an RER-specific factor"}]},
        parent_strategy=_scenario(),
        case_model={"case_id": "PP_Virgin", "records": [], "hotspots": []},
        model="fixture-model",
    )
    assert result["status"] == "needs_clarification"
    assert result["changes"] == []
    assert result["unresolved_items"] == ["Provide the RER-specific supplier factor."]


def test_existing_parameterizer_receives_only_revised_expert_versions_and_preserves_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    calls = {}

    def fake_parameterize(**kwargs):
        calls.update(kwargs)
        scenario = kwargs["scenarios"][0]
        assert scenario.calculation_mode == "not_computable"
        scenario.database_search_terms = ["LLM proposed RER polypropylene process"]
        scenario.assumptions[0]["parameter_set"] = {"conservative": 20, "central": 30, "ambitious": 40}
        return [scenario], {"requested": True, "status": "ok"}

    monkeypatch.setattr(
        "src.optimization.scenario_planner._parameterize_incomplete_strategies",
        fake_parameterize,
    )
    scenario = _scenario()
    revised = {
        **scenario,
        "hitl_strategy_version": 2,
        "hitl_consensus_status": "ACCEPTED",
    }
    untouched = {
        **{**scenario, "scenario_id": "untouched"},
        "hitl_strategy_version": 1,
        "hitl_consensus_status": "ACCEPTED",
    }
    version = {
        "change_class": "quantifiable_parameter",
        "changes": [{
            "field": "assumptions[0].parameter_set",
            "after": {"conservative": 40, "central": 60, "ambitious": 70},
        }],
    }

    rows, audit = revalidate._parameterize_expert_revisions(
        active=[revised, untouched],
        versions={scenario["scenario_id"]: version},
        case_model={"case_id": "PP_Virgin"},
        opportunity_space=[],
        model="fixture-model",
        project="fixture-project",
        database="fixture-db",
        output_dir=tmp_path,
    )

    assert len(calls["scenarios"]) == 1
    assert calls["scenarios"][0].scenario_id == scenario["scenario_id"]
    assert rows[0]["assumptions"][0]["parameter_set"] == {"conservative": 40, "central": 60, "ambitious": 70}
    assert rows[0]["database_search_terms"] == ["LLM proposed RER polypropylene process"]
    assert rows[0]["hitl_strategy_version"] == 2
    assert rows[1] == untouched
    assert audit["source"] == "existing_optimization_strategy_parameterizer"


def test_expert_reporting_selection_uses_computed_central_interval_without_changing_levels() -> None:
    results = {
        "results": [{
            "scenario_id": "strategy_1",
            "calculation_status": "computed",
            "selected_level": "ambitious",
            "impact_reduction_percent": 34.2,
            "optimized_total_impact": 100.0,
            "levels": [
                {"interval": "central", "label": "central scenario", "impact_reduction_percent": 25.7, "optimized_total_impact": 120.0},
                {"interval": "ambitious", "label": "ambitious scenario", "impact_reduction_percent": 34.2, "optimized_total_impact": 100.0},
            ],
        }]
    }
    original_levels = [dict(row) for row in results["results"][0]["levels"]]
    updated = revalidate._apply_expert_reporting_selection(
        results_doc=results,
        active_scenarios=[{"scenario_id": "strategy_1", "reporting_selection": {"primary_level": "central"}}],
    )
    row = updated["results"][0]
    assert row["selected_level"] == "central scenario"
    assert row["impact_reduction_percent"] == 25.7
    assert row["optimized_total_impact"] == 120.0
    assert row["levels"] == original_levels
    assert updated["hitl_reporting_selections"] == [{"scenario_id": "strategy_1", "requested_level": "central", "status": "selected"}]

from __future__ import annotations

from src.hitl.expert_branches import _revision_plan
from src.hitl.versions import _apply_parameter_interval_revision


def test_revision_adapter_accepts_explicit_engine_field_values_without_expert_specific_rules():
    review = {
        "strategy_id": "TEST_FIXTURE_strategy",
        "revision_changes": [{
            "target_field": "database_search_terms",
            "new_value": ["TEST_FIXTURE alternative process"],
            "unit": "search term",
        }],
    }
    changes, blocker = _revision_plan(review)
    assert blocker is None
    assert changes == [{"field": "database_search_terms", "after": ["TEST_FIXTURE alternative process"], "unit": "search term"}]


def test_revision_adapter_does_not_guess_parameters_from_free_text():
    review = {
        "strategy_id": "TEST_FIXTURE_strategy",
        "revision_changes": [{
            "target_field": "燃料替代比例",
            "new_value": "实际生产中可以用氢气替代部分天然气",
        }],
    }
    changes, blocker = _revision_plan(review)
    assert changes == []
    assert blocker is not None
    assert "supported strategy schema" in blocker


def test_revision_adapter_resolves_a_complete_labeled_parameter_set_only_against_unique_schema_field():
    scenario = {
        "scenario_id": "TEST_FIXTURE_strategy",
        "assumptions": [{
            "name": "relative_impact_reduction_percent",
            "unit": "percent",
            "values": [50, 70, 85],
            "parameter_value": 70,
            "parameter_set": {"conservative": 50, "central": 70, "ambitious": 85},
        }],
    }
    review = {
        "strategy_id": "TEST_FIXTURE_strategy",
        "revision_changes": [{
            "target_field": "relative_impact_reduction_percent",
            "new_value": "conservative 40 / central 60 / ambitious 70",
            "unit": "percent",
        }],
    }
    changes, blocker = _revision_plan(review, scenario=scenario)
    assert blocker is None
    assert changes == [{
        "field": "assumptions[0].parameter_set",
        "after": {"conservative": 40.0, "central": 60.0, "ambitious": 70.0},
        "unit": "percent",
    }]


def test_revision_adapter_blocks_ambiguous_or_inconsistent_parameter_changes():
    scenario = {
        "scenario_id": "TEST_FIXTURE_strategy",
        "assumptions": [
            {"name": "replacement_ratio", "unit": "fraction", "parameter_set": {"conservative": .1, "central": .2, "ambitious": .3}},
            {"name": "replacement_ratio", "unit": "fraction", "parameter_set": {"conservative": .2, "central": .3, "ambitious": .4}},
        ],
    }
    review = {
        "strategy_id": "TEST_FIXTURE_strategy",
        "revision_changes": [{
            "target_field": "replacement_ratio",
            "new_value": "conservative 0.2 / central 0.3 / ambitious 0.4",
            "unit": "fraction",
        }],
    }
    changes, blocker = _revision_plan(review, scenario=scenario)
    assert changes == []
    assert blocker is not None

    scenario["assumptions"].pop()
    review["revision_changes"][0]["new_value"] = "conservative 20 / central 30 / ambitious 40"
    changes, blocker = _revision_plan(review, scenario=scenario)
    assert changes == []
    assert blocker is not None and "between 0 and 1" in blocker


def test_parameter_revision_synchronizes_all_engine_intervals_and_marks_sources_unverified():
    strategy = {
        "parameter_set": {
            label: {"parameter_name": "relative_impact_reduction_percent", "value": value, "unit": "percent"}
            for label, value in (("conservative", 50), ("central", 70), ("ambitious", 85))
        },
        "parameter_basis": "Old central estimate 70 percent.",
        "assumptions": [{
            "name": "relative_impact_reduction_percent",
            "unit": "percent",
            "values": [40, 60, 70],
            "parameter_value": 60,
            "parameter_set": {"conservative": 40, "central": 60, "ambitious": 70},
            "source_basis": "literature_parameter",
            "source_claim": "Old claim that described a different range.",
            "source_verification": "not_performed",
        }],
    }
    _apply_parameter_interval_revision(
        strategy,
        0,
        {"conservative": 40, "central": 60, "ambitious": 70},
        {"source_revision_items": [{
            "target_field": "relative_impact_reduction_percent",
            "evidence": "TEST_FIXTURE paper DOI",
            "applicability_conditions": "TEST_FIXTURE boundary condition",
        }]},
    )
    assert [strategy["parameter_set"][key]["value"] for key in ("conservative", "central", "ambitious")] == [40, 60, 70]
    assumption = strategy["assumptions"][0]
    assert assumption["parameter_set"] == {"conservative": 40, "central": 60, "ambitious": 70}
    assert assumption["values"] == [40, 60, 70]
    assert assumption["parameter_value"] == 60
    assert assumption["inherited_source_claims"] == ["Old claim that described a different range."]
    assert "TEST_FIXTURE paper DOI" in assumption["source_claim"]
    assert "TEST_FIXTURE boundary condition" in assumption["source_claim"]
    assert "Not independently verified" in assumption["source_claim"]
    assert assumption["source_basis"] == "expert_assumption"
    assert assumption["human_review_required"] is True
    assert "Old central estimate" not in strategy["parameter_basis"]

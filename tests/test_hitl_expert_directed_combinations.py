"""TEST_FIXTURE only: no generated ratings or numerical fixtures are research evidence."""
from copy import deepcopy

import pytest

from src.hitl.directed_combinations import _decision_groups, build_expert_directed_combinations
from src.optimization.compliance import _audit_scenario
from src.optimization import intervals as engine


def item(sid, row, decision="REVISE", benefit=1):
    return {"scenario_id": sid, "affected_record_ids": [row], "target_scope": "foreground_exchange",
            "calculation_mode": "external_factor", "expert_decision": decision,
            "impact_reduction_percent": benefit}


def test_expert_change_beats_higher_benefit_system_and_keeps_disjoint_strategy():
    groups, conflicts = _decision_groups([item("system", "r1", "ACCEPT", 90),
        item("expert", "r1", benefit=5), item("other", "r2", "ACCEPT", 2)])
    assert [{i["scenario_id"] for i in g} for g in groups] == [{"expert", "other"}]
    assert conflicts[0]["resolution"] == "EXPERT_CHANGED_VERSION_PRECEDES_UNCHANGED_SYSTEM_STRATEGY"


def test_equal_expert_conflicts_keep_alternatives_without_benefit_ranking():
    groups, _ = _decision_groups([item("a", "r1", benefit=1), item("z", "r1", "SUPPLEMENT", 99),
                                 item("common", "r2")])
    assert [{i["scenario_id"] for i in g} for g in groups] == [{"a", "common"}, {"common", "z"}]


def test_split_expert_request_remains_atomic():
    a, b = item("child_a", "r1"), item("child_b", "r2")
    a["parent_strategy_id"] = b["parent_strategy_id"] = "new_proposal"
    groups, _ = _decision_groups([a, b, item("alternative", "r1")])
    assert {frozenset(i["scenario_id"] for i in g) for g in groups} == {
        frozenset({"child_a", "child_b"}), frozenset({"alternative"})}


def recycled_scenario():
    return {"scenario_id": "TEST_FIXTURE_recovered_PTA", "name": "recycled PTA",
        "calculation_mode": "ratio_replacement", "target_scope": "foreground_exchange",
        "evidence_level": "literature_parameter", "boundary_risk": "medium",
        "allocation_assumption": "cut-off", "functional_equivalence_claim": "same PTA specification",
        "methodology_claims": {"allocation_consistency": "not_applicable"}}


def test_recycled_explicit_allocation_has_consistent_final_state():
    row = _audit_scenario({}, recycled_scenario(), {"parameter_source_type": "expert_supplied",
        "parameter_source_claim": "TEST_FIXTURE explicit input", "computability_status": "computable"})
    assert row["allocation_consistency"] == "qualified"
    assert row["headline_eligibility"] != "exploratory_only"
    assert "Methodology compliance failed" not in row["review_notes"]


def test_recycled_not_applicable_claim_cannot_erase_missing_allocation():
    s = recycled_scenario()
    s.pop("allocation_assumption")
    row = _audit_scenario({}, s, {"parameter_source_type": "expert_supplied", "parameter_source_claim": "TEST_FIXTURE"})
    assert row["allocation_consistency"] == "fail"
    assert row["headline_eligibility"] == "exploratory_only"
    assert "Methodology compliance failed" in row["review_notes"]


def test_planner_pass_claim_alone_cannot_erase_missing_allocation():
    s = recycled_scenario()
    s.pop("allocation_assumption")
    s['methodology_claims']['allocation_consistency'] = 'pass'
    row = _audit_scenario({}, s, {"parameter_source_type": "expert_supplied", "parameter_source_claim": "TEST_FIXTURE"})
    assert row['allocation_consistency'] == 'fail'


def test_unknown_allocation_text_does_not_satisfy_treatment():
    s = recycled_scenario()
    s['allocation_assumption'] = 'TEST_FIXTURE_unknown'
    row = _audit_scenario({}, s, {"parameter_source_type": "expert_supplied", "parameter_source_claim": "TEST_FIXTURE"})
    assert row['allocation_consistency'] == 'fail'


def test_actual_methodology_fail_is_not_promoted():
    s = recycled_scenario()
    s["methodology_claims"]["functional_unit_consistency"] = "fail"
    row = _audit_scenario({}, s, {"parameter_source_type": "expert_supplied", "parameter_source_claim": "TEST_FIXTURE"})
    assert row["headline_eligibility"] == "exploratory_only"


def test_selected_unbound_strategy_cannot_report_baseline_as_computed():
    r = engine._recalculate_combined_pathway(interval="central", selected=[{"scenario_id": "unbound"}],
        case_model={}, mapping_by_sid={}, baseline_total=100, baseline_record_impacts={"r": 100},
        project=None, database=None)
    assert r["calculation_status"] == "not_computed"
    assert r["impact_reduction_percent"] is None
    assert r["unapplied_strategy_ids"] == ["unbound"]


def test_record_strategy_cannot_accept_empty_application_success(monkeypatch):
    monkeypatch.setattr(engine, "_run_combined_brightway_pathway", lambda **kw: {
        "calculation_status": "computed", "applications": [], "impact_reduction_percent": 0})
    r = engine._recalculate_combined_pathway(interval="central", selected=[item("a", "r1")],
        case_model={}, mapping_by_sid={}, baseline_total=100, baseline_record_impacts={"r1": 100},
        project=None, database=None)
    assert r["calculation_status"] == "not_computed"
    assert r["unapplied_strategy_ids"] == ["a"]


def test_partial_record_application_cannot_report_whole_strategy_success():
    selected = {**item('a', 'r1'), 'affected_record_ids':['r1','r2']}
    assert engine._unapplied_strategy_ids([selected],[{'scenario_id':'a','record_id':'r1',
        'combined_application_status':'applied_to_amount'}]) == ['a']


def documents(reduction=5):
    s = {"scenario_id": "a", "calculation_mode": "external_factor", "target_scope": "foreground_exchange",
         "affected_record_ids": ["r1"], "evidence_level": "assumption_only", "boundary_risk": "high"}
    r = {**s, "calculation_status": "computed", "parameter_source_type": "expert_supplied",
         "calculation_basis": "external_or_literature_reduction_factor_applied_to_baseline_contribution",
         "levels": [{"interval": level, "parameter_value": reduction, "parameter_multiplier": 1-reduction/100,
                     "impact_reduction": reduction, "impact_reduction_percent": reduction}
                    for level in engine.INTERVALS]}
    c = {"scenario_id": "a", "headline_eligibility": "exploratory_only",
         "functional_unit_consistency": "pass", "system_boundary_consistency": "qualified",
         "allocation_consistency": "qualified", "functional_equivalence": "exact"}
    return {"scenarios": [s]}, {"results": [r]}, {"rows": [c]}


def execute(tmp_path, monkeypatch, sd=None, rd=None, cd=None, decisions=None):
    default = documents()
    sd, rd, cd = sd or default[0], rd or default[1], cd or default[2]
    def recalc(**kw):
        chosen = kw["selected"]
        return {"calculation_status": "computed", "impact_reduction_percent": 0,
            "applications": [{"scenario_id": i["scenario_id"], "record_id": ','.join(i['affected_record_ids']),
                              "combined_application_status": "applied_TEST_FIXTURE"} for i in chosen]}
    monkeypatch.setattr(engine, "_recalculate_combined_pathway", recalc)
    return build_expert_directed_combinations(case_model={"case_id": "TEST_FIXTURE", "baseline_total_impact": 100,
        "records": [{"record_id": "r1", "impact": 100}]}, scenario_doc=sd, results_doc=rd,
        compliance_doc=cd, decisions=decisions or [{"expert_id": "TEST_FIXTURE_A", "strategy_id": "a", "decision": "REVISE"}],
        expert_id="TEST_FIXTURE_A", output_dir=tmp_path, project="TEST_FIXTURE", database="TEST_FIXTURE")


def test_no_second_evidence_risk_headline_veto_and_zero_results_retained(tmp_path, monkeypatch):
    d = execute(tmp_path, monkeypatch)
    for level in engine.INTERVALS:
        assert d["intervals"][level]["branches"][0]["selected_strategy_ids"] == ["a"]
        assert d["intervals"][level]["branches"][0]["impact_reduction_percent"] == 0


def test_negative_individual_result_is_not_optimized_away(tmp_path, monkeypatch):
    sd, rd, cd = documents(-5)
    d = execute(tmp_path, monkeypatch, sd, rd, cd)
    assert len(d["intervals"]["central"]["branches"]) == 1


def test_rejected_strategy_cannot_enter(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="rejected"):
        execute(tmp_path, monkeypatch, decisions=[{"expert_id": "TEST_FIXTURE_A", "strategy_id": "a", "decision": "REJECT"}])


def test_cross_expert_merge_cannot_enter(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="identity"):
        execute(tmp_path, monkeypatch, decisions=[{"expert_id": "TEST_FIXTURE_B", "strategy_id": "a", "decision": "ACCEPT"}])


def test_methodology_execution_failure_remains_explicit(tmp_path, monkeypatch):
    sd, rd, cd = documents()
    cd["rows"][0]["functional_unit_consistency"] = "fail"
    d = execute(tmp_path, monkeypatch, sd, rd, cd)
    assert not d["intervals"]["central"]["branches"]
    assert d["intervals"]["central"]["blocked_strategies"][0]["reason"] == "unresolved_executable_methodology_failure"


def test_missing_interval_does_not_substitute_best(tmp_path, monkeypatch):
    sd, rd, cd = documents()
    rd["results"][0]["levels"] = [rd["results"][0]["levels"][-1]]
    d = execute(tmp_path, monkeypatch, sd, rd, cd)
    assert not d["intervals"]["central"]["branches"]
    assert d["intervals"]["central"]["blocked_strategies"][0]["reason"] == "explicit_interval_result_missing_no_best_level_substitution"


def test_failed_revision_cannot_restore_parent(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="explicit expert decision"):
        execute(tmp_path, monkeypatch, decisions=[{"expert_id": "TEST_FIXTURE_A", "strategy_id": "a", "decision": "REVISE", "child_ids": []}])


def test_product_mix_rebuilds_real_brightway_inventory():
    """TEST_FIXTURE: a real LCIA solve, with no production or ecoinvent writes."""
    import uuid
    bd = pytest.importorskip("bw2data")
    pytest.importorskip("bw2calc")
    original = bd.projects.current
    project = "TEST_FIXTURE_mix_" + uuid.uuid4().hex
    bd.projects.set_current(project)
    try:
        db = "TEST_FIXTURE_background"
        bio = "TEST_FIXTURE_biosphere"
        bd.Database(bio).write({(bio, "co2"): {"name": "carbon dioxide", "unit": "kilogram",
            "categories": ("air",), "type": "emission"}})
        data = {}
        for code, intensity in [("virgin", 2.0), ("secondary", 0.4)]:
            data[(db, code)] = {"name": code, "unit": "kilogram", "reference product": "TEST_FIXTURE product",
                "type": "process", "exchanges": [
                    {"input": (db, code), "amount": 1, "type": "production"},
                    {"input": (bio, "co2"), "amount": intensity, "type": "biosphere"}]}
        bd.Database(db).write(data)
        method = ("TEST_FIXTURE", "GWP")
        bd.Method(method).register(unit="kg CO2-eq")
        bd.Method(method).write([((bio, "co2"), 1)])
        selected = {"scenario_id": "TEST_FIXTURE_rPET", "calculation_mode": "ratio_replacement",
            "target_scope": "product_composition", "affected_record_ids": [],
            "calculation_basis": "product_composition_database_candidate_compared_to_baseline_material_scope_per_functional_unit",
            "product_scope_baseline_impact": 2000, "product_quantity_for_candidate_unit": 1000,
            "selected_parameter_value": 0.5}
        case = {"case_id": "TEST_FIXTURE_mix", "functional_unit": "1000 kg", "impact_method": list(method),
            "records": [{"record_id": "material", "amount": 1000, "impact": 2000,
                "provider_database": db, "provider_code": "virgin", "input_key": [db, "virgin"],
                "unit": "kilogram", "exchange_type": "technosphere"}]}
        result = engine._recalculate_combined_pathway(interval="central", selected=[selected], case_model=case,
            mapping_by_sid={selected["scenario_id"]: {"database": db, "activity_id": "secondary"}},
            baseline_total=2000, baseline_record_impacts={"material": 2000}, project=project, database=db)
        assert result["calculation_status"] == "computed", result
        assert result["calculation_basis"] == "combined_brightway_foreground_lcia_recalculation"
        assert result["inventory_recalculation_performed"] is True
        assert result["optimized_total_impact"] == pytest.approx(1200)
        assert result["impact_reduction_percent"] == pytest.approx(40)
        app = result["applications"][0]
        assert app["candidate_amount"] == 500
        assert app["remaining_virgin_fraction"] == 0.5
        process = bd.get_activity(tuple(result["foreground_process_key"]))
        inputs = {exc.input.key: exc["amount"] for exc in process.technosphere()}
        assert inputs == {(db, "virgin"): 500, (db, "secondary"): 500}
    finally:
        bd.projects.set_current(original)
        bd.projects.delete_project(project, delete_dir=True)

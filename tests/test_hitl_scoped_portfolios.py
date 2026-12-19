"""TEST_FIXTURE engineering checks, never evidence of expert performance."""
from copy import deepcopy
from uuid import uuid4

import pytest

from src.hitl.scoped_portfolios import compile_record_partitions, pure_intensity, recalculate_scoped_portfolio


def item(sid, multiplier=.8, share=.5, intensity=.4):
    return {"scenario_id": sid, "calculation_status": "computed", "calculation_mode": "external_factor",
        "affected_record_ids": ["material"], "selected_parameter_multiplier": multiplier,
        "calculation_basis": "external_or_literature_reduction_factor_applied_to_baseline_contribution",
        "functional_unit_consistency": "pass", "system_boundary_consistency": "qualified",
        "allocation_consistency": "qualified", "functional_equivalence": "exact",
        "parameter_intervals": {"central": {"parameters": {
            "replacement_ratio": {"value": share}, "substitute_intensity_ratio": {"value": intensity}}}}}


def case():
    return {"case_id": "TEST_FIXTURE", "functional_unit": "1000 kg", "baseline_total_impact": 2000,
        "records": [{"record_id": "material", "amount": 1000, "converted_amount": 1000,
            "impact": 2000, "input_key": ["TEST_FIXTURE_background", "virgin"],
            "unit": "kilogram", "exchange_type": "technosphere"}]}


def partition():
    return [{"record_id": "material", "scope_convention": "TEST_FIXTURE residual scope",
        "components": [
            {"name": "recycled", "share": .3, "interventions": [
                {"strategy_id": "recovery", "basis": "pure_substitute_intensity"}]},
            {"name": "residual", "share": .7, "interventions": [
                {"strategy_id": "supplier", "basis": "original_factor"}]}]}]


def test_disjoint_shares_preserve_quantity_and_pure_factor_not_applied_twice():
    original = case()
    items = {"recovery": item("recovery", intensity=.4), "supplier": item("supplier", multiplier=.9)}
    prior = deepcopy((original, items))
    compiled, selected, audit = compile_record_partitions(case_model=original, items=items,
        interval="central", partitions=partition(), direct_strategy_ids=[])
    assert sum(r["amount"] for r in compiled["records"]) == 1000
    assert {s["scenario_id"]:s["selected_parameter_multiplier"] for s in selected} == {"recovery": .4, "supplier": .9}
    assert [r["allocated_amount"] for r in audit] == [300, 700]
    assert (original, items) == prior


def test_overallocated_partition_is_rejected():
    p = partition()
    p[0]["components"][0]["share"] = .4
    with pytest.raises(ValueError, match="sum to one"):
        compile_record_partitions(case_model=case(), items={}, interval="central", partitions=p, direct_strategy_ids=[])


def test_partition_cannot_rebind_strategy_to_unrelated_hotspot():
    i = item("recovery")
    i["affected_record_ids"] = ["unrelated"]
    with pytest.raises(ValueError, match="unrelated"):
        compile_record_partitions(case_model=case(), items={"recovery":i}, interval="central",
            partitions=partition(), direct_strategy_ids=[])


def test_intensity_cannot_be_back_calculated_from_whole_case_reduction():
    i = item("a")
    i["parameter_intervals"] = {}
    i["impact_reduction_percent"] = 90
    with pytest.raises(ValueError, match="cannot infer"):
        pure_intensity(i, "central")


@pytest.fixture
def bw_fixture():
    bd = pytest.importorskip("bw2data")
    pytest.importorskip("bw2calc")
    original = bd.projects.current
    project = "TEST_FIXTURE_scoped_" + uuid4().hex
    bd.projects.set_current(project)
    try:
        bg, bio = "TEST_FIXTURE_background", "TEST_FIXTURE_biosphere"
        bd.Database(bio).write({(bio,"co2"): {"name":"CO2", "unit":"kilogram", "type":"emission", "categories":("air",)}})
        data = {}
        for code, intensity in [("virgin",2.),("secondary",.4)]:
            data[(bg,code)] = {"name":code,"unit":"kilogram","type":"process", "reference product":"TEST_FIXTURE product",
                "exchanges":[{"input":(bg,code),"amount":1,"type":"production"},
                             {"input":(bio,"co2"),"amount":intensity,"type":"biosphere"}]}
        bd.Database(bg).write(data)
        method = ("TEST_FIXTURE", "GWP")
        bd.Method(method).register(unit="kg CO2-eq")
        bd.Method(method).write([((bio,"co2"),1)])
        yield bd, project, bg, method
    finally:
        bd.projects.set_current(original)
        bd.projects.delete_project(project, delete_dir=True)


def run(tmp_path, fixture, *, items, partitions=None, direct=None, mix=None, mapping=None, decisions=None, dispositions=None):
    _, project, bg, method = fixture
    c = case()
    c["impact_method"] = list(method)
    decisions = decisions if decisions is not None else [
        {"strategy_id":sid, "expert_id":"TEST_FIXTURE_A", "decision":"REVISE"} for sid in items]
    return recalculate_scoped_portfolio(case_model=c, items=items, interval="central",
        partitions=partitions or [], direct_strategy_ids=direct or [], product_mix=mix,
        mapping_by_sid=mapping or {}, decisions=decisions, dispositions=dispositions or {},
        expert_id="TEST_FIXTURE_A", project=project, database=bg, output_dir=tmp_path)


def test_real_lcia_partition_supplier_only_changes_conventional_remainder(tmp_path, bw_fixture):
    i = {"recovery":item("recovery",intensity=.4), "supplier":item("supplier",multiplier=.9)}
    r = run(tmp_path,bw_fixture,items=i,partitions=partition())
    # 300 kg * 2 * .4 + 700 kg * 2 * .9 = 1500, not a sum of standalone savings.
    assert r["optimized_total_impact"] == pytest.approx(1500)
    assert r["impact_reduction_percent"] == pytest.approx(25)
    assert r["inventory_recalculation_performed"] is True


def test_real_database_product_mix_retains_virgin_modifications(tmp_path, bw_fixture):
    i = {"improvement":item("improvement",multiplier=.8), "rPET":item("rPET",share=.5)}
    i["rPET"].update(affected_record_ids=[], target_scope="product_composition", calculation_mode="ratio_replacement",
        calculation_basis="product_composition_database_candidate_compared_to_baseline_material_scope_per_functional_unit",
        selected_parameter_value=.5, product_scope_baseline_impact=2000, product_quantity_for_candidate_unit=1000)
    r = run(tmp_path,bw_fixture,items=i,direct=["improvement"],
        mix={"strategy_id":"rPET","supply_basis":"validated_database_candidate"},
        mapping={"rPET":{"database":bw_fixture[2],"activity_id":"secondary"}})
    # Modified virgin: 1600. Half virgin plus 500 kg * .4 = 1000.
    assert r["optimized_total_impact"] == pytest.approx(1000)
    assert r["impact_reduction_percent"] == pytest.approx(50)
    exchanges = {tuple(e["input"]): e["amount"] for e in r["rebuilt_foreground_exchanges"] if e["type"] == "technosphere"}
    assert exchanges[(bw_fixture[2],"secondary")] == 500
    assert exchanges[tuple(r["product_mix_audit"]["optimized_virgin_foreground_key"])] == .5


def test_product_factor_is_calibrated_to_product_not_monomer_and_labelled(tmp_path, bw_fixture):
    i = {"improvement":item("improvement",multiplier=.8), "PCR":item("PCR",share=.2,intensity=.3)}
    r = run(tmp_path,bw_fixture,items=i,direct=["improvement"],
        mix={"strategy_id":"PCR","supply_basis":"product_relative_factor"})
    # .8 * 1600 + .2 * (2000 * .3) = 1400, full product factor is explicit.
    assert r["optimized_total_impact"] == pytest.approx(1400)
    assert r["product_mix_audit"]["physical_recycled_product_lci_created"] is False
    assert r["product_mix_audit"]["external_factor_contribution"] == 120


@pytest.mark.parametrize("decision", ["REJECT", "INSUFFICIENT_EVIDENCE"])
def test_rejected_or_insufficient_strategy_never_enters(tmp_path,bw_fixture,decision):
    with pytest.raises(ValueError,match="eligible"):
        run(tmp_path,bw_fixture,items={"a":item("a")},direct=["a"], decisions=[
            {"strategy_id":"a","expert_id":"TEST_FIXTURE_A","decision":decision}])


def test_every_omitted_computable_strategy_has_a_reason(tmp_path,bw_fixture):
    with pytest.raises(ValueError,match="every executable"):
        run(tmp_path,bw_fixture,items={"a":item("a"),"b":item("b")},direct=["a"])


def test_cross_expert_merge_is_blocked(tmp_path,bw_fixture):
    with pytest.raises(ValueError,match="cross-expert"):
        run(tmp_path,bw_fixture,items={"a":item("a")},direct=["a"], decisions=[
            {"strategy_id":"a","expert_id":"TEST_FIXTURE_B","decision":"ACCEPT"}])


def test_functional_boundary_failure_cannot_be_overridden(tmp_path,bw_fixture):
    a = item("a")
    a["functional_equivalence"] = "fail"
    with pytest.raises(ValueError,match="methodology"):
        run(tmp_path,bw_fixture,items={"a":a},direct=["a"])

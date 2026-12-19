from src.optimization.contracts import build_contracts
from src.optimization.intervals import _item, _items_route_or_product_conflict, _recalculate_combined_pathway
from src.hitl.strategy_planning import reporting_primary_selection
from src.hitl.combinations import _maximal_compatible_groups


def test_hitl_external_factor_uses_scenario_record_binding_and_reports_all_levels():
    scenario = {
        "scenario_id": "bio_based_pp_production_route",
        "name": "Bio-based PP production route",
        "description": "Apply a source factor to the propylene contribution.",
        "calculation_mode": "external_factor",
        "target_scope": "production_route",
        "target_material": "propylene",
        "affected_record_ids": ["row_002"],
        "evidence_level": "literature_parameter",
    }
    result = {
        "scenario_id": scenario["scenario_id"],
        "calculation_mode": "external_factor",
        "calculation_basis": "external_or_literature_reduction_factor_applied_to_baseline_contribution",
        "affected_record_ids": ["row_002"],
        "baseline_total_impact": 100.0,
        "affected_baseline_impact": 85.6,
        "evidence_level": "literature_parameter",
        "boundary_risk": "medium",
        "parameter_source_type": "literature_parameter",
        "parameter_source_claim": "Source factor, not verified.",
        "parameter_verification_status": "not_performed",
        "levels": [
            {"interval": "conservative", "parameter_value": 50.0, "parameter_multiplier": 0.5,
             "impact_reduction": 50.0, "impact_reduction_percent": 50.0},
            {"interval": "central", "parameter_value": 70.0, "parameter_multiplier": 0.3,
             "impact_reduction": 70.0, "impact_reduction_percent": 70.0},
            {"interval": "ambitious", "parameter_value": 85.0, "parameter_multiplier": 0.15,
             "impact_reduction": 85.0, "impact_reduction_percent": 85.0},
        ],
    }
    compliance = {"headline_eligibility": "central_interval"}
    relationship = {"relationship_type": "mutually_exclusive"}
    common = {
        "scenarios_by_sid": {scenario["scenario_id"]: scenario},
        "results_by_sid": {scenario["scenario_id"]: result},
        "compliance_by_sid": {scenario["scenario_id"]: compliance},
        "relationship_by_sid": {scenario["scenario_id"]: relationship},
    }

    central = _item(scenario["scenario_id"], **common, interval="central")
    ambitious = _item(scenario["scenario_id"], **common, interval="ambitious")
    assert central["affected_record_ids"] == ["row_002"]
    assert central["selected_parameter_value"] == 70.0
    assert ambitious["selected_parameter_value"] == 85.0

    central_result = _recalculate_combined_pathway(
        interval="central",
        selected=[central],
        case_model={},
        mapping_by_sid={},
        baseline_total=100.0,
        baseline_record_impacts={"row_002": 85.6, "other": 14.4},
        project=None,
        database=None,
    )
    assert central_result["calculation_status"] == "computed"
    assert central_result["calculation_basis"] == "record_bound_external_factor_on_existing_lcia_contributions"
    assert central_result["inventory_recalculation_performed"] is False
    assert abs(central_result["optimized_total_impact"] - 40.08) < 1e-9
    assert abs(central_result["impact_reduction_percent"] - 59.92) < 1e-9
    assert abs(central_result["optimized_record_impacts"]["row_002"] - 25.68) < 1e-9
    assert central_result["optimized_record_impacts"]["other"] == 14.4

    ambitious_result = _recalculate_combined_pathway(
        interval="ambitious",
        selected=[ambitious],
        case_model={},
        mapping_by_sid={},
        baseline_total=100.0,
        baseline_record_impacts={"row_002": 85.6, "other": 14.4},
        project=None,
        database=None,
    )
    assert abs(ambitious_result["optimized_total_impact"] - 27.24) < 1e-9
    assert abs(ambitious_result["impact_reduction_percent"] - 72.76) < 1e-9


def test_production_route_external_factor_preserves_explicit_upstream_material_row(tmp_path):
    scenario = {
        "scenario_id": "bio_based_pp_production_route",
        "name": "Bio-based PP production route",
        "description": "Replace fossil propylene with bio-based propylene from a supplier; use an external factor on propylene input row_002.",
        "mechanism": "Replace fossil propylene with bio-based propylene.",
        "calculation_mode": "external_factor",
        "target_scope": "production_route",
        "target_product": "virgin polypropylene (PP) resin",
        "target_material": "polymer",
        "affected_record_ids": ["row_002"],
        "assumptions": [{
            "name": "relative_impact_reduction_percent",
            "values": [50, 70, 85],
            "parameter_set": {"conservative": 50, "central": 70, "ambitious": 85},
            "unit": "percent",
            "source_basis": "literature_parameter",
            "source_claim": "Unverified source claim.",
        }],
    }
    case_model = {
        "case_id": "PP_TEST_FIXTURE",
        "product_name": "PP resin",
        "functional_unit": "1000 kg PP resin",
        "system_boundary": "cradle-to-gate",
        "baseline_total_impact": 100.0,
        "impact_unit": "kg CO2-eq/1000 kg",
        "impact_method": ["IPCC 2021", "climate change", "GWP100"],
        "records": [{
            "record_id": "row_002",
            "flow_name": "Propylene",
            "flow_type": "material",
            "flow_class": "material",
            "reference_product": "propylene",
            "provider_name": "propylene production",
            "impact": 85.6,
            "amount": 1014.0,
            "unit": "kg",
        }],
    }
    contracts = build_contracts(
        scenario_doc={"case_id": case_model["case_id"], "scenarios": [scenario]},
        case_model=case_model,
        output_dir=tmp_path,
        allow_exploratory_assumptions=True,
    )
    contract = contracts["contracts"][0]
    assert contract["affected_record_ids"] == ["row_002"]
    assert contract["parameters"].get("product_scope_baseline_impact") in (None, 0)


def test_expert_primary_interval_requires_explicit_unambiguous_instruction():
    assert reporting_primary_selection({
        "final_reason": "85% ambitious only as upper sensitivity; headline use central (70%)."
    }) == "central"
    assert reporting_primary_selection({"final_reason": "central is plausible."}) is None
    assert reporting_primary_selection({
        "final_reason": "headline central; headline ambitious."
    }) is None


def test_distinct_material_rows_for_one_product_can_share_a_pathway():
    eg = {
        "target_scope": "production_route",
        "target_product": "virgin PET resin",
        "target_material": "ethylene glycol",
        "affected_record_ids": ["row_002"],
    }
    pta = {
        "target_scope": "production_route",
        "target_product": "virgin PET resin",
        "target_material": "purified terephthalic acid",
        "affected_record_ids": ["row_003"],
    }
    same_eg_row = {**pta, "target_material": "ethylene glycol", "affected_record_ids": ["row_002"]}

    assert not _items_route_or_product_conflict(eg, pta)
    assert _items_route_or_product_conflict(eg, same_eg_row)


def test_product_composition_still_conflicts_with_route_transformation():
    route = {
        "target_scope": "production_route",
        "target_product": "virgin PET resin",
        "target_material": "ethylene glycol",
        "affected_record_ids": ["row_002"],
    }
    recycled_content = {
        "target_scope": "product_composition",
        "target_product": "virgin PET resin",
        "target_material": "PET",
        "affected_record_ids": [],
    }

    assert _items_route_or_product_conflict(route, recycled_content)


def test_maximal_exploratory_groups_combine_disjoint_rows_but_keep_alternatives_separate():
    eg = {
        "scenario_id": "eg_route",
        "target_scope": "production_route",
        "target_product": "virgin PET resin",
        "target_material": "ethylene glycol",
        "affected_record_ids": ["row_002"],
        "relationship_type": "sequential",
    }
    pta = {
        "scenario_id": "pta_switch",
        "target_scope": "production_route",
        "target_product": "virgin PET resin",
        "target_material": "purified terephthalic acid",
        "affected_record_ids": ["row_003"],
        "relationship_type": "sequential",
    }
    eg_supplier_alt = {**eg, "scenario_id": "eg_supplier_alt"}

    groups = _maximal_compatible_groups([eg, pta, eg_supplier_alt])
    ids = {frozenset(item["scenario_id"] for item in group) for group in groups}
    assert ids == {
        frozenset({"eg_route", "pta_switch"}),
        frozenset({"eg_supplier_alt", "pta_switch"}),
    }

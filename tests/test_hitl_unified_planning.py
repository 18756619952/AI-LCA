"""TEST_FIXTURE only: no test review is scientific expert evidence."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from src.hitl.strategy_planning import explicit_parameters, fidelity_issues, plan_expert_strategy


def submission():
    return {'expert_id': 'TEST_FIXTURE_EXPERT', 'case_id': 'TEST_FIXTURE_CASE',
            'strategy_id': 'TEST_FIXTURE_Strategy', 'final_decision': 'REVISE',
            'hotspot_record_ids': ['row_001'], 'revision_changes': [{
                'target_field': 'amount_reduction_percent',
                'new_value': 'conservative 5 / central 10 / ambitious 15', 'unit': 'percent'}]}


def scenario():
    return {'scenario_id': 'TEST_FIXTURE_Strategy', 'name': 'TEST_FIXTURE efficiency',
            'description': 'TEST_FIXTURE reduce electricity consumption by 5, 10, 15 percent. Same output.',
            'intervention_level': 'process', 'affected_record_ids': ['row_001'],
            'mechanism': 'foreground electricity consumption efficiency', 'calculation_mode': 'amount_scaling',
            'target_scope': 'foreground_exchange', 'target_material': 'electricity',
            'evidence_level': 'literature_parameter', 'result_layer': 'exploratory', 'boundary_risk': 'low',
            'assumptions': [{'name': 'amount_reduction_percent', 'values': [5, 10, 15], 'unit': 'percent',
                             'source_basis': 'literature_parameter', 'source_claim': 'TEST_FIXTURE DOI:10.0000/test',
                             'source_verification': 'not_performed', 'human_review_required': True}],
            'database_search_terms': [], 'functional_equivalence_claim': 'same product and functional unit',
            'expected_boundary_change': 'none'}


def case():
    return {'case_id': 'TEST_FIXTURE_CASE', 'product_name': 'TEST_FIXTURE product',
            'functional_unit': '1 kg TEST_FIXTURE', 'system_boundary': 'cradle-to-gate',
            'baseline_total_impact': 100.0, 'impact_unit': 'kg CO2-eq', 'impact_method': [],
            'records': [{'record_id': 'row_001', 'amount': 10, 'unit': 'kilowatt hour',
                         'flow_name': 'electricity, medium voltage', 'flow_class': 'electricity',
                         'flow_type': 'technosphere', 'impact': 20., 'impact_share': .2}]}


def test_explicit_parameters_only_reads_new_values():
    s = submission()
    s['revision_changes'][0]['old_value'] = 'conservative 60 / central 70 / ambitious 80'
    assert explicit_parameters(s)[0]['values']['central'] == 10


def test_pdh_explicit_range_cannot_be_replaced_by_llm_range():
    p = {'parameter_suggestions': [{'expert_text': 'relative_impact_reduction_percent: conservative 10 / central 20 / ambitious 30 percent'}],
         'hotspot_record_ids': ['row_001']}
    c = scenario()
    c['assumptions'][0].update(name='relative_impact_reduction_percent', values=[40, 45, 50])
    assert 'explicit_expert_parameter_changed:relative_impact_reduction_percent' in fidelity_issues(p, c, case(), {})


def test_wrong_country_candidate_is_blocked():
    s = submission()
    s['revision_changes'] = [{'new_value': '选用美国中压风电数据集'}]
    mapping = {'mappings': [{'accepted_candidates': [{'location': 'CH', 'name': 'electricity, medium voltage'}]}]}
    assert 'candidate_geography_conflicts_with_explicit_US_requirement' in fidelity_issues(s, scenario(), case(), {}, mapping=mapping)


def test_heat_pump_not_disguised_as_single_reduction():
    s = submission()
    s['mechanism'] = 'heat pump reduces gas but adds electricity'
    assert any('coupled_gas' in x for x in fidelity_issues(s, scenario(), case(), {}))


def test_major_functional_change_needs_review():
    assert 'major_functional_or_boundary_change_requires_methodology_review' in fidelity_issues(
        submission(), scenario(), case(), {'major_functional_or_boundary_change': True})


def test_llm_cannot_mark_source_verified():
    c = scenario()
    c['assumptions'][0]['source_verification'] = 'verified'
    assert 'unearned_source_verification' in fidelity_issues(submission(), c, case(), {})


@pytest.mark.parametrize('supplement', [False, True])
def test_revise_and_supplement_reach_original_parameterizer_and_real_contract_executor(tmp_path, monkeypatch, supplement):
    import src.optimization.llm_client as client
    import src.optimization.scenario_planner as planner
    from src.optimization.contracts import build_contracts
    from src.optimization.mapping import map_contracts
    from src.optimization.executors import run_executors

    calls = []
    def llm(**kw):
        data = json.loads(kw['user_prompt'])
        calls.append(data)
        if 'strategy_parameterization_targets' in data:
            result = scenario()
            result['scenario_id'] = 'test_fixture_strategy'  # core normalizes IDs
            return {'scenarios': [result]}
        if 'candidate' in data:
            return {'hard_contradictions': [], 'unresolved_evidence': []}
        return {'draft': scenario(), 'constraints': {'major_functional_or_boundary_change': False}}
    monkeypatch.setattr(client, 'call_llm_json', llm)
    monkeypatch.setattr(planner, 'call_llm_json', llm)
    monkeypatch.setattr(planner, '_database_presearch_for_requirement', lambda *a, **kw: {'status': 'TEST_FIXTURE_NO_DB'})
    monkeypatch.setattr(planner, '_llm_evidence_context', lambda **kw: {'status': 'TEST_FIXTURE_MOCK_SEARCH'})
    s = submission()
    if supplement:
        s.pop('final_decision')
        s['proposal_id'] = s.pop('strategy_id')
    result = plan_expert_strategy(submission=s, parent_strategy=None if supplement else scenario(),
                                 case_model=case(), output_dir=tmp_path / 'plan',
                                 model='TEST_FIXTURE_MODEL', project='TEST_FIXTURE', database='TEST_FIXTURE', enable_search=False)
    assert len([x for x in calls if 'strategy_parameterization_targets' in x]) == 1
    assert result['audit']['planner_called']
    assert result['scenario']['scenario_id'] == 'TEST_FIXTURE_Strategy'
    assert result['audit']['fidelity_issues'] == []
    doc = {'scenarios': [result['scenario']], 'case_id': 'TEST_FIXTURE_CASE'}
    contracts = build_contracts(scenario_doc=doc, case_model=case(), output_dir=tmp_path / 'engine')
    mapping = map_contracts(contracts_doc=contracts, case_model=case(), output_dir=tmp_path / 'engine', project=None, database=None)
    computed = run_executors(contracts_doc=contracts, mapping_doc=mapping, case_model=case(),
                            output_dir=tmp_path / 'engine', project=None, database=None)['results'][0]
    assert computed['calculation_status'] == 'computed'
    # 20 kgCO2e electricity contribution * 5/10/15%; whole case = 100 kgCO2e.
    assert [x['optimized_total_impact'] for x in computed['levels']] == [99., 98., 97.]
    assert s == json.loads((tmp_path / 'plan/source_submission.json').read_text())


def test_intake_is_append_only_and_accept_cannot_enter_revision_planner(tmp_path):
    s = submission()
    s['final_decision'] = 'ACCEPT'
    with pytest.raises(ValueError, match='only REVISE'):
        plan_expert_strategy(submission=s, parent_strategy=scenario(), case_model=case(),
                             output_dir=tmp_path / 'plan', model='TEST_FIXTURE', project='', database='', enable_search=False)


def test_rowless_product_composition_is_legal():
    s = submission()
    s['hotspot_record_ids'] = []
    c = scenario()
    c.update(target_scope='product_composition', affected_record_ids=[])
    assert 'unknown_or_missing_baseline_record_ids' not in fidelity_issues(s, c, case(), {})


def test_reporting_only_is_not_physical_reparameterization():
    from src.hitl.strategy_planning import reporting_only_selection
    s = submission()
    s['revision_changes'] = [{'change_type': '结果展示', 'new_value': 'central(25.7%)'}]
    assert reporting_only_selection(s) == 'central'
    s['revision_changes'].append({'change_type': '参数修改', 'new_value': 'new factor'})
    assert reporting_only_selection(s) is None


def test_contract_cannot_expand_specific_hotspot_to_whole_product():
    from src.hitl.planned_validation import execution_issues
    issues = execution_issues(submission=submission(), scenario=scenario(), contract={'affected_record_ids': []},
                              mapping={'mappings': []}, case_model=case(), constraints={})
    assert 'contract_scope_lost_explicit_expert_hotspot' in issues


def test_explicit_mapping_request_requires_a_real_accepted_candidate():
    from src.hitl.planned_validation import execution_issues
    s = submission()
    s['revision_changes'] = [{'change_type': '映射修改', 'new_value': 'US medium voltage wind'}]
    issues = execution_issues(submission=s, scenario=scenario(),
                              contract={'affected_record_ids': ['row_001'], 'calculation_mode': 'external_factor'},
                              mapping={'mappings': []}, case_model=case(), constraints={})
    assert 'explicit_mapping_revision_has_no_accepted_database_candidate' in issues
    assert 'explicit_database_mapping_request_changed_to_factor_or_other_mechanism' in issues


def test_html_source_reader_accepts_download_bytearray(tmp_path, monkeypatch):
    import requests
    from src.hitl.strategy_planning import read_search_documents
    class Response:
        status_code = 200
        url = 'https://example.invalid/TEST_FIXTURE'
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def raise_for_status(self):
            pass
        def iter_content(self, size):
            yield ('<html><body>TEST_FIXTURE source text: 10 kg CO2 per unit. ' * 10 + '</body></html>').encode()
    monkeypatch.setattr(requests, 'get', lambda *a, **k: Response())
    context = {'search_info': {'search_results': [{'url': Response.url, 'title': 'TEST_FIXTURE'}]}}
    rows = read_search_documents(context, tmp_path / 'sources')
    assert rows[0]['status'] == 'READ'
    assert '10 kg CO2' in rows[0]['text']


def test_missing_evidence_is_separate_from_fidelity(monkeypatch, tmp_path):
    from src.hitl.strategy_planning import audit_plan_fidelity
    import src.optimization.llm_client as client
    monkeypatch.setattr(client, 'call_llm_json', lambda **kw: {
        'hard_contradictions': [], 'unresolved_evidence': ['TEST_FIXTURE parameter applicability pending']})
    result = audit_plan_fidelity(submission=submission(), parent=scenario(), candidate=scenario(),
                                 model='TEST_FIXTURE', path=tmp_path / 'audit.json')
    assert result['hard_contradictions'] == []
    assert result['unresolved_evidence']

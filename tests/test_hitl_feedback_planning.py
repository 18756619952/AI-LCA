"""TEST_FIXTURE only. No test output is scientific expert evidence."""
from copy import deepcopy
import json
from pathlib import Path
import pytest

from src.hitl.feedback_planning import assess_plan,ledger_issues,replan_with_feedback
from src.optimization.contracts import build_contracts
from src.optimization.executors import run_executors


def fixture():
    case={'case_id':'TEST_FIXTURE_CASE','product_name':'TEST_FIXTURE product',
        'functional_unit':'1 kg TEST_FIXTURE','system_boundary':'cradle-to-gate',
        'baseline_total_impact':100.,'impact_unit':'kg CO2-eq','impact_method':[],
        'records':[{'record_id':'row_001','flow_name':'propylene','flow_class':'material',
            'flow_type':'technosphere','stage':'upstream','amount':1.,'unit':'kilogram',
            'provider_name':'propylene production','reference_product':'propylene','impact':80.,'impact_share':.8}]}
    source={'expert_id':'TEST_FIXTURE_EXPERT','case_id':case['case_id'],'proposal_id':'TEST_FIXTURE_P',
        'hotspot_record_ids':['row_001'],'strategy_description':'TEST_FIXTURE upstream propylene process change',
        'parameter_suggestions':[{'expert_text':'relative_impact_reduction_percent: conservative 10 / central 20 / ambitious 30'}]}
    scenario={'scenario_id':'TEST_FIXTURE_P','name':'TEST_FIXTURE propylene supplier change',
        'description':'Hypothesized net reduction in cradle-to-gate propylene supplier GWP. Same product and quantity.',
        'intervention_level':'material','affected_record_ids':['row_001'],'mechanism':'upstream provider intensity reduction',
        'calculation_mode':'external_factor','evidence_level':'assumption_only','result_layer':'exploratory',
        'boundary_risk':'medium','target_scope':'intermediate_material','target_material':'propylene',
        'assumptions':[{'name':'relative_impact_reduction_percent','values':[10,20,30],
             'parameter_set':dict(zip(['conservative','central','ambitious'],[10,20,30])),
             'unit':'percent','source_basis':'explicit expert assumption',
             'source_claim':'TEST_FIXTURE_P parameter_suggestions[0]: hypothesis, not independently verified',
             'source_verification':'not_performed','human_review_required':True}],
        'database_search_terms':[],'functional_equivalence_claim':'identical product quality and output quantity',
        'expected_boundary_change':'none'}
    ledger=[{'scenario_id':'TEST_FIXTURE_P','parameter':'relative_impact_reduction_percent','interval':l,
        'value':v,'unit':'percent','origin':'expert_provided','source_reference':'parameter_suggestions[0]',
        'rationale':'TEST_FIXTURE hypothesis provided in source','denominator':'affected_record_cradle_to_gate_gwp',
        'verification_status':'not_performed'} for l,v in zip(['conservative','central','ambitious'],[10,20,30])]
    return case,source,scenario,ledger


def test_assumptions_are_explicit_opt_in_and_real_executor_computes(tmp_path):
    case,source,s,ledger=fixture()
    default=build_contracts(scenario_doc={'scenarios':[s]},case_model=case,output_dir=tmp_path/'default')
    assert default['contracts'][0]['computability_status']=='not_computable'
    checked=assess_plan(submission=source,scenarios=[s],ledger=ledger,case_model=case,
        output_dir=tmp_path/'allowed',project='',database='',retrieved_urls=set())
    assert checked['assessment']['hard_issues']==[]
    c=checked['contracts']['contracts'][0]
    assert c['computability_status']=='computable'
    assert c['parameters']['hitl_exploratory_policy']['unresolved_source_warnings']
    result=run_executors(contracts_doc=checked['contracts'],mapping_doc=checked['mapping'],case_model=case,
        output_dir=tmp_path/'allowed',project=None,database=None)['results'][0]
    assert [r['optimized_total_impact'] for r in result['levels']]==[92.,84.,76.]
    assert c['parameter_verification_status']=='not_performed'


@pytest.mark.parametrize('problem', ['missing_ledger','wrong_value','fake_expert','fake_retrieved','wrong_denominator','bad_fraction','duplicate'])
def test_parameter_origin_and_numeric_errors_are_not_suppressed(problem):
    case,source,s,ledger=fixture()
    if problem=='missing_ledger':ledger=[]
    elif problem=='wrong_value':ledger[0]['value']=90
    elif problem=='fake_expert':source['parameter_suggestions']=[]
    elif problem=='fake_retrieved':ledger[0]['origin']='system_retrieved'
    elif problem=='wrong_denominator':ledger[0]['denominator']='only_furnace_heat_gwp'
    elif problem=='bad_fraction':s['assumptions'][0]['unit']='fraction';ledger[0]['unit']='fraction'
    elif problem=='duplicate':ledger.append(deepcopy(ledger[0]))
    assert ledger_issues([s],ledger,source,set())


def test_wrong_material_still_blocked_with_exploratory_policy(tmp_path):
    case,source,s,ledger=fixture();s['target_material']='ethylene glycol'
    r=assess_plan(submission=source,scenarios=[s],ledger=ledger,case_model=case,
        output_dir=tmp_path,project='',database='',retrieved_urls=set())
    assert any('material' in x or 'scope' in x for x in r['assessment']['hard_issues'])


def test_changed_expert_parameter_still_blocked(tmp_path):
    case,source,s,ledger=fixture();s['assumptions'][0]['values']=[40,50,60]
    s['assumptions'][0]['parameter_set']=dict(zip(['conservative','central','ambitious'],[40,50,60]))
    r=assess_plan(submission=source,scenarios=[s],ledger=ledger,case_model=case,
        output_dir=tmp_path,project='',database='',retrieved_urls=set())
    assert any('explicit_expert_parameter_changed' in x for x in r['assessment']['hard_issues'])


def test_feedback_reaches_original_parameterizer_then_real_executor(tmp_path,monkeypatch):
    import src.optimization.scenario_planner as planner
    monkeypatch.setattr('src.hitl.feedback_planning.interpret_request_constraints',lambda **kw:{'major_functional_or_boundary_change':False})
    case,source,s,ledger=fixture();calls=[]
    def llm(**kw):
        payload=json.loads(kw['user_prompt']);calls.append(payload)
        row=deepcopy(s)
        if len(calls)==1:row['assumptions'][0]['parameter_set']['central']=99
        return {'scenarios':[row],'completion_ledger':ledger}
    monkeypatch.setattr(planner,'call_llm_json',llm)
    monkeypatch.setattr(planner,'_database_presearch_for_requirement',lambda *a,**kw:{'status':'TEST_FIXTURE'})
    monkeypatch.setattr(planner,'_llm_evidence_context',lambda **kw:{'status':'TEST_FIXTURE'})
    result=replan_with_feedback(submission=source,case_model=case,output_dir=tmp_path/'plan',
        model='TEST_FIXTURE',project='',database='',enable_search=False)
    assert result['computed'] and len(calls)==2
    feedback=calls[1]['hitl_feedback_context']['previous_engine_feedback']['hard_issues']
    assert any('parameter' in x or 'ledger' in x for x in feedback)
    assert source==json.loads((tmp_path/'plan/source_submission.json').read_text())
    assert result['expert_confirmation']=='PENDING'
    r=json.loads((tmp_path/'plan/final_results.json').read_text())['results'][0]
    assert r['levels'][1]['optimized_total_impact']==84.


def test_bounded_exhaustion_preserves_all_attempts(tmp_path,monkeypatch):
    import src.optimization.scenario_planner as planner
    monkeypatch.setattr('src.hitl.feedback_planning.interpret_request_constraints',lambda **kw:{'major_functional_or_boundary_change':False})
    case,source,s,ledger=fixture();calls=[]
    def llm(**kw):calls.append(kw);return {'scenarios':[s],'completion_ledger':[]}
    monkeypatch.setattr(planner,'call_llm_json',llm)
    monkeypatch.setattr(planner,'_database_presearch_for_requirement',lambda *a,**kw:{'status':'TEST_FIXTURE'})
    monkeypatch.setattr(planner,'_llm_evidence_context',lambda **kw:{'status':'TEST_FIXTURE'})
    result=replan_with_feedback(submission=source,case_model=case,output_dir=tmp_path/'plan',
        model='TEST_FIXTURE',project='',database='',enable_search=False,max_rounds=2)
    assert not result['computed'] and len(calls)==2
    assert (tmp_path/'plan/round_01/feedback_to_next_round.json').exists()
    assert (tmp_path/'plan/round_02/feedback_to_next_round.json').exists()
    assert not (tmp_path/'plan/round_01/engine/05_lcia/computed_results.json').exists()


def test_child_bundle_requires_all_expert_hotspots(tmp_path):
    case,source,s,ledger=fixture();source['hotspot_record_ids'].append('row_002')
    r=assess_plan(submission=source,scenarios=[s],ledger=ledger,case_model=case,
        output_dir=tmp_path,project='',database='',retrieved_urls=set())
    assert any('bundle_missing_required_hotspots' in x for x in r['assessment']['hard_issues'])


def test_equivalent_denominator_prose_is_accepted():
    case,source,s,ledger=fixture()
    for row in ledger:row['denominator']='virgin monomer impact per kg of monomer'
    assert ledger_issues([s],ledger,source,set())==[]


def test_different_materials_require_explicit_children(tmp_path):
    case,source,s,ledger=fixture()
    other=deepcopy(case['records'][0]);other.update(record_id='row_002',flow_name='ethylene glycol',reference_product='ethylene glycol',provider_name='ethylene glycol production',impact=10.)
    case['records'].append(other)
    source['hotspot_record_ids']=['row_001','row_002'];s['affected_record_ids']=['row_001','row_002']
    result=assess_plan(submission=source,scenarios=[s],ledger=ledger,case_model=case,
        output_dir=tmp_path,project='',database='',retrieved_urls=set())
    assert any('different_materials_require' in x for x in result['assessment']['hard_issues'])


def test_existing_case_entry_uses_feedback_workflow(monkeypatch,tmp_path):
    import src.hitl.feedback_execution as execution
    from src.hitl.expert_execution import run_expert_case
    calls=[]
    def run(**kw):calls.append(kw);return {'status':'TEST_FIXTURE_DISPATCH'}
    monkeypatch.setattr(execution,'run_feedback_expert_case',run)
    result=run_expert_case(intake_dir=tmp_path,output_dir=tmp_path/'branch',expert_id='TEST_FIXTURE',
        case_key='TEST_FIXTURE',model='TEST_FIXTURE',project='TEST_FIXTURE',database='TEST_FIXTURE')
    assert result['status']=='TEST_FIXTURE_DISPATCH'
    assert calls[0]['enable_search'] is True


@pytest.mark.parametrize('body,expected', [
    ('Client Challenge. JavaScript is disabled. Please enable JavaScript.' * 5,False),
    ('Please verify you are human before accessing the article.' * 5,False),
    ('Actual technical source text about production, units and boundaries. ' * 5,True),
])
def test_web_challenge_pages_cannot_count_as_read_evidence(body,expected):
    from src.hitl.feedback_planning import usable_read_document
    assert usable_read_document({'status':'READ','text':body}) is expected


def test_original_parser_child_ids_are_restored_with_material_split_and_real_math(tmp_path,monkeypatch):
    import src.optimization.scenario_planner as planner
    monkeypatch.setattr('src.hitl.feedback_planning.interpret_request_constraints',lambda **kw:{'major_functional_or_boundary_change':False})
    case,source,s,ledger=fixture()
    case['records'][0]['impact']=60.
    other=deepcopy(case['records'][0]);other.update(record_id='row_002',flow_name='ethylene glycol',
        reference_product='ethylene glycol',provider_name='ethylene glycol production',impact=20.)
    case['records'].append(other);source['hotspot_record_ids']=['row_001','row_002']
    rows=[];logs=[]
    for suffix,rid,material in [('propylene','row_001','propylene'),('eg','row_002','ethylene glycol')]:
        row=deepcopy(s);row.update(scenario_id='TEST_FIXTURE_P__'+suffix,affected_record_ids=[rid],target_material=material,
            name='TEST_FIXTURE '+material,description='Same material and quantity; net supplier intensity factor',
            mechanism='net supplier impact reduction')
        rows.append(row)
        logs.extend([{**l,'scenario_id':row['scenario_id']} for l in deepcopy(ledger)])
    monkeypatch.setattr(planner,'call_llm_json',lambda **kw:{'scenarios':rows,'completion_ledger':logs})
    monkeypatch.setattr(planner,'_database_presearch_for_requirement',lambda *a,**kw:{'status':'TEST_FIXTURE'})
    monkeypatch.setattr(planner,'_llm_evidence_context',lambda **kw:{'status':'TEST_FIXTURE'})
    result=replan_with_feedback(submission=source,case_model=case,output_dir=tmp_path/'plan',
        model='TEST_FIXTURE',project='',database='',enable_search=False,max_rounds=1)
    assert result['computed']
    assert result['rounds'][0]['scenario_ids']==['TEST_FIXTURE_P__propylene','TEST_FIXTURE_P__eg']
    children=json.loads((tmp_path/'plan/final_results.json').read_text())['results']
    assert [c['levels'][1]['optimized_total_impact'] for c in children]==[88.,96.]
    assert all(l['scenario_id'].startswith('TEST_FIXTURE_P__') for l in json.loads((tmp_path/'plan/final_completion_ledger.json').read_text()))
    # Use the actual existing combined-vector application engine; prevent a
    # TEST_FIXTURE from creating any Brightway project at all.
    import src.optimization.intervals as intervals
    monkeypatch.setattr(intervals,'_run_combined_brightway_pathway',lambda **kw:{'status':'not_computed','reason':'TEST_FIXTURE_NO_BRIGHTWAY_WRITES'})
    from src.hitl.feedback_execution import recalculate_explicit_bundle
    read=lambda name:json.loads((tmp_path/'plan'/name).read_text())
    joint=recalculate_explicit_bundle(case_model=case,scenarios=read('final_scenarios.json'),
        results_doc=read('final_results.json'),compliance_doc=read('final_compliance.json'),
        mapping_doc=read('final_mapping.json'),output_dir=tmp_path/'joint',project='TEST_FIXTURE',database='')
    assert [r['optimized_total_impact'] for r in joint['levels']]==[92.,84.,76.]
    assert joint['manual_percentage_addition'] is False
    with pytest.raises(ValueError,match='isolated'):
        recalculate_explicit_bundle(case_model=case,scenarios=[],results_doc={},compliance_doc={},mapping_doc={},
            output_dir=tmp_path/'unsafe',project='llm_lca_bw2_clean',database='')


def test_fresh_request_keeps_original_interpretation_gate_and_explicit_major_change(tmp_path,monkeypatch):
    from src.hitl.feedback_planning import interpret_request_constraints
    import src.hitl.strategy_planning as original
    case,source,s,ledger=fixture();source['major_functional_or_boundary_change']=True
    called=[]
    def interpret(**kw):called.append(kw);return {'constraints':{'major_functional_or_boundary_change':False}}
    monkeypatch.setattr(original,'_call_json',interpret)
    constraints=interpret_request_constraints(submission=source,parent_strategy=None,case_model=case,
        model='TEST_FIXTURE',output_dir=tmp_path)
    assert called and constraints['major_functional_or_boundary_change'] is True
    checked=assess_plan(submission=source,scenarios=[s],ledger=ledger,case_model=case,
        output_dir=tmp_path/'gate',project='',database='',retrieved_urls=set(),constraints=constraints)
    assert 'major_functional_or_boundary_change_requires_methodology_review' in checked['assessment']['hard_issues']


def test_missing_constraint_interpretation_cannot_silently_approve_boundary(tmp_path,monkeypatch):
    import src.hitl.strategy_planning as original
    from src.hitl.feedback_planning import interpret_request_constraints
    case,source,s,ledger=fixture()
    monkeypatch.setattr(original,'_call_json',lambda **kw:{'status':'ERROR'})
    result=interpret_request_constraints(submission=source,parent_strategy=None,case_model=case,
        model='TEST_FIXTURE',output_dir=tmp_path)
    assert result['interpretation_failed_requires_review'] and result['major_functional_or_boundary_change']


def test_complete_branch_lifecycle_fills_initialized_decision_placeholder(tmp_path,monkeypatch):
    """TEST_FIXTURE regression for the real initializer/executor file collision."""
    from src.hitl.feedback_execution import run_feedback_expert_case
    import src.hitl.isolation as isolation
    import src.optimization.intervals as intervals
    case,source,s,ledger=fixture()
    intake=tmp_path/'intake';base=intake/'TEST_FIXTURE_CASE';base.mkdir(parents=True)
    for name,doc in [('state.json',{'case_id':case['case_id']}),('case_model_snapshot.json',case),
                     ('system_strategy_snapshot.json',{'scenarios':[],'results':[],'compliance':[]})]:
        (base/name).write_text(json.dumps(doc))
    (intake/'normalized_submissions/TEST_FIXTURE_CASE').mkdir(parents=True)
    (intake/'additional_expert_proposals.json').write_text('[]')
    monkeypatch.setattr(isolation,'copy_brightway_project',lambda *a,**kw:'TEST_FIXTURE_PROJECT')
    monkeypatch.setattr(intervals,'_run_combined_brightway_pathway',lambda **kw:{'status':'not_computed','reason':'TEST_FIXTURE_NO_DB_WRITES'})
    out=tmp_path/'branch'
    result=run_feedback_expert_case(intake_dir=intake,output_dir=out,expert_id='TEST_FIXTURE_EXPERT',
        case_key='TEST_FIXTURE_CASE',model='TEST_FIXTURE',project='TEST_FIXTURE',database='',enable_search=False)
    assert result['status']=='COMPLETED_WITH_AUDITABLE_LIMITATIONS'
    assert json.loads((out/'branch_decisions.json').read_text())==[]
    assert (out/'diagnostic_combinations/approval_notice.json').exists()
    with pytest.raises(FileExistsError):
        run_feedback_expert_case(intake_dir=intake,output_dir=out,expert_id='TEST_FIXTURE_EXPERT',
            case_key='TEST_FIXTURE_CASE',model='TEST_FIXTURE',project='TEST_FIXTURE',database='',enable_search=False)


def test_literal_revision_scope_distinguishes_unchanged_context_rows(tmp_path):
    from src.hitl.feedback_planning import explicit_scope_resolution
    case,source,s,ledger=fixture()
    case['records'][0].update(reference_product='ethylene glycol',flow_name='ethylene glycol',provider_name='ethylene glycol production')
    other=deepcopy(case['records'][0]);other.update(record_id='row_002',reference_product='purified terephthalic acid',flow_name='PTA')
    case['records'].append(other)
    source['hotspot_record_ids']=['row_001','row_002']
    source['revision_changes']=[{'hotspot_record_ids':'row_001, row_002','new_value':'下调 headline 并明确标注仅覆盖 EG 部分(21.2%)'}]
    resolution=explicit_scope_resolution(source,case)
    assert resolution['active_record_ids']==['row_001']
    assert resolution['unchanged_context_record_ids']==['row_002']
    s.update(target_material='ethylene glycol',name='TEST_FIXTURE bio EG',description='Only EG same chemical and quantity',mechanism='EG net intensity')
    result=assess_plan(submission=source,scenarios=[s],ledger=ledger,case_model=case,
        output_dir=tmp_path,project='',database='',retrieved_urls=set())
    assert not any('bundle_missing' in issue for issue in result['assessment']['hard_issues'])
    # No permission can be inferred from an old value alone.
    source['revision_changes'][0]['old_value']='仅覆盖 EG'
    source['revision_changes'][0]['new_value']='替代两种单体'
    assert explicit_scope_resolution(source,case)['active_record_ids']==['row_001','row_002']


def test_enum_denominator_with_parenthetical_explanation_is_not_false_failure():
    case,source,s,ledger=fixture()
    for row in ledger:row['denominator']='affected_record_cradle_to_gate_gwp (fossil EG GWP per kg)'
    assert ledger_issues([s],ledger,source,set())==[]
    ledger[0]['denominator']='affected_record_cradle_to_gate_gwp (only heat)'
    assert ledger_issues([s],ledger,source,set())


def test_fuel_quantity_and_its_generated_combustion_are_one_requested_carrier():
    from src.hitl.planned_validation import execution_issues
    case,source,s,ledger=fixture()
    case['records'][0].update(record_id='row_001',flow_name='natural gas',reference_product='natural gas',flow_class='fuel')
    generated=deepcopy(case['records'][0]);generated.update(record_id='row_001_combustion_co2',flow_name='Carbon dioxide, fossil',flow_class='emission')
    case['records'].append(generated)
    source.update(hotspot_record_ids=['row_001_combustion_co2'],parameter_suggestions=[])
    s.update(calculation_mode='fuel_switch',target_material='natural gas',target_scope='energy_system',affected_record_ids=['row_001','row_001_combustion_co2'])
    contract={'calculation_mode':'fuel_switch','affected_record_ids':['row_001']}
    assert 'contract_scope_lost_explicit_expert_hotspot' not in execution_issues(submission=source,scenario=s,
        contract=contract,mapping={},case_model=case,constraints={})
    contract['affected_record_ids']=['row_002']
    assert 'contract_scope_lost_explicit_expert_hotspot' in execution_issues(submission=source,scenario=s,
        contract=contract,mapping={},case_model=case,constraints={})

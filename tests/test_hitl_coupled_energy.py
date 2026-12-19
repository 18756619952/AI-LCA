"""TEST_FIXTURE only: physical-contract tests are not expert research evidence."""
from copy import deepcopy
import pytest
from src.optimization.coupled_energy import build_coupled_contract, apply_coupled_delta
from src.optimization.contracts import build_contracts
from src.hitl.strategy_planning import explicit_parameters, fidelity_issues
from src.hitl.feedback_planning import ledger_issues


def fixture():
    case={'case_id':'TEST_FIXTURE_HEAT','product_name':'TEST_FIXTURE product',
        'baseline_total_impact':1000.,'functional_unit':'1 tonne TEST_FIXTURE',
        'system_boundary':'cradle-to-gate','records':[
            {'record_id':'row_001','amount':100.,'converted_amount':100.,'provider_unit':'cubic meter',
             'reference_product':'natural gas, high pressure','input_key':['TEST_FIXTURE','gas']},
            {'record_id':'row_002','amount':230.,'converted_amount':230.,'provider_unit':'kilowatt hour',
             'reference_product':'electricity, medium voltage','input_key':['TEST_FIXTURE','power']},
            {'record_id':'row_001_combustion_co2','amount':200.,'converted_amount':200.,
             'provider_unit':'kilogram','input_key':['TEST_FIXTURE_BIO','co2']}]}
    params={'energy_replacement_share':([.1,.15,.2],'fraction'),
        'stage_gas_share':([.5]*3,'fraction'),'gas_lhv_kwh_per_m3':([10.]*3,'kWh/m3'),
        'boiler_efficiency':([.9]*3,'fraction'),'heat_pump_cop':([2.5,3.,3.5],'dimensionless')}
    s={'scenario_id':'TEST_FIXTURE_HP','name':'TEST_FIXTURE heat pump','description':'heat pump',
       'mechanism':'gas down and electricity up','intervention_level':'energy',
       'calculation_mode':'coupled_energy_balance','evidence_level':'assumption_only',
       'result_layer':'exploratory','boundary_risk':'medium','target_scope':'foreground_exchange',
       'expected_boundary_change':'none','functional_equivalence_claim':'same useful heat and output',
       'affected_record_ids':['row_001','row_002','row_001_combustion_co2'],
       'parameter_set':{'coupled_energy_balance':{'fuel_record_id':'row_001',
           'electricity_record_id':'row_002','combustion_record_ids':['row_001_combustion_co2']}},
       'assumptions':[{'name':n,'values':v,'unit':u,'parameter_set':dict(zip(['conservative','central','ambitious'],v)),
           'source_basis':'TEST_FIXTURE system assumption','source_claim':'TEST_FIXTURE not measured',
           'source_verification':'not_performed'} for n,(v,u) in params.items()]}
    return case,s


def test_heat_balance_units_and_three_linked_exchange_signs():
    case,s=fixture();c=build_coupled_contract(s,case,allow_assumptions=True)
    assert c.computability_status=='computable'
    b=c.parameters['energy_balance_levels']['central']
    assert b['gas_removed_m3']==pytest.approx(7.5)
    assert b['useful_heat_replaced_kwh']==pytest.approx(67.5)
    assert b['electricity_added_kwh']==pytest.approx(22.5)
    assert b['waste_heat_recovered_kwh']+b['electricity_added_kwh']==pytest.approx(b['useful_heat_replaced_kwh'])
    assert b['coupled_exchange_deltas']['row_001_combustion_co2']['delta']==pytest.approx(-15.)


@pytest.mark.parametrize('problem',['missing_stage','cop_zero','bad_share','missing_combustion','wrong_unit','changed_boundary','methodology_failure','missing_provider'])
def test_fundamental_contract_errors_still_block(problem):
    case,s=fixture()
    if problem=='missing_stage':s['assumptions']=[a for a in s['assumptions'] if a['name']!='stage_gas_share']
    elif problem=='cop_zero':s['assumptions'][-1]['parameter_set']['central']=0.
    elif problem=='bad_share':s['assumptions'][0]['parameter_set']['central']=1.1
    elif problem=='missing_combustion':s['affected_record_ids'].pop()
    elif problem=='wrong_unit':case['records'][0]['provider_unit']='kilogram'
    elif problem=='changed_boundary':s['expected_boundary_change']='route_change'
    elif problem=='methodology_failure':s['methodology_claims']={'functional_equivalence':'fail'}
    elif problem=='missing_provider':case['records'][0]['input_key']=[]
    assert build_coupled_contract(s,case,allow_assumptions=True).computability_status=='not_computable'


def test_new_contract_is_explicit_opt_in_and_default_path_unchanged(tmp_path):
    case,s=fixture()
    blocked=build_contracts(scenario_doc={'scenarios':[s]},case_model=case,output_dir=tmp_path/'off')
    assert blocked['contracts'][0]['computability_status']=='not_computable'
    yes=build_contracts(scenario_doc={'scenarios':[s]},case_model=case,output_dir=tmp_path/'on',allow_exploratory_assumptions=True)
    assert yes['contracts'][0]['computability_status']=='computable'


def test_chinese_explicit_share_normalized_without_turning_cop_into_share():
    sub={'parameter_suggestions':[{'expert_text':'参数分两项、分母不同：① row_001 天然气供热量削减比例（分母=工段天然气热需求）：conservative 10 / central 15 / ambitious 20，单位 percent；② 新增电力由削减热量÷COP计算，COP由系统检索确定。'}]}
    p=explicit_parameters(sub)
    assert len(p)==1 and p[0]['parameter']=='energy_replacement_share'
    assert p[0]['values']=={'conservative':.1,'central':.15,'ambitious':.2}
    case,s=fixture()
    assert not fidelity_issues(sub,s,case,{})
    s['assumptions'][0]['parameter_set']['central']=.3
    assert 'explicit_expert_parameter_changed:energy_replacement_share' in fidelity_issues(sub,s,case,{})


def test_explicit_share_stays_expert_and_cop_stays_system():
    case,s=fixture()
    sub={'parameter_suggestions':[{'expert_text':'天然气供热量削减比例：conservative 10 / central 15 / ambitious 20 percent'}]}
    ledger=[]
    for a in s['assumptions']:
        for level,v in a['parameter_set'].items():
            ledger.append({'scenario_id':s['scenario_id'],'parameter':a['name'],'interval':level,'value':v,'unit':a['unit'],
                'origin':'expert_provided' if a['name']=='energy_replacement_share' else 'system_assumption',
                'source_reference':'TEST_FIXTURE','rationale':'TEST_FIXTURE','denominator':'explicit heat balance quantity',
                'verification_status':'not_performed'})
    assert ledger_issues([s],ledger,sub,set())==[]
    next(r for r in ledger if r['parameter']=='heat_pump_cop')['origin']='expert_provided'
    assert any('mislabelled' in issue for issue in ledger_issues([s],ledger,sub,set()))


def test_coupled_delta_cannot_apply_to_wrong_provider_or_already_changed_inventory():
    case,s=fixture();c=build_coupled_contract(s,case,allow_assumptions=True)
    item={'coupled_exchange_deltas':c.parameters['energy_balance_levels']['central']['coupled_exchange_deltas']}
    p=[{'amount':230.,'input_key':['TEST_FIXTURE','power']}]
    out,apps=apply_coupled_delta(p,item,'row_002')
    assert out[0]['amount']==pytest.approx(252.5)
    assert apps[0]['combined_application_status'].startswith('applied')
    for bad in [[{'amount':230.,'input_key':['TEST_FIXTURE','wrong']}],[{'amount':200.,'input_key':['TEST_FIXTURE','power']}]]:
        assert apply_coupled_delta(bad,item,'row_002')[1][0]['combined_application_status']=='not_applied'


def test_lcia_failure_cannot_become_fallback_percentage(monkeypatch):
    import src.optimization.intervals as engine
    monkeypatch.setattr(engine,'_run_combined_brightway_pathway',lambda **kw:{'status':'not_computed','reason':'TEST_FIXTURE_LCIA_ERROR'})
    case,s=fixture()
    result=engine._recalculate_combined_pathway(interval='central',selected=[s],case_model=case,
        mapping_by_sid={},baseline_total=1000.,baseline_record_impacts={},project='TEST_FIXTURE',database='TEST_FIXTURE')
    assert result['calculation_status']=='not_computed' and result['impact_reduction_percent'] is None


def test_same_carrier_interventions_require_explicit_joint_model():
    from src.optimization.intervals import _sequential_item_compatible_with_selected
    assert not _sequential_item_compatible_with_selected({'calculation_mode':'coupled_energy_balance','affected_record_ids':['row_001']},
        [{'calculation_mode':'external_factor','affected_record_ids':['row_001']}])


def test_historical_llm_parser_does_not_enable_new_mode_implicitly():
    from src.optimization.scenario_planner import _scenarios_from_llm_rows
    _,s=fixture()
    off,_=_scenarios_from_llm_rows([deepcopy(s)],generated_by='TEST_FIXTURE')
    on,_=_scenarios_from_llm_rows([deepcopy(s)],generated_by='TEST_FIXTURE',allow_coupled_energy=True)
    assert off[0].calculation_mode=='not_computable'
    assert on[0].calculation_mode=='coupled_energy_balance'


def test_heat_pump_mode_reaches_original_parameterizer_only_for_explicit_hitl_request(monkeypatch):
    import src.optimization.scenario_planner as planner
    case,s=fixture();calls=[]
    monkeypatch.setattr(planner,'_llm_evidence_context',lambda **kw:{})
    def llm(**kw):
        calls.append(kw['payload'])
        return {'scenarios':[deepcopy(s)]}
    monkeypatch.setattr(planner,'_call_llm_json_traced',llm)
    on,audit=planner._run_strategy_parameterization_batch(case_model=case,targets=[],presearch_rows=[],
        model='TEST_FIXTURE',label_prefix='TEST_FIXTURE',planning_context={'expert_submission_verbatim':{'mechanism':'heat pump gas down electricity up'}})
    assert on[0].calculation_mode=='coupled_energy_balance'
    assert 'coupled_energy_balance' in calls[-1]['required_output_schema']['scenarios'][0]['calculation_mode']
    off,_=planner._run_strategy_parameterization_batch(case_model=case,targets=[],presearch_rows=[],
        model='TEST_FIXTURE',label_prefix='TEST_FIXTURE',planning_context=None)
    assert off[0].calculation_mode=='not_computable'
    assert 'coupled_energy_balance' not in calls[-1]['required_output_schema']['scenarios'][0]['calculation_mode']

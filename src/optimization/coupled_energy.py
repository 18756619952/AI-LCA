"""Opt-in heat-pump inventory contract, executed by the existing LCIA engine.

No percentage-of-GWP shortcut, new source claim, or implicit stage allocation.
The caller must supply all heat-balance parameters and their origins. This
version retains the existing electricity/gas supply identities; a supply change
needs a separate validated contract. Equipment construction is outside this
operational-inventory sensitivity model and is not claimed to be included.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

from .schema import CalculationContract

LEVELS = ('conservative', 'central', 'ambitious')
UNITS = {'energy_replacement_share': 'fraction', 'stage_gas_share': 'fraction',
         'gas_lhv_kwh_per_m3': 'kWh/m3', 'boiler_efficiency': 'fraction',
         'heat_pump_cop': 'dimensionless'}


def _number(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError('nonfinite_or_nonnumeric_heat_balance_parameter')
    return float(v)


def build_coupled_contract(scenario, case_model, *, allow_assumptions=False):
    c = CalculationContract(contract_id=str(scenario.get('scenario_id'))+'_contract',
        scenario_id=str(scenario.get('scenario_id')), contract_type='coupled_heat_pump_inventory',
        calculation_mode='coupled_energy_balance', affected_record_ids=[], baseline_record_ids=[],
        parameters={}, database_search_terms=[], evidence_level='assumption_only',
        result_layer='exploratory', boundary_risk='medium',
        assumptions=deepcopy(scenario.get('assumptions') or []), computability_status='not_computable',
        human_review_required=True, parameter_verification_status='not_performed',
        target_scope='foreground_exchange', target_product=str(scenario.get('target_product') or ''),
        target_material='natural gas and electricity; coupled useful-heat balance',
        target_scope_reason='explicit_carrier_ids_and_linked_combustion',
        parameter_source_type='explicit_expert_values_and_system_sensitivity_assumptions',
        parameter_source_claim='See per-parameter source_basis/source_claim; no literature verification implied.',
        uncertainty_note='Operational sensitivity only. Stage heat share, COP, temperatures and boiler efficiency need plant validation; capital equipment burdens are not included.')
    try:
        if not allow_assumptions:
            raise ValueError('coupled_energy_requires_explicit_exploratory_opt_in')
        if scenario.get('target_scope') != 'foreground_exchange' or scenario.get('expected_boundary_change') != 'none':
            raise ValueError('coupled_energy_requires_unchanged_function_and_boundary')
        if not scenario.get('functional_equivalence_claim'):
            raise ValueError('coupled_energy_functional_equivalence_claim_missing')
        if any(v == 'fail' for v in (scenario.get('methodology_claims') or {}).values()):
            raise ValueError('coupled_energy_unresolved_methodology_failure')
        spec = (scenario.get('parameter_set') or {}).get('coupled_energy_balance') or {}
        records = {r['record_id']: r for r in case_model['records']}
        gas = records[spec['fuel_record_id']]
        power = records[spec['electricity_record_id']]
        if gas['record_id'] == power['record_id']:
            raise ValueError('coupled_energy_carriers_must_differ')
        if str(gas.get('provider_unit') or '').lower() not in {'cubic meter', 'cubic metre', 'm3'}:
            raise ValueError('gas_volume_unit_unsupported')
        if str(power.get('provider_unit') or '').lower() not in {'kilowatt hour', 'kwh'}:
            raise ValueError('electricity_energy_unit_unsupported')
        if 'natural gas' not in str(gas.get('reference_product') or gas.get('flow_name')).lower():
            raise ValueError('fuel_identity_not_natural_gas')
        if 'electricity' not in str(power.get('reference_product') or power.get('flow_name')).lower():
            raise ValueError('electricity_identity_mismatch')
        paired = sorted(rid for rid in records if rid.startswith(gas['record_id']+'_combustion'))
        if not paired or sorted(spec.get('combustion_record_ids') or []) != paired:
            raise ValueError('explicit_complete_combustion_pairing_required')
        affected = [power['record_id'], gas['record_id'], *paired]
        if set(scenario.get('affected_record_ids') or []) != set(affected):
            raise ValueError('coupled_carrier_or_combustion_scope_missing')
        if any(len(records[rid].get('input_key') or []) != 2 for rid in affected):
            raise ValueError('coupled_carrier_or_combustion_provider_missing')
        amounts = {rid: _number(records[rid].get('converted_amount', records[rid].get('amount'))) for rid in affected}
        if amounts[gas['record_id']] <= 0 or any(v < 0 for v in amounts.values()):
            raise ValueError('invalid_baseline_carrier_amount')
        assumptions = {a['name']: a for a in c.assumptions}
        if len(assumptions) != len(c.assumptions) or set(assumptions) != set(UNITS):
            raise ValueError('complete_unique_heat_balance_parameters_required')
        bundles = {}
        for level in LEVELS:
            bundles[level] = {}
            for name, unit in UNITS.items():
                a = assumptions[name]
                if a.get('unit') != unit or not a.get('source_basis') or not a.get('source_claim'):
                    raise ValueError('heat_parameter_unit_or_origin_missing:'+name)
                if a.get('source_verification') not in {'not_performed', 'pending'}:
                    raise ValueError('heat_parameter_unearned_verification:'+name)
                raw = a['parameter_set'][level]
                value = _number(raw.get('value') if isinstance(raw,dict) else raw)
                if name in {'energy_replacement_share','stage_gas_share'} and not 0 <= value <= 1:
                    raise ValueError('heat_share_out_of_range:'+name)
                if name == 'boiler_efficiency' and not 0 < value <= 1:
                    raise ValueError('invalid_boiler_efficiency')
                if name == 'heat_pump_cop' and value <= 1:
                    raise ValueError('invalid_heat_pump_cop')
                if name == 'gas_lhv_kwh_per_m3' and not 5 <= value <= 20:
                    raise ValueError('gas_lhv_outside_supported_volume_basis')
                bundles[level][name] = value
        balances = {}
        for level, p in bundles.items():
            share = p['stage_gas_share'] * p['energy_replacement_share']
            gas_down = amounts[gas['record_id']] * share
            useful_heat = gas_down*p['gas_lhv_kwh_per_m3']*p['boiler_efficiency']
            electricity_up = useful_heat/p['heat_pump_cop']
            changes = {rid: {'baseline_amount':amounts[rid],
                            'expected_input_key':records[rid]['input_key'],
                            'delta':(-gas_down if rid==gas['record_id'] else electricity_up if rid==power['record_id'] else -amounts[rid]*share)} for rid in affected}
            balances[level] = {'parameters':p, 'gas_removed_m3':gas_down,
                'useful_heat_replaced_kwh':useful_heat,'electricity_added_kwh':electricity_up,
                'waste_heat_recovered_kwh':useful_heat-electricity_up,
                'coupled_exchange_deltas':changes}
        c.parameters = {'energy_balance_levels':balances,'coupled_energy_spec':spec,
            'parameter_intervals':{l:{'parameters':{n:{'value':v,'unit':UNITS[n]} for n,v in p.items()}} for l,p in bundles.items()}}
        c.affected_record_ids = c.baseline_record_ids = affected
        c.computability_status = 'computable'
    except (ValueError, KeyError, TypeError) as exc:
        c.not_computable_reason = str(exc)
    return c


def map_coupled_contract(contract, case_model, *, project, database):
    """Re-resolve every retained supply/biosphere identity in the execution DB.

    No substitute is requested: additional electricity uses the same grid row.
    Do not search for and pick a lower-carbon country or a different voltage.
    """
    base = {'contract_id':contract['contract_id'],'scenario_id':contract['scenario_id'],
            'accepted_candidates':[], 'rejected_candidates':[]}
    try:
        import bw2data as bd
        bd.projects.set_current(project)
        audit=[]
        by_id={r['record_id']:r for r in case_model['records']}
        for rid in contract['affected_record_ids']:
            r=by_id[rid]; key=tuple(r['input_key']); a=bd.get_activity(key)
            if r['exchange_type']=='technosphere':
                if key[0]!=database or a.get('reference product')!=r.get('reference_product') or a.get('unit')!=r.get('provider_unit') or a.get('location')!=r.get('provider_location'):
                    raise ValueError('carrier_identity_unit_or_geography_changed:'+rid)
            elif a.get('unit')!=r.get('provider_unit') or a.get('name')!=r.get('provider_name'):
                raise ValueError('combustion_flow_identity_changed:'+rid)
            audit.append({'record_id':rid,'input_key':list(key),'name':a.get('name'),
                'unit':a.get('unit'),'location':a.get('location'),'status':'existing_identity_revalidated'})
        return {**base,'status':'mapped','reason':'existing_carrier_supply_and_combustion_identities_revalidated',
            'baseline_provider_audit':audit,'new_supply_provider_requested':False}
    except Exception as exc:
        return {**base,'status':'not_mapped','reason':f'coupled_provider_revalidation_failed:{type(exc).__name__}:{exc}'}


def apply_coupled_delta(parts, item, record_id):
    change=(item.get('coupled_exchange_deltas') or {}).get(record_id)
    if not isinstance(change,dict) or len(parts)!=1:
        return parts,[{'combined_application_status':'not_applied','reason':'coupled_delta_or_unique_exchange_missing'}]
    part=parts[0]
    try:
        before=_number(part['amount']); delta=_number(change['delta'])
        if list(part['input_key'])!=list(change['expected_input_key']) or not math.isclose(before,change['baseline_amount'],rel_tol=1e-10,abs_tol=1e-10):
            raise ValueError('coupled_exchange_identity_or_baseline_changed')
        after=before+delta
        if after < -1e-10:
            raise ValueError('coupled_negative_exchange_amount')
        return [{**part,'amount':max(0.,after)}],[{
            'combined_application_status':'applied_as_coupled_energy_balance',
            'combined_before_amount':before,'combined_after_amount':max(0.,after),
            'signed_amount_change':delta}]
    except (KeyError,TypeError,ValueError) as exc:
        return parts,[{'combined_application_status':'not_applied','reason':str(exc)}]


def execute_coupled_contract(contract, *, base, mapping, case_model, project, database):
    from .intervals import _recalculate_combined_pathway
    if not str(project).startswith(('hitl_isolated_','TEST_FIXTURE')):
        return {**base,'calculation_status':'not_computed','not_computed_reason':'coupled_energy_requires_isolated_project'}
    if mapping.get('status')!='mapped':
        return {**base,'calculation_status':'not_computed','not_computed_reason':mapping.get('reason') or 'coupled_supply_not_revalidated'}
    levels=[]
    for level in LEVELS:
        balance=contract['parameters']['energy_balance_levels'][level]
        item={**base,'coupled_exchange_deltas':balance['coupled_exchange_deltas'],
              'energy_balance':balance,'selected_parameter_multiplier':None}
        result=_recalculate_combined_pathway(interval=level, selected=[item],case_model=case_model,
            mapping_by_sid={},baseline_total=case_model['baseline_total_impact'],
            baseline_record_impacts={r['record_id']:float(r.get('impact') or 0) for r in case_model['records']},
            project=project,database=database)
        if result.get('calculation_status')!='computed':
            return {**base,'calculation_status':'not_computed','not_computed_reason':result.get('reason') or 'coupled_lcia_failed','levels':levels}
        levels.append({**result,'label':level,'parameter_value':balance['parameters']['energy_replacement_share'],
            'parameter_multiplier':None,'energy_balance':balance,
            'coupled_exchange_deltas':balance['coupled_exchange_deltas']})
    central=next(r for r in levels if r['interval']=='central')
    return {**base,'calculation_status':'computed',
        'calculation_basis':'coupled_heat_balance_existing_foreground_brightway_lcia',
        'levels':levels,'selected_level':'central',
        **{k:central[k] for k in ('impact_reduction','impact_reduction_percent','optimized_total_impact')},
        'scientific_approval':'NOT_CREATED_BY_EXECUTION'}

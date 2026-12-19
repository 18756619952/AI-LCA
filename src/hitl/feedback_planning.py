from __future__ import annotations

"""Opt-in bounded feedback planning; historical optimization defaults are unchanged.

Expert intake is immutable. All system completions have an origin ledger.
Engine contract/mapping/methodology errors are returned to the ORIGINAL LLM
parameterizer. Only deterministic fundamental errors prevent exploratory math.
"""

from copy import deepcopy
from dataclasses import fields
import math
import os
from pathlib import Path
import re
from typing import Any

from .io import read_json, write_csv, write_json
from .schema import canonical_hash, utc_now
from .strategy_planning import explicit_parameters
from .planned_validation import execution_issues

ORIGINS = {'expert_provided', 'system_retrieved', 'system_derived', 'system_assumption', 'system_source_claim'}
LEVELS = ('conservative', 'central', 'ambitious')




def interpret_request_constraints(*, submission: dict[str, Any], parent_strategy: dict[str, Any] | None,
                                  case_model: dict[str, Any], model: str, output_dir: Path) -> dict[str, Any]:
    """Retain the existing LLM interpretation gate for new, unarchived requests."""
    from .strategy_planning import _call_json
    response = _call_json(task=(
        'Interpret an expert request without inventing expert decisions or evidence. '
        'Extract methodological constraints, not computability. A same-product provider/route change '
        'does not by itself change the functional unit. A change in product function, functional unit, '
        'system boundary or allocation basis requires explicit methodological review. '
        'Ordinary missing sources remain unresolved tasks, not a major boundary change.'),
        payload={'expert_submission_verbatim':submission,'parent_strategy':parent_strategy,
            'case':{k:case_model.get(k) for k in ('case_id','product_name','functional_unit','system_boundary')},
            'required_output':{'constraints':{'major_functional_or_boundary_change':False,
                'requirements':['expert conditions'],'unresolved_tasks':['missing evidence']}}},
        model=model,path=output_dir/'interpretation_response.json')
    constraints = response.get('constraints')
    if not isinstance(constraints,dict) or not isinstance(constraints.get('major_functional_or_boundary_change'),bool):
        return {'major_functional_or_boundary_change':True,'interpretation_failed_requires_review':True}
    # A model cannot clear a human-supplied explicit review flag.
    if submission.get('major_functional_or_boundary_change') or (submission.get('constraints') or {}).get('major_functional_or_boundary_change'):
        constraints['major_functional_or_boundary_change']=True
    return constraints


def usable_read_document(doc: dict[str, Any]) -> bool:
    """A login/challenge response is not a read scientific source."""
    if doc.get('status') != 'READ':
        return False
    body = str(doc.get('text') or ' '.join(str(p.get('text') or '') for p in doc.get('pages') or [])).lower()
    blockers = ('javascript is disabled', 'client challenge', 'please enable javascript',
                'verify you are human', 'checking your browser', 'access denied', 'just a moment...')
    return len(body.strip()) >= 100 and not any(x in body for x in blockers)


def _numeric_values(assumption: dict[str, Any]) -> dict[str, tuple[float, str]]:
    values = assumption.get('parameter_set') or {}
    fallback = assumption.get('values') or []
    out = {}
    for i, level in enumerate(LEVELS):
        v = values.get(level)
        unit = assumption.get('unit') or ''
        if isinstance(v, dict):
            unit = v.get('unit') or unit
            v = v.get('value')
        if v is None and len(fallback) == 3:
            v = fallback[i]
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            out[level] = (float(v), unit)
    return out


def _impact_denominator_matches(value: Any) -> bool:
    text = str(value or '').strip().lower()
    if text.startswith('affected_record_cradle_to_gate_gwp') and not any(x in text for x in ('only heat','furnace-only','process heat')):
        return True
    # Accept equivalent prose; a schema spelling is not a scientific failure.
    if any(x in text for x in ('furnace', 'only heat', 'process heat', '供热', '炉')):
        return False
    return bool(('virgin' in text or 'baseline' in text or '基准' in text or '原生' in text)
        and ('impact per kg' in text or 'gwp per kg' in text or '单位' in text)
        and any(x in text for x in ('monomer','propylene','material','input','单体','丙烯','原料')))


def ledger_issues(scenarios: list[dict[str, Any]], ledger: list[dict[str, Any]],
                  submission: dict[str, Any], retrieved_urls: set[str]) -> list[str]:
    issues = []
    explicit = {r['parameter']: r for r in explicit_parameters(submission)}
    if 'relative_impact_reduction_percent' in explicit and all(s.get('calculation_mode') == 'external_factor' and not any(a.get('name') == 'replacement_ratio' for a in s.get('assumptions') or []) for s in scenarios):
        explicit['external_reduction_percent'] = explicit['relative_impact_reduction_percent']
    entries = {}
    for item in ledger:
        key = (str(item.get('scenario_id')), item.get('parameter'), item.get('interval'))
        if key in entries:
            issues.append('duplicate_completion_ledger:' + str(key))
        entries[key] = item
    for s in scenarios:
        for a in s.get('assumptions') or []:
            name = a.get('name')
            values = _numeric_values(a)
            if not values:
                issues.append('non_numeric_or_missing_parameter:' + str(name))
            if len(values) != 3:
                issues.append('incomplete_three_level_parameter:' + str(name))
            raw = a.get('values') or []
            for i, level in enumerate(LEVELS):
                if level not in values:
                    continue
                value, unit = values[level]
                key = (s['scenario_id'], name, level)
                item = entries.get(key, {})
                if not item:
                    issues.append('missing_completion_ledger:' + str(key))
                    continue
                if not isinstance(item.get('value'), (int, float)) or not math.isclose(value, item['value'], abs_tol=1e-10, rel_tol=1e-10):
                    issues.append('ledger_value_mismatch:' + str(key))
                if item.get('unit') != unit:
                    issues.append('ledger_unit_mismatch:' + str(key))
                if item.get('origin') not in ORIGINS or not item.get('source_reference') or not item.get('rationale') or not item.get('denominator'):
                    issues.append('incomplete_parameter_origin:' + str(key))
                if item.get('verification_status') not in {'not_performed', 'pending'}:
                    issues.append('unearned_ledger_source_verification:' + str(key))
                if item.get('origin') == 'expert_provided':
                    wanted = explicit.get(name, {}).get('values', {}).get(level)
                    if wanted is None or not math.isclose(value, wanted, abs_tol=1e-10, rel_tol=1e-10):
                        issues.append('inferred_parameter_mislabelled_as_expert:' + str(key))
                if item.get('origin') == 'system_retrieved' and not any(url in str(item['source_reference']) for url in retrieved_urls):
                    issues.append('retrieved_origin_without_read_source:' + str(key))
                if 'percent' in str(unit).lower() and not 0 <= value <= 100:
                    issues.append('percent_out_of_range:' + str(key))
                if (unit in {'fraction', 'ratio'} or name == 'replacement_ratio') and not 0 <= value <= 1:
                    issues.append('fraction_out_of_range:' + str(key))
                if len(raw) == 3 and (not isinstance(raw[i], (int, float)) or not math.isclose(value, raw[i], abs_tol=1e-10, rel_tol=1e-10)):
                    issues.append('parameter_values_disagree_with_parameter_set:' + str(key))
                if name in {'relative_impact_reduction_percent', 'external_reduction_percent', 'substitute_intensity_ratio'} and not _impact_denominator_matches(item.get('denominator')):
                    issues.append('impact_factor_denominator_not_affected_record:' + str(key))
    return list(dict.fromkeys(issues))


def _expected_rows(submission: dict[str, Any]) -> set[str]:
    out = set(submission.get('hotspot_record_ids') or [])
    for c in submission.get('revision_changes') or []:
        out.update(re.findall(r'row_\d+(?:_combustion_co2)?', str(c.get('hotspot_record_ids') or '')))
    return out



def explicit_scope_resolution(submission: dict[str, Any], case_model: dict[str, Any]) -> dict[str, Any]:
    """Resolve only a literal revised 'EG only' statement, preserving context IDs.

    An inventory row mentioned for review is not necessarily an active change.
    No LLM-completed field can authorize silently dropping a requested material.
    """
    context = _expected_rows(submission)
    active = set(context)
    quotes = []
    # Only the requested NEW value is authoritative for scope narrowing;
    # old values, inherited examples and citations cannot authorize a change.
    for change in submission.get('revision_changes') or []:
        value=str(change.get('new_value') or '')
        if re.search(r'仅(?:覆盖|替代|作用于|修改)\s*(?:EG\b|乙二醇)',value,re.I):
            matches={r['record_id'] for r in case_model.get('records') or [] if r['record_id'] in context
                and (str(r.get('reference_product') or '').lower()=='ethylene glycol' or '乙二醇' in str(r.get('flow_name') or ''))}
            if len(matches)==1:
                active &= matches
                quotes.append(value)
    return {'context_record_ids':sorted(context),'active_record_ids':sorted(active),
        'unchanged_context_record_ids':sorted(context-active),'literal_expert_new_value_support':quotes,
        'no_new_expert_opinion':True}


def _same_fuel_combustion_pair(a: str, b: str) -> bool:
    return a==b or a.startswith(b+'_combustion') or b.startswith(a+'_combustion')


def assess_plan(*, submission: dict[str, Any], scenarios: list[dict[str, Any]], ledger: list[dict[str, Any]],
                case_model: dict[str, Any], output_dir: Path, project: str, database: str,
                retrieved_urls: set[str], constraints: dict[str, Any] | None = None) -> dict[str, Any]:
    from src.optimization.contracts import build_contracts
    from src.optimization.compliance import build_methodology_compliance
    from src.optimization.mapping import map_contracts
    sid = submission.get('strategy_id') or submission['proposal_id']
    issues = []
    ids = [s.get('scenario_id') for s in scenarios]
    if not ids or len(ids) != len(set(ids)):
        issues.append('missing_or_duplicate_scenario_ids')
    if any(not isinstance(i,str) or not (i == sid or i.startswith(sid + '__')) for i in ids):
        issues.append('scenario_identity_not_parent_or_child')
    scope_resolution=explicit_scope_resolution(submission,case_model)
    expected = set(scope_resolution['active_record_ids'])
    covered = set().union(*(set(s.get('affected_record_ids') or []) for s in scenarios)) if scenarios else set()
    missing={rid for rid in expected if not any(_same_fuel_combustion_pair(rid,c) for c in covered)}
    if missing:
        issues.append('bundle_missing_required_hotspots:' + ','.join(sorted(missing)))
    # Disjoint children prevent applying a single shared burden multiple times.
    counts = [rid for s in scenarios for rid in s.get('affected_record_ids') or []]
    if len(counts) != len(set(counts)):
        issues.append('child_scenarios_overlap_same_record')
    from src.optimization.contracts import _record_is_material_or_chemical
    by_record = {r['record_id']: r for r in case_model.get('records') or []}
    for s in scenarios:
        material_records = [by_record[r] for r in s.get('affected_record_ids') or []
                            if r in by_record and _record_is_material_or_chemical(by_record[r])]
        identities = {str(r.get('reference_product') or r.get('flow_name') or '').lower() for r in material_records}
        if len(identities) > 1 and s.get('calculation_mode') in {'ratio_replacement','database_replacement','external_factor'}:
            issues.append(s['scenario_id'] + ':different_materials_require_disjoint_child_scenarios_and_explicit_per_material_assumptions')
    issues += ledger_issues(scenarios, ledger, submission, retrieved_urls)
    doc = {'case_id': case_model['case_id'], 'scenarios': scenarios}
    write_json(output_dir/'input_scenario_doc.json',doc,overwrite=False)
    contracts = build_contracts(scenario_doc=doc,case_model=case_model,output_dir=output_dir,
                                allow_exploratory_assumptions=True)
    compliance = build_methodology_compliance(case_model=case_model,scenario_doc=doc,contracts_doc=contracts,output_dir=output_dir)
    mapping = map_contracts(contracts_doc=contracts,case_model=case_model,output_dir=output_dir,project=project,database=database)
    for s in scenarios:
        c = next(c for c in contracts['contracts'] if c['scenario_id']==s['scenario_id'])
        m = {'mappings':[m for m in mapping['mappings'] if m['scenario_id']==s['scenario_id']]}
        local = deepcopy(submission)
        # A child must preserve its own explicit values and remain inside the
        # parent scope. Bundle coverage, above, enforces all requested records.
        local['hotspot_record_ids'] = [r for r in s.get('affected_record_ids',[]) if any(_same_fuel_combustion_pair(r,e) for e in expected)] if expected else []
        fidelity_scenario = deepcopy(s)
        if s.get('calculation_mode') == 'external_factor' and not any(a.get('name') == 'replacement_ratio' for a in s.get('assumptions') or []):
            if not any(a.get('name') == 'relative_impact_reduction_percent' for a in s.get('assumptions') or []):
                for a in fidelity_scenario.get('assumptions') or []:
                    if a.get('name') == 'external_reduction_percent':
                        a['name'] = 'relative_impact_reduction_percent'
        issues += execution_issues(submission=local,scenario=fidelity_scenario,contract=c,mapping=m,case_model=case_model,constraints=constraints or {})
        if c.get('computability_status') != 'computable':
            issues.append(s['scenario_id']+':contract:'+str(c.get('not_computable_reason')))
        actual=set(c.get('affected_record_ids') or [])
        if expected and any(not any(_same_fuel_combustion_pair(r,e) for e in expected) for r in actual):
            issues.append(s['scenario_id']+':contract_expands_parent_hotspots')
        comp=next(r for r in compliance['rows'] if r['scenario_id']==s['scenario_id'])
        for name in ('functional_unit_consistency','system_boundary_consistency','allocation_consistency','functional_equivalence'):
            if comp.get(name)=='fail':issues.append(s['scenario_id']+':methodology:'+name)
    # Never turn an ordinary evidence warning into an unrecorded approval.
    report={'hard_issues':list(dict.fromkeys(issues)),
            'evidence_warnings':[{'scenario_id':s['scenario_id'],'gaps':s.get('evidence_gaps') or [],
                'contract_warnings':c.get('parameters',{}).get('hitl_exploratory_policy',{}).get('unresolved_source_warnings',[])}
                for s,c in zip(scenarios,contracts['contracts'])],
            'parameter_ledger':ledger,'scope_resolution':scope_resolution,'approval':'NOT_GRANTED','exploratory':True}
    write_json(output_dir/'assessment.json',report,overwrite=False)
    return {'assessment':report,'contracts':contracts,'mapping':mapping,'compliance':compliance}


def _actionable_repairs(issues: list[str]) -> list[str]:
    repairs = []
    for issue in issues:
        if 'energy_switch_requires_matching_fuel' in issue or 'contract_scope_lost' in issue:
            repairs.append('The engine interpreted an upstream MATERIAL-provider intervention as foreground fuel/electricity. '
                'Repair the returned target_scope to intermediate_material (or a genuinely supported production_route), '
                'target_material to the exact affected material reference_product, intervention_level to material/process, '
                'and affected_record_ids to the expert upstream input ONLY. Do not return energy_system for that material factor. '
                'This applies only to upstream MATERIAL cases. For a fuel-switch intervention whose expert row is a generated combustion contribution, use the same carrier physical fuel row (for example row_006 with row_006_combustion_co2), target_material equal to that fuel reference product, target_scope=energy_system and fuel_switch mode. Never replace the CO2 emission flow as though it were fuel. Include any net-provider factor interpretation as an explicit system assumption.')
        if 'denominator' in issue:
            repairs.append('Explicitly declare the parameter denominator: impact factors are net cradle-to-gate GWP of the affected input, '
                'not a furnace-only, plant-wide PET, or foreground energy percentage. Use denominator=affected_record_cradle_to_gate_gwp '
                'when that is the actual assumed basis; describe any additional interpretation as a system assumption, not expert-confirmed evidence.')
        if 'explicit_expert_parameter_changed' in issue or 'inferred_parameter_mislabelled_as_expert' in issue:
            repairs.append('The conservative/central/ambitious numbers in expert_submission_verbatim are FIXED POINTS, not bounds you may narrow. '
                'Copy the exact named expert values into assumptions.values and parameter_set. Keep conflicting literature in evidence_gaps. '
                'Do not replace expert values with a more plausible range; you may add a separate system assumption about applicability.')
        if 'material_conflict' in issue:
            repairs.append('target_material must be the exact reference_product token from the affected baseline row, e.g. propylene, '
                'NOT a sentence such as propylene (reference product: propylene), not process heat supply. Keep mechanism in mechanism/description. '
                'For upstream provider factors, use production_route with intervention_level=material and exact target material.')
        if 'different_materials' in issue:
            repairs.append('Split the request into one child per material, e.g. parent_id__eg and parent_id__pta. '
                'Use exact material target names and disjoint record IDs, preserve all explicit parameter ranges in each applicable child. '
                'If the same expert factor is applied to both materials, record that applicability as a SYSTEM assumption '
                'and document allocation of joint recovery burdens once. Return completion_ledger for each child.')
    if any('completion_ledger' in issue or 'denominator' in issue or 'inferred_parameter' in issue or 'retrieved_origin' in issue for issue in issues):
        repairs.append('Every assumed/derived parameter from the parent or a prior system run is SYSTEM, not expert_provided. Use exact denominator enum affected_record_cradle_to_gate_gwp for net impact factors; quantity shares use affected_record_quantity. If a URL was not actually read, use system_source_claim or system_assumption, not system_retrieved.')
    return list(dict.fromkeys(repairs))


def _engine_context(case_model: dict[str, Any], submission: dict[str, Any], parent: dict[str, Any] | None,
                    examples: list[dict[str, Any]], previous: dict[str, Any], round_index: int) -> dict[str, Any]:
    return {
        'round':round_index,'expert_submission_verbatim':submission,'parent_strategy':parent,
        'similar_historical_examples_are_unverified_not_answers':examples,
        'previous_engine_feedback':previous,
        'required_repairs':_actionable_repairs(previous.get('hard_issues') or []),
        'execution_contract':{
            'allowed_modes':{
                'external_factor':'external_reduction_percent [0,100] directly reduces affected-record GWP; OR replacement_ratio [0,1] plus relative_impact_reduction_percent/substitute_intensity_ratio',
                'ratio_replacement':'replacement_ratio [0,1] PLUS substitute intensity/reduction, unless an actual supported database mechanism is available',
                'database_replacement':'real compatible provider candidate; do not promise candidate existence',
                'amount_scaling':'foreground quantity reductions ONLY, not internal supplier process energy'},
            'coupled_heat_pump_contract':{
                'mode':'coupled_energy_balance',
                'scope':'foreground_exchange; expected_boundary_change=none; same useful heat and product',
                'parameter_set':{'coupled_energy_balance':{'fuel_record_id':'actual gas row',
                    'electricity_record_id':'actual electricity row','combustion_record_ids':['all paired baseline combustion rows']}},
                'required_assumptions_and_units':{'energy_replacement_share':'fraction of target-stage gas heat demand',
                    'stage_gas_share':'fraction of baseline gas allocated to target stage',
                    'gas_lhv_kwh_per_m3':'kWh/m3','boiler_efficiency':'fraction','heat_pump_cop':'dimensionless'},
                'rule':'All five parameters need numeric values and a source/origin at every level. Preserve expert percentages with explicit percent-to-fraction normalization. Do not claim unmeasured stage allocation or COP is expert-provided. Include gas, electricity and linked combustion in affected_record_ids. Retain temperature, waste-heat availability and capital-equipment limitations.'},
            'allowed_target_scopes':['foreground_exchange','intermediate_material','production_route','product_composition','energy_system','external_literature_factor'],
            'upstream_material_rule':'Use precise target_material matching the input name and target_scope=intermediate_material or production_route; never product=polymer when the intended affected input is propylene. Upstream heat/electricity are inside that provider, not foreground fuel/electricity rows.',
            'scope_pollution_rule':'Scenario description/mechanism/source_requirements must describe ONLY its material intervention. Do not paste this prompt, full case inventory or other unrelated strategies into them.',
            'split_rule':'Different input materials require disjoint child scenarios and per-material factors. Use a separate family/route cluster per material to avoid false mutual exclusion; document shared recovery burdens once, and any assumed allocation.',
            'source_rule':'Use expert-provided values exactly. Fill missing parameters using read sources, transparent derivations, or explicit SYSTEM assumptions. Parameter source_claim must be an honest origin reference, not a fabricated DOI. Unverified model claims are system_source_claim, not system_retrieved.',
            'denominator_rule':'Impact reduction/intensity ratio must refer to affected-record cradle-to-gate GWP. A furnace-only percent cannot be asserted as full-provider GWP reduction without a conversion. If the expert permits assumptions, a hypothesized NET provider reduction may be explicitly modelled as assumption and not as measured/verified furnace performance.',
            'output_rule':'Return complete existing OptimizationScenario objects AND completion_ledger per numeric parameter per interval. Reuse unchanged expert values even when adding system assumptions. Keep all scenario_id equal to parent ID or parent_id__suffix.',
        },
        'user_authorized_policy':{'llm_may_fill_missing':True,'exploratory_assumptions_allowed':True,
            'unverified_sources_are_warnings':True,'fundamental_material_unit_scope_balance_errors_must_be_fixed':True,
            'no_expert_approval_generated':True},
    }


def replan_with_feedback(*, submission: dict[str, Any], case_model: dict[str, Any],
                         output_dir: Path, model: str, project: str, database: str,
                         parent_strategy: dict[str, Any] | None = None,
                         archived_plan: Path | None = None, examples: list[dict[str, Any]] | None = None,
                         max_rounds: int = 3, enable_search: bool = True,
                         source_context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return after first executable plan or bounded exhaustion, never optimize results by retries."""
    from src.optimization.schema import OptimizationScenario
    from src.optimization.scenario_planner import (_run_strategy_parameterization_batch,
        _parameter_requirements_for_strategy,_review_from_strategy,_database_presearch_for_requirement)
    from src.optimization.executors import run_executors
    from .revision_retrieval import retrieve_revision_context
    from .strategy_planning import read_search_documents
    if not 1 <= max_rounds <= 3:raise ValueError('max_rounds must be between one and three')
    if output_dir.exists():raise FileExistsError('append-only output required')
    if submission.get('final_decision') not in (None,'REVISE'):raise ValueError('only REVISE or supplements may be replanned')
    if submission['case_id'] != case_model['case_id']:raise ValueError('case identity mismatch')
    output_dir.mkdir(parents=True)
    original_hash=canonical_hash(submission)
    sid=submission.get('strategy_id') or submission['proposal_id']
    write_json(output_dir/'source_submission.json',submission,overwrite=False)
    write_json(output_dir/'case_model.json',case_model,overwrite=False)
    known={f.name for f in fields(OptimizationScenario)}
    previous={}; scenario_seed=None; constraints={}
    if archived_plan:
        raw=read_json(archived_plan/'raw_parameterized_scenarios.json')
        scenario_seed=next((s for s in raw if str(s.get('scenario_id','')).casefold()==sid.casefold()),None)
        interpreted=read_json(archived_plan/'interpretation_response.json')
        constraints=interpreted.get('constraints') or {}
        if scenario_seed:
            scenario_seed=deepcopy(scenario_seed);scenario_seed['scenario_id']=sid
            assessed=assess_plan(submission=submission,scenarios=[scenario_seed],ledger=[],case_model=case_model,
                output_dir=output_dir/'round_00_archived_assessment',project=project,database=database,
                retrieved_urls=set(),constraints=constraints)
            previous=assessed['assessment']
    if not archived_plan:
        constraints=interpret_request_constraints(submission=submission,parent_strategy=parent_strategy,
            case_model=case_model,model=model,output_dir=output_dir)
    if submission.get('major_functional_or_boundary_change') or (submission.get('constraints') or {}).get('major_functional_or_boundary_change'):
        constraints['major_functional_or_boundary_change']=True
    if scenario_seed is None:
        scenario_seed=deepcopy(parent_strategy) if parent_strategy else {
            'scenario_id':sid,'name':submission.get('strategy_description') or sid,
            'description':submission.get('strategy_description') or submission.get('final_reason') or sid,
            'mechanism':submission.get('mechanism') or submission.get('final_reason') or sid,
            'affected_record_ids':list(_expected_rows(submission)),'intervention_level':'material',
            'target_scope':'intermediate_material','target_material':'',
            'calculation_mode':'not_computable','evidence_level':'assumption_only','result_layer':'exploratory',
            'boundary_risk':'medium','assumptions':[],'database_search_terms':[]}
    # Retrieval may use archived sources as context, but new read-source labels
    # can only refer to an actual successfully read document in this run.
    retrieval_seed=OptimizationScenario(**{k:v for k,v in scenario_seed.items() if k in known}).to_dict()
    retrieval_seed['description']=str(submission.get('strategy_description') or submission.get('final_reason') or sid)
    retrieval_seed['affected_record_ids']=list(_expected_rows(submission))
    # Do not seed the LLM with obsolete role/scope assignments and huge
    # embedded prompts from the rejected plan. Preserve it separately, above.
    retrieval_seed['description']=str(submission.get('strategy_description') or submission.get('final_reason') or sid)
    retrieval_seed['mechanism']=str(submission.get('mechanism') or retrieval_seed['description'])
    retrieval_seed['assumptions']=[]
    retrieval_seed['parameter_set']={}
    retrieval_seed['evidence_packets']=[]
    retrieval_seed['evidence_gaps']=[]
    retrieval_seed['source_requirements']=[]
    retrieval_seed['parameter_basis']='Expert intent and new requested values are in hitl_feedback_context; archived plans are failed attempts, not constraints.'
    scope_resolution=explicit_scope_resolution(submission,case_model)
    active_rows=set(scope_resolution['active_record_ids'])
    expected_records = [r for r in case_model.get('records') or [] if r['record_id'] in active_rows]
    retrieval_seed['affected_record_ids']=sorted(active_rows)
    if len(expected_records) == 1:
        retrieval_seed['target_scope'] = 'production_route'
        retrieval_seed['target_material'] = str(expected_records[0].get('reference_product') or expected_records[0].get('flow_name'))
        retrieval_seed['intervention_level'] = 'material'
        retrieval_seed['database_search_terms'] = [retrieval_seed['target_material']]
    elif expected_records:
        retrieval_seed['target_scope'] = 'foreground_exchange'
        retrieval_seed['target_material'] = ' / '.join(str(r.get('reference_product') or r.get('flow_name')) for r in expected_records)
        retrieval_seed['database_search_terms'] = [str(r.get('reference_product') or r.get('flow_name')) for r in expected_records]
    # A generated combustion contribution points to its physical fuel row;
    # CO2 is not a material to replace and is not a foreground fuel quantity.
    fuel_roots={rid.split('_combustion')[0] for rid in active_rows if '_combustion' in rid}
    fuel_records=[r for r in case_model.get('records') or [] if r['record_id'] in fuel_roots]
    if fuel_records:
        expected_records=fuel_records
        retrieval_seed['affected_record_ids']=sorted(active_rows | {r['record_id'] for r in fuel_records})
        retrieval_seed['target_scope']='energy_system'
        retrieval_seed['target_material']=str(fuel_records[0].get('reference_product') or fuel_records[0].get('flow_name'))
        retrieval_seed['intervention_level']='energy'
        retrieval_seed['database_search_terms']=[retrieval_seed['target_material'],'biomethane','hydrogen']
    context={};read_urls=set()
    if enable_search:
        context=retrieve_revision_context(review=submission,parent_strategy=retrieval_seed,case_model=case_model,
                                         model=model,project=project,database=database)
        write_json(output_dir/'retrieval_context.json',context,overwrite=False)
        docs=read_search_documents(context,output_dir/'read_sources')
        read_urls={d['url'] for d in docs if usable_read_document(d)}
        context = {'status': context.get('status'), 'content': str(context.get('content') or '')[:10000],
            'search_results': (context.get('search_info') or {}).get('search_results') or [],
            'read_documents': [{k:v for k,v in d.items() if k not in {'text','pages'}} |
                {'usable_scientific_text':usable_read_document(d),
                 'excerpt':str(d.get('text') or d.get('pages') or '')[:9000]} for d in docs]}

    current=[];ledger=[];assessed=None;results={'results':[]};history=[]
    for index in range(1,max_rounds+1):
        rd=output_dir/f'round_{index:02d}'
        rd.mkdir()
        feedback=_engine_context(case_model,submission,parent_strategy,examples or [],previous,index)
        feedback['scope_resolution_from_literal_expert_revision']=scope_resolution
        feedback['physical_fuel_rows_for_generated_combustion_ids']=[{k:r.get(k) for k in ('record_id','flow_name','reference_product','amount','unit')} for r in fuel_records]
        feedback['retrieved_evidence']=context
        feedback['previous_source_context_unverified']=deepcopy(source_context or {})
        feedback['explicit_expert_parameters_are_fixed_points_not_bounds'] = explicit_parameters(submission)
        feedback['exact_material_fields_from_baseline'] = [{'record_id':r['record_id'], 'target_material':r.get('reference_product') or r.get('flow_name')} for r in expected_records]
        # Historical examples illustrate syntax, not expert answers; avoid
        # drowning current constraints in their full unverified citations.
        feedback['similar_historical_examples_are_unverified_not_answers'] = [{
            **{k:v for k,v in e.items() if k != 'assumptions'},
            'assumptions':[{k:a.get(k) for k in ('name','values','unit')} for a in e.get('assumptions') or []]
        } for e in (examples or [])][:2]
        template=deepcopy(retrieval_seed)
        template['calculation_mode']='not_computable'
        template['not_computable_reason']='requires_feedback_replanning'
        requirement=_parameter_requirements_for_strategy(case_model=case_model,scenario=OptimizationScenario(**template),
            review=_review_from_strategy(case_model,OptimizationScenario(**template),{}))
        presearch=_database_presearch_for_requirement(requirement,project=project,database=database)
        targets=[{**template,'initial_calculation_mode':'not_computable','parameter_requirements':requirement}]
        write_json(rd/'planning_context.json',feedback,overwrite=False)
        old_trace=os.environ.get('OPTIMIZATION_PLANNER_TRACE_PATH')
        os.environ['OPTIMIZATION_PLANNER_TRACE_PATH']=str(rd/'original_parameterizer_trace.jsonl')
        try:
            models,audit=_run_strategy_parameterization_batch(case_model=case_model,targets=targets,
                presearch_rows=[presearch],model=model,label_prefix=f'hitl.feedback.round_{index}',planning_context=feedback)
        finally:
            if old_trace is None:os.environ.pop('OPTIMIZATION_PLANNER_TRACE_PATH',None)
            else:os.environ['OPTIMIZATION_PLANNER_TRACE_PATH']=old_trace
        current=[m.to_dict() for m in models]
        # The original parser slugs IDs, collapsing double underscores. Map
        # only exact slug equivalents back to stable parent/child identities.
        from src.optimization.scenario_planner import _sid
        slug = _sid(sid)
        def stable_id(raw):
            value = _sid(str(raw or ''))
            if value == slug:
                return sid
            if value.startswith(slug + '_'):
                return sid + '__' + value[len(slug) + 1:]
            return str(raw)
        for s in current:s['scenario_id']=stable_id(s['scenario_id'])
        ledger=deepcopy(audit.get('hitl_completion_ledger') or [])
        for item in ledger:item['scenario_id']=stable_id(item.get('scenario_id'))
        write_json(rd/'original_parameterizer_audit.json',audit,overwrite=False)
        write_json(rd/'planned_scenarios.json',current,overwrite=False)
        write_json(rd/'completion_ledger.json',ledger,overwrite=False)
        assessed=assess_plan(submission=submission,scenarios=current,ledger=ledger,case_model=case_model,
            output_dir=rd/'engine',project=project,database=database,retrieved_urls=read_urls,constraints=constraints)
        previous={**assessed['assessment'],'last_scenarios':current}
        issues=previous['hard_issues']
        if not issues:
            results=run_executors(contracts_doc=assessed['contracts'],mapping_doc=assessed['mapping'],
                case_model=case_model,output_dir=rd/'engine',project=project,database=database)
            issues=[r['scenario_id']+':executor:'+str(r.get('not_computed_reason')) for r in results['results'] if r.get('calculation_status')!='computed']
            previous['hard_issues']=issues
        write_json(rd/'feedback_to_next_round.json',previous,overwrite=False)
        history.append({'round':index,'hard_issues':issues,'scenario_ids':[s['scenario_id'] for s in current],
                        'original_parameterizer_called':True,'at':utc_now()})
        write_json(output_dir/'execution_status.json',{'status':'EXECUTABLE' if not issues else 'REPLANNING',
            'completed_rounds':index,'max_rounds':max_rounds,'hard_issues':issues,'updated_at':utc_now()})
        if not issues:break
    if canonical_hash(submission)!=original_hash:raise AssertionError('expert intake modified')
    success=bool(current and not previous['hard_issues'] and all(r['calculation_status']=='computed' for r in results['results']))
    status={'strategy_id':sid,'expert_id':submission['expert_id'],'case_id':submission['case_id'],
        'status':'COMPUTED_EXPLORATORY_PENDING_CONFIRMATION' if success else 'BLOCKED_AFTER_BOUNDED_REPLANNING',
        'computed':success,'rounds':history,'final_hard_issues':previous['hard_issues'],
        'source_submission_hash':original_hash,'expert_confirmation':'PENDING','scientific_approval':'NOT_GRANTED',
        'output_directory':str(output_dir),'finished_at':utc_now()}
    write_json(output_dir/'final_scenarios.json',current,overwrite=False)
    write_json(output_dir/'final_completion_ledger.json',ledger,overwrite=False)
    write_json(output_dir/'final_results.json',results,overwrite=False)
    write_json(output_dir/'final_contracts.json',assessed['contracts'] if assessed else {},overwrite=False)
    write_json(output_dir/'final_mapping.json',assessed['mapping'] if assessed else {},overwrite=False)
    write_json(output_dir/'final_compliance.json',assessed['compliance'] if assessed else {},overwrite=False)
    write_json(output_dir/'final_status.json',status,overwrite=False)
    return status

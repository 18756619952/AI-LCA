from __future__ import annotations

"""Append-only validation of archived plans after intake/gate corrections.

No new expert decision or LLM parameter is supplied here. The original
parameterizer output is reused, and only an explicit reporting-only request
restores the frozen physical parent. Engine outputs remain fully separate.
"""

from copy import deepcopy
from pathlib import Path
from typing import Any

from .io import read_json, write_csv, write_json
from .schema import canonical_hash, sha256_file, utc_now
from .strategy_planning import fidelity_issues, reporting_only_selection


def execution_issues(*, submission: dict[str, Any], scenario: dict[str, Any],
                     contract: dict[str, Any], mapping: dict[str, Any], case_model: dict[str, Any],
                     constraints: dict[str, Any]) -> list[str]:
    issues = fidelity_issues(submission, scenario, case_model, constraints, mapping=mapping)
    expected = set(submission.get('hotspot_record_ids') or [])
    import re
    for change in submission.get('revision_changes') or []:
        expected.update(re.findall(r'row_\d+(?:_combustion_co2)?', str(change.get('hotspot_record_ids') or '')))
    actual = set(contract.get('affected_record_ids') or [])
    # A foreground-input intervention is not a whole-product factor just
    # because the LLM labels it production_route or sets target=polymer.
    paired_fuel = contract.get('calculation_mode') == 'fuel_switch' and any(
        a.startswith(e+'_combustion') or e.startswith(a+'_combustion') for a in actual for e in expected)
    if expected and (not actual or (not expected.intersection(actual) and not paired_fuel)):
        issues.append('contract_scope_lost_explicit_expert_hotspot')
    if actual - expected and expected:
        known = {r['record_id'] for r in case_model.get('records') or []}
        # The existing engine can correctly pair combustion emissions with
        # the expert-named fuel row; this is not an unrelated scope expansion.
        unpaired = {r for r in actual - expected if not any(
            r.startswith(e + '_combustion') or e.startswith(r + '_combustion') for e in expected)}
        if unpaired.intersection(known):
            issues.append('contract_expands_expert_scope_to_unrequested_records')
    mapping_request = any(str(c.get('change_type') or '') == '映射修改' for c in submission.get('revision_changes') or [])
    if mapping_request:
        accepted = [c for m in mapping.get('mappings') or [] for c in m.get('accepted_candidates') or []]
        if not accepted:
            issues.append('explicit_mapping_revision_has_no_accepted_database_candidate')
        if contract.get('calculation_mode') not in {'database_replacement', 'ratio_replacement'}:
            issues.append('explicit_database_mapping_request_changed_to_factor_or_other_mechanism')
    return list(dict.fromkeys(issues))


def validate_archived_branch(branch: Path, *, output_dir: Path, project: str, database: str, model: str | None = None,
                             fidelity_audit_root: Path | None = None) -> dict[str, Any]:
    from src.optimization.contracts import build_contracts
    from src.optimization.compliance import build_methodology_compliance
    from src.optimization.mapping import map_contracts
    from src.optimization.executors import run_executors
    from src.optimization.relationships import build_strategy_relationships
    from .directed_combinations import build_expert_directed_combinations
    if output_dir.exists():
        raise ValueError('new validation directory required')
    output_dir.mkdir(parents=True)
    case = read_json(branch / 'case_model_snapshot.json')
    snapshot = read_json(branch / 'system_strategy_snapshot.json')
    parent_by_id = {s['scenario_id']: s for s in snapshot['scenarios']}
    reviews = [read_json(p) for p in (branch / 'source_submissions').glob('*.json')]
    expert = reviews[0]['expert_id']
    planned = []
    sources = {}
    controls = {}
    selection_by_id = {}
    for plan in sorted((branch / 'planning').iterdir()):
        source = read_json(plan / 'source_submission.json')
        sid = source.get('strategy_id') or source['proposal_id']
        candidates = read_json(plan / 'raw_parameterized_scenarios.json')
        matches = [r for r in candidates if str(r.get('scenario_id') or '').casefold() == sid.casefold()]
        candidate = deepcopy(matches[-1] if matches else read_json(plan / 'draft_strategy.json'))
        candidate['scenario_id'] = sid
        interpreted = read_json(plan / 'interpretation_response.json')
        constraints = interpreted.get('constraints') if isinstance(interpreted.get('constraints'), dict) else {}
        selection = reporting_only_selection(source)
        if model:
            from .strategy_planning import audit_plan_fidelity
            check = audit_plan_fidelity(submission=source, parent=parent_by_id.get(sid), candidate=candidate,
                model=model, path=output_dir / 'fidelity_audits' / sid / 'fidelity_response.json')
        elif fidelity_audit_root and (fidelity_audit_root / sid / 'fidelity_response.json').exists():
            check = read_json(fidelity_audit_root / sid / 'fidelity_response.json')
        else:
            check = read_json(plan / 'fidelity_response.json')
        issues = fidelity_issues(source, candidate, case, constraints)
        advisory = check.get('hard_contradictions') or check.get('violations') or []
        resolution = 'REVALIDATE_ORIGINAL_PARAMETERIZER_OUTPUT_WITH_CORRECTED_GATES'
        if selection:
            candidate = deepcopy(parent_by_id[sid])
            issues = []
            resolution = 'DISPLAY_ONLY_RESTORE_UNMODIFIED_PARENT_PHYSICAL_MODEL'
        else:
            selection = constraints.get('reporting_primary_level')
        if selection in {'conservative', 'central', 'ambitious'}:
            selection_by_id[sid] = selection
        candidate.update({'hitl_expert_id': expert, 'hitl_source_submission_hash': canonical_hash(source),
                          'hitl_final_approval': 'NOT_GRANTED_BY_SYSTEM'})
        planned.append(candidate)
        sources[sid] = source
        controls[sid] = {'constraints': constraints, 'issues': list(dict.fromkeys(issues)), 'resolution': resolution,
                         'llm_fidelity_advisory': advisory,
                         'unresolved_evidence': check.get('unresolved_evidence') or [],
                         'planner_input_sha256': sha256_file(plan / 'draft_strategy.json'),
                         'planner_output_sha256': sha256_file(plan / 'raw_parameterized_scenarios.json')}
    doc = {'case_id': case['case_id'], 'scenarios': planned, 'scenario_count': len(planned)}
    write_json(output_dir / 'input_scenario_doc.json', doc, overwrite=False)
    write_json(output_dir / 'input_case_model.json', case, overwrite=False)
    contracts = build_contracts(scenario_doc=doc, case_model=case, output_dir=output_dir)
    compliance = build_methodology_compliance(case_model=case, scenario_doc=doc, contracts_doc=contracts, output_dir=output_dir)
    mapping = map_contracts(contracts_doc=contracts, case_model=case, output_dir=output_dir, project=project, database=database)
    gated = deepcopy(contracts)
    for s in planned:
        sid = s['scenario_id']
        c = next(c for c in gated['contracts'] if c['scenario_id'] == sid)
        m = {'mappings': [m for m in mapping.get('mappings') or [] if m['scenario_id'] == sid]}
        issues = controls[sid]['issues'] + execution_issues(submission=sources[sid], scenario=s, contract=c,
                    mapping=m, case_model=case, constraints=controls[sid]['constraints'])
        if c.get('computability_status') != 'computable':
            issues.append('contract:' + str(c.get('not_computable_reason') or 'not_computable'))
        comp = next((r for r in compliance.get('rows') or [] if r['scenario_id'] == sid), {})
        for name in ('functional_unit_consistency', 'system_boundary_consistency', 'allocation_consistency', 'functional_equivalence'):
            if comp.get(name) == 'fail':
                issues.append('methodology:' + name)
        controls[sid]['issues'] = list(dict.fromkeys(issues))
        if issues:
            c.update({'computability_status': 'not_computable', 'not_computable_reason': '; '.join(controls[sid]['issues'])})
    write_json(output_dir / 'gated_executor_contracts.json', gated, overwrite=False)
    write_json(output_dir / 'validation_controls.json', controls, overwrite=False)
    results = run_executors(contracts_doc=gated, mapping_doc=mapping, case_model=case, output_dir=output_dir,
                            project=project, database=database)
    rows = []
    for r in results['results']:
        sid = r['scenario_id']
        selection = selection_by_id.get(sid)
        displayed = next((l for l in r.get('levels') or [] if l.get('interval') == selection), None)
        old = next((r for r in snapshot['results'] if r['scenario_id'] == sid), {})
        rows.append({'expert_id': expert, 'case_id': case['case_id'], 'strategy_id': sid,
                     'entry_type': 'REVISE' if sources[sid].get('review_id') else 'SUPPLEMENT',
                     'planner_called': True, 'calculation_status': r['calculation_status'],
                     'calculation_mode': r.get('calculation_mode'), 'calculation_basis': r.get('calculation_basis'),
                     'before_percent': old.get('impact_reduction_percent'),
                     'engine_selected_percent': r.get('impact_reduction_percent'),
                     'reporting_selected_interval': selection,
                     'reporting_selected_percent': displayed.get('impact_reduction_percent') if displayed else None,
                     'not_computed_reason': r.get('not_computed_reason'), 'validation_issues': controls[sid]['issues'],
                     'llm_fidelity_advisory': controls[sid]['llm_fidelity_advisory'],
                     'unresolved_evidence': controls[sid]['unresolved_evidence'],
                     'resolution': controls[sid]['resolution'],
                     'new_physical_parameterization': controls[sid]['resolution'] != 'DISPLAY_ONLY_RESTORE_UNMODIFIED_PARENT_PHYSICAL_MODEL',
                     'expert_confirmation': 'PENDING', 'scientific_headline_eligible': False,
                     'source_workbook_sha256': sources[sid].get('source_sha256'),
                     'full_results_path': str(output_dir / '05_lcia/computed_results.json')})
    write_json(output_dir / 'strategy_results.json', rows, overwrite=False)
    write_csv(output_dir / 'strategy_results.csv', rows)
    accept = {r['strategy_id'] for r in reviews if r['final_decision'] == 'ACCEPT'}
    rejected = {r['strategy_id'] for r in reviews if r['final_decision'] in {'REJECT', 'INSUFFICIENT_EVIDENCE'}}
    accepted_scenarios = [deepcopy(s) for s in snapshot['scenarios'] if s['scenario_id'] in accept]
    accepted_results = [deepcopy(r) for r in snapshot['results'] if r['scenario_id'] in accept]
    accepted_comp = [deepcopy(r) for r in snapshot['compliance'] if r['scenario_id'] in accept]
    diagnostic = {'case_id': case['case_id'], 'scenarios': accepted_scenarios + planned}
    combined_results = {'case_id': case['case_id'], 'baseline_total_impact': case['baseline_total_impact'],
                        'impact_method': case['impact_method'], 'results': accepted_results + results['results']}
    combined_comp = {'rows': accepted_comp + compliance.get('rows', [])}
    if rejected.intersection(s['scenario_id'] for s in diagnostic['scenarios']):
        raise AssertionError('excluded strategy leaked into diagnostic portfolio')
    combo = output_dir / 'diagnostic_combinations'
    write_json(combo / 'input_scenarios.json', diagnostic, overwrite=False)
    write_json(combo / 'input_results.json', combined_results, overwrite=False)
    directed_decisions=[]
    present={s['scenario_id'] for s in diagnostic['scenarios']}
    for review in reviews:
        row={**deepcopy(review),'decision':review['final_decision']}
        if row['decision']=='REVISE':
            row['child_ids']=[row['strategy_id']] if row['strategy_id'] in present else []
        directed_decisions.append(row)
    for sid, source in sources.items():
        if not source.get('review_id'):
            directed_decisions.append({'strategy_id':sid,'expert_id':expert,'decision':'SUPPLEMENT',
                'child_ids':[sid] if sid in present else []})
    build_expert_directed_combinations(case_model=case,scenario_doc=diagnostic,results_doc=combined_results,
        compliance_doc=combined_comp,decisions=directed_decisions,expert_id=expert,
        output_dir=combo,project=project,database=database)
    write_json(combo / 'approval_notice.json', {'status': 'DIAGNOSTIC_ONLY_NOT_EXPERT_APPROVED',
               'excluded_strategy_ids': sorted(rejected), 'actual_present_ids': [s['scenario_id'] for s in diagnostic['scenarios']],
               'selection_policy':'EXPERT_DECISIONS_NOT_MAXIMUM_REDUCTION',
               'relationship_and_interval_engines_rerun': True, 'no_cross_expert_merge': True}, overwrite=False)
    summary = {'status': 'VALIDATED_WITH_LIMITATIONS', 'expert_id': expert, 'case_id': case['case_id'],
               'planned_count': len(rows), 'computed_count': sum(r['calculation_status'] == 'computed' for r in rows),
               'excluded_strategy_ids': sorted(rejected), 'new_expert_approvals_created': 0,
               'no_new_llm_parameters': True, 'source_execution': str(branch), 'output_dir': str(output_dir),
               'finished_at': utc_now()}
    write_json(output_dir / 'validation_status.json', summary, overwrite=False)
    return summary

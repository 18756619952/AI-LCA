from __future__ import annotations

"""Independent expert branches using bounded planning and original LCA engines."""

from copy import deepcopy
from pathlib import Path
from typing import Any

from .io import read_json,write_json,write_csv
from .schema import canonical_hash,utc_now
from .feedback_planning import replan_with_feedback


def _recalculate_accepted(*, case: dict[str, Any], scenarios: list[dict[str, Any]],
                          output_dir: Path, project: str, database: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Re-run unchanged ACCEPT strategies through the ordinary deterministic engines."""
    from src.optimization.contracts import build_contracts
    from src.optimization.compliance import build_methodology_compliance
    from src.optimization.mapping import map_contracts
    from src.optimization.executors import run_executors

    scenario_doc = {"case_id": case["case_id"], "scenarios": scenarios}
    contracts = build_contracts(scenario_doc=scenario_doc, case_model=case,
                                output_dir=output_dir / "01_contracts", allow_exploratory_assumptions=True)
    compliance = build_methodology_compliance(case_model=case, scenario_doc=scenario_doc,
                                               contracts_doc=contracts, output_dir=output_dir / "02_compliance")
    mapping = map_contracts(contracts_doc=contracts, case_model=case,
                            output_dir=output_dir / "03_mapping", project=project, database=database)
    results = run_executors(contracts_doc=contracts, mapping_doc=mapping, case_model=case,
                            output_dir=output_dir / "04_results", project=project, database=database)
    doc = {"status": "RECALCULATED_ACCEPTED_STRATEGIES", "case_id": case["case_id"],
           "strategy_ids": [s["scenario_id"] for s in scenarios], "llm_calls": 0,
           "original_accept_decisions_unchanged": True}
    write_json(output_dir / "recalculation_audit.json", doc, overwrite=False)
    return results["results"], compliance["rows"], doc


def recalculate_explicit_bundle(*, case_model: dict[str, Any], scenarios: list[dict[str, Any]],
                                results_doc: dict[str, Any], compliance_doc: dict[str, Any],
                                mapping_doc: dict[str, Any], output_dir: Path,
                                project: str, database: str) -> dict[str, Any]:
    """Compute a requested joint intervention; never hand-add reduction percentages.

    The original interval engine normally selects eligible headline strategies.
    Here the requested children are fixed together, and its SAME application /
    rebuilt-foreground calculation is used for a labelled exploratory bundle.
    """
    from src.optimization.relationships import build_strategy_relationships
    from src.optimization.intervals import _item,_recalculate_combined_pathway
    if not project.startswith(('hitl_isolated_','TEST_FIXTURE')):
        raise ValueError('explicit exploratory bundles require an isolated Brightway project')
    sd={'case_id':case_model['case_id'],'scenarios':scenarios}
    rel=build_strategy_relationships(scenario_doc=sd,compliance_doc=compliance_doc,output_dir=output_dir)
    ss={s['scenario_id']:s for s in scenarios}
    rr={r['scenario_id']:r for r in results_doc['results']}
    cc={c['scenario_id']:c for c in compliance_doc['rows']}
    relations={r['scenario_id']:r for r in rel['rows']}
    mappings={m['scenario_id']:m for m in mapping_doc['mappings']}
    if set(ss)!=set(rr) or any(r.get('calculation_status')!='computed' for r in rr.values()):
        raise ValueError('all requested children need valid individual results')
    occupied=set()
    for s in scenarios:
        rows=set(s.get('affected_record_ids') or [])
        if occupied.intersection(rows):raise ValueError('explicit bundle children overlap')
        occupied.update(rows)
    levels=[]
    for level in ('conservative','central','ambitious'):
        selected=[_item(sid,ss,rr,cc,relations,interval=level) for sid in ss]
        r=_recalculate_combined_pathway(interval=level,selected=selected,case_model=case_model,
            mapping_by_sid=mappings,baseline_total=case_model['baseline_total_impact'],
            baseline_record_impacts={r['record_id']:float(r.get('impact') or 0) for r in case_model['records']},
            project=project,database=database)
        levels.append({**r,'interval':level,'approval_status':'EXPLORATORY_PENDING_EXPERT_CONFIRMATION',
            'explicit_requested_child_ids':list(ss),'not_a_selected_headline_portfolio':True})
    doc={'case_id':case_model['case_id'],'status':'EXPLORATORY_PENDING_EXPERT_CONFIRMATION',
        'original_interval_application_engine_called':True,'manual_percentage_addition':False,'levels':levels}
    write_json(output_dir/'joint_results.json',doc,overwrite=False)
    return doc


def run_feedback_expert_case(*, intake_dir: Path, output_dir: Path, expert_id: str,case_key: str,
                             model: str, project: str, database: str,max_rounds: int = 3,
                             enable_search: bool = True, source_context_dir: Path | None = None) -> dict[str, Any]:
    from .expert_branches import _new_branch
    from .expert_execution import _archive_context
    from .strategy_planning import reporting_only_selection,reporting_primary_selection
    from .reviews import import_review
    from .isolation import copy_brightway_project
    from src.optimization.relationships import build_strategy_relationships
    from .directed_combinations import build_expert_directed_combinations
    if output_dir.exists():raise FileExistsError('new append-only branch required')
    _new_branch(intake_dir/case_key,output_dir,expert_id)
    project=copy_brightway_project(project,output_dir)
    case=read_json(output_dir/'case_model_snapshot.json')
    snapshot=read_json(output_dir/'system_strategy_snapshot.json')
    parents={s['scenario_id']:s for s in snapshot['scenarios']}
    reviews=[read_json(p) for p in sorted((intake_dir/'normalized_submissions'/case_key).glob('*.json'))]
    reviews=[r for r in reviews if r['expert_id']==expert_id]
    if len(reviews)!=len(parents) or {r['strategy_id'] for r in reviews}!=set(parents):
        raise ValueError('one review per original strategy is required')
    proposals=[p for p in read_json(intake_dir/'additional_expert_proposals.json')
               if p['expert_id']==expert_id and p['case_id']==case['case_id']]
    if len({p['proposal_id'] for p in proposals}) != len(proposals) or set(parents).intersection(p['proposal_id'] for p in proposals):
        raise ValueError('duplicate or colliding proposal IDs')
    accepted=[];excluded=[];requests=[];decisions=[];display_only=[];primary_levels={}
    for review in reviews:
        path=output_dir/'source_submissions'/(review['review_id']+'.json')
        write_json(path,review,overwrite=False);import_review(output_dir,path,actor=expert_id)
        decision=review['final_decision'];sid=review['strategy_id']
        decisions.append({'strategy_id':sid,'review_id':review['review_id'],'expert_id':expert_id,
            'decision':decision,'five_dimensions':deepcopy(review['dimensions']),'source_hash':canonical_hash(review)})
        primary = reporting_primary_selection(review)
        if primary:
            primary_levels[sid] = primary
        if decision=='ACCEPT':accepted.append(sid)
        elif decision in {'REJECT','INSUFFICIENT_EVIDENCE'}:excluded.append(sid)
        elif decision=='REVISE':
            selected=reporting_only_selection(review)
            if selected:display_only.append((sid,selected,review))
            else:requests.append((review,parents[sid]))
        else:raise ValueError('unsupported decision')
    requests += [(p,None) for p in proposals]
    scenarios=[deepcopy(parents[sid]) for sid in accepted]
    if accepted:
        accepted_results, accepted_compliance, accepted_audit = _recalculate_accepted(
            case=case, scenarios=scenarios, output_dir=output_dir/'accepted_recalculation',
            project=project, database=database)
        for result in accepted_results:
            sid = result['scenario_id']
            level = primary_levels.get(sid)
            matches = [x for x in result.get('levels') or [] if x.get('interval') == level]
            if level and len(matches) == 1:
                selected = matches[0]
                result['expert_requested_primary_interval'] = level
                result['expert_requested_primary_result'] = deepcopy(selected)
                result['selected_level'] = selected.get('label')
                for key in ('impact_reduction','impact_reduction_percent','optimized_total_impact'):
                    if key in selected:
                        result[key] = selected[key]
        results=accepted_results
        compliance=accepted_compliance
    else:
        results=[];compliance=[];accepted_audit={'llm_calls':0,'strategy_ids':[]}
    rows=[]
    for sid,level,review in display_only:
        scenarios.append(deepcopy(parents[sid]))
        result=deepcopy(next(r for r in snapshot['results'] if r['scenario_id']==sid))
        result['hitl_reporting_primary_level']=level
        result['hitl_reporting_selected_result']=deepcopy(next(r for r in result['levels'] if r['interval']==level))
        results.append(result)
        compliance.append(deepcopy(next(r for r in snapshot['compliance'] if r['scenario_id']==sid)))
        rows.append({'strategy_id':sid,'expert_id':expert_id,'case_id':case['case_id'],'entry_type':'REVISE',
            'status':'DISPLAY_ONLY_UNCHANGED_PHYSICAL_MODEL','computed':result.get('calculation_status')=='computed',
            'new_physical_calculation':False,'reporting_primary_level':level,'expert_confirmation':'PENDING'})
    examples=[{k:s.get(k) for k in ('scenario_id','name','description','target_scope','target_material',
        'affected_record_ids','calculation_mode','assumptions')} for s in snapshot['scenarios']
        if s.get('calculation_mode') in {'external_factor','ratio_replacement'}][:4]
    for request,parent in requests:
        sid=request.get('strategy_id') or request['proposal_id']
        out=output_dir/'planning'/sid
        status=replan_with_feedback(submission=request,parent_strategy=parent,case_model=case,output_dir=out,
            model=model,project=project,database=database,examples=examples,max_rounds=max_rounds,enable_search=enable_search,
            source_context=_archive_context(source_context_dir,request))
        children=read_json(out/'final_scenarios.json')
        write_json(output_dir/'planned_versions'/sid/'feedback_version.json',{
            'strategy_id':sid,'expert_id':expert_id,'source_submission_hash':canonical_hash(request),
            'parent_hash':canonical_hash(parent) if parent else None,'child_scenarios':children,
            'child_hashes':[canonical_hash(s) for s in children],
            'status':'SYSTEM_PLANNED_PENDING_EXPERT_CONFIRMATION','scientific_approval':'NOT_GRANTED'},overwrite=False)
        child_results=read_json(out/'final_results.json')
        child_comp=read_json(out/'final_compliance.json')
        if status['computed']:
            scenarios+=children;results+=child_results['results'];compliance+=child_comp['rows']
            recalculate_explicit_bundle(case_model=case,scenarios=children,results_doc=child_results,
                compliance_doc=child_comp,mapping_doc=read_json(out/'final_mapping.json'),
                output_dir=out/'requested_bundle',project=project,database=database)
        # A failed version stays in its own audit folder, with no artificial
        # zero-valued result entering the executable branch.
        rows.append({'strategy_id':sid,'expert_id':expert_id,'case_id':case['case_id'],
            'entry_type':'REVISE' if request.get('review_id') else 'SUPPLEMENT',
            'status':status['status'],'computed':status['computed'],
            'child_ids':[s['scenario_id'] for s in children],
            'hard_issues':status['final_hard_issues'],'expert_confirmation':'PENDING'})
        write_json(output_dir/'execution_status.json',{'status':'PROCESSING','processed_requests':len(rows),
            'total_requests':len(requests),'updated_at':utc_now()})
    combo=output_dir/'diagnostic_combinations'
    sd={'case_id':case['case_id'],'scenarios':scenarios}
    rd={'case_id':case['case_id'],'baseline_total_impact':case['baseline_total_impact'],
        'impact_method':case['impact_method'],'results':results}
    cd={'rows':compliance}
    present={s['scenario_id'] for s in scenarios}
    if present.intersection(excluded):raise AssertionError('rejected strategy entered branch')
    write_json(combo/'input_scenarios.json',sd,overwrite=False)
    write_json(combo/'input_results.json',rd,overwrite=False)
    rel=build_strategy_relationships(scenario_doc=sd,compliance_doc=cd,output_dir=combo)
    execution_by_id={row['strategy_id']:row for row in rows}
    directed_decisions=[]
    for decision_row in decisions:
        item=deepcopy(decision_row)
        if item['decision']=='REVISE':
            execution=execution_by_id.get(item['strategy_id'],{})
            item['child_ids']=(execution.get('child_ids') or [item['strategy_id']]) if execution.get('computed') else []
            item['execution_issues']=execution.get('hard_issues') or []
        directed_decisions.append(item)
    for execution in rows:
        if execution.get('entry_type')=='SUPPLEMENT':
            directed_decisions.append({'strategy_id':execution['strategy_id'],'expert_id':expert_id,
                'decision':'SUPPLEMENT','child_ids':execution['child_ids'] if execution.get('computed') else [],
                'execution_issues':execution.get('hard_issues') or []})
    directed=build_expert_directed_combinations(case_model=case,scenario_doc=sd,results_doc=rd,
        compliance_doc=cd,decisions=directed_decisions,expert_id=expert_id,
        output_dir=combo,project=project,database=database)
    write_json(combo/'approval_notice.json',{'status':'DIAGNOSTIC_ONLY_PENDING_EXPERT_CONFIRMATION',
        'no_cross_expert_merge':True,'excluded_strategy_ids':excluded,
        'accepted_strategy_recalculation':accepted_audit,
        'expert_requested_primary_intervals':primary_levels,
        'selection_policy':directed['selection_policy'],
        'note':'Expert revisions and supplements precede conflicting unchanged system strategies. Equal-authority conflicts remain explicit alternatives; no maximum-reduction selection or second evidence-headline veto is applied. Planning outputs retain their confirmation and evidence flags.'},overwrite=False)
    decisions_path=output_dir/'branch_decisions.json'
    # _new_branch owns this new branch's empty placeholder. Fill it once,
    # while still refusing to replace populated audit records.
    if read_json(decisions_path) != []:
        raise FileExistsError('branch decisions already populated')
    write_json(decisions_path,decisions)
    write_json(output_dir/'strategy_results.json',rows,overwrite=False)
    write_csv(output_dir/'strategy_results.csv',rows)
    summary={'status':'COMPLETED_WITH_AUDITABLE_LIMITATIONS','expert_id':expert_id,'case':case_key,
        'review_count':len(reviews),'ratings_imported':sum(len(r['dimensions']) for r in reviews),
        'request_count':len(requests),'display_only_count':len(display_only),'computed_count':sum(r['computed'] for r in rows),
        'not_computed_count':sum(not r['computed'] for r in rows),'unchanged_accept_count':len(accepted),
        'no_cross_expert_merge':True,'new_expert_approvals_created':0,
        'combination_policy':directed['selection_policy'],
        'alternative_counts':{level:len(value['branches']) for level,value in directed['intervals'].items()},
        'finished_at':utc_now()}
    write_json(output_dir/'execution_status.json',summary)
    return summary

from __future__ import annotations

"""Shared, opt-in LLM planning entry for real expert revisions and supplements.

The intake is immutable. Interpretation never authorizes a calculation: every
request reaches the existing optimization parameterizer before fidelity and
contract gates. Source retrieval is not scientific verification or approval.
The historical automatic optimization path does not import this module.
"""

from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from typing import Any
import hashlib
import io
import json
import math
import os
import re

from .io import read_json, write_json
from .schema import canonical_hash, utc_now


POLICY = """Preserve the expert's exact intervention and explicit parameter ranges.
Do not substitute a different process, country, functional unit or boundary.
Treat a request to verify a source as a task, never as proof of verification.
Use real supplied database candidates and actually retrieved source text.
If case measurements are unavailable but the expert explicitly allows a
hypothetical sensitivity scenario, label it assumption_only/exploratory and
pending confirmation; never claim it is plant data or literature verified.
Do not convert a carrier efficiency/COP into a replacement share. A heat pump
requires gas DOWN and electricity UP with a coupled energy balance, stage
share, unit conversion, boiler efficiency and COP. A generic fuel_switch or
one-factor reduction of both rows cannot represent that mechanism.
For supported operational heat-pump sensitivities use coupled_energy_balance,
with explicit fuel/electricity/combustion IDs and stage_gas_share,
energy_replacement_share, gas_lhv_kwh_per_m3, boiler_efficiency, heat_pump_cop.
Never silently assume all plant gas belongs to the named stage.
Background-process interventions must act on the named upstream input, not
on a nonexistent foreground fuel row or the whole product by accident.
Keep literature factors distinct from LCIA of a real database candidate.
Do not infer substitute intensity from the same reduction it is meant to prove.
Keep functional unit, product identity and system boundary unchanged; major
changes require methodological review, never automatic scientific approval.
"""


def _text(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def reporting_only_selection(submission: dict[str, Any]) -> str | None:
    """An explicit display-only request cannot authorize physical replanning."""
    changes = submission.get('revision_changes') or []
    if not changes or any(str(c.get('change_type') or '') != '结果展示' for c in changes):
        return None
    levels = set()
    for change in changes:
        match = re.search(r'\b(conservative|central|ambitious)\b', str(change.get('new_value') or ''), re.I)
        if match:
            levels.add(match.group(1).lower())
    return next(iter(levels)) if len(levels) == 1 else None


def reporting_primary_selection(submission: dict[str, Any]) -> str | None:
    """Return only an explicitly named interval from the expert's decision text."""
    text = str(submission.get("final_reason") or "")
    matches = re.findall(
        r"(?:headline|主结果|主展示|主要结果)[^.;。；\n]{0,48}?\b(conservative|central|ambitious)\b",
        text,
        re.I,
    )
    levels = {match.lower() for match in matches}
    return next(iter(levels)) if len(levels) == 1 else None


def _call_json(*, task: str, payload: dict[str, Any], model: str, path: Path) -> dict[str, Any]:
    from src.optimization.llm_client import call_llm_json
    write_json(path.with_name(path.stem + '_request.json'), {'task': task, **payload}, overwrite=False)
    try:
        result = call_llm_json(
            system_prompt=task + '\n' + POLICY + '\nReturn strict JSON only.',
            user_prompt=_text(payload), model=model, enable_search=False,
            require_web_sources=False, timeout=240, max_tokens=4500,
        )
        if not isinstance(result, dict):
            raise ValueError('LLM response is not an object')
    except Exception as exc:
        result = {'status': 'ERROR', 'error': f'{type(exc).__name__}: {exc}'}
    write_json(path, result, overwrite=False)
    return result


def audit_plan_fidelity(*, submission: dict[str, Any], parent: Any, candidate: dict[str, Any],
                        model: str, path: Path) -> dict[str, Any]:
    return _call_json(
        task=(
            'Check ONLY whether this plan contradicts the expert intervention or explicit new parameters. '
            'Do NOT equate missing evidence, unresolved CONDITIONAL ratings, source_verification=not_performed, '
            'lack of final expert approval, or lack of new plant measurements with a changed mechanism. '
            'Put those in unresolved_evidence, not hard_contradictions. '
            'Apply only requirements relevant to THIS strategy: heat-pump COP rules do not apply to a steam cracker. '
            'A clearly labelled literature/expert relative-factor scenario is distinct from candidate LCIA and is '
            'not inherently a contradiction. Route change does not itself imply a changed functional unit. '
            'The inherited parent numbers are NOT newly specified expert numbers. Check the new revision text. '
            'Do not repair values or grant scientific approval.'),
        payload={'submission': submission, 'parent': parent, 'candidate': candidate,
                 'required_output': {'hard_contradictions': ['concrete contradiction and exact expert instruction'],
                                     'unresolved_evidence': ['specific missing evidence or applicability limitation'],
                                     'scientific_approval': 'NOT_GRANTED_BY_SYSTEM'}},
        model=model, path=path)


def explicit_parameters(submission: dict[str, Any]) -> list[dict[str, Any]]:
    """Read labelled new parameter sets; never use old values or result headlines."""
    rows = []
    for change in submission.get('revision_changes') or []:
        rows.append((str(change.get('target_field') or change.get('field') or ''),
                     change.get('new_value', change.get('after')), str(change.get('unit') or '')))
    for item in submission.get('parameter_suggestions') or []:
        if isinstance(item, dict):
            rows.append(('', item.get('expert_text') or _text(item), str(item.get('unit') or '')))
    out = []
    roles = r'relative_impact_reduction_percent|external_reduction_percent|substitute_intensity_ratio|replacement_ratio|energy_replacement_share|amount_reduction_percent'
    labels = ('conservative', 'central', 'ambitious')
    for field, value, unit in rows:
        if any(x in field.lower() for x in ('headline', 'source', '来源', '推导', '地区')):
            continue
        txt = value if isinstance(value, str) else _text(value)
        chunks = re.split(r';|；', txt)
        for chunk in chunks:
            role = re.search(roles, field) or re.search(roles, chunk)
            # A real workbook may label the physical quantity in Chinese,
            # without an internal engine parameter name. Keep its denominator
            # and percent->fraction conversion explicit; COP is never a share.
            gas_heat_share = role is None and bool(re.search(
                r'天然气(?:供热量|热需求).*?(?:削减|减少|替代)比例', chunk))
            if role is None and not gas_heat_share:
                continue
            values = {}
            for label in labels:
                match = re.search(r'\b' + label + r'\s*[:=：]?\s*(-?\d+(?:\.\d+)?)', chunk, re.I)
                if match:
                    values[label] = float(match.group(1))
            if set(values) == set(labels):
                name = role.group() if role else 'energy_replacement_share'
                if gas_heat_share:
                    # Only a literally stated percent authorizes normalization.
                    if not re.search(r'percent|百分|%', chunk, re.I):
                        continue
                    values = {k: v / 100 for k, v in values.items()}
                out.append({'parameter': name, 'values': values,
                            'unit': 'fraction' if gas_heat_share else unit or ('percent' if 'percent' in name else 'fraction'),
                            'source_text': chunk})
    return out


def _parameter_levels(scenario: dict[str, Any], name: str) -> dict[str, float]:
    for a in scenario.get('assumptions') or []:
        if not isinstance(a, dict) or str(a.get('name') or '').lower() != name.lower():
            continue
        raw = a.get('parameter_set') or {}
        result = {}
        for label in ('conservative', 'central', 'ambitious'):
            v = raw.get(label)
            if isinstance(v, dict):
                v = v.get('value')
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                result[label] = float(v)
        if len(result) == 3:
            return result
        v = a.get('values') or []
        if len(v) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            return dict(zip(('conservative', 'central', 'ambitious'), map(float, v)))
    return {}


def fidelity_issues(submission: dict[str, Any], scenario: dict[str, Any], case_model: dict[str, Any],
                    constraints: dict[str, Any], *, mapping: dict[str, Any] | None = None) -> list[str]:
    """Deterministic checks supplement, rather than delegate to, LLM judgment."""
    issues = []
    known = {str(r['record_id']) for r in case_model.get('records') or []}
    affected = set(scenario.get('affected_record_ids') or [])
    linked = set(submission.get('hotspot_record_ids') or [])
    for c in submission.get('revision_changes') or []:
        linked.update(re.findall(r'row_\d+(?:_combustion_co2)?', str(c.get('hotspot_record_ids') or '')))
    # Original product-composition contracts can legitimately operate on the
    # complete product without a foreground final-product row (e.g. rPET).
    rowless_product = not affected and not linked and scenario.get('target_scope') == 'product_composition'
    if (not affected and not rowless_product) or affected - known:
        issues.append('unknown_or_missing_baseline_record_ids')
    if linked and not linked.intersection(affected):
        issues.append('expert_hotspot_link_lost')
    for p in explicit_parameters(submission):
        actual = _parameter_levels(scenario, p['parameter'])
        # Changing parameter representation is a new proposal, not permission
        # to silently remove the expert's explicit values.
        if not actual or any(not math.isclose(actual.get(k, math.inf), v, rel_tol=1e-8, abs_tol=1e-10)
                             for k, v in p['values'].items()):
            issues.append('explicit_expert_parameter_changed:' + p['parameter'])
    for a in scenario.get('assumptions') or []:
        if isinstance(a, dict) and str(a.get('source_verification') or '').lower() in {'verified', 'pass', 'true'}:
            issues.append('unearned_source_verification')
    text = _text(submission).lower()
    coupled = '热泵' in text or 'heat pump' in text
    if coupled and scenario.get('calculation_mode') not in {'not_computable', 'coupled_energy_balance'}:
        issues.append('existing_contract_schema_cannot_represent_coupled_gas_decrease_electricity_increase')
    if coupled and scenario.get('calculation_mode') == 'coupled_energy_balance':
        from src.optimization.coupled_energy import build_coupled_contract
        c = build_coupled_contract(scenario, case_model, allow_assumptions=True)
        if c.computability_status != 'computable':
            issues.append('coupled_energy_contract:' + c.not_computable_reason)
    if constraints.get('major_functional_or_boundary_change'):
        issues.append('major_functional_or_boundary_change_requires_methodology_review')
    if mapping is not None:
        # Geographic/voltage constraints are checked against actual accepted
        # candidates, never inferred from the scenario's search terms.
        us = bool(re.search(r'美国|\bUS\b|United States', _text(submission), re.I))
        medium = '中压' in text or 'medium voltage' in text
        for m in mapping.get('mappings') or []:
            for c in m.get('accepted_candidates') or []:
                if us and str(c.get('location') or '') != 'US':
                    issues.append('candidate_geography_conflicts_with_explicit_US_requirement')
                if medium and 'medium voltage' not in _text({k: c.get(k) for k in ('name', 'reference_product', 'product')}).lower():
                    issues.append('candidate_voltage_conflicts_with_medium_voltage_requirement')
    return list(dict.fromkeys(issues))


def read_search_documents(context: dict[str, Any], output_dir: Path, *, max_sources: int = 5) -> list[dict[str, Any]]:
    """Read public result URLs. HTTP errors/empty text are retained as failures."""
    import requests
    from bs4 import BeautifulSoup
    from pypdf import PdfReader
    output_dir.mkdir(parents=True, exist_ok=False)
    seen = set()
    rows = []
    for item in (context.get('search_info') or {}).get('search_results') or []:
        url = str(item.get('url') or '').split('#')[0]
        if not url.startswith(('https://', 'http://')) or url in seen:
            continue
        seen.add(url)
        if len(rows) >= max_sources:
            break
        sid = hashlib.sha256(url.encode()).hexdigest()[:20]
        row = {'url': url, 'title': item.get('title'), 'source_id': sid,
               'retrieved_at': utc_now(), 'verification_status': 'TEXT_RETRIEVAL_ONLY_APPLICABILITY_UNVERIFIED'}
        try:
            with requests.get(url, stream=True, timeout=(8, 18), headers={'User-Agent': 'Mozilla/5.0'}) as response:
                response.raise_for_status()
                data = bytearray()
                for chunk in response.iter_content(65536):
                    data.extend(chunk)
                    if len(data) > 12_000_000:
                        raise ValueError('source exceeds 12 MB limit')
                row.update({'http_status': response.status_code, 'final_url': response.url,
                            'sha256': hashlib.sha256(data).hexdigest()})
            suffix = '.pdf' if data[:5] == b'%PDF-' else '.html'
            (output_dir / (sid + suffix)).write_bytes(data)
            if suffix == '.pdf':
                reader = PdfReader(io.BytesIO(data))
                pages = [{'page': i + 1, 'text': (p.extract_text() or '')[:16000]} for i, p in enumerate(reader.pages[:100])]
                # Keep page numbers; use relevant pages instead of just the cover.
                pages.sort(key=lambda p: -len(re.findall(r'\d\s*%|gwp|carbon|kg|kwh|polypropylene|glycol|terephthal|COP|energy', p['text'], re.I)))
                row['pages'] = sorted(pages[:8], key=lambda p: p['page'])
            else:
                soup = BeautifulSoup(bytes(data), 'html.parser')
                for tag in soup(['script', 'style', 'nav', 'footer']):
                    tag.decompose()
                row['text'] = '\n'.join(s.strip() for s in soup.get_text('\n').splitlines() if s.strip())[:50000]
            row['status'] = 'READ' if len(_text(row.get('pages') or row.get('text') or '')) > 100 else 'EMPTY'
        except Exception as exc:
            row.update({'status': 'FETCH_ERROR', 'error': f'{type(exc).__name__}: {exc}'})
        write_json(output_dir / (sid + '.json'), row, overwrite=False)
        rows.append(row)
    return rows


def plan_expert_strategy(*, submission: dict[str, Any], parent_strategy: dict[str, Any] | None,
                         case_model: dict[str, Any], output_dir: Path, model: str,
                         project: str, database: str, source_context: Any = None,
                         enable_search: bool = True) -> dict[str, Any]:
    """Both REVISE and post-review additions use exactly this planning function."""
    from src.optimization.schema import OptimizationScenario
    from src.optimization.scenario_planner import _parameterize_incomplete_strategies
    from .revision_retrieval import retrieve_revision_context

    output_dir.mkdir(parents=True, exist_ok=False)
    sid = str(submission.get('strategy_id') or submission.get('proposal_id') or '')
    if not sid or not submission.get('expert_id') or str(submission.get('case_id')) != str(case_model.get('case_id')):
        raise ValueError('stable expert, case and strategy/proposal identities required')
    if submission.get('final_decision') not in (None, 'REVISE'):
        raise ValueError('only REVISE decisions and expert supplements enter planning')
    write_json(output_dir / 'source_submission.json', submission, overwrite=False)
    write_json(output_dir / 'parent_strategy.json', parent_strategy, overwrite=False)
    record_fields = {'record_id', 'flow_name', 'flow_type', 'flow_class', 'stage', 'amount', 'unit',
                     'provider_name', 'reference_product', 'provider_location', 'provider_unit',
                     'impact', 'impact_share', 'exchange_type', 'input_key', 'converted_amount'}
    case_context = {k: case_model.get(k) for k in ('case_id', 'product_name', 'functional_unit', 'system_boundary',
                                                  'baseline_total_impact', 'impact_unit', 'impact_method', 'hotspots')}
    case_context['records'] = [{k: v for k, v in r.items() if k in record_fields} for r in case_model.get('records') or []]
    request = {'expert_submission_verbatim': submission, 'parent_strategy': parent_strategy,
               'case': case_context, 'task': 'Create a faithful INCOMPLETE strategy draft for the EXISTING parameterizer. Missing parameters are planning tasks, not intake rejection.'}
    interpretation = _call_json(
        task='Interpret an expert request without inventing new expert decisions or evidence. Return draft engine fields and constraints. This is NOT patch translation or a final computability decision.',
        payload={**request, 'required_output': {
            'draft': {'name': 'name', 'description': 'faithful mechanism and requested changes',
                      'mechanism': 'physical mechanism', 'intervention_level': 'process/material/energy/circularity',
                      'affected_record_ids': ['real baseline row IDs'], 'target_scope': 'foreground_exchange/intermediate_material/production_route/product_composition/energy_system',
                      'target_material': 'precise affected input, not always case product',
                      'database_search_terms': ['concrete ecoinvent queries'], 'expected_boundary_change': 'none/foreground_substitution/route_change',
                      'functional_equivalence_claim': 'what must remain unchanged'},
            'constraints': {'major_functional_or_boundary_change': False, 'requirements': ['expert conditions'],
                            'reporting_primary_level': 'central/conservative/ambitious/empty', 'unresolved_tasks': ['system retrieval tasks']},
        }}, model=model, path=output_dir / 'interpretation_response.json')
    constraints = interpretation.get('constraints') if isinstance(interpretation.get('constraints'), dict) else {}
    supplied = interpretation.get('draft') if isinstance(interpretation.get('draft'), dict) else interpretation
    known = {f.name for f in fields(OptimizationScenario)}
    base = {k: deepcopy(v) for k, v in (parent_strategy or {}).items() if k in known}
    base.update({k: deepcopy(v) for k, v in supplied.items() if k in {
        'name', 'description', 'mechanism', 'intervention_level', 'affected_record_ids',
        'target_scope', 'target_material', 'database_search_terms', 'expected_boundary_change',
        'functional_equivalence_claim'}})
    base.update({'scenario_id': sid, 'calculation_mode': 'not_computable',
                 'not_computable_reason': 'expert_request_requires_existing_system_parameterization',
                 'generated_by': 'hitl_unified_expert_draft', 'evidence_level': 'assumption_only',
                 'result_layer': 'exploratory', 'boundary_risk': 'medium'})
    base.setdefault('name', str(submission.get('strategy_description') or sid))
    base.setdefault('description', str(submission.get('strategy_description') or ''))
    base.setdefault('mechanism', str(submission.get('mechanism') or ''))
    base.setdefault('intervention_level', 'material')
    base.setdefault('affected_record_ids', submission.get('hotspot_record_ids') or [])
    base.setdefault('assumptions', [])
    base.setdefault('database_search_terms', [])
    base.setdefault('target_product', case_model.get('product_name') or '')
    # Do not carry stale parameter values into the new planner as though the
    # expert endorsed them. The immutable parent is supplied in the description.
    base['assumptions'] = []
    base['parameter_set'] = {}
    base['evidence_packets'] = []
    base['description'] += '\nEXPERT_REQUEST_VERBATIM:\n' + _text(submission) + '\nPARENT_FOR_REFERENCE_NOT_NEW_EVIDENCE:\n' + _text(parent_strategy)
    base['source_requirements'] = [POLICY, 'Missing data must be searched or explicitly marked as an authorized hypothetical assumption.']
    base['parameter_basis'] = 'Expert request awaiting existing system planner; explicit expert ranges: ' + _text(explicit_parameters(submission))
    retrieval = {'status': 'DISABLED', 'search_info': {}}
    documents = []
    if enable_search:
        retrieval = retrieve_revision_context(review=submission, parent_strategy=base, case_model=case_model,
                                              model=model, project=project, database=database)
        write_json(output_dir / 'retrieval_context.json', retrieval, overwrite=False)
        documents = read_search_documents(retrieval, output_dir / 'retrieved_documents')
    context = {'current_retrieval': retrieval, 'current_source_documents': documents,
               'archived_source_context': source_context,
               'note': 'System-retrieved source content; not expert-authored and not verified for applicability.'}
    write_json(output_dir / 'source_context.json', context, overwrite=False)
    # Keep context bounded for the original parameterizer; retain full source
    # files separately. Source text remains distinguishable from model claims.
    compact = {'retrieval_status': retrieval.get('status'),
               'search_results': (retrieval.get('search_info') or {}).get('search_results') or [],
               'documents': [{k: v for k, v in d.items() if k not in ('text', 'pages')} |
                             {'source_excerpt': _text(d.get('pages') or d.get('text') or '')[:12000]} for d in documents],
               'archived_source_context': source_context}
    base['description'] += '\nSYSTEM_RETRIEVED_CONTEXT:\n' + _text(compact)[:60000]
    write_json(output_dir / 'draft_strategy.json', base, overwrite=False)
    trace = output_dir / 'original_parameterizer_trace.jsonl'
    previous = os.environ.get('OPTIMIZATION_PLANNER_TRACE_PATH')
    os.environ['OPTIMIZATION_PLANNER_TRACE_PATH'] = str(trace)
    try:
        models, audit = _parameterize_incomplete_strategies(
            case_model=case_model, opportunity_space=[], scenarios=[OptimizationScenario(**base)],
            model=model, llm_enabled=True, project=project, database=database)
    except Exception as exc:
        models = [OptimizationScenario(**base)]
        audit = {'requested': True, 'status': 'error', 'error': f'{type(exc).__name__}: {exc}'}
    finally:
        if previous is None:
            os.environ.pop('OPTIMIZATION_PLANNER_TRACE_PATH', None)
        else:
            os.environ['OPTIMIZATION_PLANNER_TRACE_PATH'] = previous
    write_json(output_dir / 'original_parameterizer_audit.json', audit, overwrite=False)
    raw = [m.to_dict() for m in models]
    write_json(output_dir / 'raw_parameterized_scenarios.json', raw, overwrite=False)
    matches = [r for r in raw if str(r.get('scenario_id') or '').casefold() == sid.casefold()]
    candidate = deepcopy(matches[-1] if matches else base)
    alias = candidate.get('scenario_id')
    candidate['scenario_id'] = sid
    # Record identity normalization only; no parameters are silently repaired.
    identity = {'requested_id': sid, 'returned_id': alias, 'casefold_alias_only': alias != sid,
                'unrequested_ids': [r.get('scenario_id') for r in raw if str(r.get('scenario_id') or '').casefold() != sid.casefold()]}
    write_json(output_dir / 'identity_audit.json', identity, overwrite=False)
    check = audit_plan_fidelity(submission=submission, parent=parent_strategy, candidate=candidate,
                               model=model, path=output_dir / 'fidelity_response.json')
    issues = fidelity_issues(submission, candidate, case_model, constraints)
    # Free-form model criticism is an advisory record, never a deterministic
    # authorization gate. Providers have returned "instruction is satisfied"
    # inside hard_contradictions. Machine-checkable constraints and original
    # methodology/contracts control execution; scientific approval is separate.
    fidelity_advisory = check.get('hard_contradictions') or check.get('violations') or []
    # Verification is never granted by an LLM, even when requested in a form.
    from src.optimization.scenario_planner import _normalize_targeted_parameter_sources
    normalized = OptimizationScenario(**{k: v for k, v in candidate.items() if k in known})
    _normalize_targeted_parameter_sources(normalized)
    candidate = normalized.to_dict()
    selection = reporting_only_selection(submission)
    if selection and parent_strategy:
        write_json(output_dir / 'reporting_only_planner_proposal.json', candidate, overwrite=False)
        candidate = deepcopy(parent_strategy)
        candidate['scenario_id'] = sid
        constraints['reporting_primary_level'] = selection
        # The raw LLM alteration remains audited. A display-only revision
        # carries the original physical model, not the planner's new values.
        write_json(output_dir / 'reporting_only_resolution.json', {
            'action': 'PRESERVE_FROZEN_PHYSICAL_STRATEGY_SELECT_EXISTING_LEVEL',
            'primary_level': selection, 'unrequested_model_changes_discarded': issues,
            'new_physical_parameterization': False,
        }, overwrite=False)
        issues = []
    if issues:
        candidate['calculation_mode'] = 'not_computable'
        candidate['not_computable_reason'] = '; '.join(dict.fromkeys(issues))
    candidate.update({'hitl_expert_id': submission['expert_id'], 'hitl_source_submission_hash': canonical_hash(submission),
                      'hitl_source_review_id': submission.get('review_id'), 'hitl_source_proposal_id': submission.get('proposal_id'),
                      'hitl_strategy_version': 2 if parent_strategy else 1, 'hitl_final_approval': 'NOT_GRANTED_BY_SYSTEM',
                      'hitl_reporting_primary_level': constraints.get('reporting_primary_level') or ''})
    write_json(output_dir / 'planned_strategy.json', candidate, overwrite=False)
    record = {'schema_version': 'hitl_unified_planning_v1', 'strategy_id': sid,
              'expert_id': submission['expert_id'], 'case_id': submission['case_id'],
              'source_hash': canonical_hash(submission), 'planner_called': True,
              'planner_requested': bool(audit.get('requested')), 'planner_status': audit.get('status'),
              'fidelity_issues': list(dict.fromkeys(issues)), 'calculation_mode': candidate['calculation_mode'],
              'llm_fidelity_advisory': fidelity_advisory,
              'retrieval_status': retrieval.get('status'), 'read_document_count': sum(d['status'] == 'READ' for d in documents),
              'final_expert_approval': 'NOT_GRANTED_BY_SYSTEM', 'output_dir': str(output_dir)}
    write_json(output_dir / 'planning_status.json', record, overwrite=False)
    return {'scenario': candidate, 'audit': record, 'constraints': constraints}

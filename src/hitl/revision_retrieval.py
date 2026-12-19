from __future__ import annotations

"""Retrieve real database candidates and web evidence BEFORE revision parsing.

This module reuses the optimization planner's database pre-search. Retrieved
sources remain leads, never expert-authored statements or verified measurements.
"""

from dataclasses import fields
from copy import deepcopy
import json
from typing import Any

from src.optimization.llm_client import call_chat_with_wall_timeout
from src.optimization.schema import OptimizationScenario
from src.optimization.scenario_planner import (
    _database_presearch_for_requirement,
    _parameter_requirements_for_strategy,
    _review_from_strategy,
)


def retrieve_revision_context(
    *, review: dict[str, Any], parent_strategy: dict[str, Any],
    case_model: dict[str, Any], model: str | None,
    project: str, database: str,
) -> dict[str, Any]:
    known = {field.name for field in fields(OptimizationScenario)}
    scenario = OptimizationScenario(**{key: deepcopy(value) for key, value in parent_strategy.items() if key in known})
    requirement = _parameter_requirements_for_strategy(
        case_model=case_model, scenario=scenario,
        review=_review_from_strategy(case_model, scenario, {}),
    )
    requirement['review_rationale'] = json.dumps({
        'strategy': parent_strategy.get('description'), 'expert_review': review,
    }, ensure_ascii=False)
    database_context = _database_presearch_for_requirement(requirement, project=project, database=database)
    request = {
        'task': (
            'Analyze this expert revision and identify the evidence it requires. You MUST actually use web_search. '
            'Search authoritative technical literature, ecoinvent documentation, EPDs, supplier reports, or IEA sources '
            'for the requested parameter, applicability or process. Return concise source notes, exact quotations '
            'with units, geography, technology, boundary, page/table and URL/DOI where available. '
            'Distinguish reported values from derived calculations and model inference. '
            'Do not turn supplier promises, search snippets or unrelated regional factors into verified case measurements. '
            'If this is only a reporting correction, explain that no new calculation factor is needed. '
            'Do not write the revision patch; a separate stage will normalize it using your retrieved context.'
        ),
        'case': {key: case_model.get(key) for key in ('case_id', 'product_name', 'functional_unit', 'system_boundary', 'impact_method')},
        'affected_records': [row for row in case_model.get('records') or [] if row.get('record_id') in (parent_strategy.get('affected_record_ids') or [])],
        'expert_review': review, 'parent_strategy': parent_strategy,
        'parameter_requirements': requirement,
        'database_presearch_context': database_context,
    }
    result: dict[str, Any] = {
        'schema_version': 'hitl_revision_retrieval_v1',
        'review_id': review.get('review_id'), 'expert_id': review.get('expert_id'),
        'database_presearch_context': database_context, 'request': request,
        'verification_status': 'UNVERIFIED_SOURCE_LEADS', 'calculation_input': False,
    }
    try:
        response = call_chat_with_wall_timeout(
            messages=[
                {'role': 'system', 'content': 'You are an LCA evidence researcher. Analyze the requested revision, invoke web_search, and report sources and limitations. Never invent evidence.'},
                {'role': 'user', 'content': json.dumps(request, ensure_ascii=False)},
            ],
            model=model, enable_search=True, require_web_sources=True, return_search_info=True,
            search_options={'max_uses': 3},
            extra_body={'tool_choice': {'type': 'tool', 'name': 'web_search'}},
            timeout=180, max_tokens=3000,
        )
        response = response if isinstance(response, dict) else {'content': str(response)}
        info = response.get('search_info') if isinstance(response.get('search_info'), dict) else {}
        calls = info.get('server_tool_uses') or []
        results = info.get('search_results') or []
        status = 'searched_with_results' if results else ('searched_no_results' if calls else 'search_not_executed')
        result.update({'status': status, 'response': response, 'search_info': info,
                       'content': str(response.get('content') or ''), 'usage': response.get('usage') or {},
                       'search_result_count': len(results), 'search_tool_call_count': len(calls)})
    except Exception as exc:
        result.update({'status': 'search_error', 'error': f'{type(exc).__name__}: {exc}',
                       'response': {}, 'search_info': {}, 'content': '',
                       'search_result_count': 0, 'search_tool_call_count': 0})
    return result

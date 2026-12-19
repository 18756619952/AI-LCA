from __future__ import annotations

"""Translate an expert revision into the existing optimization scenario schema.

The LLM is used as an adapter, not as an evidence authority. Numeric values
must be present in the expert submission or the frozen parent strategy. The
result is subsequently passed through the normal contract, methodology,
database-mapping and executor stages.
    """

from copy import deepcopy
import json
import re
from typing import Any
from urllib.parse import urlsplit

from src.optimization.llm_client import call_llm_json

from .versions import classify_changes


_MAPPING_ROOTS = {
    "target_material",
    "target_product",
    "database_search_terms",
    "pathway_id",
    "scenario_family_id",
    "affected_record_ids",
}
_ALLOWED_CLASSIFICATIONS = {
    "quantifiable_parameter",
    "mapping_change",
    "structural_change",
    "reporting_only",
}


def _numbers(value: Any) -> set[str]:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    return {re.sub(r"^\+", "", item).rstrip("0").rstrip(".") if "." in item else item
            for item in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", text)}


def _traceable_evidence_candidates(response: Any) -> list[dict[str, Any]]:
    """Return only source candidates with a machine-checkable public locator.

    Search snippets are discovery material.  They may unlock a number for the
    adapter, but the resulting patch remains marked for human verification and
    is never treated as validated evidence by this module.
    """
    if not isinstance(response, dict):
        return []
    raw = response.get("evidence_candidates")
    if not isinstance(raw, list):
        return []
    candidates: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        locator = str(item.get("url") or item.get("doi") or item.get("DOI") or "").strip()
        if not (locator.startswith("https://") or locator.startswith("http://") or
                locator.lower().startswith("doi:") or "doi.org/" in locator.lower()):
            continue
        if not str(item.get("claim") or item.get("supported_claim") or "").strip():
            continue
        candidates.append({
            "title": str(item.get("title") or ""),
            "url": locator,
            "claim": str(item.get("claim") or item.get("supported_claim") or ""),
            "limitations": str(item.get("limitations") or ""),
            "geography": str(item.get("geography") or ""),
            "technology": str(item.get("technology") or ""),
            "unit": str(item.get("unit") or ""),
        })
    return candidates


def _search_info(response: Any) -> dict[str, Any]:
    if not isinstance(response, dict):
        return {}
    info = response.get("_search_info") or response.get("search_info")
    return info if isinstance(info, dict) else {}


def _url_key(value: Any) -> str:
    try:
        parsed = urlsplit(str(value or "").strip())
    except Exception:
        return ""
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return ""
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{parsed.path.rstrip('/')}"


def _search_backed_numbers(candidates: list[dict[str, Any]], search_results: list[Any]) -> set[str]:
    """Extract numeric values only from retrieved result text tied to a candidate.

    The model-generated candidate claim is useful for review but is not itself
    source text, so it cannot authorize a new calculation parameter.
    """
    candidate_urls = {_url_key(item.get("url")) for item in candidates if _url_key(item.get("url"))}
    retrieved_text: list[str] = []
    for result in search_results:
        if not isinstance(result, dict) or _url_key(result.get("url")) not in candidate_urls:
            continue
        retrieved_text.extend(str(result.get(key) or "") for key in ("title", "snippet", "source"))
    return _numbers(retrieved_text)


def _path_exists_or_allowed_mapping_root(scenario: dict[str, Any], path: str) -> bool:
    if path in _MAPPING_ROOTS:
        return True
    if path.startswith("reporting_selection."):
        return True
    parts = [int(item) if item.isdigit() else item
             for item in path.replace("]", "").replace("[", ".").split(".") if item]
    current: Any = scenario
    for part in parts:
        if isinstance(current, dict) and isinstance(part, str) and part in current:
            current = current[part]
        elif isinstance(current, list) and isinstance(part, int) and 0 <= part < len(current):
            current = current[part]
        else:
            return False
    return True


def normalize_expert_revision(
    *,
    review: dict[str, Any],
    parent_strategy: dict[str, Any],
    case_model: dict[str, Any],
    model: str | None,
    enable_search: bool = False,
    require_web_sources: bool = False,
    retrieval_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return validated scenario patches plus a reproducible LLM call record."""
    payload = {
        "task": (
            "Translate this expert's REVISE decision into the smallest explicit patch to the existing LCA strategy. "
            "Do not create a different strategy. Use only the expert submission and frozen case/parent-strategy data. "
            "Do not invent numeric values, evidence, suppliers, or citations. If a requested action needs missing data, "
            "return needs_clarification and list the missing information. Search terms may be proposed as search queries, "
            "but they are not evidence. Keep functional unit and system boundary unchanged unless the expert explicitly "
            "requests such a change; any such request must be marked structural_change and will require human review."
        ),
        "case": {
            "case_id": case_model.get("case_id"),
            "product_name": case_model.get("product_name"),
            "functional_unit": case_model.get("functional_unit"),
            "system_boundary": case_model.get("system_boundary"),
            "records": case_model.get("records") or [],
            "hotspots": case_model.get("hotspots") or [],
        },
        "parent_strategy": parent_strategy,
        "expert_review": review,
        "allowed_patch_fields": sorted(_MAPPING_ROOTS | {
            "calculation_mode", "functional_equivalence_claim", "expected_boundary_change",
            "allocation_assumption", "target_scope", "reporting_selection.primary_level",
        }) + [
            "assumptions[i].parameter_set (replace this object as a whole)",
            "assumptions[i].parameter_value",
            "assumptions[i].source_basis",
            "assumptions[i].source_claim",
            "assumptions[i].source_verification",
            "assumptions[i].human_review_required",
            "assumptions[i].uncertainty_note",
        ],
        "patch_examples": [
            {
                "field": "assumptions[0].parameter_set",
                "after": {"conservative": 40, "central": 60, "ambitious": 70},
                "unit": "percent",
            },
            {
                "field": "database_search_terms",
                "after": ["expert-specified database query"],
                "unit": "",
            },
        ],
        "required_output": {
            "status": "ready | needs_clarification",
            "changes": [{"field": "engine field/path", "after": "explicit replacement value", "unit": "unit or empty"}],
            "change_class": "quantifiable_parameter | mapping_change | structural_change | reporting_only | unsupported_change",
            "unresolved_items": ["specific missing information"],
            "interpretation": "brief explanation grounded in the supplied review",
            "evidence_candidates": [{"title": "source title", "url": "URL or DOI", "claim": "supported claim", "limitations": "scope and limitations"}],
        },
    }
    if enable_search:
        payload["search_policy"] = {
            "enabled": True,
            "must_search_when_needed": True,
            "instruction": (
                "For every requested revision that depends on a missing numeric value, source, database process, "
                "geographic applicability, technology applicability, or functional/boundary evidence, you MUST invoke "
                "the web search tool before answering. Search authoritative literature, EPDs, supplier documentation, "
                "ecoinvent documentation, IEA or another source named in the review. Do not claim that a source was "
                "found unless it appears in the tool's search results. Return title, URL/DOI, supported claim and "
                "limitations in evidence_candidates. Use only exact values present in a retrieved result tied to that "
                "source. If search returns no relevant source or no exact value, return needs_clarification and name "
                "what remains missing. Do not use model memory as a retrieved citation."
            ),
        }
    if retrieval_context is not None:
        payload['database_presearch_context'] = retrieval_context.get('database_presearch_context') or {}
        payload['retrieved_evidence_context'] = retrieval_context
        payload['task'] = payload['task'].replace(
            'Use only the expert submission and frozen case/parent-strategy data.',
            'Use the expert submission, frozen case/parent-strategy data, and supplied real database and web retrieval context. Do not ask the expert for database UUIDs when real candidates are supplied. Propose search terms from candidates; downstream mapping validates the actual activity. Keep unresolved scientific assumptions explicit.')
        payload['reporting_levels'] = ['conservative', 'central', 'ambitious']
    system_prompt = (
        "You are an adapter between an expert's review and an existing LCA strategy schema. "
        "Return one strict JSON object only. Treat the expert's text as instructions to normalize, not as verified facts. "
        "Never calculate an impact result. Never infer a numeric value from prose such as 'lower it' or 'use a suitable factor'. "
        + ("For any missing value, source, database process, region, technology, or boundary evidence, you MUST invoke web search first; never cite memory as search. Only emit a numeric patch when the exact value is explicitly supplied by the expert, parent strategy, or appears in a retrieved search result tied to a traceable evidence_candidates source; searched values remain pending human verification. " if enable_search else "Only emit a numeric patch when the exact value is explicitly supplied by the expert or parent strategy. ")
        + "For a three-level parameter change, replace assumptions[i].parameter_set with the complete object; "
        "never emit child paths such as assumptions[i].parameter_set.values. Do not emit values or parameter_value "
        "when only a headline display level is being discussed. "
        "Do not emit fields outside allowed_patch_fields. If the request cannot be represented safely, use needs_clarification. "
        + ("Searched numeric values require traceable evidence_candidates and remain pending human verification." if enable_search else "")
    )
    if retrieval_context is not None:
        system_prompt = system_prompt.replace(
            'For any missing value, source, database process, region, technology, or boundary evidence, you MUST invoke web search first; never cite memory as search.',
            'A separate retrieval stage has already attempted web search and database pre-search. Use its recorded results, never model memory as retrieved evidence. If it failed, report the retrieval failure separately from an actual scientific data gap.')
    try:
        response = call_llm_json(
            system_prompt=system_prompt,
            user_prompt=json.dumps(payload, ensure_ascii=False, sort_keys=True),
            model=model,
            enable_search=enable_search and retrieval_context is None,
            require_web_sources=require_web_sources and retrieval_context is None,
            timeout=180,
            max_tokens=3500,
        )
    except Exception as exc:
        return {
            "status": "error",
            "changes": [],
            "change_class": "unsupported_change",
            "unresolved_items": [],
            "interpretation": "",
            "error": f"{type(exc).__name__}: {exc}",
            "model": model,
            "request": payload,
            "response": {},
        }
    # Keep even malformed model outputs alongside their original request so a
    # blocked branch remains auditable.  Returning an error result (rather
    # than raising during validation) lets the caller write the audit file
    # before excluding the proposed revision from calculation.
    try:
        if not isinstance(response, dict):
            raise ValueError("expert revision adapter response must be a JSON object")
        status = str(response.get("status") or "").strip().lower()
        changes = response.get("changes")
        if status not in {"ready", "needs_clarification"}:
            raise ValueError(f"expert revision adapter returned unsupported status: {status or 'missing'}")
        if not isinstance(changes, list):
            if status == "needs_clarification" and changes is None:
                changes = []
            else:
                raise ValueError("expert revision adapter response must contain a changes list")
        # A value may only be repeated from the specific expert revision payload
        # being normalized or from the existing parent strategy. Unrelated
        # numbers elsewhere in the five-dimension review are not a source.
        allowed_numbers = _numbers({
            "revision_changes": review.get("revision_changes") or [],
            "parent_strategy": parent_strategy,
        })
        evidence_candidates = _traceable_evidence_candidates(response)
        search_info = (retrieval_context.get('search_info') or {}) if retrieval_context is not None else _search_info(response)
        search_results = search_info.get("search_results") if isinstance(search_info.get("search_results"), list) else []
        # A searched value is admissible only when the model returned both a
        # traceable candidate and a corresponding search record.  This keeps
        # the old no-search safety invariant while allowing the enabled path
        # to carry source-derived values into the normal contract checks.
        searched_numbers: set[str] = set()
        if enable_search and evidence_candidates and search_results:
            searched_numbers = _search_backed_numbers(evidence_candidates, search_results)
            allowed_numbers |= searched_numbers
        numeric_source_mode = "expert_or_parent_only"
        if searched_numbers:
            numeric_source_mode = "searched_candidate_pending_human_verification"
        normalized: list[dict[str, Any]] = []
        for index, raw in enumerate(changes):
            if not isinstance(raw, dict):
                raise ValueError(f"expert revision patch {index} must be an object")
            field = str(raw.get("field") or "").strip()
            if not field or "after" not in raw:
                raise ValueError(f"expert revision patch {index} must include field and after")
            if field not in _MAPPING_ROOTS and not _path_exists_or_allowed_mapping_root(parent_strategy, field):
                raise ValueError(f"expert revision adapter returned a path absent from the parent strategy: {field}")
            if field.split(".", 1)[0].split("[", 1)[0] not in _MAPPING_ROOTS and field not in {
                "calculation_mode", "functional_equivalence_claim", "expected_boundary_change",
                "allocation_assumption", "target_scope", "reporting_selection.primary_level",
            } and not field.startswith(("assumptions.", "assumptions[", "parameter_set.", "parameter_intervals.")):
                if not field.startswith("reporting_selection."):
                    raise ValueError(f"expert revision adapter returned a non-allowlisted field: {field}")
            after_numbers = _numbers(raw.get("after"))
            if not after_numbers.issubset(allowed_numbers):
                raise ValueError(f"expert revision adapter introduced unsupported numeric value(s) for {field}")
            normalized.append({"field": field, "after": deepcopy(raw["after"]), "unit": str(raw.get("unit") or "")})
        if normalized:
            change_class = classify_changes(normalized)
            if change_class not in _ALLOWED_CLASSIFICATIONS:
                raise ValueError(f"expert revision adapter produced unsupported change class: {change_class}")
        else:
            change_class = "unsupported_change"
        if status == "ready" and not normalized:
            raise ValueError("expert revision adapter marked an empty patch ready")
    except Exception as exc:
        return {
            "status": "error",
            "changes": [],
            "change_class": "unsupported_change",
            "unresolved_items": [],
            "interpretation": "",
            "error": f"{type(exc).__name__}: {exc}",
            "model": model,
            "request": payload,
            "response": response,
            "evidence_candidates": _traceable_evidence_candidates(response),
            "search_info": (retrieval_context.get('search_info') or {}) if retrieval_context is not None else _search_info(response),
        }
    return {
        "status": status,
        "changes": normalized,
        "change_class": change_class,
        "unresolved_items": [str(item) for item in response.get("unresolved_items") or []],
        "interpretation": str(response.get("interpretation") or ""),
        "model": model,
        "request": payload,
        "response": response,
        "evidence_candidates": evidence_candidates,
        "search_info": search_info,
        "numeric_source_mode": numeric_source_mode,
        "human_review_required": bool(evidence_candidates or search_info),
        "retrieval_status": retrieval_context.get('status') if retrieval_context is not None else None,
    }

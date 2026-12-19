from __future__ import annotations

"""Auditable database-first and external-evidence fallback for HITL branches.

External search results are discovery leads only. They are deliberately not
converted into scenario parameters: a named source, its values, units, region,
technology and boundary must be checked by a human before a new version can be
sent through the established contract and LCIA engine.
"""

from hashlib import sha256
from typing import Any, Callable
import json

from src.optimization.scenario_planner import _llm_evidence_context


EvidenceSearcher = Callable[[dict[str, Any]], dict[str, Any]]


def retrieve_evidence_for_mapping_gaps(
    *,
    case_model: dict[str, Any],
    contracts_doc: dict[str, Any],
    mapping_doc: dict[str, Any],
    model: str | None = None,
    searcher: EvidenceSearcher | None = None,
    enabled: bool = False,
) -> dict[str, Any]:
    """Search external sources only after a completed DB search found no match.

    No network call is made for unavailable databases or mapping errors, because
    those do not establish that an appropriate database candidate is absent.
    """
    contracts = {
        str(row.get("contract_id")): row
        for row in contracts_doc.get("contracts") or []
        if isinstance(row, dict) and row.get("contract_id")
    }
    mappings = {
        str(row.get("contract_id")): row
        for row in mapping_doc.get("mappings") or []
        if isinstance(row, dict) and row.get("contract_id")
    }
    records = {
        str(row.get("record_id")): row
        for row in case_model.get("records") or []
        if isinstance(row, dict) and row.get("record_id")
    }
    rows: list[dict[str, Any]] = []
    for contract_id, contract in contracts.items():
        mapping = mappings.get(contract_id, {})
        status = str(mapping.get("status") or "")
        reason = str(mapping.get("reason") or "").lower()
        mode = str(contract.get("calculation_mode") or "")
        search_completed_without_match = status == "no_database_candidate" or (
            status == "parameter_mapped"
            and "no accepted database candidate" in reason
            and mode in {"database_replacement", "ratio_replacement", "fuel_switch", "transport_switch"}
        )
        if not search_completed_without_match:
            continue
        scenario_id = str(contract.get("scenario_id") or "")
        affected_ids = [str(x) for x in contract.get("affected_record_ids") or []]
        payload = {
            "task": "Find traceable external evidence relevant to this expert-reviewed LCA strategy. Return source leads and data gaps; do not invent or infer parameter values.",
            "case": {
                "case_id": case_model.get("case_id"),
                "product_name": case_model.get("product_name"),
                "functional_unit": case_model.get("functional_unit"),
                "system_boundary": case_model.get("system_boundary"),
                "impact_method": case_model.get("impact_method"),
            },
            "scenario": {
                "scenario_id": scenario_id,
                "description": contract.get("description"),
                "mechanism": contract.get("mechanism"),
                "target_product": contract.get("target_product"),
                "target_material": contract.get("target_material"),
                "database_search_terms": contract.get("database_search_terms") or [],
                "source_requirements": contract.get("source_requirements") or [],
                "parameter_requirements": contract.get("parameter_requirements") or [],
                "affected_baseline_records": [records[rid] for rid in affected_ids if rid in records],
            },
            "database_search": {
                "database": mapping_doc.get("brightway_database"),
                "status": status,
                "candidate_count": mapping.get("candidate_count", 0),
                "reason": mapping.get("reason"),
            },
            "required_source_fields": [
                "title", "author_or_organization", "publication_year", "doi_or_url",
                "geography", "technology", "functional_unit", "system_boundary",
                "quoted_or_located_parameter", "unit", "page_or_table", "limitations",
            ],
        }
        request_hash = sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        if not enabled and searcher is None:
            response = {"status": "search_not_requested", "content": ""}
        elif searcher is not None:
            response = searcher(payload)
        else:
            response = _llm_evidence_context(
                label=f"hitl_external_evidence_{scenario_id}",
                task="Search literature, EPDs, supplier documentation, and authoritative reports for the supplied strategy. Return source leads only. Distinguish source text from your interpretation; if not found, say so.",
                payload={"case": payload["case"], "hotspots": payload["scenario"]["affected_baseline_records"], "reviews_to_parameterize": [payload["scenario"]], "database_presearch_context": payload["database_search"]},
                model=model,
            )
        response = response if isinstance(response, dict) else {"content": str(response)}
        search_info = response.get("search_info") if isinstance(response.get("search_info"), dict) else {}
        search_results = search_info.get("search_results") if isinstance(search_info.get("search_results"), list) else []
        safe_results = []
        for item in search_results[:30]:
            if not isinstance(item, dict):
                continue
            safe_results.append({key: item.get(key) for key in ("title", "url", "source", "snippet", "published_date") if item.get(key) is not None})
        rows.append({
            "scenario_id": scenario_id,
            "contract_id": contract_id,
            "case_id": case_model.get("case_id"),
            "trigger": "database_search_completed_no_accepted_candidate",
            "request_sha256": request_hash,
            "database_candidate_count": mapping.get("candidate_count", 0),
            "search_status": response.get("status") or "returned",
            "retrieval_performed": bool(enabled or searcher is not None),
            "source_mode": response.get("source_mode") or search_info.get("source_mode") or "",
            "search_results": safe_results,
            "search_result_count": len(safe_results),
            "evidence_notes": str(response.get("content") or "")[:12000],
            "usage": response.get("usage") or {},
            "verification_status": "UNVERIFIED_HUMAN_REVIEW_REQUIRED",
            "calculation_input": False,
            "search_enabled": bool(enabled or searcher is not None),
            "blocker": "External search output is not a verified source or parameter; verify the underlying source and create an explicit expert-authored strategy version before quantification.",
        })
    return {
        "schema_version": "hitl_external_evidence_retrieval_v1",
        "case_id": case_model.get("case_id"),
        "retrieval_count": sum(bool(row["retrieval_performed"]) for row in rows),
        "candidate_gap_count": len(rows),
        "records": rows,
        "policy": "database-first; web results are unverified discovery leads and never calculation inputs",
    }

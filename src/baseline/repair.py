from __future__ import annotations

import json
from typing import Any

from src.llm.openai_compatible_client import call_openai_compatible_chat

from .schema import BaselineRowContract, CandidateEvaluation
from .utils import norm


def build_query_repair_audit(
    *,
    contracts: list[BaselineRowContract],
    evaluations: list[CandidateEvaluation],
    use_llm_query_expansion: bool,
    enable_search: bool = False,
) -> dict[str, Any]:
    accepted = {ev.record_id for ev in evaluations if ev.decision == "accept"}
    blocked = [c for c in contracts if c.requires_provider and c.record_id not in accepted]
    audit = {
        "schema_version": "lci_first_query_repair_audit_v1",
        "status": "not_needed" if not blocked else "needed",
        "repair_enabled": bool(use_llm_query_expansion),
        "records": [],
    }
    if not blocked or not use_llm_query_expansion:
        if blocked:
            audit["status"] = "skipped_disabled"
        return audit
    for contract in blocked:
        queries = _repair_queries(contract, enable_search=enable_search)
        audit["records"].append(
            {
                "record_id": contract.record_id,
                "status": "repair_queries_generated" if queries else "no_repair_queries",
                "repair_queries": queries,
                "contract_role": contract.chosen_role,
                "provider_family": contract.provider_family,
            }
        )
    audit["status"] = "attempted"
    return audit


def apply_repair_queries_to_contracts(
    *,
    contracts: list[BaselineRowContract],
    repair_audit: dict[str, Any],
) -> list[BaselineRowContract]:
    by_id = {
        str(item.get("record_id") or ""): [str(q) for q in item.get("repair_queries") or [] if q]
        for item in repair_audit.get("records") or []
        if isinstance(item, dict)
    }
    out: list[BaselineRowContract] = []
    for contract in contracts:
        queries = by_id.get(contract.record_id) or []
        if not queries:
            out.append(contract)
            continue
        existing: list[str] = []
        seen = {norm(q) for q in existing}
        for query in [*queries, *list(contract.retrieval_queries)]:
            if norm(query) not in seen:
                existing.append(query)
                seen.add(norm(query))
        copied = BaselineRowContract(**contract.to_dict())
        copied.retrieval_queries = existing[:12]
        copied.validation = {**copied.validation, "query_repair_applied": True}
        out.append(copied)
    return out


def _repair_queries(contract: BaselineRowContract, *, enable_search: bool) -> list[str]:
    llm_queries = _llm_repair_queries(contract, enable_search=enable_search)
    deterministic_queries = _deterministic_repair_queries(contract)
    return _dedupe([*deterministic_queries, *llm_queries])


def _llm_repair_queries(contract: BaselineRowContract, *, enable_search: bool) -> list[str]:
    prompt = {
        "task": "Generate database retrieval repair queries for an LCI row whose initial provider search failed.",
        "constraints": [
            "Do not propose a different LCA role.",
            "Do not propose a candidate directly; only retrieval query strings.",
            "Queries must preserve function, product family, and unit dimension.",
        ],
        "contract": contract.to_dict(),
        "output_schema": {"repair_queries": ["string"]},
    }
    result = call_openai_compatible_chat(
        messages=[
            {"role": "system", "content": "You generate strict LCA database search repair queries. Return JSON only."},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ],
        response_format_json=True,
        extra_payload={"enable_search": True} if enable_search else None,
    )
    data: Any = None
    if isinstance(result, dict):
        if result.get("ok") and isinstance(result.get("json"), dict):
            data = result.get("json")
        elif "repair_queries" in result:
            data = result
        elif isinstance(result.get("content"), str):
            try:
                parsed = json.loads(result.get("content") or "")
                data = parsed if isinstance(parsed, dict) else None
            except Exception:
                data = None
    elif isinstance(result, str):
        try:
            parsed = json.loads(result)
            data = parsed if isinstance(parsed, dict) else None
        except Exception:
            data = None
    if not isinstance(data, dict):
        return []
    raw = data.get("repair_queries")
    if not isinstance(raw, list):
        return []
    return [str(x).strip() for x in raw if str(x).strip()][:6]


def _deterministic_repair_queries(contract: BaselineRowContract) -> list[str]:
    family = norm(contract.provider_family)
    flow = contract.flow_name
    flow_l = norm(flow)
    provider_contract = contract.provider_family_contract if isinstance(contract.provider_family_contract, dict) else {}
    if "electricity" in family:
        route = norm(provider_contract.get("electricity_generation_route"))
        if route:
            queries = [
                f"electricity production, {route}",
                f"{route} electricity",
                "electricity, low voltage",
                flow,
            ]
            if route == "geothermal":
                queries.insert(0, "electricity production, deep geothermal")
            if route == "hydro":
                queries.insert(0, "electricity production, hydro")
            return _dedupe(queries)
        return ["market for electricity", "market group for electricity", flow]
    if "transport" in family:
        return ["transport, freight", "market for transport, freight", flow]
    if "fuel" in family or "gas" in family or "coal" in family:
        return ["market for fuel", "market for natural gas", "market for diesel", flow]
    if "water" in family:
        return ["market for tap water", "market for water", flow]
    if "waste_treatment_or_disposal" in family or "waste" in family:
        if any(term in flow_l for term in ("ash", "slag", "slags", "mineral waste", "inert waste")):
            return _dedupe([
                "treatment of inert waste, inert material landfill",
                "treatment of inert waste, sanitary landfill",
                "market for inert waste, for final disposal",
                "market for inert waste",
                "treatment of ash",
                "treatment of wood ash mixture, pure, sanitary landfill",
                "treatment of hard coal ash, residual material landfill",
                "treatment of bottom ash",
                "treatment of basic oxygen furnace secondary metallurgy slag, residual material landfill",
                "market for slag landfill",
                flow,
            ])
        if "wastewater" in flow_l or "waste water" in flow_l or "sewage" in flow_l:
            return ["treatment of wastewater", "market for wastewater treatment", "waste water treatment", "sewage treatment", flow]
        if "landfill" in flow_l:
            return ["process-specific burdens, sanitary landfill", "market for process-specific burdens, sanitary landfill", "treatment of inert waste, sanitary landfill", flow]
        if "inciner" in flow_l or "waste-to-energy" in flow_l or "waste to energy" in flow_l:
            return ["treatment of municipal solid waste, incineration", "waste incineration", flow]
    if flow:
        return [flow, f"market for {flow}", f"{flow} production"]
    return []


def _dedupe(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        key = norm(text)
        if key and key not in seen:
            out.append(text)
            seen.add(key)
    return out

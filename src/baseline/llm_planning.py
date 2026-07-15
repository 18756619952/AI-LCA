from __future__ import annotations

import json
import os
from typing import Any

from src.mapping.family_policies import explicit_electricity_generation_route
from src.mapping.provider_family_contracts import build_provider_family_contract
from src.llm.openai_compatible_client import call_openai_compatible_chat

from .schema import BaselineRowContract
from .utils import norm


PLANNER_FUNCTIONAL_PROXY_EQUIVALENTS = {
    "anthracite": {"hard coal", "hard coal, run-of-mine"},
    "hard coal": {"anthracite"},
    "trap rock": {"basalt", "diabase", "gabbro"},
    "basalt": {"trap rock", "diabase", "gabbro"},
    "diabase": {"trap rock", "basalt", "gabbro"},
    "gabbro": {"trap rock", "basalt", "diabase"},
}


def build_llm_mapping_plan(
    *,
    rows: list[Any],
    contracts: list[BaselineRowContract],
    case_context: dict[str, Any],
    source_profile: dict[str, Any],
    use_llm: bool,
    enable_search: bool = False,
) -> dict[str, Any]:
    audit = {
        "schema_version": "baseline_llm_mapping_plan_v1",
        "llm_requested": bool(use_llm),
        "status": "skipped_disabled",
        "records": [],
    }
    if not use_llm:
        return audit
    planning_rows = [c for c in contracts if c.requires_provider or c.requires_biosphere]
    if not planning_rows:
        audit["status"] = "not_needed"
        return audit

    row_by_id = {
        str((row.to_dict() if hasattr(row, "to_dict") else dict(row)).get("record_id") or ""):
        (row.to_dict() if hasattr(row, "to_dict") else dict(row))
        for row in rows
    }
    compact_rows = []
    for contract in planning_rows:
        row = row_by_id.get(contract.record_id) or {}
        compact_rows.append(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "amount": row.get("amount"),
                "unit": row.get("unit"),
                "direction": row.get("direction"),
                "flow_type": row.get("flow_type"),
                "category": row.get("category"),
                "stage": row.get("stage"),
                "chosen_role": contract.chosen_role,
                "provider_family": contract.provider_family,
                "unit_dimension": contract.unit_dimension,
                "existing_queries": list(contract.retrieval_queries or []),
            }
        )
    batch_size = _env_int("BASELINE_LLM_MAPPING_PLAN_BATCH_SIZE", 8)
    batch_records = []
    failures = []
    for start in range(0, len(compact_rows), max(1, batch_size)):
        batch = compact_rows[start:start + max(1, batch_size)]
        result = _call_mapping_plan_batch(
            batch=batch,
            case_context=case_context,
            source_profile=source_profile,
            enable_search=enable_search,
        )
        if result.get("ok"):
            batch_records.extend(result.get("records") or [])
        else:
            retry = _call_mapping_plan_batch(
                batch=batch,
                case_context=case_context,
                source_profile=source_profile,
                enable_search=False,
                retry=True,
            )
            if retry.get("ok"):
                batch_records.extend(retry.get("records") or [])
            else:
                failures.append({
                    "batch_start": start,
                    "record_ids": [x.get("record_id") for x in batch],
                    "error": result.get("error") or retry.get("error") or "invalid_response",
                })
    records = batch_records
    cleaned = []
    valid_ids = {c.record_id for c in planning_rows}
    for item in records:
        if not isinstance(item, dict):
            continue
        rid = str(item.get("record_id") or "").strip()
        if rid not in valid_ids:
            continue
        cleaned.append(_clean_plan_record(item, rid))
    audit["records"] = cleaned
    if cleaned and failures:
        audit["status"] = "planned_partial"
        audit["failures"] = failures
    elif cleaned:
        audit["status"] = "planned"
    else:
        audit["status"] = "llm_invalid_response"
        audit["failures"] = failures
    return audit


def _call_mapping_plan_batch(
    *,
    batch: list[dict[str, Any]],
    case_context: dict[str, Any],
    source_profile: dict[str, Any],
    enable_search: bool,
    retry: bool = False,
) -> dict[str, Any]:
    prompt = {
        "task": "For each ordinary foreground LCI row, produce a semantic baseline mapping plan.",
        "instructions": [
            "Do not use case-specific row ids as answers; reason from the row text, unit, direction, role, and case boundary.",
            "For technosphere rows, generate ecoinvent-style retrieval queries and target reference product terms.",
            "For biosphere rows, provide canonical elementary-flow names and compartments when inferable.",
            "For internal connectors or zero-burden rows, return no provider queries.",
            "Do not invent external GWP factors or source residual factors.",
            "Return JSON only with top-level records array.",
        ],
        "output_schema": {
            "records": [
                {
                    "record_id": "string",
                    "mapping_intent": "provider|biosphere|exclude|uncertain",
                    "retrieval_queries": ["string"],
                    "target_reference_product": "string",
                    "required_identity_terms": ["string"],
                    "forbidden_candidate_terms": ["string"],
                    "biosphere_flow_name": "string",
                    "biosphere_compartment": "string",
                    "rationale": "string",
                    "confidence": "high|medium|low",
                }
            ]
        },
        "case_context": case_context,
        "source_profile_summary": {
            "functional_unit": source_profile.get("functional_unit"),
            "system_boundary": source_profile.get("system_boundary"),
            "target_metric": source_profile.get("target_metric"),
            "target_location": source_profile.get("target_location"),
        },
        "rows": batch,
    }
    try:
        result = call_openai_compatible_chat(
            messages=[
                {"role": "system", "content": "You are an LCA database mapping planner. Return strict JSON only."},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            response_format_json=True,
            extra_payload={"enable_search": True} if enable_search else None,
        )
    except Exception as exc:
        return {"ok": False, "error": repr(exc), "records": []}
    data = result.get("json") if isinstance(result, dict) and result.get("ok") else None
    if not isinstance(data, dict):
        return {"ok": False, "error": result.get("error") if isinstance(result, dict) else "invalid_response", "records": []}
    records = data.get("records")
    if not isinstance(records, list):
        return {"ok": False, "error": "llm_missing_records", "records": []}
    return {"ok": True, "records": records, "retry": retry}


def _clean_plan_record(item: dict[str, Any], rid: str) -> dict[str, Any]:
    return {
        "record_id": rid,
        "mapping_intent": str(item.get("mapping_intent") or "").strip(),
        "retrieval_queries": _clean_list(item.get("retrieval_queries"), limit=8),
        "target_reference_product": str(item.get("target_reference_product") or "").strip(),
        "required_identity_terms": _clean_list(item.get("required_identity_terms"), limit=8),
        "forbidden_candidate_terms": _clean_list(item.get("forbidden_candidate_terms"), limit=10),
        "biosphere_flow_name": str(item.get("biosphere_flow_name") or "").strip(),
        "biosphere_compartment": str(item.get("biosphere_compartment") or "").strip(),
        "rationale": str(item.get("rationale") or "").strip(),
        "confidence": str(item.get("confidence") or "").strip(),
    }


def apply_llm_mapping_plan_to_contracts(
    *,
    contracts: list[BaselineRowContract],
    llm_plan: dict[str, Any],
) -> list[BaselineRowContract]:
    if llm_plan.get("status") not in {"planned", "planned_partial"}:
        return contracts
    by_id = {
        str(item.get("record_id") or ""): item
        for item in llm_plan.get("records") or []
        if isinstance(item, dict)
    }
    out: list[BaselineRowContract] = []
    for contract in contracts:
        plan = by_id.get(contract.record_id)
        if not plan:
            out.append(contract)
            continue
        copied = BaselineRowContract(**contract.to_dict())
        llm_queries = _dedupe(
            _specific_llm_queries_for_contract(
                [
                    *list(plan.get("retrieval_queries") or []),
                    plan.get("target_reference_product") or "",
                ],
                contract=copied,
                plan=plan,
            )
        )
        queries = _dedupe([*llm_queries, *list(copied.retrieval_queries or [])])
        if queries and copied.requires_provider:
            copied.retrieval_queries = queries[:12]
        provider_contract = dict(copied.provider_family_contract or {})
        plan_required = _dedupe([
            term for term in list(plan.get("required_identity_terms") or [])
            if not _non_product_identity_context_term(term)
        ])
        _apply_plan_family_refinement(copied, provider_contract, plan)
        if _llm_transport_plan_conflicts_with_energy_fuel_contract(contract, copied, provider_contract):
            copied.provider_family = contract.provider_family
            provider_contract = dict(contract.provider_family_contract or {})
            provider_contract["llm_transport_plan_ignored_for_energy_fuel_row"] = True
        plan_required = _filter_role_context_required_terms(
            plan_required,
            contract=copied,
            provider_contract=provider_contract,
        )
        plan_required = _normalize_synonymous_required_terms(plan_required)
        if copied.requires_provider:
            refined_queries = _dedupe([
                *llm_queries,
                *list(provider_contract.get("retrieval_queries") or []),
                *list(provider_contract.get("canonical_targets") or []),
                *list(copied.retrieval_queries or []),
            ])
            refined_queries = _boost_functional_proxy_queries(
                refined_queries,
                contract=copied,
                provider_contract=provider_contract,
            )
            refined_queries = _filter_queries_for_refined_contract(
                refined_queries,
                contract=copied,
                provider_contract=provider_contract,
            )
            if refined_queries:
                copied.retrieval_queries = refined_queries[:12]
            refined_allowed = _dedupe([
                *list(copied.allowed_provider_family_terms or []),
                *list(provider_contract.get("allowed_provider_family_terms") or []),
            ])
            if refined_allowed:
                copied.allowed_provider_family_terms = refined_allowed
        if _refined_contract_controls_identity(provider_contract):
            required = _dedupe(list(provider_contract.get("required_identity_terms") or []))
        elif _deterministic_contract_controls_identity(provider_contract, copied):
            required = _dedupe(list(provider_contract.get("required_identity_terms") or []))
        elif plan_required:
            # The minimal no-domain contract often contains noisy source-table
            # words such as "produced", "total", or "additive". When the LLM
            # supplies a semantic identity, it should replace those hard gates
            # rather than make them stricter.
            required = plan_required
        else:
            required = _dedupe(list(provider_contract.get("required_identity_terms") or []))
        forbidden = _filter_role_context_forbidden_terms(
            _filter_conflicting_forbidden_terms(_dedupe([
            *list(provider_contract.get("forbidden_provider_family_terms") or provider_contract.get("forbidden_terms") or []),
            *list(plan.get("forbidden_candidate_terms") or []),
            ]), required_terms=required, target=str(plan.get("target_reference_product") or ""), provider_contract=provider_contract),
            contract=copied,
            provider_contract=provider_contract,
        )
        if required:
            provider_contract["required_identity_terms"] = required
            copied.allowed_provider_family_terms = _dedupe([*copied.allowed_provider_family_terms, *required])
        provider_contract["forbidden_provider_family_terms"] = forbidden
        merged_forbidden = _filter_role_context_forbidden_terms(
            _filter_conflicting_forbidden_terms(
                _dedupe([*list(copied.forbidden_candidate_patterns or []), *forbidden]),
                required_terms=required,
                target=str(plan.get("target_reference_product") or ""),
                provider_contract=provider_contract,
            ),
            contract=copied,
            provider_contract=provider_contract,
        )
        copied.forbidden_candidate_patterns = merged_forbidden
        if plan.get("target_reference_product"):
            provider_contract["llm_target_reference_product"] = plan.get("target_reference_product")
        provider_contract["llm_mapping_plan"] = {
            "mapping_intent": plan.get("mapping_intent"),
            "rationale": plan.get("rationale"),
            "confidence": plan.get("confidence"),
        }
        copied.provider_family_contract = provider_contract
        copied.validation = {
            **copied.validation,
            "llm_mapping_plan_applied": True,
            "llm_mapping_intent": plan.get("mapping_intent"),
            "llm_mapping_confidence": plan.get("confidence"),
            "llm_mapping_rationale": plan.get("rationale"),
            "llm_biosphere_flow_name": plan.get("biosphere_flow_name"),
            "llm_biosphere_compartment": plan.get("biosphere_compartment"),
        }
        out.append(copied)
    return out


def _filter_queries_for_refined_contract(
    queries: list[str],
    *,
    contract: BaselineRowContract,
    provider_contract: dict[str, Any],
    ) -> list[str]:
    family = norm(provider_contract.get("flow_family") or contract.provider_family)
    unit_dimension = norm(getattr(contract, "unit_dimension", ""))
    if family in {"electricity", "electricity_grid_mix"} or "electricity" in family:
        service_queries = list(provider_contract.get("retrieval_queries") or provider_contract.get("canonical_targets") or [])
        non_electric_energy_terms = (
            "market for natural gas",
            "market for fuel",
            "market for diesel",
            "natural gas production",
            "diesel production",
            "fuel production",
            "natural gas, high pressure",
            "natural gas, low pressure",
            "market for propane",
            "market for liquefied petroleum gas",
        )
        electricity_terms = (
            "electricity",
            "power",
            "grid",
            "voltage",
            "cogeneration",
            "combined heat and power",
            "chp",
        )
        out: list[str] = []
        for query in [*service_queries, *queries]:
            q = norm(query)
            if any(term in q for term in non_electric_energy_terms) and not any(term in q for term in electricity_terms):
                continue
            out.append(query)
        return _dedupe(out)
    if family == "heat_or_steam_utility":
        service_queries = list(provider_contract.get("retrieval_queries") or provider_contract.get("canonical_targets") or [])
        material_market_terms = (
            "market for natural gas",
            "market for fuel",
            "market for diesel",
            "natural gas production",
            "diesel production",
            "fuel production",
            "natural gas, high pressure",
            "natural gas, low pressure",
        )
        service_terms = (
            "heat",
            "steam",
            "thermal",
            "industrial furnace",
            "boiler",
        )
        out: list[str] = []
        for query in [*service_queries, *queries]:
            q = norm(query)
            if any(term in q for term in material_market_terms) and not any(term in q for term in service_terms):
                continue
            out.append(query)
        return _dedupe(out)
    service_terms = (
        "transport",
        "freight",
        "pipeline",
        "lorry",
        "truck",
        "rail",
        "train",
        "barge",
        "ship",
        "waterway",
        "ton kilometer",
        "tonne-km",
        "tkm",
    )
    if family != "freight_transport" and unit_dimension != "transport_service":
        flow = norm(getattr(contract, "flow_name", ""))
        source_mentions_transport = any(term in flow for term in service_terms)
        material_or_chemical_family = any(term in family for term in (
            "chemical",
            "material",
            "mineral",
            "metal",
            "bitumen",
            "industrial_gas",
        ))
        if unit_dimension in {"mass", "volume"} and not source_mentions_transport and (
            material_or_chemical_family or _looks_like_commodity_inorganic_chemical(flow)
        ):
            filtered = [
                query
                for query in queries
                if not any(term in norm(query) for term in service_terms)
            ]
            return _dedupe(filtered or queries)
        return queries
    material_market_terms = (
        "market for natural gas",
        "market for fuel",
        "market for diesel",
        "natural gas production",
        "diesel production",
        "fuel production",
    )
    out: list[str] = []
    for query in queries:
        q = norm(query)
        if any(term in q for term in material_market_terms) and not any(term in q for term in service_terms):
            continue
        out.append(query)
    return _dedupe(out)


def _boost_functional_proxy_queries(
    queries: list[str],
    *,
    contract: BaselineRowContract,
    provider_contract: dict[str, Any],
) -> list[str]:
    identity_text = norm(" ".join([
        contract.flow_name,
        str(provider_contract.get("llm_target_reference_product") or ""),
        " ".join(str(x) for x in provider_contract.get("required_identity_terms") or []),
    ]))
    boosted: list[str] = []
    if "coke breeze" in identity_text:
        boosted.extend(["coke breeze", "market for coke", "coke"])
    if "anthracite" in identity_text:
        boosted.extend(["market for hard coal", "hard coal", "hard coal, run-of-mine"])
    if any(term in identity_text for term in ("trap rock", "basalt", "diabase", "gabbro")):
        boosted.extend(["market for basalt", "basalt quarry operation", "basalt", "diabase", "gabbro", "trap rock"])
    if _looks_like_silica_or_silicate_identity(identity_text):
        boosted.extend(["market for activated silica", "activated silica", "silica gel", "silica sand"])
    return _dedupe([*boosted, *queries])


def _looks_like_silica_or_silicate_identity(text: str) -> bool:
    value = norm(text)
    return any(
        term in value
        for term in (
            "silica gel",
            "activated silica",
            "silica fume",
            "silica support",
            "silica adsorbent",
            "silicon dioxide",
            "sio2",
        )
    )


def _specific_llm_queries_for_contract(
    queries: list[Any],
    *,
    contract: BaselineRowContract,
    plan: dict[str, Any],
) -> list[str]:
    out: list[str] = []
    generic = {
        "market for chemical",
        "market for chemical, organic",
        "market for chemical, inorganic",
        "chemical, organic",
        "chemical, inorganic",
        "market for fuel",
        "market for natural gas",
        "market for diesel",
        "market for municipal solid waste",
        "treatment of municipal solid waste, incineration",
        "municipal solid waste",
    }
    plan_identity = norm(" ".join([
        str(plan.get("target_reference_product") or ""),
        " ".join(str(x) for x in plan.get("required_identity_terms") or []),
    ]))
    family = norm(getattr(contract, "provider_family", ""))
    for query in queries:
        text = str(query or "").strip()
        key = norm(text)
        if not key:
            continue
        if key in generic and _llm_plan_has_more_specific_identity(plan_identity, family=family):
            continue
        out.append(text)
    return _dedupe(out)


def _llm_plan_has_more_specific_identity(identity: str, *, family: str) -> bool:
    if not identity:
        return False
    if any(term in identity for term in (
        "limestone",
        "calcium carbonate",
        "gypsum",
        "kaolin",
        "sludge",
        "wastewater",
        "paper production",
        "retention aid",
        "rosin size",
        "sizing agent",
        "optical brightener",
        "transport",
        "freight",
        "pipeline",
    )):
        return True
    return family not in {"", "generic_technosphere_input", "aggregate_chemical_input"}


def _llm_transport_plan_conflicts_with_energy_fuel_contract(
    original: BaselineRowContract,
    copied: BaselineRowContract,
    provider_contract: dict[str, Any],
) -> bool:
    if norm(getattr(original, "unit_dimension", "")) != "energy":
        return False
    original_family = norm(getattr(original, "provider_family", ""))
    original_role = norm(getattr(original, "chosen_role", ""))
    if original_family not in {"fuel_supply", "fuel_or_energy_carrier_input"} and "fuel_supply" not in original_role:
        return False
    refined_family = norm(provider_contract.get("flow_family") or copied.provider_family)
    return "transport" in refined_family


def _apply_plan_family_refinement(
    contract: BaselineRowContract,
    provider_contract: dict[str, Any],
    plan: dict[str, Any],
) -> None:
    text = norm(" ".join([
        contract.flow_name,
        str(plan.get("target_reference_product") or ""),
        " ".join(str(x) for x in plan.get("retrieval_queries") or []),
        " ".join(str(x) for x in plan.get("required_identity_terms") or []),
        _positive_plan_rationale_for_family_refinement(plan),
    ]))
    if _looks_like_silica_or_silicate_identity(text):
        silica = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "chemical_input",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "silica_or_silicate_chemical",
                "flow_family": "commodity_chemical",
                "secondary_family": "silica_or_silicate_chemical",
                "flow_identity": contract.flow_name,
            },
        )
        if silica:
            contract.provider_family = "commodity_chemical"
            provider_contract.clear()
            provider_contract.update(silica)
            provider_contract["llm_refined_from_silica_or_silicate_identity"] = True
    elif _looks_like_electricity_input(text, contract=contract):
        electricity = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "energy_input",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "electricity_grid_mix",
                "flow_family": "electricity_grid_mix",
                "flow_identity": "electricity",
            },
        )
        if electricity:
            contract.provider_family = "electricity"
            provider_contract.clear()
            provider_contract.update(electricity)
            electricity_queries = [
                "market group for electricity, medium voltage",
                "market for electricity, medium voltage",
                "market group for electricity, low voltage",
                "market for electricity, low voltage",
                "electricity, medium voltage",
                "electricity",
            ]
            provider_contract["canonical_targets"] = _dedupe([
                *electricity_queries,
                *list(provider_contract.get("canonical_targets") or []),
            ])
            provider_contract["retrieval_queries"] = _dedupe([
                *electricity_queries,
                *list(provider_contract.get("retrieval_queries") or []),
            ])
            provider_contract["required_identity_terms"] = ["electricity"]
            provider_contract["allowed_provider_family_terms"] = _dedupe([
                *list(provider_contract.get("allowed_provider_family_terms") or []),
                "electricity",
                "market for electricity",
                "market group for electricity",
                "power",
                "voltage",
            ])
            provider_contract["forbidden_provider_family_terms"] = _dedupe([
                *list(provider_contract.get("forbidden_provider_family_terms") or []),
                "market for fuel",
                "market for natural gas",
                "natural gas production",
                "market for diesel",
                "diesel production",
                "fuel production",
            ])
            provider_contract["llm_refined_from_electricity_input"] = True
    elif _looks_like_transport_service(text, contract=contract):
        transport = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "transport",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "freight_transport",
                "flow_family": "freight_transport",
                "flow_identity": contract.flow_name,
            },
        )
        if transport:
            contract.provider_family = "freight_transport"
            provider_contract.clear()
            provider_contract.update(transport)
            provider_contract["flow_family"] = "freight_transport"
            provider_contract["primary_family"] = "transport"
            provider_contract["secondary_family"] = "freight_transport"
            provider_contract["unit_dimensions"] = ["transport_service"]
            provider_contract["direct_allowed"] = True
            provider_contract["proxy_policy"] = "minimal_transport_contract"
            provider_contract["aggregate_flow"] = False
            provider_contract["aggregate_flow_audit"] = None
            provider_contract["aggregate_proxy_policy"] = ""
            provider_contract["exact_aggregate_provider_terms"] = []
            provider_contract["component_proxy_terms"] = []
            provider_contract["central_proxy_strategy"] = ""
            provider_contract["sensitivity_proxy_candidates"] = []
            provider_contract["required_identity_terms"] = _dedupe([
                *list(provider_contract.get("required_identity_terms") or []),
                "transport",
                "freight",
            ])
            provider_contract["allowed_provider_family_terms"] = _dedupe([
                *list(provider_contract.get("allowed_provider_family_terms") or []),
                "transport",
                "freight",
                "lorry",
                "truck",
                "rail",
                "ship",
                "pipeline",
                "ton kilometer",
            ])
            provider_contract["forbidden_provider_family_terms"] = _dedupe([
                *list(provider_contract.get("forbidden_provider_family_terms") or []),
                "natural gas production",
                "market for natural gas",
                "fuel production",
            ])
            provider_contract["llm_refined_from_transport_service"] = True
    elif any(x in text for x in ("treatment of", "wastewater", "waste water", "sewage", "sludge", "biowaste", "solid waste", "industrial composting", "landfill", "incineration")):
        contract.provider_family = "waste_treatment_or_disposal"
        provider_contract["flow_family"] = "waste_treatment_or_disposal"
        provider_contract["primary_family"] = "waste"
        provider_contract["secondary_family"] = provider_contract.get("secondary_family") or "waste_treatment"
        provider_contract["route_type"] = "waste_treatment_service"
        provider_contract["unit_dimensions"] = provider_contract.get("unit_dimensions") or ["mass", "volume"]
        provider_contract["allowed_provider_family_terms"] = _dedupe([
            *list(provider_contract.get("allowed_provider_family_terms") or []),
            "waste",
            "treatment",
            "biowaste",
            "wastewater",
            "composting",
            "landfill",
            "incineration",
            "sludge",
        ])
        if any(x in text for x in ("wastewater", "waste water", "sewage", "effluent")):
            wastewater_queries = [
                "treatment of wastewater, average, wastewater treatment",
                "wastewater, average",
                "wastewater treatment",
            ]
            provider_contract["retrieval_queries"] = _dedupe([
                *wastewater_queries,
                *list(provider_contract.get("retrieval_queries") or []),
            ])
            provider_contract["canonical_targets"] = _dedupe([
                "wastewater, average",
                *list(provider_contract.get("canonical_targets") or []),
            ])
            provider_contract["required_identity_terms"] = ["wastewater"]
            provider_contract["llm_refined_from_wastewater_treatment"] = True
        if "sludge" in text and any(x in text for x in ("paper", "pulp", "paperboard", "board")):
            sludge_queries = [
                "treatment of sludge from pulp and paper production, sanitary landfill",
                "market for sludge from pulp and paper production",
                "sludge from pulp and paper production",
                "sludge treatment",
            ]
            provider_contract["retrieval_queries"] = _dedupe([
                *sludge_queries,
                *list(provider_contract.get("retrieval_queries") or []),
            ])
            provider_contract["canonical_targets"] = _dedupe([
                "sludge from pulp and paper production",
                *list(provider_contract.get("canonical_targets") or []),
            ])
            provider_contract["required_identity_terms"] = ["sludge"]
            provider_contract["llm_refined_from_paper_sludge_treatment"] = True
    elif _source_row_is_heat_or_steam_utility(contract):
        heat = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "utility_input",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "heat_or_steam_utility",
                "flow_family": "heat_or_steam_utility",
                "flow_identity": contract.flow_name,
            },
        )
        if heat:
            contract.provider_family = "heat_or_steam_utility"
            provider_contract.clear()
            provider_contract.update(heat)
            provider_contract["llm_refined_from_source_heat_or_steam_utility"] = True
    elif _looks_like_fuel_input(text, contract=contract):
        fuel = _fuel_identity_from_text(contract.flow_name) or _fuel_identity_from_text(text)
        if fuel:
            contract.provider_family = "fuel_or_energy_carrier_input"
            provider_contract["flow_family"] = "fuel_or_energy_carrier_input"
            provider_contract["primary_family"] = "energy"
            provider_contract["secondary_family"] = "gaseous_fuel" if fuel in {"propane", "liquefied petroleum gas", "natural gas"} else "liquid_fuel"
            provider_contract["route_type"] = "technosphere_provider"
            provider_contract["unit_dimensions"] = ["energy", "mass", "volume"]
            provider_contract["required_identity_terms"] = [fuel]
            targets = [f"market for {fuel}", fuel]
            if fuel == "propane":
                targets.extend(["market for liquefied petroleum gas", "liquefied petroleum gas", "lpg"])
            provider_contract["canonical_targets"] = _dedupe(targets)
            provider_contract["retrieval_queries"] = _dedupe(targets)
            provider_contract["allowed_provider_family_terms"] = _dedupe([
                fuel,
                "fuel",
                "market for",
                "liquefied petroleum gas" if fuel == "propane" else "",
                "lpg" if fuel == "propane" else "",
            ])
            provider_contract["forbidden_provider_family_terms"] = _dedupe([
                "transport",
                "vehicle",
                "passenger car",
                "waste treatment",
            ])
            provider_contract["llm_refined_from_fuel_input"] = True
    elif _looks_like_industrial_gas_input(text, contract=contract):
        gas = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "industrial_gas_input",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "industrial_gas_input",
                "flow_family": "industrial_gas_input",
                "flow_identity": contract.flow_name,
            },
        )
        if gas:
            contract.provider_family = "industrial_gas"
            provider_contract.clear()
            provider_contract.update(gas)
            target_gas = _industrial_gas_identity(contract.flow_name)
            if target_gas:
                provider_contract["required_identity_terms"] = [target_gas]
                provider_contract["canonical_targets"] = [
                    f"market for {target_gas}",
                    f"{target_gas} production",
                    target_gas,
                ]
                provider_contract["retrieval_queries"] = [
                    f"market for {target_gas}",
                    f"{target_gas} production",
                    target_gas,
                ]
            provider_contract["llm_refined_from_industrial_gas_input"] = True
    elif _looks_like_named_mineral_additive(text, contract=contract):
        mineral = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "mineral_additive",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "bulk_mineral_feedstock",
                "flow_family": "bulk_mineral_feedstock",
                "flow_identity": contract.flow_name,
            },
        )
        if mineral:
            contract.provider_family = "bulk_mineral_feedstock"
            provider_contract.clear()
            provider_contract.update(mineral)
            mineral_identity = _named_mineral_identity(text)
            if mineral_identity:
                provider_contract["required_identity_terms"] = [mineral_identity]
                provider_contract["canonical_targets"] = _dedupe([
                    f"market for {mineral_identity}, crushed, washed" if mineral_identity == "limestone" else "",
                    f"market for {mineral_identity}, crushed" if mineral_identity == "limestone" else "",
                    f"market for {mineral_identity}",
                    mineral_identity,
                    *list(provider_contract.get("canonical_targets") or []),
                ])
                provider_contract["retrieval_queries"] = _dedupe([
                    f"market for {mineral_identity}, crushed, washed" if mineral_identity == "limestone" else "",
                    f"market for {mineral_identity}, crushed" if mineral_identity == "limestone" else "",
                    f"market for {mineral_identity}",
                    mineral_identity,
                    *list(provider_contract.get("retrieval_queries") or []),
                ])
                provider_contract["allowed_provider_family_terms"] = _dedupe([
                    *list(provider_contract.get("allowed_provider_family_terms") or []),
                    mineral_identity,
                    "calcium carbonate" if mineral_identity == "limestone" else "",
                    "crushed",
                    "washed",
                ])
                provider_contract["forbidden_provider_family_terms"] = _dedupe([
                    *list(provider_contract.get("forbidden_provider_family_terms") or []),
                    "chemical, organic",
                    "market for chemical, organic",
                    "chemical, inorganic",
                    "market for chemical, inorganic",
                ])
            provider_contract["llm_refined_from_named_mineral_additive"] = True
    elif _electricity_generation_route(text):
        route = _electricity_generation_route(text)
        routed = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "energy_input",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "electricity_grid_mix",
                "flow_family": "electricity_grid_mix",
                "flow_identity": f"electricity {route}",
            },
        )
        if routed:
            contract.provider_family = "electricity"
            provider_contract.clear()
            provider_contract.update(routed)
            provider_contract["llm_refined_from_electricity_generation_route"] = True
    elif _looks_like_metal_catalyst_or_reagent(text):
        metal = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "catalyst_material",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "metal_or_metal_catalyst",
                "flow_family": "metal_or_metal_catalyst",
                "flow_identity": contract.flow_name,
            },
        )
        if metal:
            contract.provider_family = "metal_or_metal_catalyst"
            provider_contract.clear()
            provider_contract.update(metal)
            provider_contract["llm_refined_from_metal_catalyst_or_reagent"] = True
    elif _looks_like_steelmaking_ferroalloy_input(text, contract=contract):
        ferroalloy = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "material_input",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "steelmaking_ferroalloy_input",
                "flow_family": "steelmaking_ferroalloy_input",
                "flow_identity": contract.flow_name,
            },
        )
        if ferroalloy:
            contract.provider_family = "metal_or_metal_catalyst"
            provider_contract.clear()
            provider_contract.update(ferroalloy)
            provider_contract["llm_refined_from_steelmaking_ferroalloy_input"] = True
    elif _looks_like_carbon_graphite_electrode_input(text, contract=contract):
        electrode = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "material_input",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "carbon_graphite_electrode",
                "flow_family": "carbon_graphite_electrode",
                "flow_identity": contract.flow_name,
            },
        )
        if electrode:
            contract.provider_family = "carbon_graphite_electrode"
            provider_contract.clear()
            provider_contract.update(electrode)
            provider_contract["llm_refined_from_carbon_graphite_electrode_input"] = True
    elif _looks_like_process_catalyst_or_reagent(text):
        reagent = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "catalyst_input",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "process_reagent_or_catalyst",
                "flow_family": "process_reagent_or_catalyst",
                "flow_identity": contract.flow_name,
            },
        )
        if reagent:
            contract.provider_family = "catalyst_or_process_reagent"
            provider_contract.clear()
            provider_contract.update(reagent)
            provider_contract["required_identity_terms"] = ["catalyst"]
            provider_contract["llm_refined_from_process_catalyst_or_reagent"] = True
    elif _looks_like_commodity_inorganic_chemical(text):
        inorganic = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "chemical_input",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "commodity_inorganic_chemical",
                "flow_family": "commodity_inorganic_chemical",
                "flow_identity": contract.flow_name,
            },
        )
        if inorganic:
            contract.provider_family = "commodity_chemical"
            provider_contract.clear()
            provider_contract.update(inorganic)
            provider_contract["llm_refined_from_commodity_inorganic_chemical"] = True
    elif _looks_like_fuel_supply(text):
        fuel = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "energy_input",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "fuel_or_energy_carrier_input",
                "flow_family": "fuel_or_energy_carrier_input",
                "flow_identity": contract.flow_name,
            },
        )
        if fuel:
            contract.provider_family = "fuel_supply"
            provider_contract.clear()
            provider_contract.update(fuel)
            provider_contract["llm_refined_from_fuel_supply"] = True
    elif _looks_like_natural_extract_or_cleaning_chemical(text):
        aggregate = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "chemical_input",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "generic_chemical_aggregate",
                "flow_family": "generic_chemical_aggregate",
                "flow_identity": contract.flow_name,
            },
        )
        if aggregate:
            contract.provider_family = "aggregate_chemical_input"
            provider_contract.clear()
            provider_contract.update(aggregate)
            provider_contract["llm_refined_from_natural_extract_or_cleaning_chemical"] = True
    elif _looks_like_pulp_or_paper_feedstock(text):
        pulp = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "fiber_input",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "pulp_or_paper_feedstock",
                "flow_family": "pulp_or_paper_feedstock",
                "flow_identity": contract.flow_name,
            },
        )
        if pulp:
            contract.provider_family = "pulp_or_paper_feedstock"
            provider_contract.clear()
            provider_contract.update(pulp)
            provider_contract["llm_refined_from_pulp_or_paper_feedstock"] = True
    elif _looks_like_paper_chemical_aggregate(text):
        paper_chem = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "chemical_input",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "paper_chemical_generic_aggregate",
                "flow_family": "paper_chemical_generic_aggregate",
                "flow_identity": contract.flow_name,
            },
        )
        if paper_chem:
            contract.provider_family = "paper_chemical_auxiliary"
            provider_contract.clear()
            provider_contract.update(paper_chem)
            provider_contract["retrieval_queries"] = _dedupe([
                "market for retention aid, for paper production",
                "market for rosin size, for paper production",
                "market for alkylketene dimer sizing agent, for paper production",
                "market for optical brighteners, for paper production",
                "paper production chemicals",
                *list(provider_contract.get("retrieval_queries") or []),
            ])
            provider_contract["allowed_provider_family_terms"] = _dedupe([
                *list(provider_contract.get("allowed_provider_family_terms") or []),
                "paper production",
                "retention aid",
                "rosin size",
                "sizing agent",
                "optical brighteners",
            ])
            provider_contract["forbidden_provider_family_terms"] = _dedupe([
                *list(provider_contract.get("forbidden_provider_family_terms") or []),
                "chemical, organic",
                "market for chemical, organic",
            ])
            provider_contract["llm_refined_from_paper_chemical_aggregate"] = True
    elif _looks_like_packaging_material_aggregate(text):
        packaging = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "packaging_material",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "packaging_material_aggregate",
                "flow_family": "packaging_material_aggregate",
                "flow_identity": contract.flow_name,
            },
        )
        if packaging:
            contract.provider_family = "aggregate_packaging_material_input"
            provider_contract.clear()
            provider_contract.update(packaging)
            provider_contract["llm_refined_from_packaging_material_aggregate"] = True
    elif _looks_like_unspecified_process_chemical(text):
        aggregate = build_provider_family_contract(
            {
                "record_id": contract.record_id,
                "flow_name": contract.flow_name,
                "unit": "",
                "category": "chemical_input",
                "flow_type": "technosphere_input",
            },
            {
                "semantic_class": "generic_chemical_aggregate",
                "flow_family": "generic_chemical_aggregate",
                "flow_identity": contract.flow_name,
            },
        )
        if aggregate:
            contract.provider_family = "aggregate_chemical_input"
            provider_contract.clear()
            provider_contract.update(aggregate)
            provider_contract["llm_refined_from_unspecified_process_chemical"] = True


def _clean_list(value: Any, *, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    return _dedupe([str(x).strip() for x in value if str(x).strip()])[:limit]


def _positive_plan_rationale_for_family_refinement(plan: dict[str, Any]) -> str:
    rationale = str(plan.get("rationale") or "").strip()
    if not rationale:
        return ""
    negative_terms = {
        "battery",
        "li-ion",
        "lithium",
        "lithium-ion",
        "lithium ion",
        "negative electrode",
        "positive electrode",
        "anode",
        "cathode",
        "lic6",
    }
    explicit_forbidden = {
        term
        for term in (norm(term) for term in list(plan.get("forbidden_candidate_terms") or []))
        if len(term) >= 4
    }
    rationale_key = norm(rationale)
    if any(term in rationale_key for term in negative_terms):
        return ""
    if any(_family_refinement_forbidden_phrase_present(rationale_key, term) for term in explicit_forbidden):
        return ""
    return rationale


def _family_refinement_forbidden_phrase_present(text: str, term: str) -> bool:
    if not text or not term:
        return False
    if " " in term:
        return term in text
    return term in set(text.split())


def _dedupe(values: list[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        key = norm(text)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def _normalize_synonymous_required_terms(values: list[str]) -> list[str]:
    keys = {norm(v) for v in values}
    out: list[str] = []
    for value in values:
        key = norm(value)
        if key == "pvc" and ("polyvinyl chloride" in keys or "polyvinylchloride" in keys):
            continue
        if key == "polyvinylchloride" and "polyvinyl chloride" in keys:
            continue
        out.append(value)
    return _dedupe(out)


def _looks_like_unspecified_process_chemical(text: str) -> bool:
    key = norm(text)
    if not key:
        return False
    markers = {
        "defoamer",
        "defoamers",
        "defoamant",
        "defoamants",
        "anti foam",
        "anti-foam",
        "antifoam",
        "antifoaming agent",
        "refining agent",
        "process additive",
        "chemical additive",
        "additive",
        "additives",
        "auxiliary chemical",
        "auxiliary chemicals",
        "process chemical",
        "process chemicals",
        "impact modifier",
        "stabilizer",
        "stabiliser",
        "process aid",
        "processing aid",
        "sealant",
        "pigment",
        "pigments",
        "polymer additive",
        "reagent",
        "reagents",
        "consumable",
        "consumables",
        "surfactant",
        "surfactants",
        "wetting agent",
        "surface active agent",
        "surface-active agent",
        "cleaning agent",
        "washing agent",
        "detergent",
    }
    if any(marker in key for marker in markers):
        return True
    return "agent" in key and any(
        context in key
        for context in ("refining", "cleaning", "washing", "wetting", "surface", "process", "chemical")
    )


def _electricity_generation_route(text: str) -> str:
    return explicit_electricity_generation_route(text, text)


def _looks_like_electricity_input(text: str, *, contract: BaselineRowContract | None = None) -> bool:
    key = norm(text)
    parts = [key]
    if contract is not None:
        provider_contract = contract.provider_family_contract if isinstance(contract.provider_family_contract, dict) else {}
        source_flow = norm(contract.flow_name)
        source_family = norm(contract.provider_family)
        source_role = norm(contract.chosen_role)
        if (
            ("fuel_supply" in source_role or "fuel" in source_family or any(term in source_flow for term in ("coal", "coke", "diesel", "natural gas", "biogas")))
            and not any(term in source_flow for term in ("electricity", "electric power", "grid power"))
        ):
            return False
        parts.append(norm(" ".join([
            contract.flow_name,
            contract.provider_family,
            str(contract.unit_dimension or ""),
            str(provider_contract.get("flow_family") or ""),
            str(provider_contract.get("secondary_family") or ""),
        ])))
    combined = " ".join(parts)
    if any(term in combined for term in ("electricity", "electric power", "grid power", "power supply")):
        return True
    if any(term in combined for term in ("cogeneration", "combined heat and power", "chp")):
        return "electricity" in combined or "kwh" in combined or "electricity_grid_mix" in combined
    return False


def _looks_like_process_catalyst_or_reagent(text: str) -> bool:
    key = norm(text)
    if not key:
        return False
    if any(term in key for term in ("catalyst", "reagent")):
        return True
    return any(term in key for term in (
        "methoxide",
        "methylate",
        "activated carbon",
        "enzyme",
        "enzymes",
        "amylase",
        "alpha amylase",
        "alpha-amylase",
        "gluco amylase",
        "glucoamylase",
    ))


def _looks_like_metal_catalyst_or_reagent(text: str) -> bool:
    key = norm(text)
    if not key:
        return False
    if not any(term in key for term in ("catalyst", "reagent")):
        return False
    return any(term in key for term in (
        "chromium",
        "cobalt",
        "nickel",
        "platinum",
        "palladium",
        "rhodium",
        "titanium",
        "iron",
        "copper",
        "zinc",
    ))


def _looks_like_steelmaking_ferroalloy_input(
    text: str,
    *,
    contract: BaselineRowContract | None = None,
) -> bool:
    key = norm(text)
    if not key:
        return False
    if any(term in key for term in (
        "ferroalloy",
        "ferroalloys",
        "ferromanganese",
        "ferrosilicon",
        "ferrochromium",
        "ferronickel",
        "ferroniobium",
        "iron-nickel-chromium alloy",
    )):
        return True
    if not (set(key.replace("-", " ").split()) & {"alloy", "alloys"}):
        return False
    if contract is None:
        return True
    if norm(getattr(contract, "unit_dimension", "")) not in {"", "mass", "unknown"}:
        return False
    provider_contract = contract.provider_family_contract if isinstance(contract.provider_family_contract, dict) else {}
    context = norm(" ".join([
        contract.flow_name,
        contract.chosen_role,
        contract.provider_family,
        str(provider_contract.get("primary_family") or ""),
        str(provider_contract.get("secondary_family") or ""),
        str(provider_contract.get("flow_family") or ""),
    ]))
    if any(term in context for term in ("transport", "wastewater", "waste treatment", "electricity")):
        return False
    return True


def _looks_like_carbon_graphite_electrode_input(
    text: str,
    *,
    contract: BaselineRowContract | None = None,
) -> bool:
    key = norm(text)
    if not key or "electrode" not in key:
        return False
    if any(term in key for term in (
        "battery",
        "li-ion",
        "lithium",
        "negative electrode",
        "positive electrode",
        "anode",
        "cathode",
        "lic6",
    )):
        return False
    if any(term in key for term in (
        "graphite electrode",
        "carbon electrode",
        "electric arc furnace electrode",
        "eaf electrode",
        "eaf",
        "electric arc furnace",
        "steel",
        "steelmaking",
        "furnace",
        "graphite",
    )):
        return True
    if contract is None:
        return False
    provider_contract = contract.provider_family_contract if isinstance(contract.provider_family_contract, dict) else {}
    llm_plan = provider_contract.get("llm_mapping_plan") if isinstance(provider_contract.get("llm_mapping_plan"), dict) else {}
    context = norm(" ".join([
        contract.flow_name,
        contract.chosen_role,
        contract.provider_family,
        str(provider_contract.get("llm_target_reference_product") or ""),
        str(llm_plan.get("rationale") or ""),
        " ".join(str(x) for x in provider_contract.get("retrieval_queries") or []),
        " ".join(str(x) for x in provider_contract.get("canonical_targets") or []),
    ]))
    return "electrode" in context and any(term in context for term in (
        "graphite",
        "carbon electrode",
        "electric arc furnace",
        "eaf",
        "steel",
        "furnace",
    ))


def _looks_like_industrial_gas_input(text: str, *, contract: BaselineRowContract | None = None) -> bool:
    key = norm(text)
    parts = [key]
    if contract is not None:
        provider_contract = contract.provider_family_contract if isinstance(contract.provider_family_contract, dict) else {}
        parts.append(norm(" ".join([
            contract.flow_name,
            contract.provider_family,
            str(provider_contract.get("flow_family") or ""),
            str(provider_contract.get("secondary_family") or ""),
        ])))
    combined = " ".join(parts)
    if "industrial_gas" in combined or "industrial gas" in combined:
        return True
    return any(term in combined for term in ("nitrogen", "oxygen", "argon", "compressed air"))


def _looks_like_fuel_input(text: str, *, contract: BaselineRowContract | None = None) -> bool:
    combined = norm(text)
    if contract is not None:
        provider_contract = contract.provider_family_contract if isinstance(contract.provider_family_contract, dict) else {}
        combined = norm(" ".join([
            combined,
            contract.flow_name,
            contract.provider_family,
            str(contract.unit_dimension or ""),
            str(provider_contract.get("flow_family") or ""),
            str(provider_contract.get("secondary_family") or ""),
        ]))
    if not any(term in combined for term in ("propane", "lpg", "liquefied petroleum gas", "natural gas", "diesel", "gasoline", "petrol", "fuel oil")):
        return False
    if any(term in combined for term in ("transport, freight", "vehicle production", "passenger car")):
        return False
    return True


def _fuel_identity_from_text(text: str) -> str:
    key = norm(text)
    if "propane" in key:
        return "propane"
    if "liquefied petroleum gas" in key or "lpg" in key.split():
        return "liquefied petroleum gas"
    if "natural gas" in key:
        return "natural gas"
    if "heavy fuel oil" in key:
        return "heavy fuel oil"
    if "light fuel oil" in key:
        return "light fuel oil"
    if "fuel oil" in key or "residual oil" in key:
        return "fuel oil"
    if "diesel" in key:
        return "diesel"
    if "gasoline" in key:
        return "gasoline"
    if " petrol " in f" {key} ":
        return "petrol"
    return ""


def _source_row_is_heat_or_steam_utility(contract: BaselineRowContract | None) -> bool:
    if contract is None:
        return False
    provider_contract = contract.provider_family_contract if isinstance(contract.provider_family_contract, dict) else {}
    family = norm(contract.provider_family)
    contract_family = norm(provider_contract.get("flow_family") or "")
    flow = norm(contract.flow_name)
    unit_dim = norm(getattr(contract, "unit_dimension", ""))
    if family == "heat_or_steam_utility" or contract_family == "heat_or_steam_utility":
        return True
    if flow.startswith("water") or "water, hp steam" in flow or "boiler feedwater" in flow:
        return False
    if flow == "heat" and unit_dim == "energy":
        return True
    explicit_heat_service_terms = (
        "heating utility",
        "heat utility",
        "process heat",
        "district heat",
        "thermal energy",
        "steam utility",
        "utility steam",
        "steam generation",
        "industrial heat",
        "boiler heat",
    )
    if any(term in flow for term in explicit_heat_service_terms):
        return True
    if _fuel_identity_from_text(flow):
        return False
    return "steam" in flow


def _heat_or_steam_identity_from_text(text: str) -> str:
    key = norm(text)
    if "steam" in key:
        return "steam"
    if "district heat" in key:
        return "district heat"
    if "process heat" in key:
        return "process heat"
    if "thermal energy" in key or "heat" in key:
        return "heat"
    return ""


def _industrial_gas_identity(text: str) -> str:
    key = norm(text)
    for gas in ("compressed air", "nitrogen", "oxygen", "argon"):
        if gas in key:
            return gas
    return ""


def _looks_like_commodity_inorganic_chemical(text: str) -> bool:
    key = norm(text)
    if not key:
        return False
    phrases = (
        "calcium oxide",
        "quicklime",
        "sodium hydroxide",
        "potassium hydroxide",
        "sulfuric acid",
        "sulphuric acid",
        "hydrochloric acid",
        "soda ash",
        "fluoride salt",
        "aluminium fluoride",
        "aluminum fluoride",
        "sodium fluoride",
        "cryolite",
    )
    if any(term in key for term in phrases):
        return True
    tokens = set(key.replace(",", " ").split())
    return bool(tokens & {"cao", "lime"})


def _looks_like_fuel_supply(text: str) -> bool:
    key = norm(text)
    if not key:
        return False
    if any(term in key for term in ("transport", "freight", "pipeline transport", "tonne km", "tonne-km", "tkm")):
        return False
    return any(term in key for term in (
        "residual oil",
        "residual fuel oil",
        "heavy fuel oil",
        "light fuel oil",
        "diesel",
        "gasoline",
        "petrol",
        "kerosene",
        "fuel oil",
    ))


def _looks_like_transport_service(text: str, *, contract: BaselineRowContract | None = None) -> bool:
    key = norm(text)
    if contract is not None:
        unit_dimension = norm(getattr(contract, "unit_dimension", ""))
        flow = norm(getattr(contract, "flow_name", ""))
        source_mentions_transport = any(term in flow for term in ("transport", "freight", "pipeline transport", "tonne km", "tonne-km", "tkm"))
        if unit_dimension == "transport_service":
            return True
        if unit_dimension in {"mass", "volume"} and not source_mentions_transport:
            provider_contract = contract.provider_family_contract if isinstance(contract.provider_family_contract, dict) else {}
            source_family = norm(" ".join([
                getattr(contract, "provider_family", ""),
                str(provider_contract.get("flow_family") or ""),
                str(provider_contract.get("secondary_family") or ""),
            ]))
            if (
                _looks_like_commodity_inorganic_chemical(flow)
                or _looks_like_industrial_gas_input(flow)
                or any(term in source_family for term in (
                    "chemical",
                    "material",
                    "mineral",
                    "metal",
                    "bitumen",
                    "industrial_gas",
                ))
            ):
                return False
        if unit_dimension in {"energy", "mass", "volume"}:
            family = norm(getattr(contract, "provider_family", ""))
            role = norm(getattr(contract, "chosen_role", ""))
            if family in {"fuel_supply", "fuel_or_energy_carrier_input"} or "fuel_supply" in role:
                return False
        family = norm(getattr(contract, "provider_family", ""))
        if "transport" in family:
            return True
    return any(term in key for term in ("transport", "freight", "pipeline transport", "tonne km", "tonne-km", "tkm"))


def _looks_like_natural_extract_or_cleaning_chemical(text: str) -> bool:
    key = norm(text)
    if not key:
        return False
    return any(term in key for term in (
        "citrus extract",
        "plant extract",
        "natural extract",
        "alkaline cleaner",
        "cleaning agent",
        "washing agent",
        "detergent",
    ))


def _looks_like_pulp_or_paper_feedstock(text: str) -> bool:
    key = norm(text)
    if not key:
        return False
    return "pulp" in key and any(term in key for term in (
        "deinking",
        "deinked",
        "kraft",
        "softwood",
        "hardwood",
        "nbkp",
        "bctmp",
        "chemi-thermomechanical",
        "thermomechanical",
        "bleached",
    ))


def _looks_like_paper_chemical_aggregate(text: str) -> bool:
    key = norm(text)
    return "chemical" in key and "paper" in key


def _looks_like_packaging_material_aggregate(text: str) -> bool:
    key = norm(text)
    if "packaging material" in key or "packaging materials" in key:
        return True
    return "materials for converting" in key or all(term in key for term in ("ink", "plastic wrap", "pallet"))


def _looks_like_gypsum_mineral_additive(text: str, *, contract: BaselineRowContract | None = None) -> bool:
    key = norm(text)
    if "gypsum" not in key:
        return False
    if contract is not None:
        if norm(getattr(contract, "unit_dimension", "")) == "transport_service":
            return False
        role = norm(getattr(contract, "chosen_role", ""))
        family = norm(getattr(contract, "provider_family", ""))
        if "transport" in role or "transport" in family:
            return False
    if any(term in key for term in ("transport", "freight", "ship", "shipping", "truck", "lorry", "tkm", "ton kilometer", "tonne kilometer")):
        return False
    return any(term in key for term in ("mineral", "additive", "opc", "cement", "clinker", "phosphogypsum", "natural gypsum"))


def _looks_like_named_mineral_additive(text: str, *, contract: BaselineRowContract | None = None) -> bool:
    key = norm(text)
    if not key:
        return False
    if contract is not None:
        if norm(getattr(contract, "unit_dimension", "")) == "transport_service":
            return False
        role = norm(getattr(contract, "chosen_role", ""))
        family = norm(getattr(contract, "provider_family", ""))
        if "transport" in role or "transport" in family:
            return False
        source_flow = norm(getattr(contract, "flow_name", ""))
        if "chemical" in source_flow and not _named_mineral_identity(source_flow):
            return False
    if any(term in key for term in ("transport", "freight", "ship", "shipping", "truck", "lorry", "tkm", "ton kilometer", "tonne kilometer")):
        return False
    if _looks_like_gypsum_mineral_additive(text, contract=contract):
        return True
    return bool(_named_mineral_identity(key)) and any(
        term in key
        for term in ("mineral", "additive", "opc", "cement", "clinker", "filler", "feedstock", "crushed", "washed")
    )


def _named_mineral_identity(text: str) -> str:
    key = norm(text)
    if "limestone" in key or "calcium carbonate" in key or "caco3" in key:
        return "limestone"
    if "gypsum" in key:
        return "gypsum"
    if "kaolin" in key:
        return "kaolin"
    if "dolomite" in key:
        return "dolomite"
    if "feldspar" in key:
        return "feldspar"
    if "trap rock" in key:
        return "trap rock"
    if "basalt" in key:
        return "basalt"
    if "diabase" in key:
        return "diabase"
    if "gabbro" in key:
        return "gabbro"
    return ""


def _refined_contract_controls_identity(provider_contract: dict[str, Any]) -> bool:
    if provider_contract.get("llm_refined_from_source_heat_or_steam_utility"):
        return True
    if provider_contract.get("llm_refined_from_unspecified_process_chemical"):
        return True
    if provider_contract.get("llm_refined_from_process_catalyst_or_reagent"):
        return True
    if provider_contract.get("llm_refined_from_steelmaking_ferroalloy_input"):
        return True
    if provider_contract.get("llm_refined_from_electricity_input"):
        return True
    if provider_contract.get("llm_refined_from_electricity_generation_route"):
        return True
    if provider_contract.get("llm_refined_from_named_mineral_additive"):
        return True
    if provider_contract.get("llm_refined_from_paper_sludge_treatment"):
        return True
    return bool(provider_contract.get("aggregate_flow") or provider_contract.get("direct_allowed") is False)


def _deterministic_contract_controls_identity(provider_contract: dict[str, Any], contract: BaselineRowContract) -> bool:
    required = [norm(x) for x in provider_contract.get("required_identity_terms") or []]
    if not required:
        return False
    family = norm(provider_contract.get("flow_family") or contract.provider_family)
    proxy_policy = norm(provider_contract.get("proxy_policy") or "")
    if family == "bulk_mineral_feedstock" and any(x in required for x in ("trap rock", "basalt", "diabase", "gabbro", "feldspar", "sand", "gravel")):
        return True
    if family in {"commodity_chemical", "commodity_inorganic_chemical", "commodity_organic_chemical"} and "minimal_named_commodity_chemical_provider" in proxy_policy:
        return True
    return False


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except Exception:
        return default


def _filter_conflicting_forbidden_terms(
    values: list[str],
    *,
    required_terms: list[str],
    target: str,
    provider_contract: dict[str, Any] | None = None,
) -> list[str]:
    identity_text = " ".join([target, *required_terms]).lower()
    provider_contract = provider_contract if isinstance(provider_contract, dict) else {}
    route_specific_electricity = (
        norm(provider_contract.get("flow_family")) == "electricity"
        and bool(provider_contract.get("electricity_generation_route"))
    )
    industrial_gas = norm(provider_contract.get("flow_family")) in {"industrial_gas", "industrial_gas_input"}
    out: list[str] = []
    for value in values:
        term = str(value or "").strip()
        key = norm(term)
        if not key:
            continue
        if _is_concentration_or_purity_forbidden_term(key) and _has_specific_chemical_identity(required_terms, target, provider_contract):
            continue
        if _is_chemical_physical_form_term(key) and _has_specific_chemical_identity(required_terms, target, provider_contract):
            continue
        if industrial_gas and key in {"liquid", "gaseous", "gas", "compressed", "cryogenic"}:
            continue
        if industrial_gas and _forbidden_conflicts_with_industrial_gas_identity(key, required_terms, target, provider_contract):
            continue
        if route_specific_electricity and _is_voltage_level_term(key):
            continue
        # Avoid LLM over-forbidding parent strings such as "lime" when the
        # intended identity is "limestone". Candidate guards use textual
        # matching downstream, so these conflicts would wrongly reject the
        # exact provider the LLM asked for.
        compact_key = key.replace(" ", "")
        compact_identity = norm(identity_text).replace(" ", "")
        if compact_key and compact_key in compact_identity:
            continue
        if _forbidden_conflicts_with_identity_equivalent_token(key, required_terms, target, provider_contract):
            continue
        if _forbidden_conflicts_with_functional_proxy(key, required_terms, target):
            continue
        if _forbidden_conflicts_with_provider_allowed_terms(key, provider_contract):
            continue
        if _forbidden_conflicts_with_waste_treatment_proxy(key, required_terms, target, provider_contract):
            continue
        out.append(term)
    return _dedupe(out)


def _forbidden_conflicts_with_identity_equivalent_token(
    term: str,
    required_terms: list[str],
    target: str,
    provider_contract: dict[str, Any],
) -> bool:
    identity_tokens: set[str] = set()
    for value in [
        target,
        *required_terms,
        str(provider_contract.get("flow_identity") or ""),
        str(provider_contract.get("llm_target_reference_product") or ""),
        *[str(x) for x in provider_contract.get("identity_terms") or []],
        *[str(x) for x in provider_contract.get("allowed_provider_family_terms") or []],
    ]:
        identity_tokens.update(_identity_equivalent_tokens(value))
    term_tokens = _identity_equivalent_tokens(term)
    return bool(term_tokens and term_tokens.issubset(identity_tokens))


def _identity_equivalent_tokens(text: Any) -> set[str]:
    out = {
        token.strip("-_ ")
        for token in norm(text).replace(",", " ").replace("/", " ").replace("(", " ").replace(")", " ").split()
        if len(token.strip("-_ ")) >= 3
    }
    if "aluminium" in out:
        out.add("aluminum")
    if "aluminum" in out:
        out.add("aluminium")
    if "alumina" in out or "al2o3" in out:
        out.update({"aluminum", "aluminium", "oxide"})
    return out


def _forbidden_conflicts_with_functional_proxy(term: str, required_terms: list[str], target: str) -> bool:
    key = norm(term)
    identities = [norm(x) for x in [target, *required_terms] if norm(x)]
    for identity in identities:
        proxies = PLANNER_FUNCTIONAL_PROXY_EQUIVALENTS.get(identity) or set()
        if key in proxies:
            return True
    return False


def _forbidden_conflicts_with_industrial_gas_identity(
    term: str,
    required_terms: list[str],
    target: str,
    provider_contract: dict[str, Any] | None,
) -> bool:
    provider_contract = provider_contract if isinstance(provider_contract, dict) else {}
    family = norm(provider_contract.get("flow_family") or "")
    if family not in {"industrial_gas", "industrial_gas_input"}:
        return False
    gas = _industrial_gas_identity(" ".join([
        target,
        *required_terms,
        str(provider_contract.get("flow_identity") or ""),
    ]))
    if not gas:
        return False
    state_terms = {"liquid", "gaseous", "gas", "compressed", "cryogenic", "industrial", "high", "low", "pressure"}
    key_tokens = [tok for tok in norm(term).replace(",", " ").split() if tok]
    gas_tokens = set(norm(gas).split())
    if not key_tokens or not gas_tokens.intersection(key_tokens):
        return False
    remainder = [tok for tok in key_tokens if tok not in gas_tokens and tok not in state_terms]
    return not remainder


def _forbidden_conflicts_with_provider_allowed_terms(key: str, provider_contract: dict[str, Any]) -> bool:
    allowed_terms = [norm(x) for x in provider_contract.get("allowed_provider_family_terms") or provider_contract.get("allowed_terms") or []]
    query_terms = [norm(x) for x in provider_contract.get("retrieval_queries") or provider_contract.get("canonical_targets") or []]
    family = norm(provider_contract.get("flow_family") or provider_contract.get("secondary_family") or "")
    if family == "bulk_mineral_feedstock" and key in {"crushed", "aggregate", "quarry", "basalt", "diabase", "gabbro", "trap rock", "feldspar"}:
        return any(key in term or term in key for term in [*allowed_terms, *query_terms])
    if family in {"commodity_chemical", "commodity_inorganic_chemical", "commodity_organic_chemical"} and key in {"resin", "binder", "urea formaldehyde", "formaldehyde"}:
        required = [norm(x) for x in provider_contract.get("required_identity_terms") or []]
        return "urea" in required
    return False


def _forbidden_conflicts_with_waste_treatment_proxy(
    term: str,
    required_terms: list[str],
    target: str,
    provider_contract: dict[str, Any],
) -> bool:
    family = norm(provider_contract.get("flow_family") or provider_contract.get("secondary_family") or "")
    if family != "waste_treatment_or_disposal" and "waste" not in family:
        return False
    identity = norm(" ".join([
        target,
        *required_terms,
        str(provider_contract.get("flow_identity") or ""),
        str(provider_contract.get("llm_target_reference_product") or ""),
    ]))
    if not any(x in identity for x in (
        "red mud",
        "bauxite residue",
        "mineral waste",
        "inert waste",
        "slag",
        "slags",
        "ash",
    )):
        return False
    key = norm(term)
    return key in {
        "inert material landfill",
        "inert waste",
        "sanitary landfill",
        "landfill",
        "final disposal",
        "process-specific burdens",
        "process specific burdens",
    }


def _is_chemical_physical_form_term(value: str) -> bool:
    key = norm(value)
    if not key:
        return False
    return key in {
        "liquid",
        "gas",
        "gaseous",
        "anhydrous",
        "aqueous",
        "solution",
        "powder",
        "solid",
        "granular",
        "granulate",
        "dense",
        "light",
        "crystalline",
        "milled",
        "packed",
        "loose",
        "concentrated",
        "dilute",
    }


def _is_concentration_or_purity_forbidden_term(value: str) -> bool:
    key = norm(value).replace(" ", "")
    if not key:
        return False
    if key.endswith("%"):
        number = key[:-1]
        try:
            pct = float(number)
        except ValueError:
            return False
        return 0.0 < pct <= 100.0
    return False


def _has_specific_chemical_identity(
    required_terms: list[str],
    target: str,
    provider_contract: dict[str, Any] | None,
) -> bool:
    provider_contract = provider_contract if isinstance(provider_contract, dict) else {}
    text = norm(" ".join([
        target,
        *required_terms,
        str(provider_contract.get("flow_identity") or ""),
        str(provider_contract.get("flow_family") or ""),
        str(provider_contract.get("secondary_family") or ""),
    ]))
    if not text:
        return False
    if any(term in text for term in ("chemical", "reagent", "catalyst", "solvent", "ammonia", "hydroxide", "acid", "methanol", "ethanol")):
        return True
    return False


def _filter_role_context_required_terms(
    values: list[str],
    *,
    contract: BaselineRowContract,
    provider_contract: dict[str, Any],
) -> list[str]:
    family = norm(provider_contract.get("flow_family") or contract.provider_family)
    role = norm(contract.chosen_role)
    if (
        norm(getattr(contract, "unit_dimension", "")) == "energy"
        and ("fuel_supply" in role or norm(getattr(contract, "provider_family", "")) in {"fuel_supply", "fuel_or_energy_carrier_input"})
    ):
        source_fuel = _fuel_identity_from_text(contract.flow_name)
        values = [source_fuel] if source_fuel else _normalize_fuel_required_terms(values)
        out = []
        for value in values:
            key = norm(value)
            if not key or _is_fuel_use_context_term(key):
                continue
            out.append(value)
        contract_terms = [
            str(x)
            for x in (contract.provider_family_contract or {}).get("required_identity_terms", [])
            if str(x).strip() and not _is_fuel_use_context_term(norm(x))
        ]
        return _dedupe(out or contract_terms)
    if family in {"industrial_gas", "industrial_gas_input"}:
        values = _normalize_industrial_gas_required_terms(values)
    if family in {"electricity", "electricity_grid_mix"} or "electricity" in family:
        values = _dedupe([
            value
            for value in values
            if norm(value) not in {"cogeneration", "from cogeneration", "combined heat and power", "chp"}
        ])
    if family == "heat_or_steam_utility":
        source_identity = _heat_or_steam_identity_from_text(contract.flow_name)
        if source_identity:
            values = [source_identity]
        else:
            values = [
                value
                for value in values
                if norm(value) in {"heat", "steam", "process heat", "district heat", "thermal energy"}
            ]
    if family == "commodity_chemical":
        if _is_fluoride_salt_identity(contract, provider_contract):
            values = ["fluoride salt"]
        elif _is_sodium_hydroxide_identity(contract, provider_contract):
            values = ["sodium hydroxide"]
    if family == "pulp_or_paper_feedstock":
        values = _normalize_pulp_required_terms(values, contract=contract)
    if family == "bulk_mineral_feedstock" and _is_gypsum_identity_context(contract, provider_contract):
        normalized: list[str] = []
        for value in values:
            key = norm(value)
            if not key:
                continue
            if key in {"natural", "mineral", "raw", "quarried", "natural mineral", "opc", "cement", "clinker"}:
                continue
            if key in {"natural gypsum", "gypsum mineral", "mineral gypsum", "quarried gypsum"}:
                normalized.append("gypsum")
                continue
            normalized.append(value)
        values = _dedupe(normalized)
    elif family == "bulk_mineral_feedstock":
        normalized = []
        for value in values:
            key = norm(value)
            if not key:
                continue
            if key in {"aggregate", "aggregates", "crushed", "crushed aggregate", "mineral", "bulk mineral", "construction aggregate"}:
                continue
            normalized.append(value)
        values = _dedupe(normalized)
        mineral_priority = [term for term in ("gravel", "sand", "stone", "limestone") if term in {norm(x) for x in values}]
        if len(mineral_priority) > 1:
            values = [mineral_priority[0]]
    if family == "bitumen_or_asphalt_material":
        if any(norm(value) in {"bitumen", "asphalt", "asphalt binder", "virgin asphalt binder"} for value in values):
            values = ["bitumen"]
        else:
            values = [
                value
                for value in values
                if norm(value) not in {"virgin", "asphalt binder", "binder", "asphalt"}
            ]
    if family not in {"fuel_supply", "fuel_or_energy_carrier_input"} and "fuel_supply" not in role:
        return values
    values = _normalize_fuel_required_terms(values)
    out: list[str] = []
    for value in values:
        key = norm(value)
        if not key:
            continue
        if _is_fuel_use_context_term(key):
            continue
        out.append(value)
    return _dedupe(out)


def _normalize_fuel_required_terms(values: list[str]) -> list[str]:
    cleaned = [
        value
        for value in values
        if not _is_fuel_use_context_term(norm(value))
    ]
    normed = [norm(value) for value in cleaned]
    if "natural gas" in normed:
        return ["natural gas"]
    if "biogas" in normed:
        return ["biogas"]
    if "coke oven gas" in normed:
        return ["coke oven gas"]
    if "coke breeze" in normed:
        return ["coke breeze"]
    if "light fuel oil" in normed:
        return ["light fuel oil"]
    if "heavy fuel oil" in normed:
        return ["heavy fuel oil"]
    if "fuel oil" in normed:
        return ["fuel oil"]
    if "heavy fuel oil" in normed and "residual fuel oil" in normed:
        return _dedupe([
            value
            for value in cleaned
            if norm(value) != "residual fuel oil"
        ])
    if "natural gas" in normed and "gas" in normed:
        return _dedupe([
            value
            for value in cleaned
            if norm(value) != "gas"
        ])
    if "natural gas" in normed and "methane" in normed:
        return _dedupe([
            value
            for value in cleaned
            if norm(value) != "methane"
        ])
    if "petrol" in normed and "unleaded" in normed:
        return ["petrol"]
    if "diesel" in normed and ("fuel" in normed or any(_is_fuel_use_context_term(x) for x in normed)):
        return ["diesel"]
    if any(term in normed for term in {"lpg", "liquefied petroleum gas"}):
        return ["liquefied petroleum gas"]
    if "hard coal" in normed:
        return ["hard coal"]
    if "coal" in normed and ("fuel" in normed or "energy" in normed):
        return ["coal"]
    return cleaned


def _normalize_pulp_required_terms(
    values: list[str],
    *,
    contract: BaselineRowContract,
) -> list[str]:
    text = norm(" ".join([contract.flow_name, *values]))
    if "deink" in text:
        return ["deinked pulp"]
    if "chemi" in text or "bctmp" in text or "thermomechanical" in text:
        return ["chemi-thermomechanical pulp"]
    if "kraft" in text or "sulfate" in text or "sulphate" in text or "nbkp" in text:
        return ["sulfate pulp", "bleached"]
    if "pulp" in text:
        return ["pulp"]
    return values


def _normalize_industrial_gas_required_terms(values: list[str]) -> list[str]:
    cleaned = []
    for value in values:
        key = norm(value)
        if key in {"gaseous", "gas", "liquid", "compressed", "cryogenic"}:
            continue
        gas = _industrial_gas_identity(key)
        if gas:
            return [gas]
        cleaned.append(value)
    normed = [norm(value) for value in cleaned]
    for gas in ("nitrogen", "oxygen", "argon", "compressed air"):
        if gas in normed:
            return [gas]
    return cleaned


def _is_gypsum_identity_context(
    contract: BaselineRowContract,
    provider_contract: dict[str, Any],
) -> bool:
    text = norm(" ".join([
        contract.flow_name,
        str(provider_contract.get("flow_identity") or ""),
        str(provider_contract.get("llm_target_reference_product") or ""),
        " ".join(str(x) for x in provider_contract.get("canonical_targets") or []),
        " ".join(str(x) for x in provider_contract.get("retrieval_queries") or []),
    ]))
    return "gypsum" in text


def _is_sodium_hydroxide_identity(
    contract: BaselineRowContract,
    provider_contract: dict[str, Any],
) -> bool:
    text = norm(" ".join([
        contract.flow_name,
        str(provider_contract.get("flow_identity") or ""),
        str(provider_contract.get("llm_target_reference_product") or ""),
        " ".join(str(x) for x in provider_contract.get("required_identity_terms") or []),
    ]))
    if _fluoride_salt_identity_text(text):
        return False
    return "sodium hydroxide" in text or "caustic soda" in text or "naoh" in text.split()


def _is_fluoride_salt_identity(
    contract: BaselineRowContract,
    provider_contract: dict[str, Any],
) -> bool:
    text = norm(" ".join([
        contract.flow_name,
        str(provider_contract.get("flow_identity") or ""),
        str(provider_contract.get("llm_target_reference_product") or ""),
        " ".join(str(x) for x in provider_contract.get("required_identity_terms") or []),
    ]))
    return _fluoride_salt_identity_text(text)


def _fluoride_salt_identity_text(text: str) -> bool:
    key = norm(text)
    if any(term in key for term in (
        "fluoride salt",
        "fluoride salts",
        "cryolite",
        "aluminium fluoride",
        "aluminum fluoride",
        "sodium fluoride",
    )):
        return True
    terms = set(key.replace("-", " ").split())
    return "fluoride" in terms and "salt" in terms


def _filter_role_context_forbidden_terms(
    values: list[str],
    *,
    contract: BaselineRowContract,
    provider_contract: dict[str, Any],
) -> list[str]:
    family = norm(provider_contract.get("flow_family") or contract.provider_family)
    role = norm(contract.chosen_role)
    if family != "fuel_supply" and "fuel_supply" not in role:
        return values
    return _dedupe([
        value
        for value in values
        if not _is_fuel_use_context_term(norm(value))
    ])


def _is_fuel_use_context_term(value: str) -> bool:
    key = norm(value)
    if not key:
        return False
    context_terms = {
        "burned",
        "burnt",
        "combusted",
        "combustion",
        "boiler",
        "furnace",
        "steam",
        "heat",
        "heating",
        "thermal",
        "process heat",
        "dryer",
        "drying",
        "kiln",
        "machinery",
        "machine",
        "building machine",
        "burned in machinery",
        "burned in machine",
        "burned in building machine",
        "burned in boiler",
        "burnt in boiler",
        "burned in furnace",
        "burnt in furnace",
        "burned in industrial furnace",
        "burnt in industrial furnace",
        "burned for steam",
        "steam production",
        "boiler steam",
        "boiler steam production",
        "transport",
        "freight",
        "lorry",
        "truck",
        "road",
        "feedstock transport",
        "freight transport",
        "transport equipment",
    }
    if key in context_terms:
        return True
    tokens = [x for x in key.replace(",", " ").split() if x]
    if tokens and all(t in context_terms for t in tokens):
        return True
    return False


def _is_voltage_level_term(value: str) -> bool:
    key = norm(value)
    if not key:
        return False
    voltage_terms = {
        "high voltage",
        "medium voltage",
        "low voltage",
        "electricity high voltage",
        "electricity medium voltage",
        "electricity low voltage",
    }
    return key in voltage_terms or key in {f"electricity, {term}" for term in voltage_terms}


def _non_product_identity_context_term(value: Any) -> bool:
    key = norm(value)
    if not key:
        return True
    context = {
        "malaysia", "malaysian", "colombia", "colombian", "bogota",
        "spain", "spanish", "india", "indian", "canada", "canadian",
        "poland", "polish", "south africa", "south african",
        "united states", "usa", "us", "u.s.", "europe", "european",
        "row", "glo", "rer", "my", "co", "es", "za", "in", "pl", "ca",
        "pretreatment", "transesterification", "biodiesel", "methanol reformer",
        "reformer", "kiln", "as fired", "input", "output", "boiler", "steam",
        "district", "industrial", "production",
    }
    tokens = [x for x in key.replace(",", " ").split() if x]
    return key in context or bool(tokens and all(t in context for t in tokens))

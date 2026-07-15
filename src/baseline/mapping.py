from __future__ import annotations

import os
import re
from typing import Any

from src.core.unit_registry import unit_dimension as registry_unit_dimension
from src.mapping.bw2_candidate_source import BW2CandidateSource
from src.mapping.mapping_evaluator import evaluate_candidate

from .schema import BaselineRowContract, CandidateEvaluation, RetrievalRequest
from .utils import norm


def build_retrieval_requests(
    *,
    contracts: list[BaselineRowContract],
    rows: list[Any] | None = None,
    target_location: str = "",
    location_fallback: list[str] | None = None,
) -> list[RetrievalRequest]:
    out: list[RetrievalRequest] = []
    row_by_id = {
        str((r.to_dict() if hasattr(r, "to_dict") else r).get("record_id") or ""): r
        for r in (rows or [])
    }
    for contract in contracts:
        if not contract.requires_provider:
            continue
        row_target_location, row_location_fallback = _row_level_target_location(
            contract=contract,
            row=row_by_id.get(contract.record_id),
            default_target=target_location,
            default_fallback=location_fallback or [],
        )
        out.append(
            RetrievalRequest(
                record_id=contract.record_id,
                flow_name=contract.flow_name,
                queries=list(contract.retrieval_queries or [contract.flow_name]),
                provider_family=contract.provider_family,
                unit_dimension=contract.unit_dimension,
                target_location=row_target_location,
                location_fallback=row_location_fallback,
                contract=contract.to_dict(),
            )
        )
    return out


def retrieve_and_evaluate(
    *,
    rows: list[Any],
    contracts: list[BaselineRowContract],
    project: str,
    database: str,
    target_location: str = "",
    location_fallback: list[str] | None = None,
    top_k: int = 30,
) -> tuple[list[dict[str, Any]], list[CandidateEvaluation], dict[str, Any]]:
    max_queries = _env_int("BASELINE_MAX_RETRIEVAL_QUERIES_PER_ROW", 6)
    min_queries_before_accept_stop = _env_int("BASELINE_MIN_RETRIEVAL_QUERIES_PER_ROW", 2)
    row_by_id = {str((r.to_dict() if hasattr(r, "to_dict") else r).get("record_id") or ""): r for r in rows}
    retrieval_requests = build_retrieval_requests(
        contracts=contracts,
        rows=rows,
        target_location=target_location,
        location_fallback=location_fallback or [],
    )
    source = BW2CandidateSource(project_name=project, database_name=database)
    evals: list[CandidateEvaluation] = []
    audit: dict[str, Any] = {
        "schema_version": "lci_first_candidate_evaluation_audit_v1",
        "retrieval_errors": [],
        "records": [],
    }
    for req in retrieval_requests:
        row_obj = row_by_id.get(req.record_id)
        record = row_obj.to_dict() if hasattr(row_obj, "to_dict") else dict(row_obj or {})
        eval_record = _evaluation_record(record, req.contract)
        candidates: list[dict[str, Any]] = []
        errors: list[str] = []
        query_audit: list[dict[str, Any]] = []
        ordered_queries = _ordered_queries(req)
        seen_candidate_ids: set[str] = set()
        accepted_count = 0
        stop_reason = ""
        for query_index, query in enumerate(ordered_queries):
            if max_queries > 0 and query_index >= max_queries:
                stop_reason = "max_query_budget_reached"
                break
            if accepted_count > 0 and len(query_audit) >= max(1, min_queries_before_accept_stop):
                stop_reason = "accepted_candidate_found"
                break
            try:
                got = source.search_candidates(
                    raw_flow_name=req.flow_name,
                    canonical_flow_name=query,
                    object_type=req.provider_family,
                    strategy_name="lci_first_contract_retrieval",
                    strategy_hints=_strategy_hints(req, query),
                    top_k=top_k,
                )
                got_dicts = [c.to_dict() for c in got]
                for cand in got_dicts:
                    md = cand.setdefault("metadata", {})
                    if isinstance(md, dict):
                        md["retrieval_query"] = query
                new_candidates = []
                for cand in got_dicts:
                    key = str(cand.get("candidate_id") or cand.get("provider_id") or cand.get("candidate_name"))
                    if key in seen_candidate_ids:
                        continue
                    seen_candidate_ids.add(key)
                    new_candidates.append(cand)
                candidates.extend(new_candidates)
                new_accepted = 0
                for cand in new_candidates:
                    normalized = _normalize_candidate(cand)
                    ev = evaluate_candidate(eval_record, normalized)
                    ev = _apply_baseline_hard_candidate_guard(eval_record, normalized, ev)
                    if ev.get("ok"):
                        new_accepted += 1
                    evals.append(
                        CandidateEvaluation(
                            record_id=req.record_id,
                            candidate_id=str(normalized.get("candidate_id") or normalized.get("provider_id") or ""),
                            provider_name=str(normalized.get("activity_name") or normalized.get("candidate_name") or ""),
                            reference_product=str(normalized.get("reference_product_name") or normalized.get("reference_product") or ""),
                            location=str(normalized.get("location") or ""),
                            unit=str(normalized.get("reference_unit") or normalized.get("unit") or ""),
                            decision="accept" if ev.get("ok") else "reject",
                            status=str(ev.get("status") or ""),
                            reasons=[str(x) for x in ev.get("reasons") or []],
                            evidence_level="database_exact" if ev.get("match_type") == "direct" else "database_proxy" if ev.get("ok") else "",
                            raw_candidate={**normalized, "evaluation": ev},
                        )
                    )
                accepted_count += new_accepted
                query_audit.append({"query": query, "candidate_count": len(got_dicts), "new_candidate_count": len(new_candidates), "accepted_count": new_accepted, "error": ""})
            except Exception as exc:
                err = repr(exc)
                errors.append(f"{query}: {err}")
                query_audit.append({"query": query, "candidate_count": 0, "new_candidate_count": 0, "accepted_count": 0, "error": err})
        audit["records"].append(
            {
                "record_id": req.record_id,
                "query_count": len(ordered_queries),
                "executed_query_count": len(query_audit),
                "skipped_query_count": max(0, len(ordered_queries) - len(query_audit)),
                "target_location": req.target_location,
                "location_fallback": list(req.location_fallback or []),
                "query_stop_reason": stop_reason,
                "candidate_count": len(candidates),
                "accepted_count": accepted_count,
                "query_audit": query_audit,
                "errors": errors,
            }
        )
        if errors:
            audit["retrieval_errors"].append({"record_id": req.record_id, "errors": errors})
    return [r.to_dict() for r in retrieval_requests], evals, audit


def _strategy_hints(req: RetrievalRequest, query: str) -> dict[str, Any]:
    contract = req.contract or {}
    provider_contract = contract.get("provider_family_contract") if isinstance(contract.get("provider_family_contract"), dict) else {}
    return {
        "target_reference_product": query,
        "preferred_candidate_patterns": [query, *(contract.get("retrieval_queries") or [])],
        "forbidden_candidate_patterns": list(contract.get("forbidden_candidate_patterns") or []),
        "provider_family_contract": provider_contract,
        "provider_family": contract.get("provider_family"),
        "allowed_provider_family_terms": list(contract.get("allowed_provider_family_terms") or []),
        "target_location": req.target_location,
        "location_fallbacks": list(req.location_fallback or []),
        "source_required_location": provider_contract.get("source_required_location"),
        "source_location_fallbacks": list(provider_contract.get("source_location_fallbacks") or []),
        "source_preferred_provider_rule": provider_contract.get("source_preferred_provider_rule") or {},
        "source_reject_if_selected": list(provider_contract.get("source_reject_if_selected") or []),
        "source_alignment_credit_rule": provider_contract.get("source_alignment_credit_rule") or provider_contract.get("credit_rule"),
        "context_prior": {
            "functional_role": _functional_role(req),
        },
    }


def _functional_role(req: RetrievalRequest) -> str:
    family = norm(req.provider_family)
    if "transport" in family:
        return "freight_transport_service"
    if "electricity" in family:
        return "electricity_market_supply"
    if "fuel" in family or "gas" in family or "coal" in family:
        return "fuel_market_supply"
    return family.replace(" ", "_")


def _evaluation_record(record: dict[str, Any], contract: dict[str, Any]) -> dict[str, Any]:
    out = dict(record)
    out["raw_flow_name"] = out.get("flow_name")
    out["canonical_flow_name"] = out.get("flow_name")
    provider_contract = contract.get("provider_family_contract") if isinstance(contract.get("provider_family_contract"), dict) else {}
    out["mapping_contract"] = {
        "provider_family": contract.get("provider_family"),
        "provider_family_contract": provider_contract,
        "required_identity_terms": list(provider_contract.get("required_identity_terms") or []),
        "forbidden_identity_terms": list(provider_contract.get("forbidden_identity_terms") or []),
        "preferred_candidate_patterns": contract.get("retrieval_queries") or [],
        "forbidden_candidate_patterns": contract.get("forbidden_candidate_patterns") or [],
        "source_required_location": provider_contract.get("source_required_location") or "",
        "source_reject_if_selected": provider_contract.get("source_reject_if_selected") or [],
    }
    out["strategy_hints"] = out["mapping_contract"]
    return out


def _normalize_candidate(cand: dict[str, Any]) -> dict[str, Any]:
    out = dict(cand)
    name = str(out.get("candidate_name") or "")
    if " | " in name and not out.get("activity_name"):
        out["activity_name"] = name.split(" | ", 1)[0]
    out.setdefault("activity_name", out.get("provider_name") or out.get("candidate_name"))
    out.setdefault("reference_product", out.get("reference_product_name"))
    out.setdefault("reference_product_name", out.get("reference_product"))
    out.setdefault("unit", out.get("reference_unit"))
    out.setdefault("mapped_candidate_id", out.get("candidate_id") or out.get("provider_id"))
    return out


def _dedupe_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cand in candidates:
        key = str(cand.get("candidate_id") or cand.get("provider_id") or cand.get("candidate_name"))
        if key in seen:
            continue
        seen.add(key)
        out.append(cand)
    return out


def _ordered_queries(req: RetrievalRequest) -> list[str]:
    values = [*(req.queries or []), req.flow_name]
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        query = str(value or "").strip()
        key = norm(query)
        if key and key not in seen:
            seen.add(key)
            out.append(query)
    return out or [req.flow_name]


_ROW_GEO_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("CO", ("colombia", "colombian")),
    ("ES", ("spain", "spanish")),
    ("MY", ("malaysia", "malaysian")),
    ("CN", ("china", "chinese")),
    ("IN", ("india", "indian")),
    ("CA", ("canada", "canadian")),
    ("PL", ("poland", "polish")),
    ("AU", ("australia", "australian")),
    ("US", ("united states", "u.s.", "u.s.a.", "usa", "american")),
    ("BR", ("brazil", "brazilian")),
    ("DE", ("germany", "german")),
    ("FR", ("france", "french")),
    ("IT", ("italy", "italian")),
    ("GB", ("united kingdom", "great britain", "britain", "uk", "british")),
    ("RER", ("europe", "european")),
)


def _row_level_target_location(
    *,
    contract: BaselineRowContract,
    row: Any,
    default_target: str,
    default_fallback: list[str],
) -> tuple[str, list[str]]:
    row_target = _single_explicit_row_location(contract, row)
    if not row_target:
        return str(default_target or ""), list(default_fallback or [])
    default = str(default_target or "").strip()
    fallback: list[str] = []
    if default and default != row_target:
        fallback.append(default)
    for loc in default_fallback or []:
        loc_s = str(loc or "").strip()
        if loc_s and loc_s != row_target and loc_s not in fallback:
            fallback.append(loc_s)
    return row_target, fallback


def _single_explicit_row_location(contract: BaselineRowContract, row: Any) -> str:
    row_dict = row.to_dict() if hasattr(row, "to_dict") else dict(row or {})
    parts = [
        row_dict.get("flow_name"),
        row_dict.get("category"),
        row_dict.get("stage"),
        row_dict.get("process_name"),
        row_dict.get("notes"),
    ]
    raw = row_dict.get("raw")
    if isinstance(raw, dict):
        parts.extend(raw.get(k) for k in ("flow_name", "category", "stage", "process_name", "notes"))
    text = " ".join(str(p or "") for p in parts)
    if not text.strip():
        text = str(contract.flow_name or "")
    locations = _explicit_locations_in_text(text)
    return next(iter(locations)) if len(locations) == 1 else ""


def _explicit_locations_in_text(text: str) -> set[str]:
    normalized = norm(text)
    found: set[str] = set()
    for code, aliases in _ROW_GEO_ALIASES:
        if any(_contains_location_alias(normalized, alias) for alias in aliases):
            found.add(code)
    return found


def _contains_location_alias(normalized_text: str, alias: str) -> bool:
    alias_norm = norm(alias)
    if not alias_norm:
        return False
    return re.search(r"(?<![a-z0-9])" + re.escape(alias_norm) + r"(?![a-z0-9])", normalized_text) is not None


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except Exception:
        return default


def _apply_baseline_hard_candidate_guard(
    record: dict[str, Any],
    candidate: dict[str, Any],
    evaluation: dict[str, Any],
) -> dict[str, Any]:
    if not evaluation.get("ok"):
        return evaluation

    contract = record.get("mapping_contract") if isinstance(record.get("mapping_contract"), dict) else {}
    provider_contract = contract.get("provider_family_contract") if isinstance(contract.get("provider_family_contract"), dict) else {}
    expected_dims = {
        _normalize_dim(x)
        for x in (provider_contract.get("unit_dimensions") or [contract.get("unit_dimension")])
        if _normalize_dim(x)
    }
    candidate_unit = candidate.get("reference_unit") or candidate.get("unit") or candidate.get("provider_unit") or ""
    candidate_dim = _normalize_dim(registry_unit_dimension(candidate_unit))
    family = norm(contract.get("provider_family") or provider_contract.get("flow_family"))
    if expected_dims and candidate_dim and candidate_dim not in {"unknown"} and candidate_dim not in expected_dims:
        bridge = _baseline_unit_bridge_allowed(
            family=family,
            expected_dims=expected_dims,
            candidate_dim=candidate_dim,
            candidate=candidate,
        )
        if bridge:
            evaluation = {
                **evaluation,
                "baseline_unit_bridge": bridge,
                "reasons": [*list(evaluation.get("reasons") or []), "baseline_hard_guard:" + bridge],
            }
            candidate_dim = next(iter(expected_dims))
    if expected_dims and candidate_dim and candidate_dim not in {"unknown"} and candidate_dim not in expected_dims:
        return _reject_after_guard(
            evaluation,
            "baseline_hard_unit_dimension_mismatch",
            f"provider_unit_dimension_mismatch:{candidate_dim}_not_in_{','.join(sorted(expected_dims))}",
        )

    activity = norm(candidate.get("activity_name") or candidate.get("candidate_name") or "")
    reference_product = norm(candidate.get("reference_product_name") or candidate.get("reference_product") or "")
    location = str(candidate.get("location") or candidate.get("provider_location") or "").strip()
    required_location = str(provider_contract.get("source_required_location") or contract.get("source_required_location") or "").strip()
    if required_location and location != required_location:
        return _reject_after_guard(
            evaluation,
            "baseline_hard_source_required_location_mismatch",
            f"source_required_location:{required_location}_candidate_location:{location or 'missing'}",
        )
    for reject_rule in provider_contract.get("source_reject_if_selected") or contract.get("source_reject_if_selected") or []:
        if isinstance(reject_rule, dict) and _source_reject_rule_matches(reject_rule, candidate):
            return _reject_after_guard(
                evaluation,
                "baseline_hard_source_reject_if_selected",
                f"source_reject_if_selected:{reject_rule.get('reason') or reject_rule}",
            )
    flow_text = norm(" ".join(str(record.get(k) or "") for k in ("flow_name", "raw_flow_name", "canonical_flow_name", "category")))
    provider_text = f"{activity} {reference_product}"
    if family in {"fuel_or_energy_carrier_input", "fuel_supply"}:
        if any(term in provider_text for term in (" ash", "hard coal ash", "bottom ash", "fly ash", "slag", "waste", "residual material landfill", "landfill")):
            return _reject_after_guard(
                evaluation,
                "baseline_hard_fuel_supply_not_residue_or_waste_treatment",
                "fuel_supply_requires_fuel_or_energy_carrier_not_ash_residue_or_waste_treatment",
            )
        if "coal" in flow_text and not any(term in provider_text for term in ("coal", "coke", "lignite", "anthracite", "petroleum coke", "heat", "steam")):
            return _reject_after_guard(
                evaluation,
                "baseline_hard_fuel_supply_missing_coal_identity",
                "coal_fuel_supply_requires_coal_coke_lignite_anthracite_or_heat_identity",
            )

    if family in {"electricity", "electricity_grid_mix"}:
        if "import from" in activity and not any(term in activity for term in ("market for", "market group for")):
            return _reject_after_guard(
                evaluation,
                "baseline_hard_electricity_supply_not_import_edge",
                "generic_electricity_input_requires_market_supply_not_single_import_edge",
            )
        if "electricity" not in provider_text and "power" not in provider_text:
            return _reject_after_guard(
                evaluation,
                "baseline_hard_electricity_missing_identity",
                "electricity_provider_requires_electricity_or_power_identity",
            )

    if family in {"generic_technosphere_input", "unknown_material_input"} and any(
        term in activity or term in reference_product
        for term in ("sewage", "sludge", "wastewater", "waste water", "landfill", "incineration")
    ):
        return _reject_after_guard(
            evaluation,
            "baseline_hard_unknown_provider_cannot_use_waste_or_sludge_market",
            "unknown_or_generic_provider_candidate_is_waste_or_sludge_market",
        )
    if family == "waste_treatment_or_disposal":
        method_mismatch = _waste_treatment_method_mismatch(
            source_text=flow_text,
            provider_text=provider_text,
            contract=contract,
        )
        if method_mismatch:
            return _reject_after_guard(
                evaluation,
                "baseline_hard_waste_treatment_method_mismatch",
                method_mismatch,
            )
        infrastructure_terms = ("facility construction", "machine", "infrastructure", "capacity", "construction")
        if any(term in activity or term in reference_product for term in infrastructure_terms):
            return _reject_after_guard(
                evaluation,
                "baseline_hard_waste_service_not_infrastructure",
                "waste_or_wastewater_service_requires_treatment_service_not_infrastructure",
            )
        if ("wastewater" in flow_text or "waste water" in flow_text or "sewage" in flow_text) and not any(
            term in activity or term in reference_product
            for term in ("wastewater", "waste water", "sewage", "effluent")
        ):
            return _reject_after_guard(
                evaluation,
                "baseline_hard_wastewater_identity_mismatch",
                "wastewater_service_requires_wastewater_or_sewage_identity",
            )

    if family == "carbon_graphite_electrode":
        forbidden_electrode_terms = (
            "battery",
            "lithium",
            "lithium-ion",
            "lithium ion",
            "lic6",
            "cathode",
            "anode",
            "negative electrode",
            "positive electrode",
            "electrode production, negative",
            "electrode production, positive",
            "electrode, negative",
            "electrode, positive",
        )
        allowed_electrode_terms = (
            "graphite electrode",
            "carbon electrode",
            "market for graphite",
            "graphite production",
            "graphite",
            "petroleum coke",
            "carbon black",
        )
        if any(term in provider_text for term in forbidden_electrode_terms):
            return _reject_after_guard(
                evaluation,
                "baseline_hard_carbon_graphite_electrode_mismatch",
                "carbon_graphite_electrode_candidate_is_battery_or_positive_negative_electrode",
            )
        if not any(term in provider_text for term in allowed_electrode_terms):
            return _reject_after_guard(
                evaluation,
                "baseline_hard_carbon_graphite_electrode_missing_carbon_identity",
                "carbon_graphite_electrode_requires_graphite_carbon_black_or_petroleum_coke_proxy",
            )

    return evaluation


def _source_reject_rule_matches(rule: dict[str, Any], candidate: dict[str, Any]) -> bool:
    location = str(candidate.get("location") or candidate.get("provider_location") or "").strip()
    activity = norm(candidate.get("activity_name") or candidate.get("candidate_name") or "")
    reference = norm(candidate.get("reference_product_name") or candidate.get("reference_product") or "")
    if rule.get("location") and location != str(rule.get("location") or "").strip():
        return False
    activity_contains = norm(rule.get("activity_name_contains"))
    if activity_contains and activity_contains not in activity:
        return False
    reference_contains = norm(rule.get("reference_product_contains") or rule.get("reference_product"))
    if reference_contains and reference_contains not in reference:
        return False
    return True


def _waste_treatment_method_mismatch(
    *,
    source_text: str,
    provider_text: str,
    contract: dict[str, Any],
) -> str:
    required_terms = " ".join(
        str(x or "")
        for x in (
            contract.get("required_identity_terms")
            or (contract.get("provider_family_contract") or {}).get("required_identity_terms")
            or []
        )
    )
    expected = _waste_treatment_method_family(f"{source_text} {norm(required_terms)}")
    if not expected:
        return ""
    actual = _waste_treatment_method_family(provider_text)
    if actual == expected:
        return ""
    if expected == "incineration" and any(term in provider_text for term in ("waste-to-energy", "waste to energy", "thermal treatment")):
        return ""
    if expected == "landfill" and "final disposal" in provider_text:
        return ""
    if expected == "wastewater" and any(term in provider_text for term in ("waste water", "sewage", "effluent")):
        return ""
    return f"waste_treatment_method_requires_{expected}_not_{actual or 'unspecified'}"


def _waste_treatment_method_family(text: str) -> str:
    value = norm(text)
    if any(term in value for term in ("composting", "compost", "biological treatment of biowaste")):
        return "composting"
    if any(term in value for term in ("open burning", "burning of waste")):
        return "open_burning"
    if any(term in value for term in ("incineration", "waste-to-energy", "waste to energy", "wte")):
        return "incineration"
    if any(term in value for term in ("landfill", "final disposal")):
        return "landfill"
    if any(term in value for term in ("wastewater", "waste water", "sewage", "effluent")):
        return "wastewater"
    return ""


def _normalize_dim(value: Any) -> str:
    dim = norm(value)
    if dim == "count_or_unknown":
        return "unit"
    return dim


def _baseline_unit_bridge_allowed(
    *,
    family: str,
    expected_dims: set[str],
    candidate_dim: str,
    candidate: dict[str, Any],
) -> str:
    activity = norm(candidate.get("activity_name") or candidate.get("candidate_name") or "")
    reference = norm(candidate.get("reference_product_name") or candidate.get("reference_product") or "")
    text = f"{activity} {reference}"
    if family == "water_supply":
        if expected_dims & {"volume", "mass"} and candidate_dim in {"volume", "mass"} and "water" in text:
            return "provider_unit_bridge:water_mass_volume_density_assumption"
    if family in {"fuel_supply", "fuel_or_energy_carrier_input", "industrial_gas"}:
        if expected_dims & {"mass", "energy", "volume"} and candidate_dim in {"mass", "energy", "volume"}:
            if any(
                term in text
                for term in (
                    "natural gas",
                    "diesel",
                    "fuel oil",
                    "gas",
                    "methane",
                    "propane",
                    "lpg",
                    "coke",
                    "anthracite",
                    "hard coal",
                    "bituminous coal",
                    "lignite",
                    "petroleum coke",
                    "charcoal",
                )
            ):
                return "provider_unit_bridge:fuel_mass_volume_energy_review_required"
    return ""


def _reject_after_guard(evaluation: dict[str, Any], status: str, reason: str) -> dict[str, Any]:
    out = dict(evaluation)
    out["ok"] = False
    out["status"] = status
    out["match_type"] = "invalid"
    out["risk_level"] = "high"
    out["baseline_hard_guard"] = {"status": status, "reason": reason}
    out["reasons"] = [*(str(x) for x in evaluation.get("reasons") or []), "baseline_hard_guard:" + reason]
    return out

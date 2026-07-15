from __future__ import annotations
# N63_CONTRACT_FIRST_RETRIEVAL_SELECTOR_PROVIDER_ROOT_V1

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

from src.llm.model_profiles import apply_llm_model_profile
from src.llm.openai_compatible_client import openai_compatible_extra_payload_from_env
from src.runtime_settings import FORMAL_MODEL

try:
    from src.mapping.provider_family_contracts import (
        align_strategy_hints_to_provider_contract,
        build_provider_family_contract,
        build_contract_aligned_hint_profile,
    )
except Exception:
    from mapping.provider_family_contracts import (  # type: ignore
        align_strategy_hints_to_provider_contract,
        build_provider_family_contract,
        build_contract_aligned_hint_profile,
    )

try:
    from src.mapping.mapping_evaluator import (
        evaluate_candidate as unified_evaluate_candidate,
        identity_gate_audit as unified_identity_gate_audit,
    )
except Exception:
    from mapping.mapping_evaluator import (  # type: ignore
        evaluate_candidate as unified_evaluate_candidate,
        identity_gate_audit as unified_identity_gate_audit,
    )

try:
    from src.mapping.lci_ontology_registry import (
        ROUTE_BIOSPHERE_FLOW,
        ROUTE_SOURCE_CREDIT,
        ROUTE_STRUCTURAL_OUTPUT,
        ROUTE_UNKNOWN_REVIEW,
        classify_lci_exchange,
        unknown_gap_audit,
    )
except Exception:
    from mapping.lci_ontology_registry import (  # type: ignore
        ROUTE_BIOSPHERE_FLOW,
        ROUTE_SOURCE_CREDIT,
        ROUTE_STRUCTURAL_OUTPUT,
        ROUTE_UNKNOWN_REVIEW,
        classify_lci_exchange,
        unknown_gap_audit,
    )

try:
    from src.mapping_legacy_core.geography_policy import (
        GeographyPolicy,
        display_location,
        normalize_location,
        parse_location_list,
    )
except Exception:
    from mapping_legacy_core.geography_policy import (  # type: ignore
        GeographyPolicy,
        display_location,
        normalize_location,
        parse_location_list,
    )

try:
    from src.normalization.unit_basis_parser import normalize_unit_name
except Exception:
    from normalization.unit_basis_parser import normalize_unit_name  # type: ignore

try:
    from src.core.unit_registry import canonical_unit, deterministic_unit_factor, unit_dimension
except Exception:
    from core.unit_registry import canonical_unit, deterministic_unit_factor, unit_dimension  # type: ignore


def n(x: Any) -> str:
    return str(x or "").strip().lower()


def toks(x: Any) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", n(x)) if len(t) > 1]


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def stable_text(x: Any) -> str:
    return re.sub(r"\s+", " ", str(x or "").strip()).casefold()


def parse_location_fallback(value: Any) -> list[str]:
    return parse_location_list(value) or ["RoW", "GLO"]


def make_geo_policy(target_location: str | None = None, fallback_locations: Any = None) -> GeographyPolicy:
    return GeographyPolicy.from_values(target_location=target_location, fallback_locations=fallback_locations)


def location_priority_rank(location: Any, geo_policy: GeographyPolicy | None) -> int:
    """Lower is better; stable across equivalent spellings."""
    policy = geo_policy or make_geo_policy(None, None)
    loc_key = normalize_location(str(location or ""))
    if not loc_key:
        return 10_000
    for i, loc in enumerate(policy.effective_location_order):
        if loc_key == normalize_location(loc):
            return i
    return 1_000


def retrieval_score(c: dict[str, Any]) -> float:
    return safe_float(c.get("_retrieval_score") if c.get("_retrieval_score") is not None else c.get("retrieval_score"))


def aggregate_proxy_role(c: dict[str, Any]) -> str:
    md = c.get("metadata") if isinstance(c.get("metadata"), dict) else {}
    role = str(c.get("aggregate_proxy_role") or md.get("aggregate_proxy_role") or "").strip()
    if role:
        return role
    reasons = c.get("_retrieval_reasons") or md.get("retrieval_reasons") or []
    if not isinstance(reasons, list):
        reasons = [str(reasons)]
    if any("aggregate_proxy_role:component_proxy" in str(reason) for reason in reasons):
        return "component_proxy"
    if any("aggregate_proxy_role:generic_aggregate_provider" in str(reason) for reason in reasons):
        return "generic_aggregate_provider"
    if any("aggregate_proxy_role:no_aggregate_or_component_identity" in str(reason) for reason in reasons):
        return "unmatched_aggregate_provider"
    if any("aggregate_proxy_priority:component_proxy" in str(reason) for reason in reasons):
        return "component_proxy"
    if any("aggregate_proxy_priority:exact_aggregate_provider" in str(reason) for reason in reasons):
        return "generic_aggregate_provider"
    return ""


def aggregate_proxy_role_rank(c: dict[str, Any]) -> int:
    role = aggregate_proxy_role(c)
    return {
        "component_proxy": 0,
        "generic_aggregate_provider": 1,
        "unmatched_aggregate_provider": 2,
    }.get(role, 1)


def candidate_identity_tuple(c: dict[str, Any]) -> tuple[str, str, str, str, str]:
    return (
        stable_text(c.get("candidate_name")),
        stable_text(c.get("activity_name")),
        stable_text(c.get("reference_product_name") or c.get("reference_product")),
        stable_text(c.get("location")),
        stable_text(c.get("candidate_id") or c.get("provider_id")),
    )


def normalized_unit_value(value: Any) -> str:
    return stable_text(normalize_unit_name(str(value or "")))


def unit_compatibility(candidate: dict[str, Any], record: dict[str, Any] | None = None) -> tuple[bool | None, str, dict[str, Any]]:
    cand_unit = canonical_unit(candidate.get("reference_unit") or candidate.get("unit") or "")
    req_unit = canonical_unit((record or {}).get("unit") if isinstance(record, dict) else "")
    if not cand_unit or not req_unit:
        return None, "unit_missing_or_unconstrained", {"required_unit": req_unit or None, "candidate_unit": cand_unit or None}
    if cand_unit == req_unit:
        return True, "exact_unit_match", {"required_unit": req_unit, "candidate_unit": cand_unit}

    direct_factor = deterministic_unit_factor(req_unit, cand_unit)
    if direct_factor is not None:
        return True, "same_dimension_deterministic_conversion", {
            "required_unit": req_unit,
            "candidate_unit": cand_unit,
            "factor_required_to_candidate": direct_factor,
        }

    req_dim = unit_dimension(req_unit)
    cand_dim = unit_dimension(cand_unit)
    if req_dim and cand_dim and req_dim == cand_dim and req_dim not in {"unknown", "ratio_or_parameter"}:
        return True, "same_physical_dimension_requires_conversion_resolution", {
            "required_unit": req_unit,
            "candidate_unit": cand_unit,
            "required_dimension": req_dim,
            "candidate_dimension": cand_dim,
        }

    conversion_bridge_domains = {frozenset({"mass", "volume"}), frozenset({"mass", "energy"}), frozenset({"volume", "energy"})}
    if frozenset({req_dim, cand_dim}) in conversion_bridge_domains:
        return None, "cross_dimension_provider_unit_bridge_required", {
            "required_unit": req_unit,
            "candidate_unit": cand_unit,
            "required_dimension": req_dim,
            "candidate_dimension": cand_dim,
            "defer_to_conversion_gap_resolver": True,
        }

    return False, "unit_incompatible_without_conversion", {"required_unit": req_unit, "candidate_unit": cand_unit}


def candidate_sort_key(
    c: dict[str, Any],
    geo_policy: GeographyPolicy | None = None,
    contract_ok: bool | None = None,
    unit_ok: bool | None = None,
) -> tuple[Any, ...]:
    """Stable candidate ordering for deterministic LLM-visible indexes.

    Higher retrieval/contract/unit quality should appear first; all remaining
    ties are broken by deterministic candidate fields instead of input order.
    """
    reasons = c.get("_retrieval_reasons") or []
    if not isinstance(reasons, list):
        reasons = [str(reasons)]
    contract_rank = 0 if contract_ok is True else 1 if contract_ok is None else 2
    unit_rank = 0 if unit_ok is True else 1 if unit_ok is None else 2
    return (
        -retrieval_score(c),
        contract_rank,
        unit_rank,
        location_priority_rank(c.get("location"), geo_policy),
        -len(reasons),
        *candidate_identity_tuple(c),
    )


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def flow_name(r: dict[str, Any]) -> str:
    return r.get("raw_flow_name") or r.get("canonical_flow_name") or r.get("flow_name") or ""


def selected_payload(c: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_name": c.get("candidate_name"),
        "candidate_id": c.get("candidate_id"),
        "reference_product_name": c.get("reference_product_name"),
        "reference_unit": c.get("reference_unit"),
        "location": c.get("location"),
        "provider_resolution_status": "resolved",
    }


def identity_gate_audit(r: dict[str, Any], c: dict[str, Any]) -> dict[str, Any]:
    return unified_identity_gate_audit(r, c)


def existing_resolution_candidates(r: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for c in r.get("resolution_candidates") or []:
        if not isinstance(c, dict):
            continue
        cc = dict(c)
        cc.setdefault("activity_name", cc.get("activity_name") or str(cc.get("candidate_name") or "").split(" | ")[0])
        cc.setdefault("candidate_id", cc.get("candidate_id") or cc.get("provider_id"))
        cc.setdefault("reference_product_name", cc.get("reference_product_name") or cc.get("reference_product"))
        cc.setdefault("reference_unit", cc.get("reference_unit") or cc.get("unit"))
        md = cc.get("metadata") if isinstance(cc.get("metadata"), dict) else {}
        cc.setdefault("_retrieval_score", cc.get("_retrieval_score") or cc.get("retrieval_score"))
        cc.setdefault("_retrieval_reasons", md.get("retrieval_reasons") or cc.get("_retrieval_reasons") or [])
        for key in ("aggregate_proxy_role", "aggregate_exact_provider_hits", "aggregate_component_proxy_hits"):
            if key not in cc and key in md:
                cc[key] = md.get(key)
        out.append(cc)
    return out


def merge_candidate_pools(
    primary: list[dict[str, Any]],
    secondary: list[dict[str, Any]],
    max_candidates: int,
    *,
    geo_policy: GeographyPolicy | None = None,
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}

    def quality(c: dict[str, Any]) -> float:
        q = 0.0
        if c.get("_retrieval_reasons"):
            q += 1000.0
        try:
            q += float(c.get("_retrieval_score") or c.get("retrieval_score") or 0.0)
        except Exception:
            pass
        return q

    for c in list(primary) + list(secondary):
        if not isinstance(c, dict):
            continue
        cid = str(c.get("candidate_id") or c.get("provider_id") or c.get("candidate_name") or "")
        if not cid:
            continue
        old = by_id.get(cid)
        if old is None or quality(c) > quality(old):
            by_id[cid] = dict(c)

    merged = list(by_id.values())
    merged.sort(key=lambda c: candidate_sort_key(c, geo_policy=geo_policy))
    return merged[:max_candidates]


def selector_strategy_hints(r: dict[str, Any]) -> dict[str, Any]:
    for key in ["mapping_contract", "strategy_hints"]:
        v = r.get(key)
        if isinstance(v, dict):
            return v
    return {}


def _merge_mapping_contract(r: dict[str, Any], policy: dict[str, Any], rec: dict[str, Any] | None) -> None:
    if not isinstance(policy, dict):
        return
    contract = policy.get("provider_family_contract")
    if not isinstance(contract, dict):
        contract = build_provider_family_contract(rec or r, policy)

    hints = dict(r.get("mapping_contract") or {})
    hints.setdefault("semantic_class", policy.get("semantic_class"))
    hints.setdefault("route_class", policy.get("route_class"))
    hints.setdefault("provider_family", policy.get("provider_family"))
    hints.setdefault("provider_family_contract", contract)
    hints.setdefault("preferred_candidate_patterns", policy.get("preferred_reference_terms") or policy.get("preferred_query_terms") or [])
    hints.setdefault("forbidden_candidate_patterns", policy.get("forbidden_terms") or [])
    hints["selector_contract_alignment_input"] = {
        "policy_semantic_class": policy.get("semantic_class"),
        "policy_provider_family": policy.get("provider_family"),
        "pre_alignment_provider_family": (contract or {}).get("flow_family") if isinstance(contract, dict) else None,
        "pre_alignment_preferred_candidate_patterns": list(hints.get("preferred_candidate_patterns") or []),
        "pre_alignment_forbidden_candidate_patterns": list(hints.get("forbidden_candidate_patterns") or []),
    }
    hints = align_strategy_hints_to_provider_contract(hints, record=rec or r, policy=policy)
    r["mapping_contract"] = hints
    gap = hints.get("family_gap_audit")
    if gap:
        r["family_gap_audit"] = gap
    aggregate = hints.get("aggregate_flow_audit")
    if aggregate:
        r["aggregate_flow_audit"] = aggregate


def ontology_contract(r: dict[str, Any]) -> dict[str, Any]:
    hints = selector_strategy_hints(r)
    contract = hints.get("provider_family_contract")
    return contract if isinstance(contract, dict) else {}


def semantic_policy_query_terms(policy: dict[str, Any], rec: dict[str, Any] | None) -> list[str]:
    profile = build_contract_aligned_hint_profile(rec, policy)
    return [str(x) for x in (profile.get("preferred_query_terms") or []) if str(x).strip()]


def candidate_contract_acceptance(r: dict[str, Any], c: dict[str, Any]) -> tuple[bool, str, str, list[str]]:
    """Single selector-side acceptance gate backed by mapping_evaluator."""
    evaluation = unified_evaluate_candidate(r, c)
    if not evaluation.get("ok"):
        return False, "invalid", "high", [
            "mapping_evaluator:" + str(evaluation.get("status")),
            *list(evaluation.get("reasons") or [])[:8],
        ]
    return (
        True,
        str(evaluation.get("match_type") or "direct"),
        str(evaluation.get("risk_level") or "low"),
        ["mapping_evaluator:" + str(evaluation.get("status")), *list(evaluation.get("reasons") or [])[:8]],
    )


def _fallback_review_required(risk: str, c: dict[str, Any]) -> bool:
    if risk not in {"none", "low"}:
        return True
    text = candidate_text(c)
    return any(
        marker in text
        for marker in [
            "equivalent",
            "generic market",
            "unspecified",
            "neutralising agent",
            "wastewater treatment facility",
            "water works",
        ]
    )


def ontology_review_required(r: dict[str, Any]) -> tuple[bool, str | None]:
    contract = ontology_contract(r)
    if contract.get("route_type") == ROUTE_UNKNOWN_REVIEW or contract.get("unknown_fallback"):
        return True, "unknown_but_typed_family_requires_review"
    if contract.get("aggregate_flow"):
        return True, "aggregate_flow_requires_reviewed_proxy"
    if not bool(contract.get("direct_allowed", True)):
        return True, "ontology_direct_not_allowed"
    return False, None


def deterministic_topk_reselection(
    r: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    excluded_indexes: set[int] | None = None,
    candidate_limit: int | None = 30,
    geo_policy: GeographyPolicy | None = None,
) -> dict[str, Any] | None:
    excluded_indexes = excluded_indexes or set()
    pool = candidates if candidate_limit is None else candidates[:candidate_limit]
    ordered_pool = list(enumerate(pool))
    contract = ontology_contract(r)
    geo_policy = geo_policy or make_geo_policy(r.get("target_location"), r.get("location_fallback_order") or r.get("fallback_locations"))
    source_credit = (
        n(contract.get("route_type")) == ROUTE_SOURCE_CREDIT
        or n(contract.get("flow_family")) == "source_alignment_avoided_product_credit"
    )
    if ontology_contract(r).get("aggregate_flow"):
        ordered_pool.sort(key=lambda item: (aggregate_proxy_role_rank(item[1]), item[0]))
    else:
        ordered_pool.sort(key=lambda item: finalizer_rank_candidate(r, item[1], geo_policy)[0])
    for i, c in ordered_pool:
        if i in excluded_indexes:
            continue
        if source_credit and i >= 30:
            # Source-credit retrieval already carries a rule/LLM review packet.
            # Do not let low-ranked broad query matches override the configured
            # avoided-product candidate.
            continue
        ok, match_type, risk, reasons = candidate_contract_acceptance(r, c)
        if not ok:
            continue
        veto = deterministic_veto(r, c)
        if veto:
            continue
        unit_ok, unit_reason, unit_audit = unit_compatibility(c, r)
        if unit_ok is False:
            continue
        ontology_required, ontology_reason = ontology_review_required(r)
        review_required = ontology_required or _fallback_review_required(risk, c)
        out_risk = "medium" if review_required and risk in {"none", "low"} else risk
        if ontology_required:
            out_risk = "high" if ontology_contract(r).get("route_type") == ROUTE_UNKNOWN_REVIEW else max(out_risk, "medium", key=lambda x: {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}.get(x, 0))
            match_type = "functional_proxy" if match_type in {"direct", "synonym", "exact", "close_synonym"} else match_type
        return {
            "decision": "proxy_accept" if ontology_required else "accept",
            "selected_index": i,
            "match_type": match_type,
            "risk_level": out_risk,
            "confidence": "high" if i < 30 else "medium",
            "rationale": "; ".join((reasons + [unit_reason])[:8]),
            "required_human_check": review_required,
            "ontology_review_reason": ontology_reason,
            "selector_source": "n63_deterministic_topk_reselection" if i < 30 else "n63_full_pool_contract_reselection",
            "n63_reselection_reasons": (reasons + [unit_reason])[:20],
            "unit_audit": unit_audit,
            "candidate_rank_index": i,
            "finalizer_rank_audit": finalizer_rank_candidate(r, c, geo_policy)[1],
        }
    return None


def bundle_by_id(bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(rec.get("record_id")): rec
        for rec in (bundle.get("structured_lci") or {}).get("records", [])
        if isinstance(rec, dict) and rec.get("record_id")
    }


def ratio_relation_ids(norm: dict[str, Any]) -> set[str]:
    return {
        str(edge.get("record_id"))
        for edge in norm.get("conversion_edges", [])
        if isinstance(edge, dict) and edge.get("kind") == "ratio_record_relation" and edge.get("record_id")
    }


def is_output_or_coproduct(r: dict[str, Any]) -> bool:
    contract = ontology_contract(r)
    if n(contract.get("route_type")) == ROUTE_SOURCE_CREDIT or n(contract.get("flow_family")) == "source_alignment_avoided_product_credit":
        return False
    if n(contract.get("route_type")) == "waste_treatment_service" or n(contract.get("flow_family")) == "waste_treatment_or_disposal":
        return False
    semantic_contract = r.get("semantic_contract")
    if not isinstance(semantic_contract, dict):
        metadata = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
        semantic_contract = metadata.get("semantic_contract")
    if isinstance(semantic_contract, dict):
        if n(semantic_contract.get("semantic_class")) == "waste_treatment_or_disposal":
            return False
        if semantic_contract.get("mapping_eligible") is True and semantic_contract.get("requires_provider") is True:
            if "waste" in n(flow_name(r)) and any(x in n(flow_name(r)) for x in ("landfill", "incineration", "waste-to-energy", "waste to energy", "waste treatment", "waste disposal")):
                return False
    if n(r.get("semantic_class")) == "source_alignment_avoided_product_credit":
        return False
    if n(r.get("semantic_class")) == "waste_treatment_or_disposal":
        return False
    text = " ".join(n(r.get(k)) for k in ["flow_type", "direction", "review_state", "mapping_path"])
    name = n(flow_name(r))
    return "output" in text or "co_product" in text or "coproduct" in text or "co-product" in name or "coproduct" in name


def is_biosphere_or_emission(r: dict[str, Any]) -> bool:
    try:
        contract = ontology_contract(r)
        if contract.get("route_type") == ROUTE_BIOSPHERE_FLOW:
            return True
        ontology = classify_lci_exchange(r, {})
        if ontology.route_type == ROUTE_BIOSPHERE_FLOW:
            return True
    except Exception:
        pass
    text = " ".join(n(r.get(k)) for k in ["flow_type", "direction", "review_state", "mapping_path"])
    name = n(flow_name(r))
    return "biosphere" in text or "emission" in text or "emissions" in name


def provider_mapping_exclusion_reason(r: dict[str, Any]) -> str | None:
    """Return a contract-first reason to skip technosphere provider selection."""
    contract = ontology_contract(r)
    if n(contract.get("route_type")) == ROUTE_STRUCTURAL_OUTPUT:
        return "ontology_route_not_technosphere_provider:structural_output"

    semantic_contract = r.get("semantic_contract")
    if not isinstance(semantic_contract, dict):
        metadata = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
        semantic_contract = metadata.get("semantic_contract")
    if isinstance(semantic_contract, dict) and semantic_contract.get("biosphere_route") is not True:
        if semantic_contract.get("mapping_eligible") is False or semantic_contract.get("requires_provider") is False:
            return "semantic_contract_excluded_non_external_exchange"
    return None


def is_foreground_connector(r: dict[str, Any], recs: dict[str, dict[str, Any]], ratio_ids: set[str]) -> tuple[bool, str | None]:
    rid = str(r.get("record_id"))
    if rid not in ratio_ids or is_output_or_coproduct(r):
        return False, None
    rec = recs.get(rid, {})
    notes = n(rec.get("notes"))
    cp = r.get("context_pack") or {}
    has_bridge = bool(cp.get("upstream_stage")) and bool(cp.get("downstream_stage"))
    explicit = "connects" in notes and any(t in notes for t in ["conversion", "stage", "upstream", "downstream", "farming"])
    return (has_bridge and explicit), "explicit_foreground_stage_connector" if has_bridge and explicit else None


def mark_excluded(r: dict[str, Any], reason: str) -> None:
    r["selected_candidate"] = None
    r.pop("mapped_candidate_id", None)
    r.pop("provider_id", None)
    r["resolution_decision"] = "exclude"
    r["decision"] = "exclude"
    r["review_state"] = "foreground_connector_excluded" if "foreground" in reason else "structural_non_input_excluded"
    r["mapping_path"] = f"deterministic_veto:{reason}"
    r["needs_attention"] = False
    r["risk_level"] = None
    r["calculation_policy"] = {
        "include_in_calculation": False,
        "calculation_route": "excluded_by_deterministic_veto",
        "mapping_quality": "not_background_technosphere_input",
        "risk_level": None,
        "policy_source": "llm_selector_policy_v1",
        "veto_reason": reason,
    }


def should_review(r: dict[str, Any], scope: str) -> bool:
    if scope == "all":
        return True
    decision = r.get("resolution_decision") or r.get("decision")
    state = n(r.get("review_state"))
    risk = n(r.get("risk_level"))
    if decision != "accept":
        return True
    if "proxy" in state or risk in {"medium", "high", "critical"}:
        return True
    if not r.get("selected_candidate"):
        return True
    return False


def setup_db(project: str, database: str):
    import bw2data as bd
    if project:
        bd.projects.set_current(project)
    dbs = list(bd.databases)
    if database not in dbs:
        raise SystemExit(f"Brightway database {database!r} not found in project {bd.projects.current!r}; available={dbs}")
    db = bd.Database(database)
    if len(db) <= 0:
        raise SystemExit(f"Brightway database {database!r} is empty in project {bd.projects.current!r}")
    return db


def act_to_candidate(act: Any) -> dict[str, Any]:
    d = dict(act)
    name = d.get("name")
    ref = d.get("reference product")
    return {
        "candidate_name": f"{name} | {ref} | Brightway",
        "candidate_id": d.get("code") or getattr(act, "key", ["", ""])[1],
        "activity_name": name,
        "reference_product_name": ref,
        "reference_unit": d.get("unit"),
        "location": d.get("location"),
    }


def candidate_text(c: dict[str, Any]) -> str:
    return n(" ".join(str(c.get(k) or "") for k in ["activity_name", "reference_product_name", "candidate_name", "location"]))


def load_profile_queries(profile_paths: list[Path], flow: str, context: str) -> list[str]:
    out: list[str] = []
    for pp in profile_paths:
        if not pp.exists():
            continue
        prof = load_json(pp)
        for rule in prof.get("query_expansion_rules", []):
            triggers = [n(x) for x in rule.get("triggers") or []]
            if any(t and (t in n(flow) or t in n(context)) for t in triggers):
                out.extend(str(x) for x in rule.get("queries") or [])
        for fam in prof.get("families", []):
            triggers = [n(x) for x in fam.get("trigger_terms_any") or []]
            if any(t and t in n(flow) for t in triggers):
                out.extend(str(x) for x in fam.get("search_terms") or [])
    return out


def record_context(r: dict[str, Any], rec: dict[str, Any] | None) -> str:
    parts = [flow_name(r), r.get("stage") or "", r.get("flow_type") or "", r.get("direction") or ""]
    for obj in [r.get("context_pack"), r.get("mapping_contract"), rec, (rec or {}).get("metadata") if isinstance(rec, dict) else None]:
        if isinstance(obj, dict):
            for v in obj.values():
                if isinstance(v, (str, int, float)):
                    parts.append(str(v))
                elif isinstance(v, list):
                    parts.extend(str(x) for x in v[:30] if isinstance(x, (str, int, float)))
    return " ".join(parts)


def search_db(
    db: Any,
    queries: list[str],
    target_location: str | None,
    fallback_locations: Any,
    max_candidates: int,
    max_per_query: int,
) -> list[dict[str, Any]]:
    """
    Build a balanced candidate pool across all queries.

    v1 bug:
      The first broad query, e.g. "Calcium carbonate", could fill the whole
      max_candidates pool before later specific queries such as
      "soil pH raising agent" or "quicklime" were considered.

    v2 behavior:
      Score every candidate against every query, keep each candidate's best
      evidence, and sort globally. This lets specific functional/proxy queries
      compete fairly with broad literal-name queries.
    """
    candidates = [act_to_candidate(act) for act in db]

    weak_words = {"for", "the", "and", "market", "production", "from", "to", "of", "in", "as"}
    evidence_by_id: dict[str, tuple[float, dict[str, Any], list[str]]] = {}

    def query_specificity(q: str) -> float:
        qt = [t for t in toks(q) if t not in weak_words]
        # Longer, more specific queries should not be drowned out by broad names.
        return min(20.0, max(0.0, (len(qt) - 1) * 4.0))

    def score(c: dict[str, Any], q: str) -> tuple[float, list[str]]:
        text = candidate_text(c)
        activity = n(c.get("activity_name"))
        ref = n(c.get("reference_product_name"))
        qt = [t for t in toks(q) if t not in weak_words]
        if not qt:
            return 0.0, []

        hits = [t for t in qt if t in text]
        if not hits:
            return 0.0, []

        reasons = [f"query={q}", "hits=" + ",".join(hits)]
        s = len(hits) * 10.0

        if n(q) in text:
            s += 30.0
            reasons.append("exact_query_phrase_in_candidate")

        # Functional/proxy terms should be strongly represented.
        functional_terms = [
            "soil ph raising agent",
            "quicklime",
            "enzymes",
            "enzyme",
            "amylase",
            "fodder yeast",
            "limestone",
            "agricultural lime",
        ]
        for term in functional_terms:
            if term in n(q) and term in text:
                s += 45.0
                reasons.append(f"functional_term_match:{term}")

        if target_location and n(c.get("location")) == n(target_location):
            s += 8.0
            reasons.append("location_match_target")
        elif n(c.get("location")) in {"row", "glo", "rer"}:
            s += 4.0
            reasons.append("location_fallback")

        if activity.startswith("market for") or "generic market" in activity:
            s += 8.0
            reasons.append("market_or_generic_market")

        s += query_specificity(q)
        return s, reasons

    for q in queries:
        scored_for_query = []
        for c in candidates:
            s, reasons = score(c, q)
            if s <= 0:
                continue
            scored_for_query.append((s, c, reasons))

        scored_for_query.sort(key=lambda x: (-x[0], stable_text(x[1].get("candidate_name")), stable_text(x[1].get("candidate_id"))))

        # Keep top candidates per query, but merge globally afterwards.
        for s, c, reasons in scored_for_query[:max_per_query]:
            cid = str(c.get("candidate_id"))
            old = evidence_by_id.get(cid)
            if old is None or s > old[0]:
                evidence_by_id[cid] = (s, c, reasons)

    geo_policy = make_geo_policy(target_location, fallback_locations)
    merged = sorted(
        evidence_by_id.values(),
        key=lambda x: (-x[0], candidate_sort_key({**x[1], "_retrieval_score": x[0]}, geo_policy=geo_policy)),
    )
    out = []
    for s, c, reasons in merged[:max_candidates]:
        c = dict(c)
        c["_retrieval_score"] = s
        c["_retrieval_reasons"] = reasons
        out.append(c)
    return out


def llm_env() -> tuple[str | None, str | None, str]:
    apply_llm_model_profile(force=True)
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("LLM_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL") or os.environ.get("DASHSCOPE_BASE_URL") or os.environ.get("LLM_BASE_URL")
    model = os.environ.get("OPENAI_MODEL") or os.environ.get("DASHSCOPE_MODEL") or os.environ.get("LLM_MODEL") or FORMAL_MODEL
    return api_key, base_url.rstrip("/") if base_url else None, model


def llm_cache_settings() -> tuple[str, Path | None]:
    mode = (os.environ.get("LLM_CACHE_MODE") or "off").strip().lower()
    cache_dir = os.environ.get("LLM_CACHE_DIR") or "artifacts/llm_cache"
    return mode, Path(cache_dir) if cache_dir else None


def llm_cache_key(url: str, payload: dict[str, Any]) -> str:
    blob = json.dumps({"url": url, "payload": payload}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _llm_network_worker(queue: Any, *, url: str, payload: dict[str, Any], api_key: str, timeout: int) -> None:
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        try:
            result = json.loads(content)
        except Exception:
            m = re.search(r"\{.*\}", content, flags=re.S)
            if m:
                result = json.loads(m.group(0))
            else:
                raise
        queue.put(("ok", result))
    except BaseException as exc:  # pragma: no cover - exercised through parent process
        queue.put(("error", type(exc).__name__, str(exc)))


def _call_llm_network(url: str, payload: dict[str, Any], api_key: str, timeout: int) -> dict[str, Any]:
    if os.environ.get("BASELINE_LLM_USE_SUBPROCESS_TIMEOUT", "0") == "0":
        queue: list[Any] = []
        class _InlineQueue:
            def put(self, value: Any) -> None:
                queue.append(value)

        _llm_network_worker(_InlineQueue(), url=url, payload=payload, api_key=api_key, timeout=timeout)
        status, *out = queue[0]
    else:
        wall_timeout = int(os.environ.get("BASELINE_LLM_WALL_TIMEOUT", str(max(30, int(timeout) + 30))))
        ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
        queue = ctx.Queue(maxsize=1)
        process = ctx.Process(
            target=_llm_network_worker,
            kwargs={"queue": queue, "url": url, "payload": payload, "api_key": api_key, "timeout": timeout},
        )
        process.daemon = True
        process.start()
        process.join(wall_timeout)
        if process.is_alive():
            process.terminate()
            process.join(5)
            if process.is_alive():
                process.kill()
                process.join(5)
            raise TimeoutError(f"Baseline LLM subprocess wall-clock timeout after {wall_timeout}s")
        if queue.empty():
            raise RuntimeError(f"Baseline LLM subprocess exited without a response (exitcode={process.exitcode})")
        status, *out = queue.get()
    if status == "ok":
        return out[0]
    error_type = out[0] if out else "Exception"
    message = out[1] if len(out) > 1 else ""
    raise RuntimeError(f"{error_type}: {message}")


def call_llm(messages: list[dict[str, str]], timeout: int = 90) -> dict[str, Any]:
    api_key, base_url, model = llm_env()
    if not api_key or not base_url:
        raise RuntimeError("Missing OpenAI-compatible API environment variables.")
    url = base_url if base_url.endswith("/chat/completions") else base_url + "/chat/completions"
    payload = {"model": model, "messages": messages, "temperature": 0, "response_format": {"type": "json_object"}}
    payload.update(openai_compatible_extra_payload_from_env(base_url=base_url, model=model))
    cache_mode, cache_dir = llm_cache_settings()
    cache_path = None
    if cache_dir is not None and cache_mode in {"read", "replay", "readwrite"}:
        cache_path = cache_dir / f"{llm_cache_key(url, payload)}.json"
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict):
                return cached
    if cache_mode == "replay" and cache_path is not None and not cache_path.exists():
        raise RuntimeError(f"LLM cache replay miss: {cache_path}")
    result = _call_llm_network(url, payload, api_key, timeout)
    if cache_path is not None and cache_mode in {"write", "readwrite"}:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return result


def llm_query_expansion(r: dict[str, Any], rec: dict[str, Any] | None) -> list[str]:
    prompt = {
        "task": "Generate concise ecoinvent/Brightway2 search terms for this LCI flow.",
        "flow": {
            "record_id": r.get("record_id"),
            "flow_name": flow_name(r),
            "unit": r.get("unit"),
            "flow_type": r.get("flow_type"),
            "direction": r.get("direction"),
            "stage": r.get("stage"),
            "context_pack": r.get("context_pack"),
        },
        "bundle_record": rec,
        "output_schema": {"search_terms": ["term1", "term2"], "proxy_family_hint": "string or null"}
    }
    try:
        obj = call_llm([
            {"role": "system", "content": "You generate database search terms for LCA mapping. Return JSON only."},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)}
        ])
        return [str(x) for x in (obj.get("search_terms") or []) if str(x).strip()][:8]
    except Exception as e:
        print(f"WARNING: query expansion failed for {r.get('record_id')} {flow_name(r)}: {e}")
        return []


def llm_query_repair(
    r: dict[str, Any],
    rec: dict[str, Any] | None,
    candidates: list[dict[str, Any]],
    selector: dict[str, Any] | None,
    finalizer_action: dict[str, Any] | None,
) -> list[str]:
    top_candidates: list[dict[str, Any]] = []
    for i, c in enumerate(candidates[:12]):
        ok, match_type, risk, reasons = candidate_contract_acceptance(r, c)
        top_candidates.append({
            "index": i,
            "candidate": selected_payload(c),
            "contract_ok": ok,
            "match_type": match_type,
            "risk_level": risk,
            "rejection_or_acceptance_reasons": reasons[:12],
        })
    prompt = {
        "task": "Repair failed ecoinvent/Brightway2 search terms for this LCI flow after candidate review.",
        "instruction": (
            "Return concise database search terms that could retrieve exact providers or defensible same-family proxies. "
            "Do not return the rejected candidate names unless they are semantically valid. "
            "Prefer material/process identity terms over geographic variants."
        ),
        "flow": {
            "record_id": r.get("record_id"),
            "flow_name": flow_name(r),
            "unit": r.get("unit"),
            "flow_type": r.get("flow_type"),
            "direction": r.get("direction"),
            "stage": r.get("stage"),
            "semantic_class": r.get("semantic_class"),
            "mapping_contract": r.get("mapping_contract"),
        },
        "bundle_record": rec,
        "previous_selector": selector or {},
        "finalizer_action": finalizer_action or {},
        "reviewed_candidates": top_candidates,
        "output_schema": {
            "search_terms": ["exact term", "proxy family term"],
            "repair_rationale": "short explanation",
        },
    }
    try:
        obj = call_llm([
            {"role": "system", "content": "You repair LCA database retrieval queries after candidate rejection. Return JSON only."},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ], timeout=120)
        return [str(x).strip() for x in (obj.get("search_terms") or []) if str(x).strip()][:10]
    except Exception as e:
        print(f"WARNING: query repair failed for {r.get('record_id')} {flow_name(r)}: {e}")
        return []


def heuristic_select(r: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any]:
    flow_tokens = set(toks(flow_name(r)))
    scored = []
    aggregate_flow = bool(ontology_contract(r).get("aggregate_flow"))
    for i, c in enumerate(candidates):
        ct = set(toks(candidate_text(c)))
        hits = len(flow_tokens & ct)
        market = 1 if n(c.get("activity_name")).startswith("market for") else 0
        role_bonus = 8 if aggregate_flow and aggregate_proxy_role(c) == "component_proxy" else 0
        generic_penalty = 4 if aggregate_flow and aggregate_proxy_role(c) == "generic_aggregate_provider" else 0
        scored.append((hits * 10 + market + role_bonus - generic_penalty, -retrieval_score(c), i))
    scored.sort(reverse=True)
    if not scored or scored[0][0] <= 0:
        return {"decision": "escalate", "selected_index": None, "match_type": "invalid", "risk_level": "high", "confidence": "low", "rationale": "No reliable candidate.", "required_human_check": True}
    return {"decision": "proxy_accept", "selected_index": scored[0][2], "match_type": "functional_proxy", "risk_level": "high", "confidence": "low", "rationale": "Heuristic fallback because LLM selector unavailable.", "required_human_check": True}


def llm_select(
    r: dict[str, Any],
    rec: dict[str, Any] | None,
    candidates: list[dict[str, Any]],
    *,
    geo_policy: GeographyPolicy,
) -> dict[str, Any]:
    cand = []
    for i, c in enumerate(candidates[:80]):
        unit_ok, unit_reason, unit_audit = unit_compatibility(c, r)
        ok, match_type, risk, reasons = candidate_contract_acceptance(r, c)
        geo_bonus, geo_reasons, geo_audit = geo_policy.score_location(c.get("location"))
        cand.append({
            "index": i,
            "activity_name": c.get("activity_name"),
            "reference_product_name": c.get("reference_product_name"),
            "unit": c.get("reference_unit"),
            "location": c.get("location"),
            "candidate_name": c.get("candidate_name"),
            "retrieval_score": c.get("_retrieval_score"),
            "retrieval_reasons": c.get("_retrieval_reasons"),
            "aggregate_proxy_role": aggregate_proxy_role(c) or None,
            "aggregate_role_note": (
                "Audit tag only; it is not a ranking priority. For aggregate LCI rows, choose the most semantically representative proxy."
                if ontology_contract(r).get("aggregate_flow") else None
            ),
            "contract_acceptance": ok,
            "contract_match_type": match_type,
            "contract_risk_level": risk,
            "contract_reasons": reasons[:8],
            "unit_compatibility": unit_reason,
            "unit_audit": unit_audit,
            "location_priority_bonus": geo_bonus,
            "location_priority_reasons": geo_reasons,
            "location_audit": geo_audit,
        })
    prompt = {
        "task": "Select the best database candidate for this LCI flow, or reject/escalate.",
        "flow": {
            "record_id": r.get("record_id"),
            "flow_name": flow_name(r),
            "unit": r.get("unit"),
            "flow_type": r.get("flow_type"),
            "direction": r.get("direction"),
            "stage": r.get("stage"),
            "context_pack": r.get("context_pack"),
            "mapping_contract": r.get("mapping_contract"),
            "target_location": r.get("target_location"),
            "location_fallback_order": parse_location_fallback(r.get("location_fallback_order") or r.get("fallback_locations") or None),
            "effective_location_order": geo_policy.effective_location_order,
        },
        "bundle_record": rec,
        "candidates": cand,
        "rules": [
            "Use accept only for direct or close synonym matches.",
            "Use proxy_accept for functional proxies and assign medium/high risk.",
            "Reject unrelated activity/reference-product-only matches.",
            "Do not choose foreground connectors or co-product outputs as background inputs.",
            "If semantic and unit compatibility are equivalent, prefer the target location, then the effective location order.",
            "Do not claim 'no location specified' when target_location or location_fallback_order is present in the flow or contract.",
            "If you choose a lower-ranked candidate, explain why the higher-ranked candidate is not better on semantic, unit, or contract grounds.",
            "For aggregate LCI flows, aggregate_proxy_role is an audit label, not a priority order.",
            "For aggregate LCI flows, prefer the semantically most representative industry-specific component proxy over a generic chemical/material market when both pass contract and unit gates.",
            "For aggregate LCI flows, generic organic/inorganic chemical markets are fallback or sensitivity proxies unless no industry-specific component proxy is semantically representative.",
        ],
        "output_schema": {
            "decision": "accept | proxy_accept | reject | escalate",
            "selected_index": "integer or null",
            "match_type": "direct | synonym | functional_proxy | broad_proxy | invalid",
            "risk_level": "low | medium | high | critical",
            "confidence": "high | medium | low",
            "rationale": "short reason",
            "required_human_check": "boolean",
            "selected_candidate_location": "string or null",
        }
    }
    return call_llm([
        {"role": "system", "content": "You are a strict LCA database mapping reviewer. Return JSON only."},
        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)}
    ])


def deterministic_veto(r: dict[str, Any], c: dict[str, Any]) -> list[str]:
    reasons = []
    identity_gate = identity_gate_audit(r, c)
    if not identity_gate.get("ok"):
        reasons.append("identity_gate:" + str(identity_gate.get("status")))
    text = candidate_text(c)
    flow = n(flow_name(r))
    if any(t in flow for t in ["yeast", "amylase", "enzyme"]) and any(t in text for t in ["electricity", "land tenure", "energy feed, gross"]):
        reasons.append("biological_or_enzyme_input_to_unrelated_energy_or_land")
    if any(t in text for t in ["rare earth", "cobalt production"]) and not any(t in flow for t in ["rare earth", "cobalt"]):
        reasons.append("unrelated_metal_process")
    if "calcium carbonate" in flow and "precipitated" in text and any(t in n(json.dumps(r, ensure_ascii=False)) for t in ["soil", "farming", "corn", "liming"]):
        reasons.append("precipitated_caco3_veto_for_liming_context")
    return reasons


def semantic_similarity_signals(r: dict[str, Any], c: dict[str, Any]) -> dict[str, Any]:
    flow_text = n(" ".join(str(x or "") for x in [
        flow_name(r),
        r.get("raw_flow_name"),
        r.get("canonical_flow_name"),
        r.get("semantic_class"),
        (r.get("mapping_contract") or {}).get("semantic_class") if isinstance(r.get("mapping_contract"), dict) else "",
    ]))
    cand_text = n(" ".join(str(x or "") for x in [
        c.get("candidate_name"),
        c.get("activity_name"),
        c.get("reference_product_name"),
        c.get("reference_product"),
    ]))
    flow_tokens = {t for t in toks(flow_text) if len(t) >= 3}
    cand_tokens = {t for t in toks(cand_text) if len(t) >= 3}
    overlap = sorted(flow_tokens & cand_tokens)
    overlap_score = len(overlap)
    return {
        "flow_tokens": sorted(flow_tokens),
        "candidate_tokens": sorted(cand_tokens),
        "token_overlap": overlap,
        "token_overlap_score": overlap_score,
        "same_or_related_family": overlap_score >= 1 or bool(set(flow_tokens) & set(cand_tokens)),
        "candidate_text": cand_text,
        "flow_text": flow_text,
    }


def finalizer_rank_candidate(r: dict[str, Any], c: dict[str, Any], geo_policy: GeographyPolicy) -> tuple[tuple[Any, ...], dict[str, Any]]:
    unit_ok, unit_reason, unit_audit = unit_compatibility(c, r)
    ok, match_type, risk, reasons = candidate_contract_acceptance(r, c)
    veto = deterministic_veto(r, c)
    geo_bonus, geo_reasons, geo_audit = geo_policy.score_location(c.get("location"))
    semantic = semantic_similarity_signals(r, c)
    identity_gate = identity_gate_audit(r, c)
    contract = ontology_contract(r)
    family = n(contract.get("flow_family"))
    secondary = n(contract.get("secondary_family"))
    route = n(contract.get("electricity_generation_route") or (r.get("mapping_contract") or {}).get("electricity_generation_route"))
    cand_text_l = n(candidate_text(c))
    ref_l = n(c.get("reference_product_name") or c.get("reference_product"))
    default_supply_penalty = 0
    default_supply_bonus = 0
    route_specific_rank = 0
    route_specific_reasons: list[str] = []
    if family == "electricity" and route:
        if route not in cand_text_l:
            route_specific_rank += 8
            route_specific_reasons.append(f"electricity_generation_route_missing:{route}")
        elif "electricity production" in cand_text_l:
            route_specific_rank -= 4
            route_specific_reasons.append(f"electricity_generation_route_match:{route}")
        if cand_text_l.startswith("market for electricity") or cand_text_l.startswith("market group for electricity"):
            route_specific_rank += 8
            route_specific_reasons.append("route_specific_electricity_deprioritizes_generic_market")
        if route == "photovoltaic":
            source_text = n(" ".join(str(x or "") for x in [
                r.get("flow_name"),
                r.get("raw_flow_name"),
                r.get("canonical_flow_name"),
                contract.get("flow_identity"),
            ]))
            source_requests_building_pv = any(
                term in source_text
                for term in ["roof", "flat-roof", "slanted-roof", "facade", "building integrated", "building-integrated"]
            )
            source_installation_match = False
            for term in ["flat-roof", "slanted-roof", "facade", "roof"]:
                if term in source_text and term in cand_text_l:
                    route_specific_rank -= 10
                    source_installation_match = True
                    route_specific_reasons.append(f"photovoltaic_source_requested_installation_type:{term}")
                    break
            if not source_installation_match and ("open ground" in cand_text_l or "utility scale" in cand_text_l or "570kwp" in cand_text_l):
                route_specific_rank -= 7
                route_specific_reasons.append("photovoltaic_generic_supply_prefers_open_ground")
            if not source_requests_building_pv and any(
                term in cand_text_l
                for term in ["facade", "flat-roof", "slanted-roof", "roof installation", "laminated, integrated"]
            ):
                route_specific_rank += 6
                route_specific_reasons.append("photovoltaic_building_specific_deprioritized_without_source_request")
    if family == "electricity" and not route:
        if "medium voltage" in ref_l:
            default_supply_bonus = 0
        elif "high voltage" in ref_l or "low voltage" in ref_l:
            default_supply_penalty += 2
        if geo_audit.get("location_match_type") == "non_preferred_location":
            default_supply_penalty += 4
    if family == "fuel_or_energy_carrier_input":
        if any(x in cand_text_l for x in ("passenger car", "transport, passenger", "vehicle production", "market for transport")):
            default_supply_penalty += 8
        if any(x in cand_text_l for x in ("dewatering of ethanol", "ethanol from biomass", "market for biomass", "market for wood chips")):
            default_supply_penalty += 6
        if secondary == "heat_or_steam_utility" and any(x in cand_text_l for x in ("heat production", "steam production")):
            default_supply_bonus = 0
    return (
        (
            0 if not veto else 1,
            0 if ok else 1,
            0 if identity_gate.get("ok") else 1,
            _unit_preference_rank(unit_ok, unit_reason),
            route_specific_rank,
            default_supply_penalty,
            -geo_bonus,
            aggregate_proxy_role_rank(c) if ontology_contract(r).get("aggregate_flow") else 0,
            default_supply_bonus,
            -semantic["token_overlap_score"],
            -retrieval_score(c),
            stable_text(c.get("candidate_name")),
            stable_text(c.get("candidate_id") or c.get("provider_id")),
        ),
        {
            "contract_ok": ok,
            "contract_match_type": match_type,
            "contract_risk": risk,
            "contract_reasons": reasons,
            "unit_ok": unit_ok,
            "unit_reason": unit_reason,
            "unit_audit": unit_audit,
            "veto": veto,
            "geo_bonus": geo_bonus,
            "geo_reasons": geo_reasons,
            "geo_audit": geo_audit,
            "semantic": semantic,
            "identity_gate": identity_gate,
            "aggregate_proxy_role": aggregate_proxy_role(c) or None,
            "default_supply_penalty": default_supply_penalty,
            "route_specific_rank": route_specific_rank,
            "route_specific_reasons": route_specific_reasons,
        },
    )


def _unit_preference_rank(unit_ok: bool | None, unit_reason: Any) -> int:
    reason = n(unit_reason)
    if unit_ok is True and reason == "exact_unit_match":
        return 0
    if unit_ok is True:
        return 1
    if unit_ok is None and "cross_dimension_provider_unit_bridge_required" in reason:
        return 3
    if unit_ok is None:
        return 2
    return 4


def finalizer_should_override(
    r: dict[str, Any],
    selected: dict[str, Any],
    candidate: dict[str, Any],
    *,
    selected_idx: int,
    candidate_idx: int,
    geo_policy: GeographyPolicy,
) -> tuple[bool, str, dict[str, Any]]:
    selected_rank, selected_meta = finalizer_rank_candidate(r, selected, geo_policy)
    candidate_rank, candidate_meta = finalizer_rank_candidate(r, candidate, geo_policy)
    if selected_meta["contract_ok"] is not True:
        return False, "selected_candidate_not_evaluator_accepted", {
            "selected": selected_meta,
            "candidate": candidate_meta,
        }
    if candidate_meta["veto"]:
        return False, "candidate_hard_vetoed", candidate_meta
    if candidate_meta["contract_ok"] is not True:
        return False, "candidate_contract_failed", candidate_meta
    if candidate_meta["unit_ok"] is False:
        return False, "candidate_unit_incompatible", candidate_meta

    selected_unit_rank = _unit_preference_rank(selected_meta["unit_ok"], selected_meta["unit_reason"])
    candidate_unit_rank = _unit_preference_rank(candidate_meta["unit_ok"], candidate_meta["unit_reason"])
    if (
        candidate_unit_rank < selected_unit_rank
        and selected_meta["identity_gate"].get("ok")
        and candidate_meta["identity_gate"].get("ok")
        and selected_meta["contract_ok"] is True
        and candidate_meta["contract_ok"] is True
    ):
        return True, "dominant_unit_evidence", {
            "selected": selected_meta,
            "candidate": candidate_meta,
            "selected_unit_rank": selected_unit_rank,
            "candidate_unit_rank": candidate_unit_rank,
        }

    selected_route_rank = int(selected_meta.get("route_specific_rank") or 0)
    candidate_route_rank = int(candidate_meta.get("route_specific_rank") or 0)
    if (
        candidate_route_rank < selected_route_rank
        and selected_meta["identity_gate"].get("ok")
        and candidate_meta["identity_gate"].get("ok")
        and selected_meta["contract_ok"] is True
        and candidate_meta["contract_ok"] is True
        and candidate_meta["unit_ok"] in {True, None}
    ):
        return True, "dominant_route_specific_evidence", {
            "selected": selected_meta,
            "candidate": candidate_meta,
            "selected_route_rank": selected_route_rank,
            "candidate_route_rank": candidate_route_rank,
        }

    # Conservative dominance: same/related semantic family, unit compatible,
    # contract not worse, and better location or meaningfully higher score.
    candidate_sem = candidate_meta["semantic"]
    selected_sem = selected_meta["semantic"]
    semantic_overlap = len(set(candidate_sem["token_overlap"]) & set(selected_sem["token_overlap"]))
    sem_related = semantic_overlap > 0 or candidate_sem["same_or_related_family"] or selected_sem["same_or_related_family"]
    if not sem_related:
        return False, "semantic_ambiguity", {
            "selected": selected_meta,
            "candidate": candidate_meta,
        }

    candidate_geo = candidate_meta["geo_audit"]
    selected_geo = selected_meta["geo_audit"]
    cand_loc = normalize_location(candidate.get("location"))
    sel_loc = normalize_location(selected.get("location"))
    location_better = candidate_meta["geo_bonus"] > selected_meta["geo_bonus"] or (
        candidate_geo.get("location_match_type") in {"target_exact", "fallback", "default_preferred"}
        and selected_geo.get("location_match_type") not in {"target_exact", "fallback", "default_preferred"}
    )
    score_delta = retrieval_score(candidate) - retrieval_score(selected)
    score_better = score_delta >= max(100.0, abs(retrieval_score(selected)) * 0.15)

    # Location is only a tie-breaker after identity and unit compatibility.
    # It must never replace a direct identity match with a merely same-family
    # provider from a preferred geography.
    selected_identity = selected_meta["identity_gate"].get("status")
    candidate_identity = candidate_meta["identity_gate"].get("status")
    identity_equivalent = (
        selected_identity == candidate_identity
        and selected_meta["semantic"]["token_overlap_score"] <= candidate_meta["semantic"]["token_overlap_score"]
        and retrieval_score(candidate) >= retrieval_score(selected) * 0.90
    )

    if location_better and identity_equivalent and (candidate_meta["contract_ok"] is True or selected_meta["contract_ok"] is not False):
        return True, "dominant_location_evidence", {
            "selected": selected_meta,
            "candidate": candidate_meta,
            "location_better": True,
            "score_delta": score_delta,
        }
    if score_better and sem_related and candidate_meta["contract_ok"] is True and candidate_meta["unit_ok"] in {True, None}:
        return True, "dominant_score_evidence", {
            "selected": selected_meta,
            "candidate": candidate_meta,
            "location_better": location_better,
            "score_delta": score_delta,
        }
    return False, "ambiguous_finalizer_no_override", {
        "selected": selected_meta,
        "candidate": candidate_meta,
        "location_better": location_better,
        "score_delta": score_delta,
        "selected_location": sel_loc or None,
        "candidate_location": cand_loc or None,
    }


DIRECT_OR_EXACT_MATCH_TYPES = {"direct", "synonym", "exact", "close_synonym"}
PROXY_FALLBACK_REQUIRES_QUERY_REPAIR_REASON = "selector_explicit_reject_requires_query_repair_before_proxy_fallback"


def _fallback_is_direct_or_exact(fallback: dict[str, Any] | None) -> bool:
    if not isinstance(fallback, dict):
        return False
    return n(fallback.get("match_type")) in DIRECT_OR_EXACT_MATCH_TYPES


def _block_proxy_fallback_for_query_repair(selector: dict[str, Any], fallback: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], int]:
    selector = dict(selector)
    selector["selector_override_reason"] = PROXY_FALLBACK_REQUIRES_QUERY_REPAIR_REASON
    selector["dominance_evidence"] = {"fallback": fallback}
    selector["finalizer_warning"] = {
        "kind": "selector_explicit_reject_proxy_fallback_blocked",
        "reason": "The LLM selector explicitly rejected or invalidated the candidate pool; proxy fallback must first trigger query repair and re-search.",
    }
    return selector, {"decision": "escalate", "reason": PROXY_FALLBACK_REQUIRES_QUERY_REPAIR_REASON}, -1


def apply_finalizer(r: dict[str, Any], candidates: list[dict[str, Any]], selector: dict[str, Any], geo_policy: GeographyPolicy) -> tuple[dict[str, Any], dict[str, Any], int]:
    selector_decision = n(selector.get("decision"))
    selector_match_type = n(selector.get("match_type"))
    selector_confidence = n(selector.get("confidence"))
    selector_explicit_reject = (
        selector_decision in {"reject", "invalid", "no_match", "non_accept"}
        or selector_match_type == "invalid"
    )
    selector_explicit_escalate = selector_decision == "escalate"
    idx = selector.get("selected_index")
    if idx is None:
        if selector_explicit_reject:
            fallback = deterministic_topk_reselection(r, candidates, candidate_limit=None, geo_policy=geo_policy)
            if fallback is None:
                selector = dict(selector)
                selector["selector_override_reason"] = "selector_explicit_reject_no_contract_valid_fallback"
                selector["finalizer_warning"] = {
                    "kind": "selector_explicit_reject",
                    "reason": "Reviewer rejected all candidates and no deterministic contract-valid fallback was available.",
                }
                return selector, {"decision": "escalate", "reason": "selector_explicit_reject"}, -1
            if not _fallback_is_direct_or_exact(fallback):
                return _block_proxy_fallback_for_query_repair(selector, fallback)
            selector = dict(selector)
            selector["llm_suggested_index"] = None
            selector["llm_suggested_candidate"] = None
            selector["selector_finalizer_policy"] = {
                "target_location": geo_policy.target_location,
                "location_fallback_order": list(geo_policy.fallback_locations or []),
                "effective_location_order": geo_policy.effective_location_order,
            }
            selector["selector_override_reason"] = "selector_explicit_reject_overridden_by_contract_valid_fallback"
            selector["dominance_evidence"] = {"fallback": fallback, "selected_missing_index": True}
            selector["final_selected_index"] = int(fallback["selected_index"])
            selector["finalizer_warning"] = {
                "kind": "selector_explicit_reject_overridden",
                "reason": "The LLM selector rejected the pool, but deterministic evaluator recovered a contract-valid candidate.",
            }
            return dict(fallback, previous_selector_result=selector), {"decision": "override", "reason": "selector_explicit_reject_contract_reselection"}, int(fallback["selected_index"])
        fallback = deterministic_topk_reselection(r, candidates, candidate_limit=None, geo_policy=geo_policy)
        if fallback is not None:
            if selector_explicit_escalate and fallback.get("match_type") not in {"direct", "synonym", "exact", "close_synonym"}:
                selector = dict(selector)
                selector["selector_override_reason"] = "selector_escalate_proxy_fallback_blocked"
                selector["dominance_evidence"] = {"fallback": fallback, "selected_missing_index": True}
                selector["finalizer_warning"] = {
                    "kind": "selector_escalate_proxy_fallback_blocked",
                    "reason": "Reviewer escalated the flow; deterministic fallback may only rescue direct/exact candidates.",
                }
                return selector, {"decision": "escalate", "reason": "selector_escalate_proxy_fallback_blocked"}, -1
            selector = dict(selector)
            selector["llm_suggested_index"] = None
            selector["llm_suggested_candidate"] = None
            selector["selector_finalizer_policy"] = {
                "target_location": geo_policy.target_location,
                "location_fallback_order": list(geo_policy.fallback_locations or []),
                "effective_location_order": geo_policy.effective_location_order,
            }
            selector["selector_override_reason"] = "selector_non_accept_deterministic_reselection"
            selector["dominance_evidence"] = {"fallback": fallback, "selected_missing_index": True}
            selector["final_selected_index"] = int(fallback["selected_index"])
            selector["finalizer_warning"] = {
                "kind": "selector_missing_index",
                "reason": "llm_selector_rejected_or_escalated_but_contract_valid_deterministic_fallback_exists",
            }
            return dict(fallback, previous_selector_result=selector), {"decision": "override", "reason": "selector_non_accept_deterministic_reselection"}, int(fallback["selected_index"])
        return selector, {"decision": "escalate", "reason": "selector_missing_index"}, -1
    try:
        selected_idx = int(idx)
        selected = candidates[selected_idx]
    except Exception:
        return selector, {"decision": "escalate", "reason": "selector_invalid_index"}, -1

    selector = dict(selector)
    selector["llm_suggested_index"] = selected_idx
    selector["llm_suggested_candidate"] = selected_payload(selected)
    selector["selector_finalizer_policy"] = {
        "target_location": geo_policy.target_location,
        "location_fallback_order": list(geo_policy.fallback_locations or []),
        "effective_location_order": geo_policy.effective_location_order,
    }
    selector["finalizer_warning"] = None
    selector["needs_attention"] = bool(selector.get("required_human_check"))

    selected_contract_ok, selected_match_type, selected_risk, selected_reasons = candidate_contract_acceptance(r, selected)
    selected_unit_ok, selected_unit_reason, selected_unit_audit = unit_compatibility(selected, r)

    if selector_explicit_reject:
        fallback = deterministic_topk_reselection(r, candidates, excluded_indexes={selected_idx}, candidate_limit=None, geo_policy=geo_policy)
        if fallback is not None:
            if not _fallback_is_direct_or_exact(fallback):
                blocked_selector, blocked_action, _blocked_idx = _block_proxy_fallback_for_query_repair(selector, fallback)
                return blocked_selector, blocked_action, selected_idx
            selector["selector_override_reason"] = "selector_explicit_reject_selected_candidate_overridden_by_contract_valid_fallback"
            selector["dominance_evidence"] = {
                "selected_contract_ok": selected_contract_ok,
                "selected_match_type": selected_match_type,
                "selected_risk": selected_risk,
                "selected_reasons": selected_reasons,
                "selected_unit_ok": selected_unit_ok,
                "selected_unit_reason": selected_unit_reason,
                "selected_unit_audit": selected_unit_audit,
                "fallback": fallback,
            }
            selector["finalizer_warning"] = {
                "kind": "selector_explicit_reject_overridden",
                "reason": "The LLM selector rejected the selected candidate, but deterministic evaluator recovered a different contract-valid candidate.",
            }
            return dict(fallback, previous_selector_result=selector), {"decision": "override", "reason": "selector_explicit_reject_contract_reselection"}, int(fallback["selected_index"])
        selector["selector_override_reason"] = "selector_explicit_reject_blocked_no_contract_valid_fallback"
        selector["dominance_evidence"] = {
            "selected_contract_ok": selected_contract_ok,
            "selected_match_type": selected_match_type,
            "selected_risk": selected_risk,
            "selected_reasons": selected_reasons,
            "selected_unit_ok": selected_unit_ok,
            "selected_unit_reason": selected_unit_reason,
            "selected_unit_audit": selected_unit_audit,
        }
        selector["finalizer_warning"] = {
            "kind": "selector_explicit_reject",
            "reason": "Reviewer rejected the selected candidate; finalizer will not promote it into calculation.",
        }
        return selector, {"decision": "escalate", "reason": "selector_explicit_reject"}, selected_idx
    if selector_explicit_escalate and selected_match_type not in {"direct", "synonym", "exact", "close_synonym"}:
        selector["selector_override_reason"] = "selector_escalate_proxy_blocked"
        selector["dominance_evidence"] = {
            "selected_contract_ok": selected_contract_ok,
            "selected_match_type": selected_match_type,
            "selected_risk": selected_risk,
            "selected_reasons": selected_reasons,
            "selected_unit_ok": selected_unit_ok,
            "selected_unit_reason": selected_unit_reason,
            "selected_unit_audit": selected_unit_audit,
        }
        selector["finalizer_warning"] = {
            "kind": "selector_escalate_proxy_blocked",
            "reason": "Reviewer escalated a non-direct proxy candidate; it must remain manual-review, not a calculable mapping.",
        }
        return selector, {"decision": "escalate", "reason": "selector_escalate_proxy_blocked"}, selected_idx

    selected_veto = deterministic_veto(r, selected)
    if selected_veto or not selected_contract_ok or selected_unit_ok is False:
        selector["finalizer_warning"] = {
            "kind": "hard_gate_fail",
            "reasons": selected_veto,
            "contract_ok": selected_contract_ok,
            "unit_ok": selected_unit_ok,
        }
        fallback = deterministic_topk_reselection(r, candidates, excluded_indexes={selected_idx}, geo_policy=geo_policy)
        if fallback is None:
            selector["selector_override_reason"] = "hard_gate_failure_no_alternative"
            selector["dominance_evidence"] = {
                "selected_veto": selected_veto,
                "selected_contract_ok": selected_contract_ok,
                "selected_unit_ok": selected_unit_ok,
                "selected_match_type": selected_match_type,
                "selected_risk": selected_risk,
                "selected_reasons": selected_reasons,
                "selected_unit_reason": selected_unit_reason,
                "selected_unit_audit": selected_unit_audit,
            }
            return selector, {"decision": "escalate", "reason": "hard_gate_failure_no_alternative", "veto": selected_veto}, selected_idx
        selector["selector_override_reason"] = "hard_gate_failure_deterministic_reselection"
        selector["dominance_evidence"] = {
            "selected_veto": selected_veto,
            "selected_contract_ok": selected_contract_ok,
            "selected_unit_ok": selected_unit_ok,
            "selected_match_type": selected_match_type,
            "selected_risk": selected_risk,
            "selected_reasons": selected_reasons,
            "selected_unit_reason": selected_unit_reason,
            "selected_unit_audit": selected_unit_audit,
            "fallback": fallback,
        }
        return dict(fallback, previous_selector_result=selector), {"decision": "accept", "reason": "hard_gate_failure_reselected"}, int(fallback["selected_index"])

    best_idx = selected_idx
    best_candidate = selected
    best_override_reason = None
    best_evidence: dict[str, Any] | None = None
    for i, cand in enumerate(candidates[:30]):
        if i == selected_idx:
            continue
        override, reason, evidence = finalizer_should_override(
            r,
            selected,
            cand,
            selected_idx=selected_idx,
            candidate_idx=i,
            geo_policy=geo_policy,
        )
        if not override:
            continue
        better_key = finalizer_rank_candidate(r, cand, geo_policy)[0]
        current_key = finalizer_rank_candidate(r, best_candidate, geo_policy)[0]
        if better_key < current_key:
            best_idx = i
            best_candidate = cand
            best_override_reason = reason
            best_evidence = evidence

    if best_idx != selected_idx:
        selector["selector_override_reason"] = best_override_reason
        selector["dominance_evidence"] = best_evidence
        selector["final_selected_index"] = best_idx
        selector["ambiguous_finalizer_no_override"] = False
        return selector, {"decision": "override", "reason": best_override_reason}, best_idx

    selector["final_selected_index"] = selected_idx
    selector["selector_override_reason"] = None
    selector["dominance_evidence"] = {
        "selected": finalizer_rank_candidate(r, selected, geo_policy)[1],
        "result": "no_override",
    }
    selector["ambiguous_finalizer_no_override"] = True if any(
        finalizer_should_override(r, selected, cand, selected_idx=selected_idx, candidate_idx=i, geo_policy=geo_policy)[1] == "ambiguous_finalizer_no_override"
        for i, cand in enumerate(candidates[:30])
        if i != selected_idx
    ) else False
    return selector, {"decision": "accept", "reason": "kept_llm_choice"}, selected_idx


def update_accept(r: dict[str, Any], c: dict[str, Any], sel: dict[str, Any]) -> None:
    evaluation = unified_evaluate_candidate(r, c)
    if not evaluation.get("ok"):
        update_escalate(r, "mapping_evaluator_reject:" + str(evaluation.get("status")), sel)
        r["mapping_evaluator_audit"] = evaluation
        return

    decision = sel.get("decision")
    match_type = evaluation.get("match_type") or sel.get("match_type") or "direct"
    risk = evaluation.get("risk_level") or sel.get("risk_level") or "low"
    ontology_required, ontology_reason = ontology_review_required(r)
    contract = ontology_contract(r)
    source_credit = (
        n(contract.get("route_type")) == ROUTE_SOURCE_CREDIT
        or n(contract.get("flow_family")) == "source_alignment_avoided_product_credit"
    )
    if ontology_required:
        if match_type in {"direct", "synonym", "exact", "close_synonym"}:
            match_type = "functional_proxy"
        risk = "high" if ontology_contract(r).get("route_type") == ROUTE_UNKNOWN_REVIEW else ("medium" if risk in {"none", "low"} else risk)
        sel = dict(sel)
        sel["required_human_check"] = True
        sel["ontology_review_reason"] = ontology_reason
    if source_credit and risk in {"none", "low"}:
        risk = "medium"
        match_type = "source_alignment_credit_provider"
    direct = decision == "accept" and match_type in {"direct", "synonym"} and risk in {"none", "low"}
    payload = selected_payload(c)
    cid = c.get("candidate_id") or c.get("provider_id")
    r["selected_candidate"] = payload
    r["selected_index"] = sel.get("final_selected_index", sel.get("selected_index"))
    r["mapped_candidate_id"] = cid
    r["provider_id"] = cid
    r["provider_name"] = payload.get("candidate_name")
    r["provider_reference_product"] = payload.get("reference_product_name")
    r["provider_unit"] = payload.get("reference_unit")
    r["provider_location"] = payload.get("location")
    r["provider_resolution_status"] = "resolved"
    r["resolution_decision"] = "accept"
    r["decision"] = "accept"
    r["review_state"] = "direct_accept" if direct else "proxy_review_accept"
    r["mapping_path"] = "llm_candidate_selector_accept_with_rule_veto"
    r["needs_attention"] = bool(risk in {"medium", "high", "critical"} or sel.get("required_human_check"))
    r["risk_level"] = risk
    r["calculation_policy"] = {
        "include_in_calculation": True,
        "calculation_route": "brightway2",
        "mapping_quality": "direct" if direct else match_type,
        "risk_level": risk,
        "policy_source": "llm_selector_policy_v1",
        "required_human_check": bool(sel.get("required_human_check") or ontology_required),
        "ontology_review_reason": ontology_reason,
    }
    r["mapping_evaluator_audit"] = evaluation
    r["llm_candidate_selector_result"] = sel


def update_escalate(r: dict[str, Any], reason: str, sel: dict[str, Any] | None = None) -> None:
    r["selected_candidate"] = None
    r["resolution_decision"] = "escalate"
    r["decision"] = "escalate"
    r["review_state"] = "manual_review_queue"
    r["mapping_path"] = f"llm_candidate_selector_escalate:{reason}"
    r["needs_attention"] = True
    r["risk_level"] = "high"
    r["calculation_policy"] = {"include_in_calculation": False, "calculation_route": "not_yet_resolved", "mapping_quality": reason, "risk_level": "high", "policy_source": "llm_selector_policy_v1"}
    if sel:
        r["llm_candidate_selector_result"] = sel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--normalization-report", default=None)
    ap.add_argument("--semantic-plan", default=None)
    ap.add_argument("--semantic-mapping-policy", default=None)
    ap.add_argument("--project", default="llm_lca_bw2_clean")
    ap.add_argument("--database", default="ecoinvent-3.9.1-cutoff")
    ap.add_argument("--target-location", default=None)
    ap.add_argument("--profile", default="config/mapping_profiles/generic_chemical_synonyms.json")
    ap.add_argument("--domain-profile", default="config/mapping_profiles/domain_proxy_profiles.json")
    ap.add_argument("--review-scope", choices=["non_accepted_or_proxy", "all"], default="non_accepted_or_proxy")
    ap.add_argument("--use-llm-query-expansion", action="store_true")
    ap.add_argument("--use-llm-selector", action="store_true")
    ap.add_argument("--require-llm", action="store_true")
    ap.add_argument("--disable-query-repair", action="store_true")
    ap.add_argument("--location-fallback", default="RoW,GLO")
    ap.add_argument("--max-candidates", type=int, default=80)
    ap.add_argument("--max-per-query", type=int, default=80)
    args = ap.parse_args()

    mapping = load_json(Path(args.mapping))
    bundle = load_json(Path(args.bundle))
    norm = load_json(Path(args.normalization_report)) if args.normalization_report else {}
    semantic_policy_doc = load_json(Path(args.semantic_mapping_policy)) if args.semantic_mapping_policy else {}
    semantic_policies = semantic_policy_doc.get("policies") if isinstance(semantic_policy_doc.get("policies"), dict) else {}
    recs = bundle_by_id(bundle)
    ratio_ids = ratio_relation_ids(norm)
    db = setup_db(args.project, args.database)
    geo_policy = make_geo_policy(args.target_location, args.location_fallback)

    counts: dict[str, int] = {}
    report_records = []
    family_gap_records = []
    aggregate_flow_records = []

    for r in mapping.get("requests", []):
        if not isinstance(r, dict):
            continue
        rid = str(r.get("record_id"))
        rec = recs.get(rid)
        semantic_policy = semantic_policies.get(rid) if isinstance(semantic_policies.get(rid), dict) else {}
        _merge_mapping_contract(r, semantic_policy, rec)
        gap = r.get("family_gap_audit")
        if isinstance(gap, dict):
            family_gap_records.append({
                "record_id": rid,
                "flow_name": flow_name(r),
                "typed_fallback": gap.get("secondary_family"),
                "route_type": gap.get("route_type"),
                "proxy_policy": gap.get("proxy_policy"),
                "direct_allowed": gap.get("direct_allowed"),
                "recommended_action": gap.get("recommended_action"),
            })
        aggregate = r.get("aggregate_flow_audit")
        if isinstance(aggregate, dict):
            aggregate_flow_records.append({
                "record_id": rid,
                "flow_name": flow_name(r),
                "secondary_family": aggregate.get("secondary_family"),
                "aggregate_proxy_policy": aggregate.get("aggregate_proxy_policy"),
                "exact_aggregate_provider_terms": list(aggregate.get("exact_aggregate_provider_terms") or []),
                "sensitivity_proxy_candidates": list(aggregate.get("sensitivity_proxy_candidates") or []),
                "recommended_action": aggregate.get("recommended_action"),
            })

        if is_output_or_coproduct(r):
            mark_excluded(r, "structural_product_or_coproduct_output")
            counts["excluded_structural"] = counts.get("excluded_structural", 0) + 1
            continue

        fg, reason = is_foreground_connector(r, recs, ratio_ids)
        if fg:
            mark_excluded(r, f"foreground_connector:{reason}")
            counts["excluded_foreground"] = counts.get("excluded_foreground", 0) + 1
            continue

        if is_biosphere_or_emission(r):
            counts["skipped_biosphere"] = counts.get("skipped_biosphere", 0) + 1
            continue

        provider_exclusion = provider_mapping_exclusion_reason(r)
        if provider_exclusion:
            mark_excluded(r, provider_exclusion)
            counts["excluded_non_provider_contract"] = counts.get("excluded_non_provider_contract", 0) + 1
            continue

        if not should_review(r, args.review_scope):
            counts["kept_existing_accept"] = counts.get("kept_existing_accept", 0) + 1
            continue

        context = record_context(r, rec)
        queries = []
        for x in [flow_name(r), r.get("canonical_flow_name"), r.get("raw_flow_name")]:
            if x and str(x) not in queries:
                queries.append(str(x))
        for x in load_profile_queries([Path(args.profile), Path(args.domain_profile)], flow_name(r), context):
            if x and x not in queries:
                queries.append(x)
        for x in semantic_policy_query_terms(semantic_policy, rec):
            if x and x not in queries:
                queries.append(x)
        if args.use_llm_query_expansion:
            for x in llm_query_expansion(r, rec):
                if x and x not in queries:
                    queries.append(x)

        # N63: keep the contract-aware Step-4 candidate pool and merge it with
        # query-expanded re-search candidates. The Step-4 pool carries retrieval
        # contract metadata that the selector needs for deterministic top-K fallback.
        initial_candidates = existing_resolution_candidates(r)
        search_candidates = search_db(db, queries, args.target_location, args.location_fallback, args.max_candidates, args.max_per_query)
        candidates = merge_candidate_pools(initial_candidates, search_candidates, args.max_candidates, geo_policy=geo_policy)
        if not candidates:
            repair_terms: list[str] = []
            repair_enabled = bool(args.use_llm_query_expansion and not args.disable_query_repair)
            repair_audit = {
                "trigger": "no_candidates_after_query_expansion",
                "enabled": repair_enabled,
                "status": "skipped_disabled" if not repair_enabled else "attempted_no_terms",
                "previous_queries": list(queries),
                "repair_terms": [],
                "candidate_count_after_repair": 0,
            }
            if repair_enabled:
                repair_terms = [
                    x for x in llm_query_repair(
                        r,
                        rec,
                        [],
                        {"decision": "escalate", "rationale": "No candidates after query expansion."},
                        {"decision": "escalate", "reason": "no_candidates_after_query_expansion"},
                    )
                    if x and x not in queries
                ]
                repair_audit["repair_terms"] = list(repair_terms)
            if repair_terms:
                repair_audit["status"] = "attempted"
                queries += repair_terms
                search_candidates = search_db(
                    db,
                    queries,
                    args.target_location,
                    args.location_fallback,
                    args.max_candidates,
                    args.max_per_query,
                )
                candidates = merge_candidate_pools(initial_candidates, search_candidates, args.max_candidates, geo_policy=geo_policy)
                repair_audit["candidate_count_after_repair"] = len(candidates)
                if not candidates:
                    repair_audit["status"] = "attempted_no_candidates"
        if not candidates:
            selector_audit = {
                "decision": "escalate",
                "rationale": "No candidates after query expansion.",
                "query_repair_audit": repair_audit if "repair_audit" in locals() else {
                    "trigger": "no_candidates_after_query_expansion",
                    "enabled": False,
                    "status": "not_attempted",
                    "previous_queries": list(queries),
                    "repair_terms": [],
                    "candidate_count_after_repair": 0,
                },
            }
            update_escalate(r, "no_candidates_after_query_expansion", selector_audit)
            counts["no_candidates"] = counts.get("no_candidates", 0) + 1
            report_records.append({
                "record_id": rid,
                "flow_name": flow_name(r),
                "queries": queries,
                "candidate_count": 0,
                "top_candidates": [],
                "selected_candidate": None,
                "selector": selector_audit,
            })
            continue

        try:
            selector = llm_select(r, rec, candidates, geo_policy=geo_policy) if args.use_llm_selector else heuristic_select(r, candidates)
            selector["llm_used"] = bool(args.use_llm_selector)
        except Exception as e:
            if args.require_llm:
                raise
            print(f"WARNING: LLM selector failed for {rid} {flow_name(r)}: {e}")
            selector = heuristic_select(r, candidates)
            selector["llm_used"] = False

        selector["candidate_pool_order"] = [selected_payload(c) | {
            "retrieval_score": c.get("_retrieval_score"),
            "retrieval_reasons": c.get("_retrieval_reasons"),
        } for c in candidates[:20]]
        selector["selection_context"] = {
            "target_location": args.target_location,
            "location_fallback_order": parse_location_fallback(args.location_fallback),
            "effective_location_order": geo_policy.effective_location_order,
        }

        selector, finalizer_action, final_idx = apply_finalizer(r, candidates, selector, geo_policy)
        if finalizer_action.get("decision") == "escalate":
            repair_terms: list[str] = []
            repair_enabled = bool(args.use_llm_query_expansion and not args.disable_query_repair)
            query_repair_audit = {
                "trigger": "finalizer_escalate",
                "enabled": repair_enabled,
                "status": "skipped_disabled" if not repair_enabled else "attempted_no_terms",
                "repair_terms": [],
                "previous_queries": list(queries),
                "previous_finalizer_action": finalizer_action,
                "candidate_count_before_repair": len(candidates),
                "candidate_count_after_repair": 0,
            }
            if repair_enabled:
                repair_terms = [
                    x for x in llm_query_repair(r, rec, candidates, selector, finalizer_action)
                    if x and x not in queries
                ]
                query_repair_audit["repair_terms"] = list(repair_terms)
            if repair_terms:
                query_repair_audit["status"] = "attempted"
                repaired_queries = queries + repair_terms
                repaired_search_candidates = search_db(
                    db,
                    repaired_queries,
                    args.target_location,
                    args.location_fallback,
                    args.max_candidates,
                    args.max_per_query,
                )
                repaired_candidates = merge_candidate_pools(
                    initial_candidates,
                    repaired_search_candidates,
                    args.max_candidates,
                    geo_policy=geo_policy,
                )
                query_repair_audit["candidate_count_after_repair"] = len(repaired_candidates)
                if repaired_candidates:
                    try:
                        repaired_selector = (
                            llm_select(r, rec, repaired_candidates, geo_policy=geo_policy)
                            if args.use_llm_selector else heuristic_select(r, repaired_candidates)
                        )
                        repaired_selector["llm_used"] = bool(args.use_llm_selector)
                    except Exception as e:
                        if args.require_llm:
                            raise
                        print(f"WARNING: LLM selector failed after query repair for {rid} {flow_name(r)}: {e}")
                        repaired_selector = heuristic_select(r, repaired_candidates)
                        repaired_selector["llm_used"] = False
                    repaired_selector["candidate_pool_order"] = [selected_payload(c) | {
                        "retrieval_score": c.get("_retrieval_score"),
                        "retrieval_reasons": c.get("_retrieval_reasons"),
                    } for c in repaired_candidates[:20]]
                    repaired_selector["selection_context"] = {
                        "target_location": args.target_location,
                        "location_fallback_order": parse_location_fallback(args.location_fallback),
                        "effective_location_order": geo_policy.effective_location_order,
                    }
                    repaired_selector["query_repair_audit"] = {
                        "status": "attempted_selector_rerun",
                        "repair_terms": repair_terms,
                        "previous_queries": queries,
                        "previous_finalizer_action": finalizer_action,
                        "candidate_count_after_repair": len(repaired_candidates),
                    }
                    repaired_selector, repaired_action, repaired_idx = apply_finalizer(
                        r,
                        repaired_candidates,
                        repaired_selector,
                        geo_policy,
                    )
                    query_repair_audit["post_repair_finalizer_action"] = repaired_action
                    if repaired_action.get("decision") != "escalate":
                        repaired_selector["query_repair_audit"]["status"] = "accepted_after_query_repair"
                        candidates = repaired_candidates
                        queries = repaired_queries
                        selector = repaired_selector
                        finalizer_action = repaired_action
                        final_idx = repaired_idx
                        counts["accepted_after_query_repair"] = counts.get("accepted_after_query_repair", 0) + 1
                    else:
                        query_repair_audit["status"] = "attempted_rejected"
                        selector["query_repair_audit"] = query_repair_audit
                else:
                    query_repair_audit["status"] = "attempted_no_candidates"
                    selector["query_repair_audit"] = query_repair_audit
            elif "query_repair_audit" not in selector:
                selector["query_repair_audit"] = query_repair_audit

        if finalizer_action.get("decision") == "escalate":
            update_escalate(r, finalizer_action.get("reason") or "finalizer_escalate", selector)
            counts["finalizer_escalate"] = counts.get("finalizer_escalate", 0) + 1
            report_records.append({
                "record_id": rid,
                "flow_name": flow_name(r),
                "queries": queries,
                "candidate_count": len(candidates),
                "top_candidates": selector.get("candidate_pool_order") or [],
                "selected_candidate": None,
                "selector": selector,
            })
            continue

        idx = selector.get("final_selected_index", selector.get("selected_index"))
        if idx is None:
            update_escalate(r, "finalizer_missing_selected_index", selector)
            counts["invalid_selected_index"] = counts.get("invalid_selected_index", 0) + 1
            continue
        try:
            c = candidates[int(idx)]
        except Exception:
            update_escalate(r, "invalid_selected_index", selector)
            counts["invalid_selected_index"] = counts.get("invalid_selected_index", 0) + 1
            continue

        update_accept(r, c, selector)
        if selector.get("selector_source") == "n63_deterministic_topk_reselection":
            counts["accepted_by_n63_topk_reselection"] = counts.get("accepted_by_n63_topk_reselection", 0) + 1
        elif selector.get("selector_override_reason"):
            counts["accepted_by_finalizer_override"] = counts.get("accepted_by_finalizer_override", 0) + 1
        else:
            counts["accepted_by_llm_selector"] = counts.get("accepted_by_llm_selector", 0) + 1

        report_records.append({
            "record_id": rid,
            "flow_name": flow_name(r),
            "queries": queries,
            "candidate_count": len(candidates),
            "top_candidates": selector.get("candidate_pool_order") or [],
            "selected_candidate": selected_payload(c),
            "selector": selector,
        })

    save_json(Path(args.output), mapping)
    report_path = Path(args.output).with_suffix(".llm_selector_report.json")
    save_json(report_path, {
        "backend": "llm_selector_mapping_v1",
        "counts": counts,
        "family_gap_report": {
            "schema_version": "family_gap_report_v1",
            "unknown_row_count": len(family_gap_records),
            "records": family_gap_records,
        },
        "aggregate_flow_report": {
            "schema_version": "aggregate_flow_report_v1",
            "aggregate_row_count": len(aggregate_flow_records),
            "records": aggregate_flow_records,
        },
        "records": report_records,
    },)
    print("Saved LLM-selector mapping:", args.output)
    print("Saved LLM-selector report:", report_path)
    print("Actions:", counts)


if __name__ == "__main__":
    main()

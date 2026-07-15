#!/usr/bin/env python3
"""
Canonical provider finalizer for LLM-LCA lifecycle governance.

This version adds selector-contract-aware, deterministic direct/proxy labeling.

Why this exists
---------------
Earlier governance could produce stable BW2 providers while direct/proxy labels
still changed across repeated runs. The main cause was that lifecycle governance
sometimes relied on legacy reviewer/review_state fields instead of the newer
selector contract fields written by llm_selector_mapping.py.

This module makes the label source order explicit:

1. final_selected_provider / selection_trace / llm_candidate_selector_result
2. final_mapping_gate / calculation_policy / mapping_quality
3. legacy reviewer fields only as fallback

The important rule is: if the current selector contract says a mapping is a
functional/broad proxy, governance must keep it as proxy even if a legacy field
says direct_accept. Conversely, direct/synonym matches can be direct only when
there is no proxy signal.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import re
from typing import Any, Dict, Optional, Tuple

from src.pipeline.semantic_contract_spine import hard_block_reason, get_contract
from src.mapping.mapping_evaluator import evaluate_candidate


LOW = "low"
MEDIUM = "medium"
HIGH = "high"
VERY_HIGH = "very_high"
CRITICAL = "critical"

DIRECT_DATABASE_MAPPING = "direct_database_mapping"
PROXY_DATABASE_MAPPING = "proxy_database_mapping"
UNRESOLVED_REQUIRED_INVENTORY = "unresolved_required_inventory"
STRUCTURAL_EXCLUDED = "structural_excluded"
BIOSPHERE_FLOW_MAPPING = "biosphere_flow_mapping"
LITERATURE_IMPUTED_FACTOR = "literature_imputed_factor"


DIRECT_MATCH_TYPES = {
    "direct",
    "exact",
    "equivalent",
    "same",
    "direct_match",
    "identity",
    "synonym",
    "close_synonym",
}

REVIEWER_HARD_BLOCK_DECISIONS = {"reject", "invalid", "no_match", "non_accept"}

PROXY_MATCH_TOKENS = (
    "proxy",
    "functional_proxy",
    "broad_proxy",
    "substitute",
    "surrogate",
    "analog",
    "approximation",
)


LOW_PRIORITY_LEGACY_SOURCES = {
    "llm_reviewer_result",
    "reviewer_result",
}


def _lower(x: Any) -> str:
    return str(x or "").strip().lower()


def _first_nonempty(*values: Any) -> Optional[Any]:
    for v in values:
        if v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        if isinstance(v, (list, dict)) and not v:
            continue
        return v
    return None


def get_path(obj: Dict[str, Any], path: str, default: Any = None) -> Any:
    cur: Any = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def get_flow_name(record: Dict[str, Any]) -> str:
    return str(_first_nonempty(
        record.get("flow_name"),
        record.get("raw_flow_name"),
        record.get("canonical_flow_name"),
        record.get("name"),
        get_path(record, "context_pack.flow_name"),
        get_path(record, "input_record.flow_name"),
        get_path(record, "original_record.flow_name"),
        "",
    ))


def get_unit(record: Dict[str, Any]) -> str:
    return str(_first_nonempty(
        record.get("unit"),
        get_path(record, "context_pack.unit"),
        get_path(record, "input_record.unit"),
        get_path(record, "original_record.unit"),
        "",
    ))


def get_amount(record: Dict[str, Any]) -> Any:
    return _first_nonempty(
        record.get("amount"),
        get_path(record, "context_pack.amount"),
        get_path(record, "input_record.amount"),
        get_path(record, "original_record.amount"),
    )


def normalize_match_type(match_type: Any) -> str:
    mt = _lower(match_type)
    if not mt:
        return "unknown"
    if mt in DIRECT_MATCH_TYPES:
        return "direct" if mt != "synonym" and mt != "close_synonym" else "synonym"
    if any(tok in mt for tok in PROXY_MATCH_TOKENS):
        return "proxy"
    if mt in {"invalid", "reject", "unrelated"}:
        return "invalid"
    return mt


def normalize_confidence(conf: Any) -> str:
    c = _lower(conf)
    if c in {"high", "medium", "low", "none"}:
        return c
    if c in {"very high", "very_high"}:
        return "high"
    return c or "unknown"


def normalize_risk(risk: Any, default: str = MEDIUM) -> str:
    r = _lower(risk)
    if r in {LOW, MEDIUM, HIGH, VERY_HIGH, CRITICAL}:
        return r
    if r in {"very high", "very-high"}:
        return VERY_HIGH
    return default


def _dict_or_empty(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) else {}


def _has_external_factor(record: Dict[str, Any]) -> bool:
    md = _dict_or_empty(record.get("metadata"))
    factor = _dict_or_empty(record.get("external_factor") or md.get("external_factor") or md.get("imputed_factor"))
    policy = get_calculation_policy(record)
    contract = get_contract(record)
    route = _lower(contract.get("calculation_route") or policy.get("calculation_route"))
    return bool(
        factor.get("factor_value") is not None
        or factor.get("value") is not None
        or contract.get("external_factor_route")
        or route in {"literature_imputed_factor", "engineering_estimate_factor", "source_alignment_external_factor"}
    )


def get_reviewer_result(record: Dict[str, Any]) -> Dict[str, Any]:
    rr = record.get("llm_reviewer_result") or record.get("reviewer_result") or {}
    return _dict_or_empty(rr)


def get_selector_result(record: Dict[str, Any]) -> Dict[str, Any]:
    # New selector contract uses llm_candidate_selector_result. Keep legacy aliases.
    sr = (
        record.get("llm_candidate_selector_result")
        or record.get("llm_selector_result")
        or record.get("selector_result")
        or {}
    )
    return _dict_or_empty(sr)


def get_selection_trace(record: Dict[str, Any]) -> Dict[str, Any]:
    return _dict_or_empty(record.get("selection_trace"))


def get_final_mapping_gate(record: Dict[str, Any]) -> Dict[str, Any]:
    return _dict_or_empty(record.get("final_mapping_gate"))


def get_calculation_policy(record: Dict[str, Any]) -> Dict[str, Any]:
    return _dict_or_empty(record.get("calculation_policy"))


def _stale_preselection_reviewer(record: Dict[str, Any]) -> bool:
    reviewer = get_reviewer_result(record)
    selector = get_selector_result(record)
    if not reviewer or not selector:
        return False
    rationale = _lower(reviewer.get("rationale"))
    return bool(record.get("selected_candidate")) and (
        "no selected candidate" in rationale
        or "selected candidate was available" in rationale
        or "selected candidate was not available" in rationale
    )


def _candidate_identity_text(candidate: Dict[str, Any]) -> str:
    parts = []
    for key in (
        "candidate_id",
        "provider_id",
        "activity_id",
        "candidate_name",
        "activity_name",
        "provider_name",
        "reference_product_name",
        "reference_product",
        "provider_reference_product",
    ):
        value = candidate.get(key)
        if value not in (None, "", [], {}):
            parts.append(str(value))
    return " | ".join(_lower(x) for x in parts if x)


def _reviewer_current_candidate_mismatch(record: Dict[str, Any]) -> bool:
    reviewer = get_reviewer_result(record)
    cand = _candidate_from_selected(record)
    if not reviewer or not cand:
        return False

    current_ids = {
        _lower(cand.get(key))
        for key in ("candidate_id", "provider_id", "activity_id")
        if _lower(cand.get(key))
    }
    reviewer_ids = {
        _lower(reviewer.get(key))
        for key in ("candidate_id", "provider_id", "activity_id", "selected_candidate_id")
        if _lower(reviewer.get(key))
    }
    if current_ids and reviewer_ids and current_ids.isdisjoint(reviewer_ids):
        return True

    reviewer_text = _lower(json.dumps(reviewer, ensure_ascii=False))
    quoted = [
        m.group(1).strip().lower()
        for m in re.finditer(r"selected candidate\s+['\"]([^'\"]+)['\"]", reviewer_text)
        if m.group(1).strip()
    ]
    if quoted:
        current_names = [
            _lower(cand.get(key))
            for key in (
                "candidate_name",
                "activity_name",
                "provider_name",
                "reference_product_name",
                "reference_product",
                "provider_reference_product",
            )
            if _lower(cand.get(key))
        ]
        for old_name in quoted:
            if old_name and not any(old_name in cur or cur in old_name for cur in current_names):
                return True
    return False


def _current_authoritative_accepts_candidate(record: Dict[str, Any]) -> bool:
    gate = get_final_mapping_gate(record)
    policy = get_calculation_policy(record)
    selector = get_selector_result(record)
    gate_status = _lower(gate.get("status"))
    gate_decision = _lower(gate.get("decision"))
    selector_decision = _lower(selector.get("decision"))

    gate_accepts = gate_status in {"accepted", "accept"} and gate_decision in {"", "accept", "accepted", "proxy_accept"}
    selector_accepts = selector_decision in {"accept", "proxy_accept"}
    if not gate_accepts or not selector_accepts:
        return False
    if policy.get("include_in_calculation") is not True:
        return False

    cand = _candidate_from_selected(record)
    if not cand:
        return False
    try:
        audit = evaluate_candidate(record, cand)
    except Exception:
        return False
    return bool(audit.get("ok"))


def _reviewer_hard_blocks(record: Dict[str, Any]) -> bool:
    reviewer = get_reviewer_result(record)
    if not reviewer or _stale_preselection_reviewer(record):
        return False
    if _current_authoritative_accepts_candidate(record):
        return False
    if _repaired_direct_selector(record):
        return False
    decision = _lower(reviewer.get("decision"))
    match_type = normalize_match_type(reviewer.get("match_type"))
    return decision in REVIEWER_HARD_BLOCK_DECISIONS or match_type == "invalid"


def _repaired_direct_selector(record: Dict[str, Any]) -> bool:
    selector = get_selector_result(record)
    has_repair_trace = isinstance(selector.get("query_repair_audit"), dict)
    has_changed_candidate_trace = _reviewer_current_candidate_mismatch(record)
    reviewer = get_reviewer_result(record)
    reviewer_text = _lower(json.dumps(reviewer, ensure_ascii=False)) if reviewer else ""
    cand = _candidate_from_selected(record)
    evaluator_resolves_policy_conflict = False
    if "forbidden" in reviewer_text and cand:
        try:
            audit = evaluate_candidate(record, cand)
            evaluator_resolves_policy_conflict = (
                bool(audit.get("ok"))
                and audit.get("candidate_constraint_audit", {}).get("ok") is True
            )
        except Exception:
            evaluator_resolves_policy_conflict = False
    if not has_repair_trace and not has_changed_candidate_trace and not evaluator_resolves_policy_conflict:
        return False
    selector_decision = _lower(selector.get("decision"))
    if selector_decision not in {"accept", "proxy_accept"}:
        return False
    if cand:
        try:
            audit = evaluate_candidate(record, cand)
            if audit.get("ok") and has_changed_candidate_trace:
                return True
            if audit.get("ok") and selector_decision == "accept":
                return normalize_match_type(audit.get("match_type")) in {"direct", "synonym"}
        except Exception:
            pass
    if selector_decision != "accept":
        return False
    return normalize_match_type(selector.get("match_type")) in {"direct", "synonym"}


def has_selector_contract(record: Dict[str, Any]) -> bool:
    st = get_selection_trace(record)
    fsp = _dict_or_empty(record.get("final_selected_provider"))
    sel = get_selector_result(record)
    return bool(
        st.get("selected_candidate_id")
        or fsp.get("provider_id")
        or fsp.get("candidate_id")
        or sel.get("selected_candidate_id")
    )


def collect_authoritative_quality_signals(record: Dict[str, Any]) -> Dict[str, Any]:
    """Collect current selector/policy label evidence in priority order.

    This avoids the old problem where stale review_state/direct_accept could
    override mapping_quality=functional_proxy.
    """
    st = get_selection_trace(record)
    sel = get_selector_result(record)
    gate = get_final_mapping_gate(record)
    policy = get_calculation_policy(record)
    fsp = _dict_or_empty(record.get("final_selected_provider"))

    raw_values = [
        st.get("selector_match_type"),
        sel.get("match_type"),
        gate.get("match_type"),
        gate.get("mapping_quality"),
        policy.get("mapping_quality"),
        record.get("mapping_quality"),
        fsp.get("mapping_quality"),
        fsp.get("selection_match_type"),
    ]

    risks = [
        st.get("selector_risk_level"),
        sel.get("risk_level"),
        gate.get("risk_level"),
        policy.get("risk_level"),
        record.get("risk_level"),
        fsp.get("risk_level"),
    ]

    confidences = [
        st.get("selector_confidence"),
        sel.get("confidence"),
        gate.get("confidence"),
        fsp.get("selection_confidence"),
    ]

    raw_text = " ".join(_lower(v) for v in raw_values if v not in (None, ""))
    proxy_signal = any(tok in raw_text for tok in PROXY_MATCH_TOKENS)
    direct_signal = any(normalize_match_type(v) in {"direct", "synonym"} for v in raw_values)

    # Strong proxy beats direct. This is the key consistency rule.
    if proxy_signal:
        mapping_kind = "proxy"
    elif direct_signal:
        mapping_kind = "direct"
    else:
        mapping_kind = "unknown"

    risk = normalize_risk(_first_nonempty(*risks), default=MEDIUM if mapping_kind == "proxy" else LOW)
    confidence = normalize_confidence(_first_nonempty(*confidences))

    return {
        "mapping_kind": mapping_kind,
        "risk_level": risk,
        "confidence": confidence,
        "raw_quality_text": raw_text,
        "source": "selector_contract" if has_selector_contract(record) else "legacy_quality_fields",
        "proxy_signal": proxy_signal,
        "direct_signal": direct_signal,
    }


def reviewer_accepts(record: Dict[str, Any]) -> Tuple[bool, str, str, str]:
    rr = get_reviewer_result(record)
    decision = _lower(rr.get("decision"))
    match_type = normalize_match_type(rr.get("match_type"))
    confidence = normalize_confidence(rr.get("confidence"))
    required_human_check = bool(rr.get("required_human_check", False))

    if decision == "accept" and confidence in {"high", "medium"} and not required_human_check:
        return True, match_type, confidence, "llm_reviewer_accept"
    if decision == "accept" and confidence in {"high", "medium"} and required_human_check:
        return True, match_type if match_type != "unknown" else "proxy", confidence, "llm_reviewer_accept_with_human_check"
    return False, match_type, confidence, "reviewer_not_accepting_or_missing"


def _candidate_from_final_selected_provider(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    fsp = _dict_or_empty(record.get("final_selected_provider"))
    cid = _first_nonempty(fsp.get("provider_id"), fsp.get("candidate_id"), fsp.get("activity_id"))
    if not cid:
        return None
    return {
        "candidate_id": cid,
        "provider_id": _first_nonempty(fsp.get("provider_id"), cid),
        "candidate_name": _first_nonempty(fsp.get("activity_name"), fsp.get("provider_name"), fsp.get("candidate_name")),
        "activity_name": _first_nonempty(fsp.get("activity_name"), fsp.get("provider_name"), fsp.get("candidate_name")),
        "reference_product_name": _first_nonempty(fsp.get("reference_product"), fsp.get("reference_product_name")),
        "reference_unit": _first_nonempty(fsp.get("unit"), fsp.get("reference_unit")),
        "location": fsp.get("location"),
        "provider_resolution_status": fsp.get("status") or "resolved",
        "source": "final_selected_provider",
    }


def _candidate_from_selection_trace(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    st = get_selection_trace(record)
    snap = _dict_or_empty(st.get("selected_candidate_snapshot"))
    cid = _first_nonempty(st.get("selected_candidate_id"), snap.get("candidate_id"), snap.get("provider_id"))
    if not cid:
        return None
    return {
        "candidate_id": cid,
        "provider_id": _first_nonempty(snap.get("provider_id"), cid),
        "candidate_name": _first_nonempty(snap.get("candidate_name"), snap.get("activity_name"), snap.get("provider_name")),
        "activity_name": _first_nonempty(snap.get("activity_name"), snap.get("candidate_name"), snap.get("provider_name")),
        "reference_product_name": _first_nonempty(snap.get("reference_product_name"), snap.get("reference_product")),
        "reference_unit": _first_nonempty(snap.get("reference_unit"), snap.get("unit")),
        "location": snap.get("location"),
        "provider_resolution_status": "resolved",
        "source": "selection_trace.selected_candidate_snapshot",
    }


def _candidate_from_top_level(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    mapped_id = _first_nonempty(record.get("mapped_candidate_id"), record.get("candidate_id"), record.get("provider_id"))
    provider_status = _first_nonempty(record.get("provider_resolution_status"), record.get("resolution_status"))
    if not mapped_id and _lower(provider_status) != "resolved":
        return None
    return {
        "candidate_id": mapped_id,
        "provider_id": _first_nonempty(record.get("provider_id"), mapped_id),
        "candidate_name": _first_nonempty(record.get("provider_name"), record.get("candidate_name"), record.get("mapped_dataset")),
        "reference_product_name": _first_nonempty(record.get("reference_product_name"), record.get("provider_reference_product"), record.get("reference_product")),
        "reference_unit": _first_nonempty(record.get("reference_unit"), record.get("provider_unit"), record.get("unit")),
        "location": _first_nonempty(record.get("provider_location"), record.get("location")),
        "provider_resolution_status": provider_status or ("resolved" if mapped_id else None),
        "source": "top_level_provider_fields",
    }


def _candidate_from_selected(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for key in ("selected_candidate", "selected_provider", "provider", "mapped_candidate"):
        c = record.get(key)
        if isinstance(c, dict):
            return dict(c, source=key)
    sr = get_selector_result(record)
    for key in ("selected_candidate", "selected_provider", "provider"):
        c = sr.get(key)
        if isinstance(c, dict):
            return dict(c, source=f"selector_result.{key}")
    return None


def _score_candidate(record: Dict[str, Any], cand: Dict[str, Any]) -> float:
    score = 0.0
    if _lower(cand.get("provider_resolution_status")) == "resolved" or cand.get("provider_id") or cand.get("candidate_id"):
        score += 50
    flow_name = _lower(get_flow_name(record))
    cand_name = _lower(cand.get("candidate_name") or cand.get("activity_name"))
    ref_product = _lower(cand.get("reference_product_name") or cand.get("reference_product"))
    if flow_name and flow_name.split()[0] in (cand_name + " " + ref_product):
        score += 20
    unit = _lower(get_unit(record))
    cunit = _lower(cand.get("reference_unit") or cand.get("unit"))
    unit_pairs = [
        ("kwh", "kilowatt hour"),
        ("kg", "kilogram"),
        ("g", "kilogram"),
        ("mj", "megajoule"),
        ("tkm", "ton kilometer"),
    ]
    if unit and cunit and (unit == cunit or any((unit == a and b in cunit) or (unit == b and a in cunit) for a, b in unit_pairs)):
        score += 25
    if _lower(cand.get("location")) in {"cn", "row", "glo"}:
        score += 10

    # Respect semantic policy/candidate ranking hints if present.
    for field in ("_combined_score", "_policy_score"):
        try:
            if cand.get(field) is not None:
                score += float(cand.get(field)) / 10.0
        except Exception:
            pass

    hints = record.get("strategy_hints") if isinstance(record.get("strategy_hints"), dict) else {}
    forbidden = hints.get("forbidden_candidate_patterns") or hints.get("hard_forbidden_patterns") or []
    for pat in forbidden:
        if _lower(pat) and _lower(pat) in cand_name:
            score -= 100
    preferred = hints.get("preferred_candidate_patterns") or []
    for pat in preferred:
        if _lower(pat) and _lower(pat) in cand_name:
            score += 15
    if hints.get("require_market_dataset") and ("market" in cand_name):
        score += 15
    return score




# N54A_NO_REJECTED_CANDIDATE_PROMOTION_V1

def _n54a_json_text(obj: Any) -> str:
    try:
        import json
        return json.dumps(obj, ensure_ascii=False).lower()
    except Exception:
        return str(obj).lower()


def _n54a_candidate_promotion_block_reason(record: Dict[str, Any]) -> str:
    """Return a reason when unresolved candidate-list promotion must be blocked.

    This is category-level governance. It does not mention any single flow.
    It prevents rejected/manual-review/provider-family-violating candidates from
    being revived only because they remain inside resolution_candidates.
    """
    gate = get_final_mapping_gate(record)
    policy = get_calculation_policy(record)
    selector = get_selector_result(record)
    selection_trace = get_selection_trace(record)

    text = " ".join([
        _lower(record.get("decision")),
        _lower(record.get("resolution_decision")),
        _lower(record.get("review_state")),
        _lower(record.get("mapping_status")),
        _lower(record.get("status")),
        _lower(record.get("mapping_quality")),
        _lower(record.get("risk_level")),
        _lower(record.get("manual_review_reason")),
        _lower(record.get("rejection_reason")),
        _lower(record.get("attention_reason")),
        _lower(gate.get("status")),
        _lower(gate.get("decision")),
        _lower(gate.get("reason")),
        _lower(gate.get("veto_reason")),
        _lower(gate.get("mapping_quality")),
        _lower(policy.get("calculation_route")),
        _lower(policy.get("veto_reason")),
        _lower(policy.get("mapping_quality")),
        _lower(policy.get("policy_source")),
        _lower(selector.get("decision")),
        _lower(selector.get("status")),
        _lower(selector.get("reason")),
        _lower(selection_trace.get("selection_status")),
        _lower(selection_trace.get("selector_decision")),
    ])

    full_text = text + " " + _n54a_json_text({
        "final_mapping_gate": gate,
        "calculation_policy": policy,
        "selector": selector,
        "selection_trace": selection_trace,
        "record_review_state": record.get("review_state"),
        "record_mapping_path": record.get("mapping_path"),
        "record_manual_review_reason": record.get("manual_review_reason"),
    })

    hard_block_tokens = [
        "provider_family_contract_violation",
        "provider-family contract violation",
        "cross-family proxy is forbidden",
        "gate_reject",
        "gate reject",
        "blocked",
        "hard_block",
        "hard block",
        "reject",
        "invalid",
        "unrelated",
        "non_accept_decision",
        "non-accept decision",
        "manual_review_queue",
        "manual review queue",
        "manual_review_required",
        "requires_manual_review",
        "manual review required",
    ]

    if any(tok in full_text for tok in hard_block_tokens):
        return "candidate_promotion_blocked_by_reject_manual_review_or_provider_family_gate"

    include_mapping = policy.get("include_in_mapping")
    include_calc = policy.get("include_in_calculation")
    if include_mapping is False or include_calc is False:
        return "candidate_promotion_blocked_by_calculation_policy_veto"

    return ""


def _n54a_candidate_is_rejected(cand: Dict[str, Any]) -> bool:
    text = _n54a_json_text(cand)
    reject_tokens = [
        "provider_family_contract_violation",
        "gate_reject",
        "blocked",
        "hard_block",
        "reject",
        "invalid",
        "unrelated",
        "non_accept_decision",
        "manual_review_queue",
        "cross-family proxy is forbidden",
    ]
    return any(tok in text for tok in reject_tokens)


def _candidate_from_resolution_candidates(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    # N54A_NO_REJECTED_CANDIDATE_PROMOTION_V1
    block_reason = _n54a_candidate_promotion_block_reason(record)
    if block_reason:
        record["_n54a_candidate_promotion_block_reason"] = block_reason
        return None

    cands = record.get("resolution_candidates") or record.get("candidates") or []
    if not isinstance(cands, list) or not cands:
        return None

    resolved = [
        c for c in cands
        if isinstance(c, dict)
        and not _n54a_candidate_is_rejected(c)
        and (
            _lower(c.get("provider_resolution_status")) == "resolved"
            or c.get("provider_id")
            or c.get("candidate_id")
        )
    ]
    if not resolved:
        record["_n54a_candidate_promotion_block_reason"] = "all_resolution_candidates_rejected_or_not_computable"
        return None

    best = max(resolved, key=lambda c: _score_candidate(record, c))
    if _score_candidate(record, best) < 40:
        return None

    best = dict(best)
    best["source"] = "promoted_from_resolution_candidates"
    best["promotion_score"] = _score_candidate(record, best)
    return best


def find_best_provider_evidence(record: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
    # New immutable selector contract evidence first.
    for finder_name, finder in (
        ("final_selected_provider", _candidate_from_final_selected_provider),
        ("selection_trace", _candidate_from_selection_trace),
        ("selected_candidate", _candidate_from_selected),
        ("top_level_provider_fields", _candidate_from_top_level),
        ("resolution_candidates", _candidate_from_resolution_candidates),
    ):
        c = finder(record)
        if c:
            return c, finder_name
    return None, "no_provider_evidence"


@dataclass
class FinalizedProvider:
    provider_status: str
    calculation_path: str
    risk_level: str
    can_enter_bw2: bool
    requires_human_check: bool
    status_reason: str
    final_status_source: str
    provider: Dict[str, Any]


def canonicalize_provider(record: Dict[str, Any], candidate: Dict[str, Any], source: str) -> Dict[str, Any]:
    cid = _first_nonempty(candidate.get("candidate_id"), candidate.get("provider_id"), record.get("mapped_candidate_id"), record.get("provider_id"))
    return {
        "status": "resolved" if cid else "unresolved",
        "candidate_id": cid,
        "provider_id": _first_nonempty(candidate.get("provider_id"), cid),
        "activity_name": _first_nonempty(candidate.get("activity_name"), candidate.get("candidate_name"), record.get("provider_name"), record.get("mapped_dataset")),
        "reference_product": _first_nonempty(candidate.get("reference_product_name"), candidate.get("reference_product"), record.get("reference_product_name")),
        "unit": _first_nonempty(candidate.get("reference_unit"), candidate.get("unit"), record.get("reference_unit"), record.get("unit")),
        "location": _first_nonempty(candidate.get("location"), record.get("provider_location"), record.get("location")),
        "source": source,
        "raw_candidate": candidate,
    }


def _finalize_from_authoritative_quality(record: Dict[str, Any], provider: Dict[str, Any], evidence_source: str) -> Optional[FinalizedProvider]:
    q = collect_authoritative_quality_signals(record)
    if q["mapping_kind"] == "proxy":
        risk = normalize_risk(q.get("risk_level"), default=HIGH)
        # Functional proxy should remain visible; medium risk is allowed for lower-risk proxies.
        if risk == LOW:
            risk = MEDIUM
        return FinalizedProvider(
            provider_status="resolved_proxy",
            calculation_path=PROXY_DATABASE_MAPPING,
            risk_level=risk,
            can_enter_bw2=True,
            requires_human_check=True,
            status_reason="selector_contract_proxy_mapping_quality_preserved",
            final_status_source="selector_contract_quality_reconciliation",
            provider=provider,
        )
    if q["mapping_kind"] == "direct":
        conf = q.get("confidence")
        risk = normalize_risk(q.get("risk_level"), default=LOW if conf == "high" else MEDIUM)
        # Direct/synonym with explicit medium-risk uncertainty remains direct but visible.
        return FinalizedProvider(
            provider_status="resolved",
            calculation_path=DIRECT_DATABASE_MAPPING,
            risk_level=risk,
            can_enter_bw2=True,
            requires_human_check=(risk in {MEDIUM, HIGH, VERY_HIGH}),
            status_reason="selector_contract_direct_or_synonym_mapping_quality_preserved",
            final_status_source="selector_contract_quality_reconciliation",
            provider=provider,
        )
    return None


def finalize_provider(record: Dict[str, Any], *, allow_candidate_promotion: bool = True) -> FinalizedProvider:
    """Return a canonical final provider decision for one technosphere input."""
    if _has_external_factor(record):
        policy = get_calculation_policy(record)
        contract = get_contract(record)
        return FinalizedProvider(
            provider_status="external_factor_available",
            calculation_path=LITERATURE_IMPUTED_FACTOR,
            risk_level=normalize_risk(policy.get("risk_level") or contract.get("risk_level"), default=VERY_HIGH),
            can_enter_bw2=False,
            requires_human_check=True,
            status_reason="source_alignment_external_factor_available",
            final_status_source="source_alignment_external_factor_contract",
            provider={},
        )

    # N56_SEMANTIC_CONTRACT_SPINE_PROVIDER_FINALIZER_V1
    # Do not inspect selected_candidate, top-level provider fields, or resolution_candidates
    # when the semantic contract or final gate already says this row is excluded/blocked.
    block_kind, block_reason = hard_block_reason(record)
    if block_kind == "structural_excluded":
        return FinalizedProvider(
            provider_status="not_required_semantic_contract_excluded",
            calculation_path=STRUCTURAL_EXCLUDED,
            risk_level=LOW,
            can_enter_bw2=False,
            requires_human_check=False,
            status_reason=block_reason,
            final_status_source="semantic_contract_spine",
            provider={},
        )
    if block_kind == "blocked":
        return FinalizedProvider(
            provider_status="unresolved",
            calculation_path=UNRESOLVED_REQUIRED_INVENTORY,
            risk_level=CRITICAL,
            can_enter_bw2=False,
            requires_human_check=True,
            status_reason=block_reason,
            final_status_source="semantic_contract_spine",
            provider={},
        )
    if _reviewer_hard_blocks(record) and not _repaired_direct_selector(record):
        return FinalizedProvider(
            provider_status="unresolved",
            calculation_path=UNRESOLVED_REQUIRED_INVENTORY,
            risk_level=CRITICAL,
            can_enter_bw2=False,
            requires_human_check=True,
            status_reason="reviewer_hard_block_preserved_by_provider_finalizer",
            final_status_source="provider_finalizer_reviewer_hard_block",
            provider={},
        )

    reviewer_ok, match_type, confidence, reviewer_reason = reviewer_accepts(record)
    candidate, evidence_source = find_best_provider_evidence(record)

    if candidate is None:
        block_reason = str(record.get("_n54a_candidate_promotion_block_reason") or "").strip()
        return FinalizedProvider(
            provider_status="unresolved",
            calculation_path=UNRESOLVED_REQUIRED_INVENTORY,
            risk_level=CRITICAL,
            can_enter_bw2=False,
            requires_human_check=True,
            status_reason=block_reason or "no_resolved_provider_evidence",
            final_status_source="provider_finalizer",
            provider={},
        )

    provider = canonicalize_provider(record, candidate, evidence_source)
    has_provider_id = bool(provider.get("candidate_id") or provider.get("provider_id"))
    if not has_provider_id:
        return FinalizedProvider(
            provider_status="unresolved",
            calculation_path=UNRESOLVED_REQUIRED_INVENTORY,
            risk_level=CRITICAL,
            can_enter_bw2=False,
            requires_human_check=True,
            status_reason="provider_evidence_missing_activity_id",
            final_status_source="provider_finalizer",
            provider=provider,
        )

    # New behavior: selector contract/current mapping quality is authoritative.
    # This prevents old review_state or stale reviewer results from changing
    # direct/proxy counts across repeated runs with the same provider.
    if evidence_source in {"final_selected_provider", "selection_trace", "selected_candidate", "top_level_provider_fields"}:
        fp = _finalize_from_authoritative_quality(record, provider, evidence_source)
        if fp is not None:
            return fp

    # Fallback legacy behavior for records without selector contract.
    if reviewer_ok:
        if match_type == "direct" or match_type == "synonym":
            return FinalizedProvider(
                provider_status="resolved",
                calculation_path=DIRECT_DATABASE_MAPPING,
                risk_level=LOW if confidence == "high" else MEDIUM,
                can_enter_bw2=True,
                requires_human_check=False,
                status_reason="resolved_provider_and_reviewer_accept_override_stale_decision",
                final_status_source="provider_reviewer_reconciliation",
                provider=provider,
            )
        return FinalizedProvider(
            provider_status="resolved_proxy",
            calculation_path=PROXY_DATABASE_MAPPING,
            risk_level=MEDIUM if confidence == "high" else HIGH,
            can_enter_bw2=True,
            requires_human_check=True,
            status_reason="resolved_provider_and_reviewer_proxy_accept",
            final_status_source="provider_reviewer_reconciliation",
            provider=provider,
        )

    if evidence_source in {"selected_candidate", "top_level_provider_fields", "final_selected_provider", "selection_trace"}:
        q = collect_authoritative_quality_signals(record)
        if q.get("mapping_kind") == "proxy":
            calc = PROXY_DATABASE_MAPPING
            risk = HIGH
            reason = "resolved_provider_without_accepting_reviewer_treated_as_high_risk_proxy"
        else:
            calc = DIRECT_DATABASE_MAPPING
            risk = MEDIUM
            reason = "resolved_provider_without_accepting_reviewer_treated_as_medium_risk_direct"
        return FinalizedProvider(
            provider_status="resolved" if calc == DIRECT_DATABASE_MAPPING else "resolved_proxy",
            calculation_path=calc,
            risk_level=risk,
            can_enter_bw2=True,
            requires_human_check=True,
            status_reason=reason,
            final_status_source="provider_evidence_reconciliation",
            provider=provider,
        )

    if allow_candidate_promotion and evidence_source == "resolution_candidates":
        return FinalizedProvider(
            provider_status="resolved_candidate_promoted",
            calculation_path=DIRECT_DATABASE_MAPPING,
            risk_level=MEDIUM,
            can_enter_bw2=True,
            requires_human_check=True,
            status_reason="promoted_from_resolved_candidate_requires_review",
            final_status_source="provider_candidate_promotion",
            provider=provider,
        )

    return FinalizedProvider(
        provider_status="unresolved",
        calculation_path=UNRESOLVED_REQUIRED_INVENTORY,
        risk_level=CRITICAL,
        can_enter_bw2=False,
        requires_human_check=True,
        status_reason="provider_evidence_not_sufficient_for_computation",
        final_status_source="provider_finalizer",
        provider=provider,
    )


def finalize_provider_dict(record: Dict[str, Any], *, allow_candidate_promotion: bool = True) -> Dict[str, Any]:
    return asdict(finalize_provider(record, allow_candidate_promotion=allow_candidate_promotion))

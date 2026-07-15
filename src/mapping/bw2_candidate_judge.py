from __future__ import annotations

from typing import Any

from src.mapping.bw2_decision_engine import choose_best_candidate
from src.mapping.bw2_llm_reviewer import BW2LLMReviewer


def judge_bw2_candidates(
    *,
    raw_flow_name: str,
    object_type: str,
    strategy_name: str,
    strategy_hints: dict[str, Any],
    candidates: list[dict[str, Any]],
    record: dict[str, Any] | None = None,
    context_pack: dict[str, Any] | None = None,
    semantic_profile: dict[str, Any] | None = None,
    use_llm_reviewer: bool = True,
) -> dict[str, Any]:
    """
    Candidate judge with a structured reviewer layer.

    Contract:
    1. Rule engine scores and selects the best candidate.
    2. Structured reviewer returns accept/reject/escalate + match_type/confidence.
    3. Final decision is conservative: hard rule rejection cannot be overridden;
       proxy mappings must be explicitly allowed; low-confidence cases escalate.
    """
    rule_result = choose_best_candidate(
        raw_flow_name=raw_flow_name,
        object_type=object_type,
        strategy_name=strategy_name,
        strategy_hints=strategy_hints,
        candidates=candidates,
    )

    selected_block = rule_result.get("selected")
    selected_candidate = selected_block["candidate"] if selected_block else None
    rule_decision = selected_block["decision"] if selected_block else "unresolved"
    rule_score = selected_block["final_score"] if selected_block else None
    rule_reasons = selected_block["reasons"] if selected_block else []

    if rule_decision == "unresolved":
        rule_decision_for_review = "escalate"
    else:
        rule_decision_for_review = rule_decision

    reviewer = BW2LLMReviewer(enabled=use_llm_reviewer)
    reviewer_result = reviewer.review(
        record=record
        or {
            "raw_flow_name": raw_flow_name,
            "object_type": object_type,
        },
        context_pack=context_pack or {},
        semantic_profile=semantic_profile or {},
        strategy_name=strategy_name,
        strategy_hints=strategy_hints,
        selected_candidate=selected_candidate,
        rule_decision=rule_decision_for_review,
        rule_score=rule_score,
        rule_reasons=list(rule_reasons),
        top_candidates=list(rule_result.get("scored_candidates") or [])[:5],
    )
    final_decision, final_reasons = reviewer.combine_with_rule_gate(
        rule_decision=rule_decision_for_review,
        reviewer_result=reviewer_result,
        strategy_hints=strategy_hints,
    )

    return {
        "judge_backend": "rule_based_candidate_judge_plus_structured_reviewer_v1",
        "selection_mode": rule_result.get("selection_mode"),
        "selected_candidate": selected_candidate,
        "selected_decision": final_decision if selected_candidate else "unresolved",
        "selected_score": rule_score,
        "selected_reasons": list(rule_reasons) + list(final_reasons),
        "scored_candidates": rule_result.get("scored_candidates") or [],
        "rule_decision": rule_decision,
        "rule_score": rule_score,
        "rule_reasons": list(rule_reasons),
        "llm_reviewer_result": reviewer_result,
        "reviewer_final_reasons": final_reasons,
    }

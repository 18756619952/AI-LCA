from __future__ import annotations

from typing import List, Optional

from .request_schema import CandidateSelectionRequest, CandidateRecord


def apply_final_gate(request: CandidateSelectionRequest, candidates: List[CandidateRecord], *, allow_review_decision: bool = False) -> List[CandidateRecord]:
    for c in candidates:
        if c.bucket.startswith("rejected_"):
            c.decision = "reject"; c.evidence_level = "rejected_or_not_executable"; c.reasons.append(c.skipped_reason or "rejected_bucket"); continue
        hint = (c.llm_scores or {}).get("decision_hint", "review")
        intensity_accepted = (c.intensity or {}).get("accepted", request.mode != "optimization_substitution")
        hard_ok = c.deterministic_scores.get("profile_score", 0.0) > 0 and c.deterministic_scores.get("reference_product_score", 0.0) >= 0.5
        voltage_score = c.deterministic_scores.get("voltage_score", 0.0)
        if not hard_ok:
            c.decision = "reject"; c.evidence_level = "rejected_or_not_executable"; c.reasons.append("hard_constraint_failed")
        elif request.mode == "optimization_substitution" and not intensity_accepted:
            c.decision = "reject"; c.evidence_level = "rejected_or_not_executable"; c.reasons.append("intensity_screen_failed_or_missing")
        elif hint == "accept" and voltage_score >= 0.95:
            c.decision = "accept"; c.evidence_level = "strict_auto_accept"; c.reasons.append("llm_accept_and_hard_checks_passed")
        elif hint == "review" and allow_review_decision:
            c.decision = "review_accept"; c.evidence_level = "screening_review_accept"; c.reasons.append("llm_review_allowed_for_screening")
        elif hint == "accept":
            c.decision = "review_accept" if allow_review_decision else "review"; c.evidence_level = "screening_review_accept" if allow_review_decision else "review_queue"; c.reasons.append("llm_accept_but_critical_caveat")
        else:
            c.decision = "review" if hint == "review" else "reject"; c.evidence_level = "review_queue" if hint == "review" else "rejected_or_not_executable"; c.reasons.append(f"llm_decision_{hint}_not_auto_accepted")
    return candidates


def select_best_candidate(candidates: List[CandidateRecord]) -> Optional[CandidateRecord]:
    accepted = [c for c in candidates if c.evidence_level in {"strict_auto_accept", "screening_review_accept"}]
    if not accepted:
        return None
    accepted.sort(key=lambda c: (0 if c.evidence_level == "strict_auto_accept" else 1, -c.deterministic_scores.get("deterministic_score", 0.0), -float(c.llm_scores.get("semantic_fit_score", 0.0) if c.llm_scores else 0.0), c.provider_name))
    return accepted[0]

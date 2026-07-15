from __future__ import annotations

from typing import Callable, Dict, List, Optional

from .bucketer import bucket_candidates, select_bucket_top_k
from .hard_filters import apply_candidate_hard_filters
from .feature_scorer import score_candidate_features
from .final_gate import apply_final_gate, select_best_candidate
from .intensity_screen import simple_intensity_screen
from .llm_semantic_scorer import score_candidates_with_llm
from .request_schema import CandidateSelectionRequest, CandidateRecord, GovernanceResult


class CandidateGovernanceEngine:
    def __init__(self, *, max_llm_candidates: int = 50, max_intensity_candidates: int = 12, bucket_caps: Optional[Dict[str, int]] = None, use_llm_scoring: bool = False, llm_model: Optional[str] = None, llm_base_url: Optional[str] = None, llm_api_key_env: str = "DASHSCOPE_API_KEY", allow_review_decision: bool = False):
        self.max_llm_candidates = max_llm_candidates
        self.max_intensity_candidates = max_intensity_candidates
        self.bucket_caps = bucket_caps
        self.use_llm_scoring = use_llm_scoring
        self.llm_model = llm_model
        self.llm_base_url = llm_base_url
        self.llm_api_key_env = llm_api_key_env
        self.allow_review_decision = allow_review_decision

    def run(self, request: CandidateSelectionRequest, candidates: List[CandidateRecord], *, intensity_lookup: Optional[Callable[[CandidateRecord], float]] = None, required_max_ratio: float = 0.8) -> GovernanceResult:
        retrieved_count = len(candidates)
        candidates, hard_filter_counts = apply_candidate_hard_filters(request, candidates)
        candidates, bucket_counts = bucket_candidates(request, candidates)
        candidates = score_candidate_features(request, candidates)
        preselected = select_bucket_top_k(candidates, self.bucket_caps)
        preselected.sort(key=lambda c: (-c.deterministic_scores.get("deterministic_score", 0.0), c.bucket, c.provider_name))
        llm_candidates = preselected[: self.max_llm_candidates]
        skipped_by_cap_count = max(0, retrieved_count - len(llm_candidates))
        llm_candidates = score_candidates_with_llm(request, llm_candidates, use_llm=self.use_llm_scoring, model=self.llm_model, base_url=self.llm_base_url, api_key_env=self.llm_api_key_env)
        llm_candidates.sort(key=lambda c: (-c.deterministic_scores.get("deterministic_score", 0.0), -float(c.llm_scores.get("semantic_fit_score", 0.0) if c.llm_scores else 0.0), c.provider_name))
        intensity_candidates = simple_intensity_screen(request, llm_candidates[: self.max_intensity_candidates], intensity_lookup=intensity_lookup, required_max_ratio=required_max_ratio, max_candidates=self.max_intensity_candidates)
        gated = apply_final_gate(request, intensity_candidates, allow_review_decision=self.allow_review_decision)
        selected = select_best_candidate(gated)
        accepted = [c for c in gated if c.evidence_level == "strict_auto_accept"]
        review = [c for c in gated if c.evidence_level in {"screening_review_accept", "review_queue"}]
        rejected = [c for c in candidates if c.bucket.startswith("rejected_")] + [c for c in gated if c.evidence_level == "rejected_or_not_executable"]
        status = "resolved" if selected else "no_candidate_auto_selected"
        evidence_level = selected.evidence_level if selected else "review_queue_or_rejected"
        return GovernanceResult(request=request, retrieved_count=retrieved_count, bucket_counts=bucket_counts, llm_scored_count=len(llm_candidates), intensity_screen_count=len(intensity_candidates), skipped_by_cap_count=skipped_by_cap_count, selected_candidate=selected, accepted_candidates=accepted, review_candidates=review, rejected_candidates=rejected, all_candidates=candidates, status=status, evidence_level=evidence_level, audit={"max_llm_candidates": self.max_llm_candidates, "max_intensity_candidates": self.max_intensity_candidates, "allow_review_decision": self.allow_review_decision, "use_llm_scoring": self.use_llm_scoring, "hard_filter_counts": hard_filter_counts})


def run_candidate_governance(request: CandidateSelectionRequest, candidates: List[CandidateRecord], **kwargs) -> GovernanceResult:
    return CandidateGovernanceEngine(**kwargs).run(request, candidates)

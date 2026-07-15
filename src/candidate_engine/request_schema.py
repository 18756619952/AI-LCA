from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class CandidateSelectionRequest:
    mode: str  # baseline_mapping | optimization_substitution
    record_id: str
    flow_name: str
    flow_family: str
    target_provider_family: Optional[str] = None
    intervention_goal: Optional[str] = None
    required_function: Optional[str] = None
    unit: Optional[str] = None
    target_location: Optional[str] = None
    allowed_fallback_locations: List[str] = field(default_factory=list)
    baseline_provider_name: Optional[str] = None
    baseline_reference_product: Optional[str] = None
    baseline_location: Optional[str] = None
    baseline_unit: Optional[str] = None
    baseline_provider_id: Optional[str] = None
    baseline_unit_impact: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CandidateRecord:
    candidate_id: str
    provider_name: str
    reference_product: str = ""
    location: str = ""
    unit: str = ""
    provider_family: str = ""
    activity_type: str = ""
    database: str = ""
    raw_score: float = 0.0
    voltage: str = "unknown"
    bucket: str = "unbucketed"
    bucket_rank: Optional[int] = None
    selected_for_llm_scoring: bool = False
    selected_for_intensity_screen: bool = False
    skipped_reason: str = ""
    deterministic_scores: Dict[str, float] = field(default_factory=dict)
    llm_scores: Dict[str, Any] = field(default_factory=dict)
    intensity: Dict[str, Any] = field(default_factory=dict)
    evidence_level: str = ""
    decision: str = "undecided"
    reasons: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def display_name(self) -> str:
        rp = f" | {self.reference_product}" if self.reference_product else ""
        loc = f" | {self.location}" if self.location else ""
        return f"{self.provider_name}{rp}{loc}"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GovernanceResult:
    request: CandidateSelectionRequest
    retrieved_count: int
    bucket_counts: Dict[str, int]
    llm_scored_count: int
    intensity_screen_count: int
    skipped_by_cap_count: int
    selected_candidate: Optional[CandidateRecord]
    accepted_candidates: List[CandidateRecord]
    review_candidates: List[CandidateRecord]
    rejected_candidates: List[CandidateRecord]
    all_candidates: List[CandidateRecord]
    status: str
    evidence_level: str
    audit: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

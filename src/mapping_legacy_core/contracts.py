from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class MappingRecordContext:
    record_id: str
    raw_flow_name: str
    canonical_flow_name: str
    amount: float
    unit: str
    flow_type: str | None
    stage: str
    process_name: str | None
    object_type: str
    semantic_profile: dict[str, Any]
    context_pack: dict[str, Any]
    context_prior: dict[str, Any]


@dataclass
class StrategyResult:
    strategy_name: str
    strategy_hints: dict[str, Any]


@dataclass
class Candidate:
    candidate_name: str
    candidate_id: str
    reference_product_name: str | None
    reference_unit: str | None
    location: str | None
    object_type: str | None
    retrieval_score: float
    semantic_score: float | None
    provider_resolution_status: str
    provider_id: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_name": self.candidate_name,
            "candidate_id": self.candidate_id,
            "reference_product_name": self.reference_product_name,
            "reference_unit": self.reference_unit,
            "location": self.location,
            "object_type": self.object_type,
            "retrieval_score": self.retrieval_score,
            "semantic_score": self.semantic_score,
            "provider_resolution_status": self.provider_resolution_status,
            "provider_id": self.provider_id,
            "source": self.source,
            "metadata": dict(self.metadata or {}),
        }


@dataclass
class RetrievalResult:
    candidates: list[Candidate]
    retrieval_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class JudgeResult:
    selected_candidate: Candidate | None
    selected_decision: str
    selected_score: float | None
    selected_reasons: list[str]
    scored_candidates: list[dict[str, Any]]
    judge_backend: str
    selection_mode: str
    rule_decision: str | None = None
    rule_score: float | None = None
    rule_reasons: list[str] = field(default_factory=list)
    llm_reviewer_result: dict[str, Any] = field(default_factory=dict)
    reviewer_final_reasons: list[str] = field(default_factory=list)


@dataclass
class ClosureResult:
    final_candidate: Candidate | None
    final_decision: str
    review_state: str
    closure_backend: str
    closure_metadata: dict[str, Any] = field(default_factory=dict)


class FrontendPort(Protocol):
    def build_context(self, record: Any, structured_lci: Any) -> MappingRecordContext: ...
    def infer_strategy(self, ctx: MappingRecordContext) -> StrategyResult: ...


class RetrievalPort(Protocol):
    def retrieve(self, ctx: MappingRecordContext, strategy: StrategyResult) -> RetrievalResult: ...


class JudgePort(Protocol):
    def judge(
        self,
        ctx: MappingRecordContext,
        strategy: StrategyResult,
        retrieval: RetrievalResult,
    ) -> JudgeResult: ...


class ClosurePort(Protocol):
    def close(
        self,
        ctx: MappingRecordContext,
        strategy: StrategyResult,
        retrieval: RetrievalResult,
        judge: JudgeResult,
    ) -> ClosureResult: ...
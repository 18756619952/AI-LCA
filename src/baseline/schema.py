from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any


ROLE_TECHNOSPHERE_PROVIDER = "technosphere_provider"
ROLE_BIOSPHERE_EMISSION = "biosphere_emission"
ROLE_FUEL_SUPPLY_ONLY = "fuel_supply_only"
ROLE_FUEL_SUPPLY_PLUS_COMBUSTION = "fuel_supply_plus_combustion"
ROLE_SOURCE_CREDIT = "source_credit"
ROLE_ZERO_BURDEN_INPUT = "zero_burden_input"
ROLE_INTERNAL_CONNECTOR = "internal_connector"
ROLE_EXTERNAL_FACTOR = "external_factor"
ROLE_UNRESOLVED_DATA_GAP = "unresolved_data_gap"

VALID_ROW_ROLES = {
    ROLE_TECHNOSPHERE_PROVIDER,
    ROLE_BIOSPHERE_EMISSION,
    ROLE_FUEL_SUPPLY_ONLY,
    ROLE_FUEL_SUPPLY_PLUS_COMBUSTION,
    ROLE_SOURCE_CREDIT,
    ROLE_ZERO_BURDEN_INPUT,
    ROLE_INTERNAL_CONNECTOR,
    ROLE_EXTERNAL_FACTOR,
    ROLE_UNRESOLVED_DATA_GAP,
}

DECISION_INCLUDED_BW2_PROVIDER = "included_bw2_provider"
DECISION_INCLUDED_BIOSPHERE = "included_biosphere"
DECISION_INCLUDED_EXTERNAL_FACTOR = "included_external_factor"
DECISION_EXCLUDED_STRUCTURAL = "excluded_structural"
DECISION_ZERO_BURDEN = "zero_burden"
DECISION_UNRESOLVED_NONBLOCKING = "unresolved_nonblocking_data_gap"
DECISION_UNRESOLVED_BLOCKING = "unresolved_blocking"


def to_plain(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_plain(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_plain(v) for v in obj]
    return obj


@dataclass
class CaseRunSpec:
    case_id: str
    run_tag: str
    input_path: str
    input_sha256: str
    product_name: str = ""
    functional_unit: str = ""
    system_boundary: str = ""
    target_metric: str = "gwp100"
    target_location: str = ""
    location_fallback: list[str] = field(default_factory=lambda: ["RoW", "GLO"])
    project: str = "llm_lca_bw2_clean"
    database: str = "ecoinvent-3.9.1-cutoff"
    source_alignment_config: str = ""
    source_alignment_config_sha256: str = ""
    use_llm: bool = False
    use_llm_query_expansion: bool = False
    enable_search: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


@dataclass
class SourceMethodProfile:
    source: str = "lci_inferred"
    functional_unit: str = ""
    system_boundary: str = ""
    target_metric: str = "gwp100"
    target_location: str = ""
    location_fallback: list[str] = field(default_factory=list)
    impact_method: tuple[str, str, str] | None = ("IPCC 2021", "climate change", "global warming potential (GWP100)")
    source_reference_value: float | None = None
    source_reference_unit: str = ""
    allocation: dict[str, Any] = field(default_factory=dict)
    regional_background: dict[str, Any] = field(default_factory=dict)
    zero_burden_rules: list[dict[str, Any]] = field(default_factory=list)
    credit_rules: list[dict[str, Any]] = field(default_factory=list)
    external_factor_rules: list[dict[str, Any]] = field(default_factory=list)
    component_recipe_rules: list[dict[str, Any]] = field(default_factory=list)
    transport_distance_rules: list[dict[str, Any]] = field(default_factory=list)
    row_role_rules: list[dict[str, Any]] = field(default_factory=list)
    constraints: dict[str, Any] = field(default_factory=dict)
    uncertainty: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


@dataclass
class LciRowObservation:
    record_id: str
    flow_name: str
    amount: float
    unit: str
    direction: str = "input"
    flow_type: str = ""
    category: str = ""
    stage: str = ""
    process_name: str = ""
    notes: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


@dataclass
class RowRoleInterpretation:
    record_id: str
    chosen_role: str
    rationale: str
    confidence: str = "medium"
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    llm_used: bool = False
    source: str = "deterministic_interpreter"
    uncertainty: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


@dataclass
class BaselineRowContract:
    record_id: str
    flow_name: str
    chosen_role: str
    calculation_route: str
    requires_provider: bool
    requires_biosphere: bool = False
    external_factor_route: bool = False
    mapping_eligible: bool = False
    unit_dimension: str = "unknown"
    provider_family: str = "unknown"
    provider_family_contract: dict[str, Any] = field(default_factory=dict)
    allowed_provider_family_terms: list[str] = field(default_factory=list)
    forbidden_candidate_patterns: list[str] = field(default_factory=list)
    retrieval_queries: list[str] = field(default_factory=list)
    source_boundary_action: str = "ordinary"
    confidence: str = "medium"
    review_required: bool = False
    rationale: str = ""
    interpretation: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


@dataclass
class RetrievalRequest:
    record_id: str
    flow_name: str
    queries: list[str]
    provider_family: str
    unit_dimension: str
    target_location: str = ""
    location_fallback: list[str] = field(default_factory=list)
    contract: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


@dataclass
class CandidateEvaluation:
    record_id: str
    candidate_id: str
    provider_name: str
    reference_product: str = ""
    location: str = ""
    unit: str = ""
    decision: str = "reject"
    status: str = "rejected"
    reasons: list[str] = field(default_factory=list)
    evidence_level: str = ""
    raw_candidate: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


@dataclass
class ComputabilityDecision:
    record_id: str
    final_status: str
    calculation_route: str
    include_in_lcia: bool
    reason: str
    selected_candidate: dict[str, Any] | None = None
    external_factor: dict[str, Any] | None = None
    blocking: bool = False
    review_required: bool = False
    audit: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


@dataclass
class MaterializedExchange:
    record_id: str
    exchange_type: str
    flow_name: str
    amount: float
    unit: str
    status: str
    provider: dict[str, Any] | None = None
    biosphere_flow: dict[str, Any] | None = None
    external_factor: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)

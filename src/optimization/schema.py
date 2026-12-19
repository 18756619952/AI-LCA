from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

InterventionLevel = Literal["process", "material", "energy", "transport", "circularity", "system"]
CalculationMode = Literal[
    "amount_scaling",
    "database_replacement",
    "ratio_replacement",
    "fuel_switch",
    "coupled_energy_balance",
    "transport_switch",
    "external_factor",
    "not_computable",
]
EvidenceLevel = Literal["database_exact", "database_proxy", "literature_parameter", "assumption_only"]
ResultLayer = Literal["strict", "scenario", "exploratory"]
BoundaryRisk = Literal["low", "medium", "high"]
TargetScope = Literal[
    "foreground_exchange",
    "intermediate_material",
    "product_composition",
    "production_route",
    "energy_system",
    "transport_service",
    "external_literature_factor",
    "system",
]


@dataclass
class BaselineRecord:
    record_id: str
    flow_name: str
    flow_type: str
    flow_class: str
    stage: str
    amount: float
    unit: str
    provider_name: str
    reference_product: str
    provider_location: str
    provider_unit: str
    provider_id: str
    impact: float
    impact_share: float
    exchange_type: str
    input_key: list[str] = field(default_factory=list)
    converted_amount: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OptimizationScenario:
    scenario_id: str
    name: str
    description: str
    intervention_level: InterventionLevel
    affected_record_ids: list[str]
    mechanism: str
    calculation_mode: CalculationMode
    evidence_level: EvidenceLevel
    result_layer: ResultLayer
    boundary_risk: BoundaryRisk
    assumptions: list[dict[str, Any]]
    database_search_terms: list[str]
    expected_effect: str = "reduce_impact"
    generated_by: str = "deterministic_scenario_planner"
    selection_rationale: str = ""
    hotspot_basis: str = ""
    technical_feasibility_rationale: str = ""
    parameter_basis: str = ""
    evidence_packets: list[dict[str, Any]] = field(default_factory=list)
    evidence_gaps: list[str] = field(default_factory=list)
    source_requirements: list[str] = field(default_factory=list)
    scenario_family_id: str = ""
    pathway_id: str = ""
    parameter_set: dict[str, Any] = field(default_factory=dict)
    methodology_claims: dict[str, Any] = field(default_factory=dict)
    expected_boundary_change: str = ""
    allocation_assumption: str = ""
    functional_equivalence_claim: str = ""
    target_scope: TargetScope | str = "foreground_exchange"
    target_product: str = ""
    target_material: str = ""
    opportunity_family_id: str = ""
    opportunity_review_status: str = ""
    opportunity_review_rationale: str = ""
    not_computable_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CalculationContract:
    contract_id: str
    scenario_id: str
    contract_type: str
    calculation_mode: CalculationMode
    affected_record_ids: list[str]
    baseline_record_ids: list[str]
    parameters: dict[str, Any]
    database_search_terms: list[str]
    evidence_level: EvidenceLevel
    result_layer: ResultLayer
    boundary_risk: BoundaryRisk
    assumptions: list[dict[str, Any]]
    computability_status: str
    not_computable_reason: str = ""
    parameter_source_type: str = ""
    parameter_source_claim: str = ""
    parameter_verification_status: str = "not_applicable"
    human_review_required: bool = False
    uncertainty_note: str = ""
    target_scope: TargetScope | str = "foreground_exchange"
    target_product: str = ""
    target_material: str = ""
    opportunity_family_id: str = ""
    target_scope_reason: str = ""
    llm_declared_calculation_mode: str = ""
    llm_not_computable_reason: str = ""
    system_normalization_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

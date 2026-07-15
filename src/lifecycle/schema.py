from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Literal

RecordRole = Literal[
    "technosphere_input",
    "biosphere_emission",
    "product_output",
    "coproduct_output",
    "normalization_intermediate",
    "foreground_connector",
    "informational_record",
    "unknown_required_input",
]

CalculationPath = Literal[
    "direct_database_mapping",
    "proxy_database_mapping",
    "biosphere_flow_mapping",
    "literature_imputed_factor",
    "engineering_estimate_factor",
    "structural_excluded",
    "unresolved_required_inventory",
    "unresolved_no_evidence",
    "not_applicable",
]

RiskLevel = Literal["none", "low", "medium", "high", "very_high", "critical"]

ResultClass = Literal[
    "verified_lca",
    "screening_lca_with_proxy",
    "imputed_lca",
    "diagnostic_only_incomplete_inventory",
    "invalid_lca_result_required_flow_missing",
]

@dataclass
class LifecycleState:
    record_role: str
    requires_provider: bool
    requires_calculation: bool
    calculation_path: str
    risk_level: str
    bw2_action: str
    affects_inventory_completeness: bool
    needs_attention: bool
    attention_level: str
    status_reason: str
    evidence_required: bool = False
    can_enter_bw2: bool = False
    can_enter_hybrid_calculation: bool = False
    can_be_final_lca_component: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


STRUCTURAL_ROLES = {
    "product_output",
    "coproduct_output",
    "normalization_intermediate",
    "foreground_connector",
    "informational_record",
}

REQUIRED_ROLES = {
    "technosphere_input",
    "biosphere_emission",
    "unknown_required_input",
}

DATABASE_PATHS = {
    "direct_database_mapping",
    "proxy_database_mapping",
    "biosphere_flow_mapping",
}

IMPUTED_PATHS = {
    "literature_imputed_factor",
    "engineering_estimate_factor",
}

RISK_ORDER = {
    "none": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
    "very_high": 4,
    "critical": 5,
}

def max_risk(levels: list[str]) -> str:
    best = "none"
    for level in levels:
        level = str(level or "none").strip().lower()
        if level not in RISK_ORDER:
            level = "critical"
        if RISK_ORDER[level] > RISK_ORDER[best]:
            best = level
    return best

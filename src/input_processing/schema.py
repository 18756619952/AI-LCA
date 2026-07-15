from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class FlowType(str, Enum):
    MATERIAL = "material"
    ENERGY = "energy"
    TRANSPORT = "transport"
    BIOSPHERE = "biosphere"
    PRODUCT = "product"


@dataclass
class ContributionItem:
    name: str
    level: str
    contribution_value: float
    contribution_share: float | None
    unit: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LCIRecord:
    record_id: str
    stage: str
    flow_name: str
    flow_type: str
    direction: str
    amount: float
    unit: str
    process_name: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StructuredLCI:
    product_name: str
    functional_unit: str
    system_boundary: str
    records: list[LCIRecord]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LCAResult:
    total_impact: float
    impact_unit: str
    method_name: str
    stage_contributions: list[ContributionItem] = field(default_factory=list)
    flow_contributions: list[ContributionItem] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_impact": self.total_impact,
            "impact_unit": self.impact_unit,
            "method_name": self.method_name,
            "stage_contributions": [x.to_dict() for x in self.stage_contributions],
            "flow_contributions": [x.to_dict() for x in self.flow_contributions],
            "metadata": self.metadata,
        }

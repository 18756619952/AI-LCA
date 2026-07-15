from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ObjectType(str, Enum):
    MATERIAL = "material"
    ENERGY_CARRIER = "energy_carrier"
    UTILITY = "utility"
    TRANSPORT_SERVICE = "transport_service"
    NUTRIENT = "nutrient"
    BIO_INPUT = "bio_input"
    FORMULATED_MATERIAL = "formulated_material"
    OTHER = "other"


@dataclass
class ResolutionRequest:
    record_id: str
    raw_flow_name: str
    canonical_flow_name: str
    amount: float
    unit: str
    flow_type: str
    stage: str
    object_type: ObjectType
    metadata: dict[str, Any] = field(default_factory=dict)
    semantic_profile: dict[str, Any] = field(default_factory=dict)
    strategy_name: str = ""
    strategy_hints: dict[str, Any] = field(default_factory=dict)
    resolution_stage: str = "direct_mapping"

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "raw_flow_name": self.raw_flow_name,
            "canonical_flow_name": self.canonical_flow_name,
            "amount": self.amount,
            "unit": self.unit,
            "flow_type": self.flow_type,
            "stage": self.stage,
            "object_type": self.object_type.value,
            "metadata": self.metadata,
            "semantic_profile": self.semantic_profile,
            "strategy_name": self.strategy_name,
            "strategy_hints": self.strategy_hints,
            "resolution_stage": self.resolution_stage,
        }

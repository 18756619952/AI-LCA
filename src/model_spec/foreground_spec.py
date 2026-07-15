from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class BackgroundTarget:
    database: str | None = None
    code: str | None = None
    name: str | None = None
    reference_product: str | None = None
    unit: str | None = None
    location: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ForegroundExchangeSpec:
    record_id: str
    stage: str
    flow_name: str
    exchange_role: str
    amount: float
    unit: str
    direction: str
    flow_type: str
    target: BackgroundTarget | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ForegroundModelSpec:
    process_name: str
    reference_product_name: str
    functional_unit: str
    exchanges: list[ForegroundExchangeSpec]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

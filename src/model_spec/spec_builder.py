from __future__ import annotations

from src.input_processing.schema import StructuredLCI
from src.model_spec.foreground_spec import (
    BackgroundTarget,
    ForegroundExchangeSpec,
    ForegroundModelSpec,
)


def build_foreground_model_spec(structured_lci: StructuredLCI) -> ForegroundModelSpec:
    exchanges: list[ForegroundExchangeSpec] = []
    for record in structured_lci.records:
        rr = (record.metadata or {}).get("resolution_result") or {}
        sel = rr.get("selected_candidate") or {}
        target = None
        if sel:
            target = BackgroundTarget(
                name=sel.get("candidate_name"),
                reference_product=sel.get("reference_product_name"),
                unit=sel.get("reference_unit"),
                location=sel.get("location"),
                metadata={
                    "candidate_id": sel.get("candidate_id"),
                    "provider_id": sel.get("provider_id"),
                    "source": sel.get("source"),
                },
            )
        exchanges.append(
            ForegroundExchangeSpec(
                record_id=record.record_id,
                stage=record.stage,
                flow_name=record.flow_name,
                exchange_role="technosphere_input" if record.direction == "input" else "product_output",
                amount=float(record.amount),
                unit=record.unit,
                direction=record.direction,
                flow_type=record.flow_type,
                target=target,
                metadata=record.metadata or {},
            )
        )

    return ForegroundModelSpec(
        process_name=f"{structured_lci.product_name} foreground process",
        reference_product_name=structured_lci.product_name,
        functional_unit=structured_lci.functional_unit,
        exchanges=exchanges,
        metadata=structured_lci.metadata or {},
    )

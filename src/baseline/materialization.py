from __future__ import annotations

from typing import Any

from src.input_processing.schema import LCIRecord, StructuredLCI

from .schema import (
    ComputabilityDecision,
    DECISION_EXCLUDED_STRUCTURAL,
    DECISION_INCLUDED_BIOSPHERE,
    DECISION_INCLUDED_BW2_PROVIDER,
    DECISION_INCLUDED_EXTERNAL_FACTOR,
    DECISION_ZERO_BURDEN,
    MaterializedExchange,
)


def materialize_inventory(
    *,
    rows: list[Any],
    decisions: list[ComputabilityDecision],
    product_name: str,
    functional_unit: str,
    system_boundary: str,
    source_profile: dict[str, Any] | None = None,
) -> tuple[StructuredLCI, list[MaterializedExchange], dict[str, Any]]:
    row_by_id = {str((r.to_dict() if hasattr(r, "to_dict") else r).get("record_id") or ""): r for r in rows}
    decision_by_id = {d.record_id: d for d in decisions}
    records: list[LCIRecord] = []
    exchanges: list[MaterializedExchange] = []
    for rid, row_obj in row_by_id.items():
        row = row_obj.to_dict() if hasattr(row_obj, "to_dict") else dict(row_obj)
        decision = decision_by_id.get(rid)
        if decision is None:
            continue
        if decision.final_status == DECISION_INCLUDED_BW2_PROVIDER:
            rec, exch = _provider_record(row, decision)
            records.append(rec)
            exchanges.append(exch)
        elif decision.final_status == DECISION_INCLUDED_BIOSPHERE:
            rec, exch = _biosphere_record(row, decision)
            records.append(rec)
            exchanges.append(exch)
        elif decision.final_status == DECISION_INCLUDED_EXTERNAL_FACTOR:
            rec, exch = _external_factor_record(row, decision)
            records.append(rec)
            exchanges.append(exch)
        elif decision.final_status in {DECISION_ZERO_BURDEN, DECISION_EXCLUDED_STRUCTURAL}:
            exchanges.append(_excluded_exchange(row, decision))
    structured = StructuredLCI(
        product_name=product_name or "foreground_product",
        functional_unit=functional_unit or "unit",
        system_boundary=system_boundary or "unspecified_lci_boundary",
        records=records,
        metadata={
            "schema_version": "lci_first_materialized_inventory_v1",
            "materialization_policy": "only_computability_decision_records_enter_lcia",
            **_source_alignment_metadata(source_profile or {}),
        },
    )
    audit = {
        "schema_version": "lci_first_materialization_audit_v1",
        "input_row_count": len(rows),
        "materialized_lcia_record_count": len(records),
        "exchange_count": len(exchanges),
        "status_counts": _count_statuses(decisions),
    }
    return structured, exchanges, audit


def _source_alignment_metadata(source_profile: dict[str, Any]) -> dict[str, Any]:
    constraints = source_profile.get("constraints") if isinstance(source_profile.get("constraints"), dict) else {}
    profile = constraints.get("source_alignment_profile") if isinstance(constraints.get("source_alignment_profile"), dict) else {}
    execution_policy = profile.get("execution_policy") if isinstance(profile.get("execution_policy"), dict) else {}
    if not profile and not execution_policy:
        return {}
    return {
        "source_alignment_audit": {
            "source_alignment_profile": profile,
            "execution_policy": execution_policy,
        }
    }


def structured_lci_to_bundle(structured: StructuredLCI, *, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "schema_version": "bw2_ready_bundle_lci_first_v1",
        "product_name": structured.product_name,
        "functional_unit": structured.functional_unit,
        "system_boundary": structured.system_boundary,
        "structured_lci": {
            "product_name": structured.product_name,
            "functional_unit": structured.functional_unit,
            "system_boundary": structured.system_boundary,
            "records": [r.to_dict() for r in structured.records],
        },
        "metadata": {
            **(metadata or {}),
            "baseline_engine": "lci_first_contract_baseline",
            "bw2_bundle_source": "computability_decisions",
        },
    }


def _provider_record(row: dict[str, Any], decision: ComputabilityDecision) -> tuple[LCIRecord, MaterializedExchange]:
    cand = decision.selected_candidate or {}
    candidate_name = str(cand.get("candidate_name") or cand.get("activity_name") or "")
    reference_product = cand.get("reference_product_name") or cand.get("reference_product")
    meta = _base_metadata(row, decision)
    meta.update(
        {
            "mapped_dataset": candidate_name,
            "mapped_candidate_id": cand.get("candidate_id") or cand.get("provider_id") or cand.get("mapped_candidate_id"),
            "provider_resolution_status": "resolved",
            "resolution_decision": "accept",
            "review_state": "accepted_by_lci_first_evaluator",
            "mapping_path": "lci_first_contract_evaluator",
            "resolution_candidates": [cand],
            "strategy_name": "lci_first_contract_retrieval",
            "strategy_hints": (decision.audit.get("contract") or {}).get("mapping_contract") or {},
            "calculation_policy": {
                "include_in_calculation": True,
                "calculation_route": decision.calculation_route,
                "mapping_quality": "accepted_database_provider",
                "risk_level": "medium" if decision.review_required else "low",
                "required_human_check": decision.review_required,
                "policy_source": "lci_first_computability_decision",
            },
        }
    )
    if reference_product:
        meta["reference_product_name"] = reference_product
    if cand.get("location"):
        meta["location"] = cand.get("location")
    if cand.get("reference_unit") or cand.get("unit"):
        meta["reference_unit"] = cand.get("reference_unit") or cand.get("unit")
    rec = _record_from_row(row, flow_type="material", direction="input", metadata=meta)
    return rec, MaterializedExchange(
        record_id=rec.record_id,
        exchange_type="technosphere",
        flow_name=rec.flow_name,
        amount=rec.amount,
        unit=rec.unit,
        status=decision.final_status,
        provider=cand,
        metadata=meta,
    )


def _biosphere_record(row: dict[str, Any], decision: ComputabilityDecision) -> tuple[LCIRecord, MaterializedExchange]:
    meta = _base_metadata(row, decision)
    meta.update(
        {
            "biosphere_exchange_candidate": True,
            "calculation_policy": {
                "include_in_calculation": True,
                "calculation_route": "brightway2_biosphere_exchange",
                "mapping_quality": "direct_biosphere_emission",
                "risk_level": "low",
                "required_human_check": decision.review_required,
                "policy_source": "lci_first_computability_decision",
            },
        }
    )
    rec = _record_from_row(row, flow_type="biosphere", direction="emission", metadata=meta)
    return rec, MaterializedExchange(
        record_id=rec.record_id,
        exchange_type="biosphere",
        flow_name=rec.flow_name,
        amount=rec.amount,
        unit=rec.unit,
        status=decision.final_status,
        metadata=meta,
    )


def _external_factor_record(row: dict[str, Any], decision: ComputabilityDecision) -> tuple[LCIRecord, MaterializedExchange]:
    meta = _base_metadata(row, decision)
    meta.update(
        {
            "external_factor": decision.external_factor or {},
            "bw2_inclusion_status": "included_external_factor",
            "bw2_inclusion_reason": "lci_first_external_factor",
            "calculation_policy": {
                "include_in_calculation": True,
                "calculation_route": "source_alignment_external_factor",
                "mapping_quality": "source_alignment_external_factor",
                "risk_level": "high",
                "required_human_check": True,
                "policy_source": "lci_first_computability_decision",
            },
        }
    )
    rec = _record_from_row(row, flow_type=str(row.get("flow_type") or "external_factor"), direction=str(row.get("direction") or "input"), metadata=meta)
    return rec, MaterializedExchange(
        record_id=rec.record_id,
        exchange_type="external_factor",
        flow_name=rec.flow_name,
        amount=rec.amount,
        unit=rec.unit,
        status=decision.final_status,
        external_factor=decision.external_factor,
        metadata=meta,
    )


def _excluded_exchange(row: dict[str, Any], decision: ComputabilityDecision) -> MaterializedExchange:
    return MaterializedExchange(
        record_id=str(row.get("record_id") or ""),
        exchange_type="excluded",
        flow_name=str(row.get("flow_name") or ""),
        amount=float(row.get("amount") or 0),
        unit=str(row.get("unit") or ""),
        status=decision.final_status,
        metadata=_base_metadata(row, decision),
    )


def _record_from_row(row: dict[str, Any], *, flow_type: str, direction: str, metadata: dict[str, Any]) -> LCIRecord:
    return LCIRecord(
        record_id=str(row.get("record_id") or ""),
        stage=str(row.get("stage") or "foreground"),
        flow_name=str(row.get("flow_name") or ""),
        flow_type=flow_type,
        direction=direction,
        amount=float(row.get("amount") or 0),
        unit=str(row.get("unit") or ""),
        process_name=str(row.get("process_name") or row.get("stage") or "foreground"),
        metadata=metadata,
    )


def _base_metadata(row: dict[str, Any], decision: ComputabilityDecision) -> dict[str, Any]:
    raw_md = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    return {
        **raw_md,
        "raw_row": row.get("raw") or raw_md.get("raw_row") or row,
        "lci_first_computability_decision": decision.to_dict(),
        "semantic_contract": decision.audit.get("contract") or {},
    }


def _count_statuses(decisions: list[ComputabilityDecision]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for decision in decisions:
        counts[decision.final_status] = counts.get(decision.final_status, 0) + 1
    return counts

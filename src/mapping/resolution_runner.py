from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.input_processing.schema import LCIRecord, StructuredLCI
from src.mapping.context_builder import build_process_context_pack
from src.mapping.context_prior import (
    infer_contextual_query_prior,
    merge_context_prior_into_strategy_hints,
)
from src.mapping.category_policies import infer_bio_process_role
from src.mapping.family_policies import get_carrier_family_policy
from src.mapping.semantic_skeleton import (
    classify_object_type,
    infer_semantic_profile,
    normalize_name,
)
from src.mapping.types import ObjectType, ResolutionRequest
from src.mapping.provider_family_contracts import align_strategy_hints_to_provider_contract


def _extract_active_ingredient(raw_flow_name: str) -> str | None:
    text = raw_flow_name or ""
    if "(" in text and ")" in text:
        inner = text.split("(", 1)[1].rsplit(")", 1)[0].strip()
        return inner or None
    return None


def _route_strategy(
    raw_flow_name: str,
    object_type: ObjectType,
    semantic_profile: dict[str, Any],
    context_prior: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """
    Build a fresh strategy_hints dict per record.

    Important:
    - never reuse lists/dicts between records
    - formulated-material override only for formulated-material records
    """
    raw_l = (raw_flow_name or "").lower()
    canonical = str((semantic_profile or {}).get("canonical_flow_name") or raw_flow_name or "")

    hints: dict[str, Any] = {
        "preferred_candidate_patterns": [],
        "forbidden_candidate_patterns": [],
        "require_market_dataset": False,
    }

    active = _extract_active_ingredient(raw_flow_name)

    if object_type == ObjectType.FORMULATED_MATERIAL and active:
        hints["active_ingredient_anchor"] = active
        hints["preferred_candidate_patterns"] = [f"market for {active}", active]
        hints["require_market_dataset"] = True
        hints = merge_context_prior_into_strategy_hints(hints, context_prior)
        return "formulated_material_strategy", hints

    if object_type == ObjectType.NUTRIENT:
        hints = merge_context_prior_into_strategy_hints(hints, context_prior)
        return "nutrient_strategy", hints

    if object_type == ObjectType.TRANSPORT_SERVICE:
        hints["require_market_dataset"] = True
        hints = merge_context_prior_into_strategy_hints(hints, context_prior)
        return "transport_service_strategy", hints

    if object_type in {ObjectType.UTILITY, ObjectType.ENERGY_CARRIER}:
        policy = get_carrier_family_policy(raw_flow_name, canonical)
        hints["require_market_dataset"] = bool(policy.get("require_market_dataset"))
        hints["forbidden_candidate_patterns"] = list(policy.get("hard_forbidden_patterns") or [])
        hints["preferred_candidate_patterns"] = list(policy.get("preferred_candidate_patterns") or [])
        hints["carrier_family"] = policy.get("family")
        hints["carrier_family_policy"] = dict(policy)
        hints = merge_context_prior_into_strategy_hints(hints, context_prior)
        return "energy_utility_strategy", hints

    if object_type == ObjectType.BIO_INPUT:
        role = infer_bio_process_role(raw_flow_name, canonical)
        hints["proxy_allowed"] = True
        if role.get("preferred_candidate_patterns"):
            hints["preferred_candidate_patterns"] = list(role["preferred_candidate_patterns"])
        if role.get("role"):
            hints["bio_process_role"] = role["role"]
        hints = merge_context_prior_into_strategy_hints(hints, context_prior)
        return "bio_input_strategy", hints

    hints = merge_context_prior_into_strategy_hints(hints, context_prior)
    return "generic_material_strategy", hints


def _build_request_from_record(record, structured_lci=None) -> ResolutionRequest:
    norm = normalize_name(record.flow_name)
    object_type = classify_object_type(
        raw_flow_name=record.flow_name,
        canonical_flow_name=norm,
        flow_type=getattr(record, "flow_type", None),
        unit=record.unit,
    )
    semantic_profile = infer_semantic_profile(record, object_type, norm)

    context_pack = {}
    if structured_lci is not None:
        context_pack = build_process_context_pack(record=record, structured_lci=structured_lci)

    context_prior = infer_contextual_query_prior(
        context_pack=dict(context_pack),
        raw_flow_name=record.flow_name,
        object_type=object_type.value,
        semantic_profile=dict(semantic_profile),
        config=None,
    )

    strategy_name, strategy_hints = _route_strategy(
        record.flow_name,
        object_type,
        dict(semantic_profile),
        context_prior=dict(context_prior),
    )
    strategy_hints = align_strategy_hints_to_provider_contract(
        strategy_hints,
        record={
            "record_id": record.record_id,
            "flow_name": record.flow_name,
            "raw_flow_name": record.flow_name,
            "canonical_flow_name": norm,
            "amount": float(record.amount),
            "unit": record.unit,
            "flow_type": getattr(record, "flow_type", None),
            "stage": record.stage,
            "object_type": object_type.value,
            "process_name": getattr(record, "process_name", None),
            "semantic_class": semantic_profile.get("semantic_class"),
        },
        policy={
            "semantic_class": semantic_profile.get("semantic_class"),
            "strategy_name": strategy_name,
        },
    )

    metadata = dict(getattr(record, "metadata", {}) or {})
    metadata["semantic_profile"] = dict(semantic_profile)
    metadata["strategy_name"] = strategy_name
    metadata["strategy_hints"] = dict(strategy_hints)
    metadata["context_pack"] = dict(context_pack)
    metadata["context_prior"] = dict(context_prior)

    return ResolutionRequest(
        record_id=record.record_id,
        raw_flow_name=record.flow_name,
        canonical_flow_name=norm,
        amount=float(record.amount),
        unit=record.unit,
        flow_type=getattr(record, "flow_type", None),
        stage=record.stage,
        object_type=object_type,
        metadata=metadata,
        semantic_profile=dict(semantic_profile),
        strategy_name=strategy_name,
        strategy_hints=dict(strategy_hints),
        resolution_stage="direct_mapping",
    )


def build_requests(structured_lci: StructuredLCI) -> list[ResolutionRequest]:
    return [_build_request_from_record(r, structured_lci=structured_lci) for r in structured_lci.records]


def load_structured_lci_from_bundle(bundle_path: str | Path) -> StructuredLCI:
    payload = json.loads(Path(bundle_path).read_text(encoding="utf-8"))
    s = payload["structured_lci"]

    records: list[LCIRecord] = []
    for r in s["records"]:
        records.append(
            LCIRecord(
                record_id=r["record_id"],
                stage=r["stage"],
                flow_name=r["flow_name"],
                flow_type=r["flow_type"],
                direction=r["direction"],
                amount=float(r["amount"]),
                unit=r["unit"],
                process_name=r["process_name"],
                metadata=r.get("metadata", {}),
            )
        )

    return StructuredLCI(
        product_name=s["product_name"],
        functional_unit=s["functional_unit"],
        system_boundary=s["system_boundary"],
        records=records,
        metadata=s.get("metadata", {}),
    )

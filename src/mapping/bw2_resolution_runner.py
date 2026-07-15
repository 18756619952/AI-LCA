from __future__ import annotations

import json
from pathlib import Path

from src.input_processing.schema import LCIRecord, StructuredLCI
from src.mapping.bw2_candidate_judge import judge_bw2_candidates
from src.mapping.bw2_candidate_source import BW2CandidateSource
from src.mapping.bw2_llm_frontend import BW2LLMFrontend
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
from src.mapping.types import ObjectType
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
    semantic_profile: dict,
    context_prior: dict | None = None,
) -> tuple[str, dict]:
    raw_l = (raw_flow_name or "").lower()
    canonical = str((semantic_profile or {}).get("canonical_flow_name") or raw_flow_name or "")

    hints: dict = {
        "preferred_candidate_patterns": [],
        "forbidden_candidate_patterns": [],
        "require_market_dataset": False,
        "target_reference_product": None,
        "required_semantic_tags": [],
        "forbidden_semantic_tags": [],
        "target_semantic_family": None,
    }

    active = _extract_active_ingredient(raw_flow_name)

    if object_type == ObjectType.FORMULATED_MATERIAL and active:
        hints["active_ingredient_anchor"] = active
        hints["preferred_candidate_patterns"] = [f"market for {active}", active]
        hints["require_market_dataset"] = True
        hints["target_reference_product"] = active
        hints["target_semantic_family"] = "active_ingredient_market_supply"
        hints["required_semantic_tags"] = ["active_ingredient_identity"]
        hints = merge_context_prior_into_strategy_hints(hints, context_prior)
        return "formulated_material_strategy", hints

    if object_type == ObjectType.NUTRIENT:
        hints["require_market_dataset"] = True
        hints["target_semantic_family"] = "inorganic_fertilizer_supply"
        hints["required_semantic_tags"] = ["fertilizer_supply", "inorganic"]
        hints["forbidden_semantic_tags"] = [
            "organic",
            "organo_mineral",
            "manure",
            "compost",
            "waste_derived",
            "treatment_process",
            "equipment_or_infrastructure",
            "transport_service",
            "refrigerated_logistics",
        ]

        if "p2o5" in raw_l:
            hints["target_reference_product"] = "inorganic phosphorus fertiliser, as P2O5"
            hints["preferred_candidate_patterns"] = [
                "inorganic phosphorus fertiliser, as P2O5",
                "inorganic phosphorus fertiliser",
                "phosphorus fertiliser",
            ]
        elif "k2o" in raw_l:
            hints["target_reference_product"] = "inorganic potassium fertiliser, as K2O"
            hints["preferred_candidate_patterns"] = [
                "inorganic potassium fertiliser, as K2O",
                "inorganic potassium fertiliser",
                "potassium fertiliser",
            ]
        elif "nitrogen" in raw_l:
            hints["target_reference_product"] = "inorganic nitrogen fertiliser, as N"
            hints["preferred_candidate_patterns"] = [
                "inorganic nitrogen fertiliser, as N",
                "inorganic nitrogen fertiliser",
                "nitrogen fertiliser",
            ]

        hints["forbidden_candidate_patterns"] = [
            "organic",
            "organo-mineral",
            "manure",
            "compost",
            "waste",
            "recycled",
            "refrigerated",
            "transport",
            "vehicle",
            "equipment",
            "infrastructure",
            "treatment, sludge",
            "venting",
            "air separation",
        ]
        hints = merge_context_prior_into_strategy_hints(hints, context_prior)
        return "nutrient_strategy", hints

    if object_type == ObjectType.TRANSPORT_SERVICE:
        hints["require_market_dataset"] = True
        hints["target_semantic_family"] = "freight_transport_service"
        hints["required_semantic_tags"] = ["transport_service", "freight"]
        hints["forbidden_semantic_tags"] = [
            "refrigerated_logistics",
            "equipment_or_infrastructure",
            "fuel_or_energy_supply",
        ]
        hints["preferred_candidate_patterns"] = [
            "market group for transport, freight, lorry, unspecified",
            "market for transport, freight, lorry",
            "transport, freight, lorry",
        ]
        hints["forbidden_candidate_patterns"] = [
            "refrigeration machine",
            "reefer",
            "freezing",
            "cooling",
            "refrigerant",
        ]
        hints = merge_context_prior_into_strategy_hints(hints, context_prior)
        return "transport_service_strategy", hints

    if object_type in {ObjectType.UTILITY, ObjectType.ENERGY_CARRIER}:
        policy = get_carrier_family_policy(raw_flow_name, canonical)
        hints["require_market_dataset"] = bool(policy.get("require_market_dataset"))
        hints["forbidden_candidate_patterns"] = list(policy.get("hard_forbidden_patterns") or [])
        hints["preferred_candidate_patterns"] = list(policy.get("preferred_candidate_patterns") or [])
        hints["carrier_family"] = policy.get("family")
        hints["carrier_family_policy"] = dict(policy)
        hints["target_reference_product"] = canonical
        hints["target_semantic_family"] = "market_utility_supply"
        hints["required_semantic_tags"] = ["market_supply"]
        hints["forbidden_semantic_tags"] = [
            "equipment_or_infrastructure",
            "waste_treatment",
        ]
        hints = merge_context_prior_into_strategy_hints(hints, context_prior)
        return "energy_utility_strategy", hints

    if object_type == ObjectType.BIO_INPUT:
        role = infer_bio_process_role(raw_flow_name, canonical)
        hints["proxy_allowed"] = True
        hints["target_semantic_family"] = "bio_input_or_proxy"
        hints["required_semantic_tags"] = ["bio_input"]
        if role.get("preferred_candidate_patterns"):
            hints["preferred_candidate_patterns"] = list(role["preferred_candidate_patterns"])
        if role.get("role"):
            hints["bio_process_role"] = role["role"]
        hints = merge_context_prior_into_strategy_hints(hints, context_prior)
        return "bio_input_strategy", hints

    hints["target_reference_product"] = canonical
    hints["target_semantic_family"] = "generic_material_supply"
    hints["required_semantic_tags"] = ["material_supply"]
    hints["forbidden_semantic_tags"] = [
        "transport_service",
        "refrigerated_logistics",
        "waste_treatment",
        "equipment_or_infrastructure",
    ]
    hints = merge_context_prior_into_strategy_hints(hints, context_prior)
    return "generic_material_strategy", hints


def _align_route_to_contract(
    *,
    record: LCIRecord,
    norm: str,
    object_type: ObjectType,
    semantic_profile: dict,
    strategy_name: str,
    strategy_hints: dict,
) -> dict:
    record_payload = {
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
    }
    policy_payload = {
        "semantic_class": semantic_profile.get("semantic_class"),
        "strategy_name": strategy_name,
    }
    return align_strategy_hints_to_provider_contract(
        strategy_hints,
        record=record_payload,
        policy=policy_payload,
    )


def build_bw2_mapping_requests(
    structured_lci: StructuredLCI,
    *,
    project_name: str,
    database_name: str,
    use_llm_frontend: bool = True,
) -> dict:
    source = BW2CandidateSource(project_name=project_name, database_name=database_name)
    llm_frontend = BW2LLMFrontend(enabled=use_llm_frontend)

    requests: list[dict] = []

    for record in structured_lci.records:
        norm = normalize_name(record.flow_name)
        object_type = classify_object_type(
            raw_flow_name=record.flow_name,
            canonical_flow_name=norm,
            flow_type=getattr(record, "flow_type", None),
            unit=record.unit,
        )
        semantic_profile = infer_semantic_profile(record, object_type, norm)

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
        strategy_hints = _align_route_to_contract(
            record=record,
            norm=norm,
            object_type=object_type,
            semantic_profile=dict(semantic_profile),
            strategy_name=strategy_name,
            strategy_hints=dict(strategy_hints),
        )

        llm_result = llm_frontend.infer_frontend(
            record={
                "record_id": record.record_id,
                "raw_flow_name": record.flow_name,
                "canonical_flow_name": norm,
                "amount": float(record.amount),
                "unit": record.unit,
                "flow_type": getattr(record, "flow_type", None),
                "stage": record.stage,
                "object_type": object_type.value,
                "process_name": getattr(record, "process_name", None),
            },
            context_pack=dict(context_pack),
            semantic_profile=dict(semantic_profile),
            heuristic_prior=dict(context_prior),
            strategy_name=strategy_name,
            strategy_hints=dict(strategy_hints),
        )

        strategy_hints = llm_frontend.apply_frontend_to_strategy_hints(
            strategy_hints=dict(strategy_hints),
            llm_frontend_result=dict(llm_result),
        )
        strategy_hints = _align_route_to_contract(
            record=record,
            norm=norm,
            object_type=object_type,
            semantic_profile=dict(semantic_profile),
            strategy_name=strategy_name,
            strategy_hints=dict(strategy_hints),
        )

        raw_candidates = source.search_candidates(
            raw_flow_name=record.flow_name,
            canonical_flow_name=norm,
            object_type=object_type.value,
            strategy_name=strategy_name,
            strategy_hints=strategy_hints,
            top_k=15,
        )
        candidate_dicts = [c.to_dict() for c in raw_candidates]

        judge = judge_bw2_candidates(
            raw_flow_name=record.flow_name,
            object_type=object_type.value,
            strategy_name=strategy_name,
            strategy_hints=strategy_hints,
            candidates=candidate_dicts,
            record={
                "record_id": record.record_id,
                "raw_flow_name": record.flow_name,
                "canonical_flow_name": norm,
                "amount": float(record.amount),
                "unit": record.unit,
                "flow_type": getattr(record, "flow_type", None),
                "stage": record.stage,
                "object_type": object_type.value,
                "process_name": getattr(record, "process_name", None),
            },
            context_pack=dict(context_pack),
            semantic_profile=dict(semantic_profile),
        )

        selected = judge.get("selected_candidate")
        selected_decision = judge.get("selected_decision") or "unresolved"

        requests.append(
            {
                "record_id": record.record_id,
                "raw_flow_name": record.flow_name,
                "canonical_flow_name": norm,
                "amount": float(record.amount),
                "unit": record.unit,
                "flow_type": getattr(record, "flow_type", None),
                "stage": record.stage,
                "object_type": object_type.value,
                "semantic_profile": dict(semantic_profile),
                "strategy_name": strategy_name,
                "strategy_hints": dict(strategy_hints),
                "resolution_stage": "direct_mapping",
                "context_pack": dict(context_pack),
                "context_prior": dict(context_prior),
                "llm_frontend_result": dict(llm_result),
                "resolution_candidates": candidate_dicts,
                "judge_backend": judge.get("judge_backend"),
                "selection_mode": judge.get("selection_mode"),
                "judge_scored_candidates": judge.get("scored_candidates") or [],
                "judge_selected_reasons": judge.get("selected_reasons") or [],
                "rule_decision": judge.get("rule_decision"),
                "rule_score": judge.get("rule_score"),
                "rule_reasons": judge.get("rule_reasons") or [],
                "llm_reviewer_result": judge.get("llm_reviewer_result") or {},
                "reviewer_final_reasons": judge.get("reviewer_final_reasons") or [],
                "mapped_dataset": selected["candidate_name"] if selected else None,
                "mapped_candidate_id": selected["candidate_id"] if selected else None,
                "mapping_confidence": judge.get("selected_score"),
                "provider_resolution_status": selected["provider_resolution_status"] if selected else None,
                "resolution_decision": selected_decision,
                "mapping_mode": "bw2_native_search_plus_llm_frontend_plus_judge" if selected else "unresolved",
            }
        )

    return {
        "product_name": structured_lci.product_name,
        "functional_unit": structured_lci.functional_unit,
        "system_boundary": structured_lci.system_boundary,
        "request_count": len(requests),
        "requests": requests,
        "metadata": {
            "mapping_backend": "brightway_native_candidate_source",
            "judge_backend": "rule_based_candidate_judge_plus_structured_reviewer_v1",
            "frontend_backend": "llm_plus_heuristic_frontend",
            "project_name": project_name,
            "database_name": database_name,
            "use_llm_frontend": use_llm_frontend,
        },
    }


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

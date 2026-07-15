from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.input_processing.schema import LCIRecord, StructuredLCI
from src.mapping.lci_ontology_registry import ROUTE_BIOSPHERE_FLOW, classify_lci_exchange
from src.mapping.provider_family_contracts import build_provider_family_contract
from src.mapping_legacy_core.contracts import (
    ClosurePort,
    FrontendPort,
    JudgePort,
    RetrievalPort,
)


def _record_mapping_dict(record: LCIRecord) -> dict[str, Any]:
    md = record.metadata if isinstance(record.metadata, dict) else {}
    raw_row = md.get("raw_row") if isinstance(md.get("raw_row"), dict) else {}
    return {
        "record_id": record.record_id,
        "flow_name": record.flow_name,
        "raw_flow_name": record.flow_name,
        "canonical_flow_name": record.flow_name,
        "amount": record.amount,
        "unit": record.unit,
        "flow_type": record.flow_type,
        "direction": record.direction,
        "stage": record.stage,
        "process_name": record.process_name,
        "category": raw_row.get("category"),
        "raw": raw_row,
        "metadata": md,
    }


def _is_biosphere_record(record: LCIRecord) -> bool:
    record_dict = _record_mapping_dict(record)
    try:
        if classify_lci_exchange(record_dict, {}).route_type == ROUTE_BIOSPHERE_FLOW:
            return True
    except Exception:
        pass

    flow_type = str(record.flow_type or "").strip().lower()
    direction = str(record.direction or "").strip().lower()
    category = str(record_dict.get("category") or "").strip().lower()
    return (
        flow_type in {"biosphere", "elementary_flow", "elementary flow"}
        or direction in {"emission", "emissions", "resource"}
        or category.startswith(("emission_", "resource_", "land_"))
    )


def _biosphere_mapping_request(record: LCIRecord) -> dict[str, Any]:
    record_dict = _record_mapping_dict(record)
    family = classify_lci_exchange(record_dict, {})
    contract = build_provider_family_contract(record_dict, {})
    md = record.metadata if isinstance(record.metadata, dict) else {}
    return {
        "record_id": record.record_id,
        "raw_flow_name": record.flow_name,
        "canonical_flow_name": record.flow_name,
        "amount": record.amount,
        "unit": record.unit,
        "flow_type": record.flow_type,
        "direction": record.direction,
        "stage": record.stage,
        "object_type": "biosphere_emission",
        "semantic_profile": {
            "canonical_flow_name": record.flow_name,
            "semantic_class": "biosphere_emission",
            "typing_confidence": "ontology_biosphere_route",
            "secondary_family": family.secondary_family,
            "route_type": family.route_type,
        },
        "context_pack": {
            "record_id": record.record_id,
            "stage": record.stage,
            "process_name": record.process_name,
            "flow_name": record.flow_name,
            "flow_type": record.flow_type,
            "direction": record.direction,
            "unit": record.unit,
            "amount": record.amount,
        },
        "context_prior": {},
        "strategy_name": "biosphere_exchange_strategy",
        "strategy_hints": {
            "target_reference_product": record.flow_name,
            "target_semantic_family": "biosphere_flow",
            "required_semantic_tags": ["biosphere_flow"],
            "forbidden_semantic_tags": ["market_supply", "technosphere_provider"],
            "provider_family_contract": contract,
        },
        "mapping_contract": {
            "semantic_class": "biosphere_emission",
            "route_class": ROUTE_BIOSPHERE_FLOW,
            "provider_family": "biosphere_emission",
            "provider_family_contract": contract,
            "preferred_candidate_patterns": list(family.canonical_targets or family.retrieval_queries or (record.flow_name,)),
            "forbidden_candidate_patterns": list(family.forbidden_terms),
        },
        "resolution_candidates": [],
        "retrieval_metadata": {
            "retrieval_backend": "skipped_biosphere_exchange_not_technosphere_provider",
            "ontology_profile": family.to_dict(),
        },
        "geography_audit": {},
        "judge_backend": "not_run_biosphere_exchange",
        "selection_mode": "not_applicable",
        "judge_scored_candidates": [],
        "judge_selected_reasons": ["biosphere_exchange_not_technosphere_provider"],
        "rule_decision": "accept",
        "rule_score": None,
        "rule_reasons": ["biosphere_exchange_not_technosphere_provider"],
        "llm_reviewer_result": {},
        "reviewer_final_reasons": ["skipped_biosphere_exchange"],
        "closure_backend": "biosphere_exchange_mapping_plan",
        "closure_metadata": {
            "mapping_path": "biosphere_exchange_not_technosphere_provider",
            "ontology_profile": family.to_dict(),
        },
        "review_state": "biosphere_exchange_candidate",
        "review_packet": {},
        "mapping_path": "biosphere_exchange_not_technosphere_provider",
        "mapped_dataset": None,
        "mapped_candidate_id": None,
        "provider_resolution_status": None,
        "resolution_decision": "accept",
        "decision": "accept",
        "mapping_confidence": None,
        "mapping_mode": "legacy_compatible_mapping_mainline_v3_finish",
        "calculation_policy": {
            "include_in_calculation": True,
            "calculation_route": "brightway2_biosphere_exchange",
            "mapping_quality": "direct_biosphere_emission",
            "risk_level": None,
            "required_human_check": False,
            "policy_source": "legacy_orchestrator_biosphere_skip",
        },
        "metadata": md,
    }


class LegacyCompatibleMappingOrchestrator:
    def __init__(
        self,
        *,
        frontend: FrontendPort,
        retrieval: RetrievalPort,
        judge: JudgePort,
        closure: ClosurePort,
    ):
        self.frontend = frontend
        self.retrieval = retrieval
        self.judge = judge
        self.closure = closure

    def map_structured_lci(self, structured_lci: StructuredLCI) -> dict[str, Any]:
        requests: list[dict[str, Any]] = []

        for record in structured_lci.records:
            md = record.metadata if isinstance(record.metadata, dict) else {}
            calc_policy = md.get("calculation_policy") if isinstance(md.get("calculation_policy"), dict) else {}
            lci_sg = md.get("lci_sg") if isinstance(md.get("lci_sg"), dict) else {}
            include_in_mapping = calc_policy.get("include_in_mapping")
            if include_in_mapping is False or lci_sg.get("mapping_eligible") is False:
                reason = calc_policy.get("veto_reason") or lci_sg.get("mapping_exclusion_reason") or "excluded_by_lci_sg_mapping_plan"
                route = calc_policy.get("calculation_route") or lci_sg.get("mapping_route") or "lci_sg_excluded"
                requests.append(
                    {
                        "record_id": record.record_id,
                        "raw_flow_name": record.flow_name,
                        "canonical_flow_name": record.flow_name,
                        "amount": record.amount,
                        "unit": record.unit,
                        "flow_type": record.flow_type,
                        "stage": record.stage,
                        "object_type": "lci_sg_excluded_non_external_exchange",
                        "semantic_profile": {},
                        "context_pack": {},
                        "context_prior": {},
                        "strategy_name": "lci_sg_mapping_plan_skip",
                        "strategy_hints": {"lci_sg_reason": reason, "lci_sg_route": route},
                        "resolution_candidates": [],
                        "retrieval_metadata": {"retrieval_backend": "skipped_by_lci_sg_mapping_plan"},
                        "geography_audit": {},
                        "judge_backend": "not_run_lci_sg_excluded",
                        "selection_mode": "not_applicable",
                        "judge_scored_candidates": [],
                        "judge_selected_reasons": [f"lci_sg_mapping_plan_excluded:{reason}"],
                        "rule_decision": "exclude",
                        "rule_score": None,
                        "rule_reasons": [reason],
                        "llm_reviewer_result": {},
                        "reviewer_final_reasons": ["skipped_by_lci_sg_mapping_plan"],
                        "closure_backend": "lci_sg_mapping_plan",
                        "closure_metadata": {"mapping_path": f"lci_sg_mapping_plan:{reason}", "lci_sg": lci_sg},
                        "review_state": "lci_sg_internal_or_structural_excluded",
                        "review_packet": {},
                        "mapping_path": f"lci_sg_mapping_plan:{reason}",
                        "mapped_dataset": None,
                        "mapped_candidate_id": None,
                        "provider_resolution_status": None,
                        "resolution_decision": "exclude",
                        "decision": "exclude",
                        "mapping_confidence": None,
                        "mapping_mode": "legacy_compatible_mapping_mainline_v3_finish",
                        "calculation_policy": calc_policy,
                        "metadata": md,
                    }
                )
                continue

            if _is_biosphere_record(record):
                requests.append(_biosphere_mapping_request(record))
                continue

            ctx = self.frontend.build_context(record, structured_lci)
            strategy = self.frontend.infer_strategy(ctx)
            retrieval = self.retrieval.retrieve(ctx, strategy)
            judge = self.judge.judge(ctx, strategy, retrieval)
            closure = self.closure.close(ctx, strategy, retrieval, judge)

            final_candidate = closure.final_candidate
            review_packet = dict((closure.closure_metadata or {}).get("review_packet") or {})
            retrieval_metadata = dict(retrieval.retrieval_metadata or {})
            geography_audit = dict(retrieval_metadata.get("geography_audit") or {})

            requests.append(
                {
                    "record_id": ctx.record_id,
                    "raw_flow_name": ctx.raw_flow_name,
                    "canonical_flow_name": ctx.canonical_flow_name,
                    "amount": ctx.amount,
                    "unit": ctx.unit,
                    "flow_type": ctx.flow_type,
                    "direction": getattr(record, "direction", None),
                    "stage": ctx.stage,
                    "object_type": ctx.object_type,
                    "semantic_profile": dict(ctx.semantic_profile),
                    "context_pack": dict(ctx.context_pack),
                    "context_prior": dict(ctx.context_prior),
                    "strategy_name": strategy.strategy_name,
                    "strategy_hints": dict(strategy.strategy_hints),
                    "resolution_candidates": [c.to_dict() for c in retrieval.candidates],
                    "retrieval_metadata": retrieval_metadata,
                    "geography_audit": geography_audit,
                    "requested_location": geography_audit.get("requested_location"),
                    "selected_location": geography_audit.get("selected_location"),
                    "location_match_type": geography_audit.get("location_match_type"),
                    "geography_resolution": geography_audit.get("geography_resolution"),
                    "location_fallback_order": geography_audit.get("location_fallback_order"),
                    "candidate_locations_seen": geography_audit.get("candidate_locations_seen"),
                    "geography_warning": geography_audit.get("geography_warning"),
                    "judge_backend": judge.judge_backend,
                    "selection_mode": judge.selection_mode,
                    "judge_scored_candidates": list(judge.scored_candidates),
                    "judge_selected_reasons": list(judge.selected_reasons),
                    "rule_decision": judge.rule_decision,
                    "rule_score": judge.rule_score,
                    "rule_reasons": list(judge.rule_reasons or []),
                    "llm_reviewer_result": dict(judge.llm_reviewer_result or {}),
                    "reviewer_final_reasons": list(judge.reviewer_final_reasons or []),
                    "closure_backend": closure.closure_backend,
                    "closure_metadata": dict(closure.closure_metadata),
                    "review_state": closure.review_state,
                    "review_packet": review_packet,
                    "mapping_path": (closure.closure_metadata or {}).get("mapping_path"),
                    "mapped_dataset": final_candidate.candidate_name if final_candidate else None,
                    "mapped_candidate_id": final_candidate.candidate_id if final_candidate else None,
                    "provider_resolution_status": final_candidate.provider_resolution_status if final_candidate else None,
                    "resolution_decision": closure.final_decision,
                    "mapping_confidence": judge.selected_score,
                    "mapping_mode": "legacy_compatible_mapping_mainline_v3_finish",
                }
            )

        return {
            "product_name": structured_lci.product_name,
            "functional_unit": structured_lci.functional_unit,
            "system_boundary": structured_lci.system_boundary,
            "request_count": len(requests),
            "requests": requests,
            "metadata": {
                "mapping_backend": "legacy_compatible_mapping_mainline_v3_finish",
                "chain": ["frontend", "retrieval", "judge", "closure", "writeback"],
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

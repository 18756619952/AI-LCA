from __future__ import annotations

from typing import Any

from .record_role_classifier import classify_record_role
from .schema import LifecycleState
from .utils import as_dict, as_list, canonical_unit, flow_name, metadata, normalize_text


def _provider_candidates(record: dict[str, Any]) -> list[dict[str, Any]]:
    md = metadata(record)
    candidates = []
    for source in (
        record.get("provider"),
        md.get("provider"),
        record.get("selected_candidate"),
        md.get("selected_candidate"),
        record.get("candidate_metadata"),
        md.get("candidate_metadata"),
        record.get("mapped_dataset"),
        md.get("mapped_dataset"),
    ):
        d = as_dict(source)
        if d:
            candidates.append(d)
    # resolution candidates are not necessarily selected, but useful for diagnostics only.
    return candidates


def _has_resolved_database_provider(record: dict[str, Any]) -> bool:
    md = metadata(record)
    for key in ("mapped_candidate_id", "candidate_id", "provider_id", "activity_id", "activity_code"):
        if str(record.get(key) or md.get(key) or "").strip():
            return True
    mapped = as_dict(record.get("mapped_dataset") or md.get("mapped_dataset"))
    for key in ("id", "code", "activity_id", "activity_code", "database_code"):
        if str(mapped.get(key) or "").strip():
            return True
    selected = as_dict(record.get("selected_candidate") or md.get("selected_candidate"))
    for key in ("id", "candidate_id", "provider_id", "activity_id", "activity_code", "code"):
        if str(selected.get(key) or "").strip():
            return True
    # Name-only provider is not enough for BW2 exchange, but can indicate partial resolution.
    return False


def _has_partial_provider(record: dict[str, Any]) -> bool:
    md = metadata(record)
    fields = [
        "provider_name", "provider_location", "reference_product_name", "reference_unit",
        "mapped_dataset", "selected_candidate", "candidate_metadata", "mapped_candidate_id",
    ]
    return any(record.get(k) or md.get(k) for k in fields)


def _has_external_factor(record: dict[str, Any]) -> bool:
    md = metadata(record)
    factor = as_dict(record.get("external_factor") or md.get("external_factor") or md.get("imputed_factor"))
    return bool(factor.get("factor_value") or factor.get("value"))


def _is_proxy(record: dict[str, Any]) -> bool:
    md = metadata(record)
    text = " ".join(
        normalize_text(x)
        for x in [
            record.get("review_state"), md.get("review_state"),
            record.get("mapping_quality"), md.get("mapping_quality"),
            record.get("mapping_path"), md.get("mapping_path"),
            record.get("calculation_path"), md.get("calculation_path"),
        ]
    )
    return "proxy" in text or "imputed" in text or "generic" in text or "substitute" in text


def _existing_risk(record: dict[str, Any]) -> str:
    md = metadata(record)
    risk = normalize_text(record.get("risk_level") or md.get("risk_level"))
    aliases = {
        "": "",
        "none": "none",
        "low": "low",
        "medium": "medium",
        "med": "medium",
        "high": "high",
        "very high": "very_high",
        "very_high": "very_high",
        "critical": "critical",
    }
    return aliases.get(risk, "")


def _biosphere_is_resolved(record: dict[str, Any]) -> bool:
    md = metadata(record)
    # Do not require mapped_candidate_id; biosphere flows have separate IDs/keys.
    for key in ("biosphere_flow_id", "biosphere_flow_code", "biosphere_flow_key", "elementary_flow_id"):
        if str(record.get(key) or md.get(key) or "").strip():
            return True
    state = normalize_text(record.get("review_state") or md.get("review_state"))
    path = normalize_text(record.get("mapping_path") or md.get("mapping_path"))
    if "biosphere_exchange_candidate" in state or "biosphere_path" in path or "biosphere_candidate" in state:
        # Candidate is not necessarily fully resolved, so count as partial only.
        return False
    return False


def resolve_calculation_path(
    record: dict[str, Any],
    *,
    product_name: str | None = None,
) -> LifecycleState:
    role, role_reason = classify_record_role(record, product_name=product_name)
    md = metadata(record)
    decision = normalize_text(record.get("resolution_decision") or record.get("decision") or md.get("resolution_decision") or md.get("decision"))
    review_state = normalize_text(record.get("review_state") or md.get("review_state"))

    if role in {"product_output", "coproduct_output", "normalization_intermediate", "foreground_connector", "informational_record"}:
        return LifecycleState(
            record_role=role,
            requires_provider=False,
            requires_calculation=False,
            calculation_path="structural_excluded",
            risk_level="none",
            bw2_action="exclude_structural",
            affects_inventory_completeness=False,
            needs_attention=False,
            attention_level="none",
            status_reason=role_reason,
            evidence_required=False,
            can_enter_bw2=False,
            can_enter_hybrid_calculation=False,
            can_be_final_lca_component=True,
        )

    if role == "biosphere_emission":
        if _biosphere_is_resolved(record):
            risk = _existing_risk(record) or "low"
            return LifecycleState(
                record_role=role,
                requires_provider=False,
                requires_calculation=True,
                calculation_path="biosphere_flow_mapping",
                risk_level=risk,
                bw2_action="include_biosphere_exchange",
                affects_inventory_completeness=True,
                needs_attention=risk in {"high", "very_high", "critical"},
                attention_level="hard" if risk in {"high", "very_high", "critical"} else "none",
                status_reason="biosphere_flow_resolved",
                evidence_required=False,
                can_enter_bw2=True,
                can_enter_hybrid_calculation=True,
                can_be_final_lca_component=risk not in {"critical"},
            )
        if _has_external_factor(record):
            return LifecycleState(
                record_role=role,
                requires_provider=False,
                requires_calculation=True,
                calculation_path="literature_imputed_factor",
                risk_level=_existing_risk(record) or "very_high",
                bw2_action="include_external_factor_contribution",
                affects_inventory_completeness=True,
                needs_attention=True,
                attention_level="hard",
                status_reason="biosphere_unresolved_but_external_factor_available",
                evidence_required=True,
                can_enter_bw2=False,
                can_enter_hybrid_calculation=True,
                can_be_final_lca_component=False,
            )
        return LifecycleState(
            record_role=role,
            requires_provider=False,
            requires_calculation=True,
            calculation_path="unresolved_required_inventory",
            risk_level="critical",
            bw2_action="block_final_lca_generate_biosphere_resolution_task",
            affects_inventory_completeness=True,
            needs_attention=True,
            attention_level="hard",
            status_reason="biosphere_mapping_unresolved",
            evidence_required=True,
            can_enter_bw2=False,
            can_enter_hybrid_calculation=False,
            can_be_final_lca_component=False,
        )

    # Required technosphere-like item.
    if _has_resolved_database_provider(record):
        proxy = _is_proxy(record)
        existing = _existing_risk(record)
        if proxy:
            risk = existing or "medium"
            path = "proxy_database_mapping"
        else:
            risk = existing or "low"
            path = "direct_database_mapping"
        return LifecycleState(
            record_role=role,
            requires_provider=True,
            requires_calculation=True,
            calculation_path=path,
            risk_level=risk,
            bw2_action="include_technosphere_exchange",
            affects_inventory_completeness=True,
            needs_attention=risk in {"high", "very_high", "critical"} or path == "proxy_database_mapping",
            attention_level="soft" if risk in {"medium", "high"} or path == "proxy_database_mapping" else ("hard" if risk in {"very_high", "critical"} else "none"),
            status_reason="database_provider_resolved",
            evidence_required=False,
            can_enter_bw2=True,
            can_enter_hybrid_calculation=True,
            can_be_final_lca_component=risk not in {"very_high", "critical"},
        )

    if _has_external_factor(record):
        return LifecycleState(
            record_role=role,
            requires_provider=True,
            requires_calculation=True,
            calculation_path="literature_imputed_factor",
            risk_level=_existing_risk(record) or "very_high",
            bw2_action="include_external_factor_contribution",
            affects_inventory_completeness=True,
            needs_attention=True,
            attention_level="hard",
            status_reason="database_provider_unresolved_external_factor_available",
            evidence_required=True,
            can_enter_bw2=False,
            can_enter_hybrid_calculation=True,
            can_be_final_lca_component=False,
        )

    if decision in {"reject", "rejected"}:
        reason = "selected_candidate_rejected_record_requires_alternative_path"
    elif decision in {"escalate", "manual_review", "needs_review"} or "manual_review" in review_state:
        reason = "record_escalated_requires_proxy_or_imputation"
    elif _has_partial_provider(record):
        reason = "partial_provider_schema_not_bw2_computable"
    else:
        reason = "no_resolved_provider_no_external_factor"

    return LifecycleState(
        record_role=role,
        requires_provider=True,
        requires_calculation=True,
        calculation_path="unresolved_required_inventory",
        risk_level="critical",
        bw2_action="block_final_lca_generate_proxy_or_imputation_task",
        affects_inventory_completeness=True,
        needs_attention=True,
        attention_level="hard",
        status_reason=reason,
        evidence_required=True,
        can_enter_bw2=False,
        can_enter_hybrid_calculation=False,
        can_be_final_lca_component=False,
    )

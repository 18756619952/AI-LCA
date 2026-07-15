from __future__ import annotations

import json
import os
from typing import Any

from src.llm.openai_compatible_client import call_openai_compatible_chat
from src.mapping.lci_ontology_registry import (
    ROUTE_BIOSPHERE_FLOW,
    ROUTE_SOURCE_CREDIT,
    ROUTE_STRUCTURAL_OUTPUT,
    ROUTE_WASTE_TREATMENT_SERVICE,
    classify_lci_exchange,
)

from .schema import (
    ROLE_BIOSPHERE_EMISSION,
    ROLE_EXTERNAL_FACTOR,
    ROLE_FUEL_SUPPLY_ONLY,
    ROLE_FUEL_SUPPLY_PLUS_COMBUSTION,
    ROLE_INTERNAL_CONNECTOR,
    ROLE_SOURCE_CREDIT,
    ROLE_TECHNOSPHERE_PROVIDER,
    ROLE_UNRESOLVED_DATA_GAP,
    ROLE_ZERO_BURDEN_INPUT,
    RowRoleInterpretation,
    VALID_ROW_ROLES,
)
from .utils import norm, unit_dimension


def interpret_rows(
    *,
    rows: list[Any],
    case_context: dict[str, Any],
    source_profile: dict[str, Any],
    use_llm: bool,
    enable_search: bool = False,
) -> list[RowRoleInterpretation]:
    deterministic = [_deterministic_interpretation(row, source_profile) for row in rows]
    if not use_llm:
        return deterministic
    review_rows = rows if _llm_role_review_all_rows_enabled() else _rows_requiring_llm_review(rows, deterministic)
    if not review_rows:
        return deterministic
    llm_payload = _llm_interpret_rows_batched(
        rows=review_rows,
        case_context=case_context,
        source_profile=source_profile,
        enable_search=enable_search,
    )
    if not llm_payload:
        return deterministic
    llm_by_id = {
        str(item.get("record_id") or ""): item
        for item in (llm_payload.get("rows") or [])
        if isinstance(item, dict)
    }
    out: list[RowRoleInterpretation] = []
    row_by_id = {
        str((row.to_dict() if hasattr(row, "to_dict") else dict(row)).get("record_id") or ""): row
        for row in rows
    }
    for base in deterministic:
        item = llm_by_id.get(base.record_id)
        if not item:
            out.append(base)
            continue
        role = str(item.get("chosen_role") or item.get("role") or base.chosen_role)
        if role not in VALID_ROW_ROLES:
            role = base.chosen_role
        confidence = str(item.get("confidence") or base.confidence)
        rationale = str(item.get("rationale") or item.get("selection_rationale") or base.rationale)
        alternatives = item.get("alternatives") if isinstance(item.get("alternatives"), list) else base.alternatives
        evidence = item.get("evidence") if isinstance(item.get("evidence"), list) else base.evidence
        uncertainty = item.get("uncertainty") if isinstance(item.get("uncertainty"), list) else base.uncertainty
        row_obj = row_by_id.get(base.record_id)
        row_record = row_obj.to_dict() if hasattr(row_obj, "to_dict") else dict(row_obj or {})
        proposed_role = role
        role, confidence, rationale, uncertainty = _reconcile_llm_role(
            row_record,
            base=base,
            proposed_role=role,
            proposed_confidence=confidence,
            proposed_rationale=rationale,
            proposed_uncertainty=[str(x) for x in uncertainty],
        )
        hard_reconciled = any(
            str(x).startswith(f"hard_role_reconciliation:{proposed_role}_overridden_by_")
            for x in uncertainty
        )
        out.append(
            RowRoleInterpretation(
                record_id=base.record_id,
                chosen_role=role,
                rationale=rationale,
                confidence=confidence,
                alternatives=alternatives,
                evidence=evidence,
                llm_used=not hard_reconciled,
                source="deterministic_interpreter" if hard_reconciled else "llm_row_role_interpretation",
                uncertainty=[str(x) for x in uncertainty],
            )
        )
    return out


def _llm_interpret_rows_batched(
    *,
    rows: list[Any],
    case_context: dict[str, Any],
    source_profile: dict[str, Any],
    enable_search: bool,
) -> dict[str, Any] | None:
    try:
        batch_size = int(os.environ.get("BASELINE_LLM_ROW_ROLE_BATCH_SIZE", "8"))
    except Exception:
        batch_size = 8
    batch_size = max(1, batch_size)

    records: list[dict[str, Any]] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        payload = _safe_llm_interpret_rows(
            rows=batch,
            case_context=case_context,
            source_profile=source_profile,
            enable_search=enable_search,
        )
        batch_rows = payload.get("rows") if isinstance(payload, dict) else None
        if isinstance(batch_rows, list):
            records.extend([x for x in batch_rows if isinstance(x, dict)])
            continue

        # Retry as single rows. This keeps a malformed large response from
        # erasing LLM review for the whole inventory while preserving
        # deterministic fallback for rows whose individual call still fails.
        for row in batch:
            retry_payload = _safe_llm_interpret_rows(
                rows=[row],
                case_context=case_context,
                source_profile=source_profile,
                enable_search=False,
            )
            retry_rows = retry_payload.get("rows") if isinstance(retry_payload, dict) else None
            if isinstance(retry_rows, list):
                records.extend([x for x in retry_rows if isinstance(x, dict)])

    return {"rows": records} if records else None


def _safe_llm_interpret_rows(
    *,
    rows: list[Any],
    case_context: dict[str, Any],
    source_profile: dict[str, Any],
    enable_search: bool,
) -> dict[str, Any] | None:
    try:
        return _llm_interpret_rows(
            rows=rows,
            case_context=case_context,
            source_profile=source_profile,
            enable_search=enable_search,
        )
    except Exception:
        return None


def _llm_role_review_enabled() -> bool:
    """Return whether baseline row-role LLM review is explicitly enabled.

    LLM use in baseline remains available for concrete repair/expansion tasks,
    but row-role interpretation itself must not be a hidden blocking dependency
    of the generic LCI-first compiler.
    """
    value = os.environ.get("BASELINE_ENABLE_LLM_ROLE_REVIEW", "")
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _llm_role_review_all_rows_enabled() -> bool:
    value = os.environ.get("BASELINE_LLM_ROLE_REVIEW_ALL_ROWS", "1")
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _rows_requiring_llm_review(rows: list[Any], deterministic: list[RowRoleInterpretation]) -> list[Any]:
    """Select only genuinely ambiguous rows for LLM role review.

    The baseline engine must be able to run on arbitrary LCIs without making a
    whole-table LLM call a blocking prerequisite. Deterministic ontology output
    is used as the executable default; LLM review is reserved for low-confidence
    or underspecified rows where semantic judgment can change the contract.
    """
    try:
        limit = int(os.environ.get("BASELINE_LLM_ROLE_REVIEW_MAX_ROWS", "8"))
    except Exception:
        limit = 8
    if limit <= 0:
        return []

    by_id = {
        str((row.to_dict() if hasattr(row, "to_dict") else dict(row)).get("record_id") or ""): row
        for row in rows
    }
    selected: list[Any] = []
    for base in deterministic:
        row = by_id.get(base.record_id)
        rec = row.to_dict() if hasattr(row, "to_dict") else dict(row or {})
        if _needs_llm_role_review(rec, base):
            selected.append(row)
        if len(selected) >= limit:
            break
    return selected


def _needs_llm_role_review(record: dict[str, Any], base: RowRoleInterpretation) -> bool:
    if base.confidence == "high":
        return False
    if base.chosen_role == ROLE_UNRESOLVED_DATA_GAP:
        return True

    text = " ".join(
        norm(record.get(k))
        for k in ("flow_name", "flow_type", "category", "direction", "stage", "notes", "unit")
    )
    if not norm(record.get("flow_name")) or unit_dimension(record.get("unit")) == "unknown":
        return True
    ambiguity_markers = (
        "unknown",
        "unspecified",
        "not specified",
        "n.e.c",
        "nec",
        "miscellaneous",
        "other ",
        "aggregate",
        "total ",
        "combined",
        "chemicals",
        "materials",
        "auxiliaries",
        "inputs",
        "waste",
    )
    return any(marker in text for marker in ambiguity_markers)


def _reconcile_llm_role(
    record: dict[str, Any],
    *,
    base: RowRoleInterpretation,
    proposed_role: str,
    proposed_confidence: str,
    proposed_rationale: str,
    proposed_uncertainty: list[str],
) -> tuple[str, str, str, list[str]]:
    """Apply non-negotiable LCA row-role constraints after LLM interpretation.

    The LLM is useful for ambiguous rows, but product/output structure,
    elementary flows, explicit source rules, and zero-burden/source-credit
    boundary markers must remain executable contracts rather than suggestions.
    """
    forced_role = _hard_forced_role(record, base)
    if forced_role and forced_role != proposed_role:
        reason = f"hard_role_reconciliation:{proposed_role}_overridden_by_{forced_role}"
        uncertainty = [*proposed_uncertainty, reason]
        rationale = (
            f"{base.rationale} LLM proposed {proposed_role}, but source/boundary "
            f"hard validation requires {forced_role}."
        )
        return forced_role, base.confidence, rationale, uncertainty
    return proposed_role, proposed_confidence, proposed_rationale, proposed_uncertainty


def _hard_forced_role(record: dict[str, Any], base: RowRoleInterpretation) -> str:
    text = " ".join(
        norm(record.get(k))
        for k in ("flow_name", "flow_type", "category", "direction", "stage", "notes", "unit")
    )
    direction = norm(record.get("direction"))
    flow_type = norm(record.get("flow_type"))
    category = norm(record.get("category"))

    if base.chosen_role in {
        ROLE_ZERO_BURDEN_INPUT,
        ROLE_EXTERNAL_FACTOR,
    } and base.confidence == "high":
        return base.chosen_role

    if _looks_like_waste_treatment_service_output(record, text=text):
        return ROLE_TECHNOSPHERE_PROVIDER

    if (
        base.chosen_role == ROLE_INTERNAL_CONNECTOR
        and base.confidence == "high"
        and _has_explicit_internal_connector_evidence(
            record,
            text=text,
            direction=direction,
            flow_type=flow_type,
            category=category,
        )
    ):
        return base.chosen_role

    if _looks_like_product_or_coproduct_output(direction=direction, flow_type=flow_type, category=category):
        return ROLE_INTERNAL_CONNECTOR

    if _looks_like_recycled_material_output(record):
        return ROLE_INTERNAL_CONNECTOR

    if _has_explicit_internal_connector_evidence(
        record,
        text=text,
        direction=direction,
        flow_type=flow_type,
        category=category,
    ):
        return ROLE_INTERNAL_CONNECTOR

    if _looks_like_thermal_balance_connector(record, text=text, unit_dim=unit_dimension(record.get("unit"))):
        return ROLE_INTERNAL_CONNECTOR

    if base.chosen_role == ROLE_BIOSPHERE_EMISSION and base.confidence == "high":
        return ROLE_BIOSPHERE_EMISSION

    if (
        flow_type in {"biosphere", "elementary_flow", "elementary flow"}
        or direction in {"emission", "emissions", "resource"}
        or category.startswith(("emission", "resource", "land"))
        or (
            any(x in text for x in ["carbon dioxide", "co2", "methane", "nitrous oxide", "n2o", "to air", "to water", "to soil"])
            and "feedstock" not in text
        )
    ):
        return ROLE_BIOSPHERE_EMISSION

    if base.chosen_role == ROLE_SOURCE_CREDIT and any(x in text for x in ["credit", "avoided", "sold for recycling", "sold for reuse"]):
        return ROLE_SOURCE_CREDIT

    if (
        base.chosen_role == ROLE_TECHNOSPHERE_PROVIDER
        and "electricity" in text
        and not any(x in text for x in ["combustion", "burned", "burnt", "fuel combustion"])
    ):
        return ROLE_TECHNOSPHERE_PROVIDER

    if (
        base.chosen_role == ROLE_TECHNOSPHERE_PROVIDER
        and (
            category == "industrial_gas_input"
            or flow_type == "industrial_gas_input"
            or any(x in text for x in ["nitrogen", "oxygen", "argon", "compressed air", "industrial gas"])
        )
    ):
        return ROLE_TECHNOSPHERE_PROVIDER

    if (
        base.chosen_role == ROLE_TECHNOSPHERE_PROVIDER
        and (
            "wastewater" in text
            or "waste water" in text
            or "sewage" in text
            or "solid waste" in text
            or "refractory waste" in text
            or flow_type == "waste_output"
            or category in {"wastewater", "solid_waste", "waste"}
        )
    ):
        return ROLE_TECHNOSPHERE_PROVIDER

    return ""


def _has_explicit_internal_connector_evidence(
    record: dict[str, Any],
    *,
    text: str,
    direction: str,
    flow_type: str,
    category: str,
) -> bool:
    if _looks_like_product_or_coproduct_output(direction=direction, flow_type=flow_type, category=category):
        return True
    identity_text = " ".join(norm(record.get(k)) for k in ("flow_name", "flow_type", "category", "direction"))
    if any(x in identity_text for x in ["internal connector", "internal intermediate", "foreground connector"]):
        return True
    if _looks_like_raw_meal_kiln_connector(record, text=text):
        return True
    notes = norm(record.get("notes"))
    if any(
        marker in notes
        for marker in (
            "do not map this row",
            "this row is an internal connector",
            "this flow is an internal connector",
            "row represents an internal connector",
            "this row is an internal intermediate",
            "this flow is an internal intermediate",
            "row represents an internal intermediate",
        )
    ):
        return True
    if _looks_like_thermal_balance_connector(record, text=text, unit_dim=unit_dimension(record.get("unit"))):
        return True
    return False


def _looks_like_raw_meal_kiln_connector(record: dict[str, Any], *, text: str) -> bool:
    flow_name = norm(record.get("flow_name"))
    if "raw meal" not in flow_name:
        return False
    if not any(marker in flow_name for marker in ("raw meal to kiln", "kiln feed", "kiln input", "to kiln")):
        return False
    material_identity_terms = (
        "limestone",
        "clay",
        "shale",
        "marl",
        "sand",
        "silica",
        "iron ore",
        "iron correction",
        "bauxite",
        "gypsum",
        "laterite",
    )
    if any(term in flow_name for term in material_identity_terms):
        return False
    context = " ".join(
        norm(record.get(k))
        for k in ("flow_type", "category", "direction", "stage", "notes")
    )
    return any(
        marker in " ".join([flow_name, context, text])
        for marker in (
            "raw meal to kiln",
            "kiln feed",
            "kiln input",
            "foreground_internal_connector",
            "foreground internal connector",
            "internal connector",
            "internal intermediate",
        )
    )


def _deterministic_interpretation(row: Any, source_profile: dict[str, Any]) -> RowRoleInterpretation:
    record = row.to_dict() if hasattr(row, "to_dict") else dict(row)
    rid = str(record.get("record_id") or "")
    row_identity_text = " ".join(
        norm(x)
        for x in [
            record.get("flow_name"),
            record.get("flow_type"),
            record.get("category"),
            record.get("direction"),
            record.get("unit"),
        ]
    )
    text = " ".join([row_identity_text, norm(record.get("notes"))])
    amount = float(record.get("amount") or 0)
    direction = norm(record.get("direction"))
    flow_type = norm(record.get("flow_type"))
    category = norm(record.get("category"))
    unit_dim = unit_dimension(record.get("unit"))

    md = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    if md.get("source_component_recipe_replaced_by_generated_rows"):
        return _interp(row, ROLE_INTERNAL_CONNECTOR, "Row is represented by source-alignment component recipe rows.", "high")
    source_role = _source_row_role_rule(record, source_profile)
    if source_role is not None:
        role, rationale = source_role
        return _interp(row, role, rationale, "high")
    if _is_external_factor_row(record):
        return _interp(row, ROLE_EXTERNAL_FACTOR, "Row is an explicit source-alignment external factor contribution.", "high")
    if _matches_source_rules(record, source_profile, "zero_burden_rules"):
        return _interp(row, ROLE_ZERO_BURDEN_INPUT, "Matched a source-alignment zero-burden/cut-off rule.", "high")
    if _matches_cutoff_recycled_feedstock_policy(record, source_profile):
        return _interp(row, ROLE_ZERO_BURDEN_INPUT, "Source allocation policy treats recovered/recycled feedstock as a cut-off zero-burden input.", "high")
    if _matches_cutoff_waste_derived_fuel_policy(record, source_profile):
        return _interp(row, ROLE_ZERO_BURDEN_INPUT, "Source allocation policy treats waste-derived fuel supply as a cut-off zero-burden input.", "high")
    if _matches_source_rules(record, source_profile, "external_factor_rules"):
        return _interp(row, ROLE_EXTERNAL_FACTOR, "Matched a source-alignment external-factor rule.", "high")
    if _matches_source_rules(record, source_profile, "credit_rules") or amount < 0 or _explicit_credit_identity(row_identity_text):
        return _interp(row, ROLE_SOURCE_CREDIT, "Row is negative, explicitly credit-like, or matched a source-alignment avoided-burden rule.", "medium")
    if _looks_like_waste_treatment_service_output(record, text=text):
        return _interp(row, ROLE_TECHNOSPHERE_PROVIDER, "Row describes a waste or wastewater treatment service requiring a background treatment provider.", "high")
    if _looks_like_product_or_coproduct_output(direction=direction, flow_type=flow_type, category=category):
        return _interp(row, ROLE_INTERNAL_CONNECTOR, "Product/output rows define foreground structure rather than external background demand.", "high")
    if _looks_like_recycled_material_output(record):
        return _interp(row, ROLE_INTERNAL_CONNECTOR, "Recovered/recycled material output rows are foreground boundary outputs, not external provider demands.", "high")
    if _looks_like_infrastructure_descriptor(record, unit_dim=unit_dim):
        return _interp(row, ROLE_INTERNAL_CONNECTOR, "Row describes infrastructure capacity or a structural descriptor without a materialized amount per functional unit.", "high")
    if _looks_like_internal_recycled_intermediate(record):
        return _interp(row, ROLE_INTERNAL_CONNECTOR, "Row describes a foreground internal/recycled intermediate rather than an external background demand.", "high")
    identity_boundary_text = " ".join(norm(record.get(k)) for k in ("flow_name", "flow_type", "category", "direction"))
    notes = norm(record.get("notes"))
    note_level_connector = any(
        x in notes
        for x in [
            "do not map this row",
            "this row is an internal connector",
            "this flow is an internal connector",
            "row represents an internal connector",
        ]
    )
    if (
        any(x in identity_boundary_text for x in ["internal connector", "internal intermediate", "raw meal to kiln", "foreground connector"])
        or note_level_connector
    ):
        return _interp(row, ROLE_INTERNAL_CONNECTOR, "Notes or category indicate a foreground/internal connector.", "high")

    if _is_explicit_elementary_flow(record, text=text, direction=direction, flow_type=flow_type, category=category):
        return _interp(row, ROLE_BIOSPHERE_EMISSION, "Direction/category/name indicates a direct elementary flow.", "high")

    try:
        fam = classify_lci_exchange(record, {})
        if fam.route_type == ROUTE_BIOSPHERE_FLOW:
            return _interp(row, ROLE_BIOSPHERE_EMISSION, "Ontology classifies the row as a biosphere elementary flow.", "high")
        if fam.route_type == ROUTE_SOURCE_CREDIT:
            return _interp(row, ROLE_SOURCE_CREDIT, "Ontology classifies the row as source credit.", "medium")
        if fam.route_type == ROUTE_STRUCTURAL_OUTPUT:
            return _interp(row, ROLE_INTERNAL_CONNECTOR, "Ontology classifies the row as structural foreground/output relation.", "medium")
        if fam.route_type == ROUTE_WASTE_TREATMENT_SERVICE:
            return _interp(row, ROLE_TECHNOSPHERE_PROVIDER, "Ontology classifies the row as a waste or wastewater treatment service.", "high")
    except Exception:
        pass

    if _is_explicit_elementary_flow(record, text=text, direction=direction, flow_type=flow_type, category=category):
        return _interp(row, ROLE_BIOSPHERE_EMISSION, "Direction/category/name indicates a direct elementary flow.", "medium")

    if unit_dim == "transport_service" or ("transport" in text and any(x in text for x in ["pipeline", "freight", "truck", "lorry", "rail", "ship", "barge"])):
        return _interp(row, ROLE_TECHNOSPHERE_PROVIDER, "Row describes a freight/transport service and should be mapped as transport, not as the transported commodity.", "high")

    if _looks_like_thermal_balance_connector(record, text=text, unit_dim=unit_dim):
        return _interp(row, ROLE_INTERNAL_CONNECTOR, "Thermal energy balance rows are foreground connectors when fuel inputs and direct emissions are listed separately.", "high")

    if _looks_like_external_fuel_supply(record, text=text, unit_dim=unit_dim):
        if any(x in text for x in ["combustion", "burned", "burnt", "thermal energy", "process heat"]):
            return _interp(row, ROLE_FUEL_SUPPLY_PLUS_COMBUSTION, "Fuel/thermal row may require supply plus combustion treatment.", "medium")
        return _interp(row, ROLE_FUEL_SUPPLY_ONLY, "Fuel row interpreted as upstream fuel supply unless combustion emissions are explicit.", "medium")

    if unit_dim == "unknown" and not record.get("flow_name"):
        return _interp(row, ROLE_UNRESOLVED_DATA_GAP, "Row lacks enough flow name/unit information for safe calculation.", "low")

    return _interp(row, ROLE_TECHNOSPHERE_PROVIDER, "Ordinary external technosphere input requiring database provider mapping.", "medium")


def _is_external_factor_row(record: dict[str, Any]) -> bool:
    flow_type = norm(record.get("flow_type"))
    category = norm(record.get("category"))
    md = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    if flow_type == "external_factor" or category == "source_alignment_external_factor":
        return True
    if isinstance(md.get("external_factor"), dict):
        return True
    raw = record.get("raw") if isinstance(record.get("raw"), dict) else {}
    return bool(raw.get("source_external_factor_rule_id") or raw.get("generated_from_record_id")) and flow_type == "external_factor"


def _looks_like_infrastructure_descriptor(record: dict[str, Any], *, unit_dim: str) -> bool:
    text = " ".join(norm(record.get(k)) for k in ("flow_name", "flow_type", "category", "unit", "notes"))
    if any(x in text for x in ("infrastructure_descriptor", "infrastructure input", "infrastructure_input")):
        return True
    if any(x in text for x in ("capacity", "kva", "kg/h", "m3 capacity", "descriptor")) and any(
        x in text for x in ("tank", "boiler", "transformer", "generator", "furnace", "facility", "equipment")
    ):
        return True
    return unit_dim == "unknown" and any(x in text for x in ("capacity", "descriptor"))


def _looks_like_product_or_coproduct_output(*, direction: str, flow_type: str, category: str) -> bool:
    output_tokens = {"output", "product", "reference product"}
    product_tokens = {"product", "co-product", "coproduct", "co_product", "byproduct", "by-product", "by_product"}
    return (
        direction in output_tokens
        or flow_type in product_tokens
        or category in {"product", *product_tokens}
        or flow_type in {"product_output", "co_product_output", "coproduct_output", "byproduct_output"}
        or category in {"product_output", "co_product_output", "coproduct_output", "byproduct_output"}
    )


def _looks_like_waste_treatment_service_output(record: dict[str, Any], *, text: str | None = None) -> bool:
    identity_text = text or " ".join(
        norm(record.get(k))
        for k in ("flow_name", "flow_type", "category", "direction", "stage", "notes", "unit")
    )
    try:
        amount = float(record.get("amount") or 0)
    except Exception:
        amount = 0.0
    flow_type = norm(record.get("flow_type"))
    category = norm(record.get("category"))
    direction = norm(record.get("direction"))
    if _looks_like_product_or_coproduct_output(direction=direction, flow_type=flow_type, category=category):
        return False
    if amount < 0:
        return False
    if "waste heat" in identity_text:
        return False
    if any(
        marker in identity_text
        for marker in (
            "credit",
            "avoided",
            "sold for recycling",
            "sold for reuse",
            "recycled material output",
            "recovered material output",
        )
    ):
        return False
    if flow_type in {"waste_output", "solid_waste_output", "liquid_waste_output"}:
        return True
    if category in {"wastewater", "solid_waste", "solid_waste_output", "liquid_waste_output", "waste"}:
        return True
    return any(
        marker in identity_text
        for marker in (
            "wastewater",
            "waste water",
            "sewage",
            "effluent",
            "solid waste",
            "refractory waste",
            "landfill",
            "waste disposal",
            "waste treatment",
            "sludge",
            "coal ash",
            "bottom ash",
            "fly ash",
            "slag",
            "residue",
        )
    )


def _looks_like_internal_recycled_intermediate(record: dict[str, Any]) -> bool:
    identity_text = " ".join(norm(record.get(k)) for k in ("flow_name", "flow_type", "category", "direction"))
    if any(
        x in identity_text
        for x in (
            "internal_intermediate",
            "internal intermediate",
            "internal_fuel_recycled",
            "internal fuel recycled",
            "foreground_internal_connector",
        )
    ):
        return True
    notes = norm(record.get("notes"))
    # Source tables often use notes like "internal intermediate products excluded"
    # on every external input row. That phrase describes the table boundary, not
    # the role of the current row, so only direct row-level internal markers count.
    return bool(
        any(
            marker in notes
            for marker in (
                "this row is an internal",
                "this flow is an internal",
                "row represents an internal",
                "foreground internal connector",
                "recycled in the process",
            )
        )
    )


def _looks_like_recycled_material_output(record: dict[str, Any]) -> bool:
    flow_name = norm(record.get("flow_name"))
    category = norm(record.get("category"))
    notes = norm(record.get("notes"))
    text = " ".join([flow_name, category, notes])
    if "recycled material output" in text or "recovered material output" in text:
        return True
    if category in {"recycled_material_output", "recovered_material_output"}:
        return True
    return bool(
        ("recycled" in flow_name or "recovered" in flow_name)
        and "output" in text
        and "material" in text
    )


def _matches_cutoff_recycled_feedstock_policy(record: dict[str, Any], source_profile: dict[str, Any]) -> bool:
    if not isinstance(source_profile, dict):
        return False
    allocation = source_profile.get("allocation") if isinstance(source_profile.get("allocation"), dict) else {}
    policy_text = " ".join(
        norm(x)
        for x in [
            allocation.get("source_method"),
            allocation.get("method"),
            allocation.get("feedstock_burden_rule"),
            allocation.get("inventory_allocation_state"),
            allocation.get("evidence"),
            source_profile.get("source_method_family"),
        ]
    )
    constraints = source_profile.get("constraints") if isinstance(source_profile.get("constraints"), dict) else {}
    source_alignment = constraints.get("source_alignment_profile") if isinstance(constraints.get("source_alignment_profile"), dict) else {}
    runtime_config = source_alignment.get("runtime_config") if isinstance(source_alignment.get("runtime_config"), dict) else {}
    execution_policy = source_alignment.get("execution_policy") if isinstance(source_alignment.get("execution_policy"), dict) else {}
    policy_text = " ".join(
        [
            policy_text,
            norm(runtime_config.get("source_method_family")),
            norm(execution_policy.get("feedstock_burden_rule")),
            norm(execution_policy.get("recycling_or_waste_rule")),
            norm(execution_policy.get("rows_to_exclude_internal_connectors")),
        ]
    )
    has_cutoff = any(term in policy_text for term in ("cutoff", "cut off", "cut-off"))
    has_zero_burden = "zero burden" in policy_text or "zero-burden" in policy_text or "zero_burden" in policy_text
    if not (has_cutoff or "recycled_content_zero_burden" in policy_text):
        return False
    if not has_zero_burden:
        return False
    if not any(x in policy_text for x in ("recycled", "postconsumer", "post consumer", "recovered", "secondary", "waste paper", "wastepaper")):
        return False
    flow_type = norm(record.get("flow_type"))
    category = norm(record.get("category"))
    direction = norm(record.get("direction"))
    if (
        "product" in flow_type
        or "product" in category
        or "output" in direction
        or flow_type in {"elementary_flow", "biosphere", "transport_input"}
        or any(x in category for x in ("emission", "energy", "fuel", "transport", "water_consumption", "solid_waste", "waste"))
    ):
        return False
    text = " ".join(norm(record.get(k)) for k in ("flow_name", "flow_type", "category", "direction"))
    feedstock_terms = (
        "postconsumer",
        "post consumer",
        "recycled",
        "recovered",
        "collected and sorted",
        "scrap",
        "secondary",
        "waste paper",
        "wastepaper",
    )
    material_terms = ("feedstock", "resin", "plastic", "polypropylene", "polyethylene", "pet", "hdpe", "pp", "flake", "pellet", "material", "paper", "fiber", "fibre")
    return (
        ("feedstock" in text or "scrap" in text or "postconsumer" in text or "post consumer" in text or "waste paper" in text or "wastepaper" in text)
        and any(term in text for term in feedstock_terms)
        and any(term in text for term in material_terms)
    )


def _matches_cutoff_waste_derived_fuel_policy(record: dict[str, Any], source_profile: dict[str, Any]) -> bool:
    if not isinstance(source_profile, dict):
        return False
    allocation = source_profile.get("allocation") if isinstance(source_profile.get("allocation"), dict) else {}
    policy_text = " ".join(
        norm(x)
        for x in [
            allocation.get("source_method"),
            allocation.get("method"),
            allocation.get("feedstock_burden_rule"),
            source_profile.get("source_method_family"),
        ]
    )
    if "cutoff" not in policy_text and "cut off" not in policy_text and "cut-off" not in policy_text:
        return False
    if not any(term in policy_text for term in ("waste", "recovered", "recycled", "rdf", "refuse")):
        return False
    identity_text = " ".join(norm(record.get(k)) for k in ("flow_name", "flow_type", "category", "direction"))
    identity_text = identity_text.replace("-", " ")
    note_text = norm(record.get("notes")).replace("-", " ")
    text = " ".join([identity_text, note_text])
    if "transport" in identity_text or any(term in identity_text for term in ("emission", "carbon dioxide", "co2", "nitrogen oxides", "sulfur dioxide")):
        return False
    waste_fuel_terms = (
        "refuse derived fuel",
        "rdf",
        "waste derived fuel",
        "waste-derived fuel",
        "recovered fuel",
        "secondary fuel",
        "waste fuel",
    )
    fossil_fuel_terms = (
        "coal",
        "natural gas",
        "diesel",
        "gasoline",
        "petrol",
        "fuel oil",
        "heavy fuel oil",
        "light fuel oil",
        "lpg",
        "coke",
    )
    if any(term in identity_text for term in fossil_fuel_terms) and not any(term in identity_text for term in waste_fuel_terms):
        return False
    if any(term in identity_text for term in waste_fuel_terms):
        return True
    generic_waste_fuel_identity = any(term in identity_text for term in ("fuel input", "fuel_input", "kiln fuel", "alternative fuel", "secondary fuel"))
    return generic_waste_fuel_identity and any(term in note_text for term in waste_fuel_terms)


def _looks_like_external_fuel_supply(record: dict[str, Any], *, text: str, unit_dim: str) -> bool:
    flow_label = " ".join(norm(record.get(k)) for k in ("flow_name", "category", "flow_type"))
    if any(x in flow_label for x in ("infrastructure", "tank", "storage", "capacity", "wastewater", "waste water", "sewage", "internal")):
        return False
    if unit_dim not in {"mass", "volume", "energy"}:
        return False
    return bool(
        "fuel" in flow_label
        or "natural gas" in flow_label
        or "coal" in flow_label
        or "diesel" in flow_label
        or "gasoline" in flow_label
        or "petrol" in flow_label
        or "lpg" in flow_label
        or "mazut" in flow_label
        or "residual oil" in flow_label
        or "fuel oil" in flow_label
        or ("coke" in flow_label and "cooking" not in flow_label)
        or ("thermal energy" in text or "process heat" in text)
    )


def _looks_like_thermal_balance_connector(record: dict[str, Any], *, text: str, unit_dim: str) -> bool:
    if unit_dim != "energy":
        return False
    flow_label = " ".join(norm(record.get(k)) for k in ("flow_name", "category", "flow_type", "notes"))
    if not any(term in flow_label for term in ("thermal energy", "process heat", "heat balance", "energy balance")):
        return False
    if any(term in flow_label for term in ("natural gas", "coal", "diesel", "gasoline", "fuel oil", "steam import", "purchased steam", "district heat")):
        return False
    return any(term in flow_label for term in ("balance", "kiln", "process", "constant across scenarios", "energy to"))


def _is_explicit_elementary_flow(
    record: dict[str, Any],
    *,
    text: str,
    direction: str,
    flow_type: str,
    category: str,
) -> bool:
    """Return true for rows that describe elementary flows, even with process labels.

    Many source LCIs append process context to direct emissions, for example
    "Carbon monoxide, transport". The context label must not override the
    elementary-flow role and send the row into provider retrieval.
    """
    if flow_type in {"biosphere", "elementary_flow", "elementary flow"}:
        return True
    if direction in {"emission", "emissions", "resource"}:
        return True
    if category.startswith(("emission", "resource", "land")) or category.endswith("_emission") or "_emission_" in category:
        return True
    emission_terms = (
        "carbon dioxide",
        "co2",
        "carbon monoxide",
        "sulfur dioxide",
        "sulphur dioxide",
        "nitric oxide",
        "nitrogen dioxide",
        "nitrogen oxides",
        "dinitrogen monoxide",
        "nitrous oxide",
        "methane",
        "ch4",
        "n2o",
        "nmvoc",
        "voc",
        "particulate matter",
        "particulates",
        "to air",
        "to water",
        "to soil",
    )
    return "feedstock" not in text and any(term in text for term in emission_terms)


def _interp(row: Any, role: str, rationale: str, confidence: str) -> RowRoleInterpretation:
    rec = row.to_dict() if hasattr(row, "to_dict") else dict(row)
    evidence = [
        {
            "evidence_type": "lci_row_text",
            "flow_name": rec.get("flow_name"),
            "unit": rec.get("unit"),
            "direction": rec.get("direction"),
            "category": rec.get("category"),
        }
    ]
    return RowRoleInterpretation(
        record_id=str(rec.get("record_id") or ""),
        chosen_role=role,
        rationale=rationale,
        confidence=confidence,
        alternatives=[],
        evidence=evidence,
        llm_used=False,
        source="deterministic_interpreter",
        uncertainty=[] if confidence == "high" else ["Role should be reviewed if this row is high-impact."],
    )


def _matches_source_rules(record: dict[str, Any], source_profile: dict[str, Any], key: str) -> bool:
    rules = source_profile.get(key) if isinstance(source_profile, dict) else []
    if not isinstance(rules, list):
        return False
    rid = norm(record.get("record_id"))
    raw = record.get("raw") if isinstance(record.get("raw"), dict) else {}
    md = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    text = " ".join(norm(record.get(k)) for k in ("flow_name", "category", "stage", "process_name"))
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        explicit_ids = [
            norm(rule.get(k))
            for k in ("record_id", "row_id", "trigger_record_id", "source_record_id", "generated_record_id", "rule_id", "id")
            if norm(rule.get(k))
        ]
        record_ids = {
            rid,
            norm(raw.get("source_external_factor_rule_id")),
            norm(raw.get("generated_from_record_id")),
            norm(md.get("source_external_factor_rule_id")),
        }
        if explicit_ids and any(x and x in explicit_ids for x in record_ids):
            return True
        rule_text = " ".join(norm(rule.get(k)) for k in ("flow_name", "trigger_flow_name", "match", "contains", "pattern", "name"))
        terms = [norm(x) for x in rule.get("terms", [])] if isinstance(rule.get("terms"), list) else []
        if terms and all(term in text for term in terms if term):
            return True
        if rule_text and rule_text in text:
            return True
    return False


def _source_row_role_rule(record: dict[str, Any], source_profile: dict[str, Any]) -> tuple[str, str] | None:
    rules = source_profile.get("row_role_rules") if isinstance(source_profile, dict) else []
    if not isinstance(rules, list):
        return None
    rid = norm(record.get("record_id"))
    text = " ".join(norm(record.get(k)) for k in ("flow_name", "category", "stage", "process_name", "notes"))
    role_aliases = {
        "structural_foreground_connector": ROLE_INTERNAL_CONNECTOR,
        "foreground_structural": ROLE_INTERNAL_CONNECTOR,
        "internal": ROLE_INTERNAL_CONNECTOR,
        "internal_connector": ROLE_INTERNAL_CONNECTOR,
        "zero_burden": ROLE_ZERO_BURDEN_INPUT,
        "zero_burden_input": ROLE_ZERO_BURDEN_INPUT,
        "external_factor": ROLE_EXTERNAL_FACTOR,
        "biosphere": ROLE_BIOSPHERE_EMISSION,
        "biosphere_emission": ROLE_BIOSPHERE_EMISSION,
        "technosphere": ROLE_TECHNOSPHERE_PROVIDER,
        "technosphere_provider": ROLE_TECHNOSPHERE_PROVIDER,
        "unresolved": ROLE_UNRESOLVED_DATA_GAP,
        "unresolved_data_gap": ROLE_UNRESOLVED_DATA_GAP,
    }
    for rule in rules:
        if not isinstance(rule, dict) or rule.get("enabled") is False:
            continue
        explicit_ids = [
            norm(rule.get(k))
            for k in ("record_id", "row_id", "trigger_record_id", "source_record_id")
            if norm(rule.get(k))
        ]
        rule_text = " ".join(norm(rule.get(k)) for k in ("flow_name", "trigger_flow_name", "match", "contains", "pattern", "name"))
        terms = [norm(x) for x in rule.get("terms", [])] if isinstance(rule.get("terms"), list) else []
        matched = bool(explicit_ids and rid in explicit_ids)
        if not matched and terms:
            matched = all(term in text for term in terms if term)
        if not matched and rule_text:
            matched = rule_text in text
        if not matched:
            continue
        raw_role = norm(rule.get("role") or rule.get("chosen_role") or rule.get("calculation_role") or "")
        role = role_aliases.get(raw_role, raw_role)
        if role not in VALID_ROW_ROLES:
            continue
        rationale = str(
            rule.get("rationale")
            or rule.get("source_basis")
            or rule.get("source_claim")
            or f"Matched source-alignment row role rule: {role}."
        )
        return role, rationale
    return None


def _explicit_credit_identity(text: str) -> bool:
    credit_markers = (
        "credit",
        "avoided product",
        "avoided burden",
        "avoided due to",
        "export of",
        "sold for recycling",
        "sold for reuse",
    )
    return any(marker in text for marker in credit_markers)


def _llm_interpret_rows(*, rows: list[Any], case_context: dict[str, Any], source_profile: dict[str, Any], enable_search: bool) -> dict[str, Any] | None:
    compact_rows = []
    for row in rows:
        rec = row.to_dict() if hasattr(row, "to_dict") else dict(row)
        compact_rows.append(
            {
                "record_id": rec.get("record_id"),
                "flow_name": rec.get("flow_name"),
                "amount": rec.get("amount"),
                "unit": rec.get("unit"),
                "direction": rec.get("direction"),
                "flow_type": rec.get("flow_type"),
                "category": rec.get("category"),
                "stage": rec.get("stage"),
                "notes": rec.get("notes"),
            }
        )
    prompt = {
        "task": "Interpret each LCI row's LCA calculation role for a generic LCI-first baseline engine.",
        "allowed_roles": sorted(VALID_ROW_ROLES),
        "instructions": [
            "Do not force every row into database provider mapping.",
            "Explain why the selected role fits the LCI row, unit, direction, and source boundary.",
            "List plausible alternatives when ambiguous.",
            "Return JSON only with a top-level rows array.",
        ],
        "case_context": case_context,
        "source_profile": source_profile,
        "rows": compact_rows,
    }
    # Row-role interpretation is a semantic classification task over the LCI
    # table itself. It must not invoke provider web search: search belongs in
    # query repair / parameter evidence steps after a concrete contract exists.
    result = call_openai_compatible_chat(
        messages=[
            {"role": "system", "content": "You are a strict LCA inventory compiler. Return JSON only."},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ],
        response_format_json=True,
        enable_search=False,
    )
    if not result.get("ok") or not isinstance(result.get("json"), dict):
        return None
    data = result.get("json")
    return data if isinstance(data, dict) else None

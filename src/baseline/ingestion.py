from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .schema import LciRowObservation
from .utils import first_present, norm, safe_float


def ingest_lci_csv(path: str | Path) -> list[LciRowObservation]:
    p = Path(path)
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    observations: list[LciRowObservation] = []
    for idx, raw in enumerate(rows, start=1):
        cleaned = {str(k or "").strip(): v for k, v in raw.items()}
        lower = {norm(k).replace(" ", "_"): v for k, v in cleaned.items()}
        record_id = str(
            first_present(
                cleaned.get("record_id"),
                cleaned.get("row_id"),
                cleaned.get("id"),
                lower.get("record_id"),
                lower.get("row_id"),
                f"row_{idx:03d}",
            )
        )
        flow_name = str(
            first_present(
                cleaned.get("flow_name"),
                cleaned.get("flow"),
                cleaned.get("name"),
                cleaned.get("input"),
                cleaned.get("exchange"),
                lower.get("flow_name"),
                lower.get("flow"),
                lower.get("name"),
                lower.get("input"),
                "",
            )
        )
        amount = safe_float(
            first_present(
                cleaned.get("amount"),
                cleaned.get("quantity"),
                cleaned.get("value"),
                lower.get("amount"),
                lower.get("quantity"),
                lower.get("value"),
                0.0,
            )
        )
        unit = str(first_present(cleaned.get("unit"), cleaned.get("units"), lower.get("unit"), lower.get("units"), ""))
        direction = str(
            first_present(
                cleaned.get("direction"),
                cleaned.get("flow_direction"),
                lower.get("direction"),
                lower.get("flow_direction"),
                "input",
            )
        )
        flow_type = str(
            first_present(
                cleaned.get("flow_type"),
                cleaned.get("type"),
                lower.get("flow_type"),
                lower.get("type"),
                "",
            )
        )
        category = str(first_present(cleaned.get("category"), lower.get("category"), ""))
        stage = str(first_present(cleaned.get("stage"), cleaned.get("process_stage"), lower.get("stage"), lower.get("process_stage"), "foreground"))
        process_name = str(first_present(cleaned.get("process_name"), cleaned.get("process"), lower.get("process_name"), lower.get("process"), stage))
        notes = str(first_present(cleaned.get("notes"), cleaned.get("note"), cleaned.get("source_notes"), lower.get("notes"), lower.get("note"), lower.get("source_notes"), ""))
        observations.append(
            LciRowObservation(
                record_id=record_id,
                flow_name=flow_name,
                amount=amount,
                unit=unit,
                direction=direction,
                flow_type=flow_type,
                category=category,
                stage=stage,
                process_name=process_name,
                notes=notes,
                raw=cleaned,
                metadata={"raw_row": cleaned},
            )
        )
    return observations


def infer_case_context_from_lci(rows: list[LciRowObservation]) -> dict[str, Any]:
    outputs = [r for r in rows if norm(r.direction) in {"output", "product", "reference product"} or "product" in norm(r.flow_type)]
    product = outputs[0].flow_name if outputs else ""
    fu = ""
    if outputs:
        out = outputs[0]
        fu = f"{out.amount:g} {out.unit} {out.flow_name}".strip()
    uncertainty: list[str] = []
    if not product:
        uncertainty.append("No explicit product output row was found; product_name should be supplied or reviewed.")
    if not fu:
        uncertainty.append("No explicit functional unit row was found; functional_unit should be supplied or reviewed.")
    return {
        "product_name": product,
        "functional_unit": fu,
        "system_boundary": "unspecified_lci_boundary",
        "target_metric": "gwp100",
        "foreground_background_boundary": "inferred_from_lci_rows",
        "case_context_uncertainty": uncertainty,
    }


def apply_source_component_recipes(
    rows: list[LciRowObservation],
    component_recipe_rules: list[dict[str, Any]],
) -> tuple[list[LciRowObservation], dict[str, Any]]:
    """Expand source-alignment component recipes into ordinary LCI rows.

    A source adapter may state that a foreground row has no faithful database
    provider and should instead be represented by a small source-cited recipe.
    The baseline engine should not special-case that row during LCIA; it should
    add auditable component rows and mark the original row as structurally
    replaced by the recipe.
    """
    rules = [r for r in component_recipe_rules if isinstance(r, dict) and r.get("enabled") is not False]
    if not rules:
        return rows, {"schema_version": "source_component_recipe_expansion_v1", "expanded_count": 0, "records": []}

    row_by_id = {r.record_id: r for r in rows}
    expanded_rows: list[LciRowObservation] = []
    audit_records: list[dict[str, Any]] = []
    replaced_ids: set[str] = set()
    for rule in rules:
        trigger_id = str(rule.get("trigger_record_id") or rule.get("record_id") or rule.get("row_id") or "").strip()
        trigger_name = norm(rule.get("trigger_flow_name") or rule.get("flow_name") or "")
        trigger = row_by_id.get(trigger_id) if trigger_id else None
        if trigger is None and trigger_name:
            trigger = next((r for r in rows if trigger_name and trigger_name in norm(r.flow_name)), None)
        if trigger is None:
            audit_records.append({"rule_id": rule.get("rule_id"), "status": "trigger_row_not_found"})
            continue
        components = rule.get("components") if isinstance(rule.get("components"), list) else []
        generated: list[dict[str, Any]] = []
        for idx, component in enumerate(components, start=1):
            if not isinstance(component, dict):
                continue
            amount = _component_amount(trigger.amount, component)
            flow_name = str(component.get("flow_name") or component.get("component_id") or "").strip()
            unit = str(component.get("unit") or trigger.unit or "").strip()
            if not flow_name or unit == "":
                generated.append({"component_index": idx, "status": "skipped_missing_flow_or_unit"})
                continue
            rid = f"source_component_{trigger.record_id}_{component.get('component_id') or idx}"
            metadata = {
                "raw_row": {
                    "generated_from_record_id": trigger.record_id,
                    "source_component_recipe_rule_id": rule.get("rule_id"),
                    "source_component_id": component.get("component_id") or idx,
                },
                "source_alignment_component_recipe_generated": {
                    "rule_id": rule.get("rule_id"),
                    "trigger_record_id": trigger.record_id,
                    "component": component,
                    "source_basis": component.get("source_basis") or rule.get("source_basis"),
                    "source_claim": rule.get("source_claim"),
                    "source_reference": rule.get("source_reference"),
                    "source_verification": rule.get("source_verification") or "not_performed",
                    "human_review_required": bool(rule.get("requires_review", True)),
                },
                "source_alignment_retrieval_hints": {
                    "provider_queries": component.get("provider_queries") or [],
                    "target_reference_product": component.get("target_reference_product") or component.get("flow_name"),
                },
                "semantic_class": component.get("semantic_class"),
            }
            new_row = LciRowObservation(
                record_id=rid,
                flow_name=flow_name,
                amount=amount,
                unit=unit,
                direction="input",
                flow_type="technosphere_input",
                category=str(component.get("semantic_class") or "source_component_recipe"),
                stage=trigger.stage,
                process_name=trigger.process_name,
                notes=str(component.get("source_basis") or rule.get("source_basis") or ""),
                raw=metadata["raw_row"],
                metadata=metadata,
            )
            expanded_rows.append(new_row)
            generated.append({"record_id": rid, "flow_name": flow_name, "amount": amount, "unit": unit, "status": "generated"})
        if generated:
            replaced_ids.add(trigger.record_id)
        audit_records.append(
            {
                "rule_id": rule.get("rule_id"),
                "trigger_record_id": trigger.record_id,
                "status": "expanded" if generated else "no_components_generated",
                "generated_components": generated,
            }
        )

    out_rows: list[LciRowObservation] = []
    for row in rows:
        if row.record_id in replaced_ids:
            copied = LciRowObservation(**row.to_dict())
            copied.metadata = {
                **copied.metadata,
                "source_component_recipe_replaced_by_generated_rows": True,
            }
            copied.notes = "Source component recipe replaces this row for baseline materialization. " + copied.notes
            out_rows.append(copied)
        else:
            out_rows.append(row)
    out_rows.extend(expanded_rows)
    return out_rows, {
        "schema_version": "source_component_recipe_expansion_v1",
        "expanded_count": len(expanded_rows),
        "replaced_record_ids": sorted(replaced_ids),
        "records": audit_records,
    }


def apply_source_external_factor_rules(
    rows: list[LciRowObservation],
    external_factor_rules: list[dict[str, Any]],
) -> tuple[list[LciRowObservation], list[dict[str, Any]], dict[str, Any]]:
    """Materialize additive source-alignment factors as separate LCI rows.

    Some benchmark adapters use an external factor as a residual stage
    contribution in addition to database-modeled foreground rows.  The trigger
    row must keep its ordinary role; the external contribution is represented
    by a generated row with an explicit factor basis so the LCIA layer does not
    multiply the residual by the trigger row amount.
    """
    active_rules = [
        rule
        for rule in external_factor_rules
        if isinstance(rule, dict) and rule.get("enabled") is not False
    ]
    if not active_rules:
        return rows, external_factor_rules, {
            "schema_version": "source_external_factor_expansion_v1",
            "generated_count": 0,
            "records": [],
        }

    row_by_id = {r.record_id: r for r in rows}
    out_rows = list(rows)
    remaining_rules: list[dict[str, Any]] = []
    audit_records: list[dict[str, Any]] = []
    generated_count = 0
    for rule in active_rules:
        if not _external_factor_additive_mode(rule):
            remaining_rules.append(rule)
            continue
        trigger = _find_trigger_row(row_by_id, rows, rule)
        if trigger is None:
            audit_records.append({"rule_id": rule.get("rule_id"), "status": "trigger_row_not_found"})
            continue
        factor_value = _external_factor_value(rule)
        if factor_value is None:
            audit_records.append({"rule_id": rule.get("rule_id"), "status": "missing_numeric_factor"})
            continue
        amount = _external_factor_base_amount(rule, default=1.0)
        factor_obj = rule.get("external_factor") if isinstance(rule.get("external_factor"), dict) else {}
        rule_id = str(rule.get("rule_id") or rule.get("id") or f"external_factor_{generated_count + 1}").strip()
        generated_id = str(rule.get("generated_record_id") or f"source_external_factor_{rule_id}").strip()
        generated_name = str(rule.get("generated_flow_name") or rule.get("flow_name") or f"Source residual factor for {trigger.flow_name}").strip()
        generated_unit = str(rule.get("generated_unit") or rule.get("factor_base_unit") or trigger.unit or "functional unit").strip()
        factor = {
            "schema_version": "lci_first_external_factor_v1",
            "factor_value": factor_value,
            "factor_unit": factor_obj.get("factor_unit") or factor_obj.get("unit") or rule.get("factor_unit") or rule.get("unit"),
            "factor_base_amount": amount,
            "factor_base_unit": generated_unit,
            "factor_application_mode": "additive_to_provider",
            "factor_basis": rule.get("factor_basis") or "per_generated_external_factor_row_amount",
            "source_claim": factor_obj.get("source_claim") or rule.get("source_claim"),
            "source_basis": factor_obj.get("source_basis") or rule.get("source_basis"),
            "source_reference": factor_obj.get("source_reference") or rule.get("source_reference"),
            "source_verification": factor_obj.get("source_verification") or rule.get("source_verification") or "not_performed",
            "human_review_required": bool(rule.get("requires_review", factor_obj.get("human_review_required", True))),
            "trigger_record_id": trigger.record_id,
            "rule_id": rule_id,
        }
        factor = {k: v for k, v in factor.items() if v not in (None, "", [], {})}
        generated = LciRowObservation(
            record_id=generated_id,
            flow_name=generated_name,
            amount=amount,
            unit=generated_unit,
            direction="input",
            flow_type="external_factor",
            category="source_alignment_external_factor",
            stage=trigger.stage or "source_alignment_external_factor",
            process_name=trigger.process_name or "source_alignment_external_factor",
            notes=str(rule.get("calculation_note") or rule.get("source_basis") or ""),
            raw={
                "generated_from_record_id": trigger.record_id,
                "source_external_factor_rule_id": rule_id,
            },
            metadata={
                "raw_row": {
                    "generated_from_record_id": trigger.record_id,
                    "source_external_factor_rule_id": rule_id,
                },
                "external_factor": factor,
                "source_alignment_external_factor_rule": {
                    "schema_version": "source_external_factor_rule_execution_v1",
                    "rule_id": rule_id,
                    "trigger_record_id": trigger.record_id,
                    "application_mode": "additive_to_provider",
                },
            },
        )
        out_rows.append(generated)
        generated_count += 1
        audit_records.append(
            {
                "rule_id": rule_id,
                "status": "generated_additive_external_factor_row",
                "trigger_record_id": trigger.record_id,
                "generated_record_id": generated_id,
                "factor_value": factor_value,
                "amount": amount,
                "unit": generated_unit,
            }
        )
    return out_rows, remaining_rules, {
        "schema_version": "source_external_factor_expansion_v1",
        "generated_count": generated_count,
        "records": audit_records,
    }


def apply_source_transport_distance_rules(
    rows: list[LciRowObservation],
    transport_distance_rules: list[dict[str, Any]],
) -> tuple[list[LciRowObservation], dict[str, Any]]:
    """Convert source-reported transport distances into transport work.

    Some source LCIs report transport table values as distances even when a
    normalized CSV carries a transport-service unit. The engine must not guess
    this from magnitude alone; a source-alignment adapter must identify the
    distance row and either link a payload row or provide an explicit payload
    mass. The resulting amount is tonne-kilometres per functional unit.
    """
    rules = [r for r in transport_distance_rules if isinstance(r, dict) and r.get("enabled") is not False]
    if not rules:
        return rows, {
            "schema_version": "source_transport_distance_audit_v1",
            "converted_count": 0,
            "records": [],
        }

    row_by_id = {r.record_id: r for r in rows}
    out_rows = list(rows)
    audit_records: list[dict[str, Any]] = []
    converted_count = 0
    for rule in rules:
        transport = _find_trigger_row(row_by_id, out_rows, rule)
        if transport is None:
            audit_records.append({"rule_id": rule.get("rule_id"), "status": "transport_row_not_found"})
            continue
        distance = _distance_km_from_rule_or_row(rule, transport)
        payload_mass_kg, payload_basis = _payload_mass_kg(rule, row_by_id)
        if distance is None:
            audit_records.append({
                "rule_id": rule.get("rule_id"),
                "record_id": transport.record_id,
                "status": "missing_distance_km",
            })
            continue
        if payload_mass_kg is None:
            audit_records.append({
                "rule_id": rule.get("rule_id"),
                "record_id": transport.record_id,
                "status": "missing_payload_mass",
            })
            continue
        amount_tkm = distance * payload_mass_kg / 1000.0
        converted = LciRowObservation(**transport.to_dict())
        original_amount = converted.amount
        original_unit = converted.unit
        converted.amount = amount_tkm
        converted.unit = str(rule.get("target_unit") or "tkm")
        converted.metadata = {
            **converted.metadata,
            "source_transport_distance_conversion": {
                "schema_version": "source_transport_distance_conversion_v1",
                "rule_id": rule.get("rule_id"),
                "source_amount": original_amount,
                "source_unit": original_unit,
                "distance_km": distance,
                "payload_mass_kg": payload_mass_kg,
                "payload_basis": payload_basis,
                "converted_amount_tkm": amount_tkm,
                "source_claim": rule.get("source_claim") or rule.get("source_basis"),
                "source_verification": rule.get("source_verification") or "not_performed",
                "human_review_required": bool(rule.get("requires_review", True)),
            },
        }
        converted.notes = (
            f"Source transport distance converted to tkm using payload mass. {converted.notes}"
        ).strip()
        idx = next((i for i, row in enumerate(out_rows) if row.record_id == transport.record_id), None)
        if idx is not None:
            out_rows[idx] = converted
        converted_count += 1
        audit_records.append({
            "rule_id": rule.get("rule_id"),
            "record_id": transport.record_id,
            "status": "converted_distance_to_tkm",
            "source_amount": original_amount,
            "source_unit": original_unit,
            "distance_km": distance,
            "payload_mass_kg": payload_mass_kg,
            "converted_amount_tkm": amount_tkm,
            "payload_basis": payload_basis,
        })
    return out_rows, {
        "schema_version": "source_transport_distance_audit_v1",
        "converted_count": converted_count,
        "records": audit_records,
    }


def _component_amount(trigger_amount: float, component: dict[str, Any]) -> float:
    if "amount" in component:
        return safe_float(component.get("amount"))
    if "amount_per_trigger_unit" in component:
        return trigger_amount * safe_float(component.get("amount_per_trigger_unit"))
    if "amount_per_reference" in component:
        amount_per_reference = safe_float(component.get("amount_per_reference"))
        reference_amount = safe_float(component.get("reference_amount"), 1.0)
        if reference_amount:
            return trigger_amount * amount_per_reference / reference_amount
    return 0.0


def _distance_km_from_rule_or_row(rule: dict[str, Any], row: LciRowObservation) -> float | None:
    for key in ("distance_km", "distance", "transport_distance_km"):
        if rule.get(key) not in (None, ""):
            return safe_float(rule.get(key))
    source_unit = norm(rule.get("source_quantity_type") or rule.get("source_unit_semantics") or "")
    if source_unit in {"distance", "distance_km", "km", "kilometer", "kilometre"}:
        return safe_float(row.amount)
    unit = norm(rule.get("source_unit") or row.unit)
    if unit in {"km", "kilometer", "kilometre", "kilometers", "kilometres"}:
        return safe_float(row.amount)
    return None


def _payload_mass_kg(rule: dict[str, Any], row_by_id: dict[str, LciRowObservation]) -> tuple[float | None, dict[str, Any]]:
    for key in ("payload_mass_kg", "payload_kg", "linked_payload_mass_kg"):
        if rule.get(key) not in (None, ""):
            return safe_float(rule.get(key)), {"source": key}
    payload_record_id = str(rule.get("payload_record_id") or rule.get("linked_payload_record_id") or "").strip()
    if payload_record_id:
        payload = row_by_id.get(payload_record_id)
        if payload is None:
            return None, {"source": "payload_record_id", "payload_record_id": payload_record_id, "status": "not_found"}
        amount_kg = _mass_to_kg(payload.amount, payload.unit)
        if amount_kg is None:
            return None, {
                "source": "payload_record_id",
                "payload_record_id": payload_record_id,
                "payload_unit": payload.unit,
                "status": "unsupported_payload_unit",
            }
        return amount_kg, {
            "source": "payload_record_id",
            "payload_record_id": payload_record_id,
            "payload_flow_name": payload.flow_name,
            "payload_amount": payload.amount,
            "payload_unit": payload.unit,
        }
    return None, {"source": "missing"}


def _mass_to_kg(amount: float, unit: Any) -> float | None:
    u = norm(unit)
    if u in {"kg", "kilogram", "kilograms"}:
        return float(amount)
    if u in {"g", "gram", "grams"}:
        return float(amount) / 1000.0
    if u in {"mg", "milligram", "milligrams"}:
        return float(amount) / 1_000_000.0
    if u in {"t", "ton", "tons", "tonne", "tonnes", "metric ton", "metric tonne"}:
        return float(amount) * 1000.0
    return None


def _external_factor_additive_mode(rule: dict[str, Any]) -> bool:
    factor_obj = rule.get("external_factor") if isinstance(rule.get("external_factor"), dict) else {}
    mode = (
        rule.get("application_mode")
        or rule.get("external_factor_application_mode")
        or factor_obj.get("application_mode")
        or factor_obj.get("external_factor_application_mode")
        or ""
    )
    return norm(mode) in {"additive_to_provider", "provider_plus_external_factor", "additive residual", "additive_residual"}


def _external_factor_value(rule: dict[str, Any]) -> float | None:
    factor_obj = rule.get("external_factor") if isinstance(rule.get("external_factor"), dict) else {}
    raw = factor_obj.get("factor_value", factor_obj.get("value"))
    if raw in (None, ""):
        raw = rule.get("factor_value", rule.get("value"))
    if raw in (None, ""):
        return None
    try:
        return float(raw)
    except Exception:
        return None


def _external_factor_base_amount(rule: dict[str, Any], *, default: float) -> float:
    factor_obj = rule.get("external_factor") if isinstance(rule.get("external_factor"), dict) else {}
    for key in ("factor_base_amount", "generated_amount", "amount", "base_amount"):
        if key in rule and rule.get(key) not in (None, ""):
            return safe_float(rule.get(key), default)
        if key in factor_obj and factor_obj.get(key) not in (None, ""):
            return safe_float(factor_obj.get(key), default)
    return default


def _find_trigger_row(
    row_by_id: dict[str, LciRowObservation],
    rows: list[LciRowObservation],
    rule: dict[str, Any],
) -> LciRowObservation | None:
    for key in ("trigger_record_id", "record_id", "row_id", "source_record_id"):
        rid = str(rule.get(key) or "").strip()
        if rid and rid in row_by_id:
            return row_by_id[rid]
    trigger_name = norm(rule.get("trigger_flow_name") or rule.get("flow_name") or rule.get("match") or "")
    if trigger_name:
        return next((row for row in rows if trigger_name in norm(row.flow_name)), None)
    return None

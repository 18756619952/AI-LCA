#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

# N59B_SEMANTIC_TAXONOMY_LCI_SG_EXECUTOR_V1
from src.core.semantic_taxonomy import (
    classify_lci_sg_record,
    lci_sg_is_land_transformation_biosphere,
    lci_sg_refined_semantic_class,
    lci_sg_route_role_class,
)


def _read_json(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"LCI-SG must be a JSON object: {path}")
    return data


def _safe_float(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return default
    try:
        return float(text)
    except Exception:
        return default


def _record_amount_unit(record: dict[str, Any]) -> tuple[float, str]:
    q = record.get("quantity") if isinstance(record.get("quantity"), dict) else {}
    normalized = q.get("normalized") if isinstance(q.get("normalized"), dict) else {}
    mapping = record.get("mapping") if isinstance(record.get("mapping"), dict) else {}
    amount = _safe_float(mapping.get("net_external_amount"), None)
    if amount is None:
        amount = _safe_float(normalized.get("amount"), 0.0) or 0.0
    unit = str(normalized.get("unit") or mapping.get("unit") or (record.get("raw") or {}).get("unit") or "")
    return amount, unit


def _is_zero(value: float | None) -> bool:
    return value is None or abs(float(value)) < 1e-15




# N55A_INTERNAL_SUBSYSTEM_CONNECTOR_EXCLUSION_V1

def _n55a_lower(x: Any) -> str:
    return str(x or "").strip().lower()


def _n55a_record_text(record: dict[str, Any]) -> str:
    raw = record.get("raw") if isinstance(record.get("raw"), dict) else {}
    sem = record.get("semantic") if isinstance(record.get("semantic"), dict) else {}
    mapping = record.get("mapping") if isinstance(record.get("mapping"), dict) else {}

    parts = [
        raw.get("flow_name"),
        raw.get("flow_type"),
        raw.get("category"),
        raw.get("notes"),
        raw.get("process_name"),
        raw.get("stage"),
        sem.get("flow_name_canonical"),
        sem.get("flow_family"),
        sem.get("direction"),
        mapping.get("reason"),
    ]
    return " ".join(_n55a_lower(x) for x in parts if x not in (None, ""))


def _n55a_is_internal_subsystem_connector(record: dict[str, Any]) -> bool:
    """Detect foreground/internal subsystem connector rows that should not be mapped.

    Category-level rule:
    - internal_intermediate_input or internal feedstock connector;
    - notes/name indicate subsystem link, expanded rows, or explicit do-not-map;
    - not a biosphere emission, target product, or co-product.
    """
    raw = record.get("raw") if isinstance(record.get("raw"), dict) else {}
    sem = record.get("semantic") if isinstance(record.get("semantic"), dict) else {}

    if bool(sem.get("is_biosphere_emission")) or bool(sem.get("is_target_product")) or bool(sem.get("is_co_product")):
        return False

    direction = _n55a_lower(sem.get("direction") or raw.get("direction"))
    flow_type = _n55a_lower(raw.get("flow_type") or sem.get("flow_family"))
    category = _n55a_lower(raw.get("category"))
    text = _n55a_record_text(record)

    internal_type = (
        flow_type in {
            "internal_intermediate_input",
            "internal_intermediate",
            "internal_feedstock",
            "foreground_connector",
            "foreground_internal_connector",
            "normalization_relation",
        }
        or ("internal" in flow_type and "input" in flow_type)
        or "internal_feedstock" in category
    )

    explicit_do_not_map = (
        "do not map" in text
        or "do not also map" in text
        or "not map this row as external input" in text
        or "not mapped as external input" in text
        or "not an external input" in text
        or ("do not" in text and "map" in text and "external input" in text)
    )

    expanded_subsystem_hint = (
        "internal link" in text
        or "expanded agricultural subsystem" in text
        or "expanded below" in text
        or "inputs are expanded" in text
        or ("expanded" in text and "rows" in text)
        or ("expanded" in text and "below" in text)
        or ("subsystem" in text and "expanded" in text)
        or ("subsystem" in text and "below" in text)
        or "foreground subsystem" in text
        or "process node" in text
        or "stage node" in text
    )

    if direction and direction != "input":
        return False

    return bool(internal_type and (explicit_do_not_map or expanded_subsystem_hint))




# N56_SEMANTIC_CONTRACT_SPINE_EXECUTOR_V1



# N58D_LAND_TRANSFORMATION_BIOSPHERE_V1

def _n58d_lower(x: Any) -> str:
    return str(x or "").strip().lower()


def _n58d_is_land_transformation_biosphere(record: dict[str, Any]) -> bool:
    # N59B_SEMANTIC_TAXONOMY_LCI_SG_EXECUTOR_V1
    return bool(lci_sg_is_land_transformation_biosphere(record))


def _n56_role_class_from_route(record: dict[str, Any], route: str, include: bool) -> tuple[str, str]:
    # N59B_SEMANTIC_TAXONOMY_LCI_SG_EXECUTOR_V1
    return lci_sg_route_role_class(record, route, include)



# N56I_SPECIALIZED_TRANSPORT_INFRASTRUCTURE_CONTRACT_V1

def _n56i_lower(x: Any) -> str:
    return str(x or "").strip().lower()


def _n56i_record_text(record: dict[str, Any], flow_name: str = "") -> str:
    raw = record.get("raw") if isinstance(record.get("raw"), dict) else {}
    sem = record.get("semantic") if isinstance(record.get("semantic"), dict) else {}
    parts = [
        flow_name,
        raw.get("flow_name"),
        raw.get("flow_type"),
        raw.get("category"),
        raw.get("unit"),
        raw.get("units"),
        raw.get("notes"),
        sem.get("flow_name_canonical"),
        sem.get("flow_family"),
    ]
    return " ".join(_n56i_lower(x) for x in parts if x not in (None, ""))


def _n56i_record_unit(record: dict[str, Any]) -> str:
    raw = record.get("raw") if isinstance(record.get("raw"), dict) else {}
    return _n56i_lower(raw.get("unit") or raw.get("units") or "")


def _n56i_refine_semantic_class(record: dict[str, Any], flow_name: str, semantic_class: str) -> str:
    # N59B_SEMANTIC_TAXONOMY_LCI_SG_EXECUTOR_V1
    return lci_sg_refined_semantic_class(record, flow_name, semantic_class)


def _n56_build_semantic_contract(record: dict[str, Any], rid: str, flow_name: str, include: bool, reason: str, route: str) -> dict[str, Any]:
    role, semantic_class = _n56_role_class_from_route(record, route, include)
    semantic_class = _n56i_refine_semantic_class(record, flow_name, semantic_class)
    requires_provider = role in {"technosphere_input", "unknown_required_input"} and include
    requires_calculation = bool(include or role == "biosphere_emission")
    provider_allowed = bool(requires_provider and requires_calculation)

    return {
        "schema_version": "semantic_contract_spine_v1",
        "record_id": rid,
        "flow_name": flow_name,
        "record_role": role,
        "semantic_class": semantic_class,
        "mapping_eligible": bool(include),
        "requires_provider": bool(requires_provider),
        "requires_calculation": bool(requires_calculation),
        "provider_allowed": bool(provider_allowed),
        "biosphere_route": role == "biosphere_emission",
        "calculation_route": route,
        "exclusion_reason": None if include else reason,
        "review_required": False,
        "risk_level": None,
        "contract_source": "lci_semantic_graph_executor",
    }



def _mapping_decision(record: dict[str, Any], amount: float) -> tuple[bool, str, str]:
    sem = record.get("semantic") if isinstance(record.get("semantic"), dict) else {}
    mapping = record.get("mapping") if isinstance(record.get("mapping"), dict) else {}
    supply = record.get("supply_mode") if isinstance(record.get("supply_mode"), dict) else {}
    direction = str(sem.get("direction") or (record.get("raw") or {}).get("direction") or "").lower()
    mode = str(supply.get("mode") or "")
    action = str(supply.get("recommended_action") or "")

    taxonomy_state = classify_lci_sg_record(record)
    if (
        taxonomy_state.status_class == "structural_excluded"
        and taxonomy_state.semantic_category in {"water_consumption_indicator", "resource_consumption_indicator"}
    ):
        return (
            False,
            taxonomy_state.role_reason,
            "lci_sg_resource_consumption_indicator_excluded",
        )
    if (
        taxonomy_state.status_class == "structural_excluded"
        and taxonomy_state.semantic_category == "ambient_air_input"
    ):
        return (
            False,
            taxonomy_state.role_reason,
            "lci_sg_ambient_air_input_excluded",
        )
    if taxonomy_state.status_class == "structural_excluded":
        semantic_category = str(taxonomy_state.semantic_category or "")
        if semantic_category in {
            "foreground_connector_or_normalization_relation",
            "foreground_internal_connector",
            "internal_intermediate",
            "internal_material_transfer",
        }:
            route = "lci_sg_internal_subsystem_connector_excluded"
        elif semantic_category == "target_product_output":
            route = "lci_sg_target_product_excluded"
        elif semantic_category == "co_product_output":
            route = "lci_sg_coproduct_output_excluded"
        else:
            route = "lci_sg_mapping_not_required"
        return (
            False,
            taxonomy_state.role_reason or "structural_or_internal_record_not_external_exchange",
            route,
        )

    # N55A_INTERNAL_SUBSYSTEM_CONNECTOR_EXCLUSION_V1
    if _n55a_is_internal_subsystem_connector(record):
        return (
            False,
            "internal_subsystem_connector_expanded_rows_not_external_exchange",
            "lci_sg_internal_subsystem_connector_excluded",
        )

    if bool(sem.get("is_foreground_connector")):
        return False, "foreground_connector", "lci_sg_foreground_connector_excluded"
    if bool(sem.get("is_target_product")):
        return False, "target_product_output", "lci_sg_target_product_excluded"
    if bool(sem.get("is_biosphere_emission")) or _n58d_is_land_transformation_biosphere(record):
        # Biosphere exchanges are not technosphere provider mappings, but they
        # must remain calculation-eligible so the existing biosphere mapping
        # path can append them to the BW2 bundle. Do this before generic
        # output/co-product exclusion so direct emissions and land transformation
        # exchanges are not lost.
        reason = "eligible_land_transformation_biosphere_exchange" if _n58d_is_land_transformation_biosphere(record) else "eligible_biosphere_exchange"
        return True, reason, "lci_sg_biosphere_exchange"
    if bool(sem.get("is_co_product")):
        return False, "co_product_or_product_output", "lci_sg_coproduct_output_excluded"
    if direction == "output":
        return False, "foreground_output_not_external_input", "lci_sg_output_excluded"
    if direction == "input" and _is_zero(amount) and (mode or action):
        return False, "net_external_amount_zero_after_supply_mode_planning", "lci_sg_supply_mode_internal_excluded"
    eligible = bool(mapping.get("eligible_for_database_mapping") or sem.get("is_external_exchange_candidate"))
    if not eligible:
        return False, str(mapping.get("reason") or "not_eligible_for_external_mapping"), "lci_sg_mapping_not_required"
    return True, "eligible_net_external_exchange", "lci_sg_external_exchange"


def _record_to_bundle_record(record: dict[str, Any], index: int) -> dict[str, Any]:
    rid = str(record.get("record_id") or f"row_{index}")
    raw = record.get("raw") if isinstance(record.get("raw"), dict) else {}
    sem = record.get("semantic") if isinstance(record.get("semantic"), dict) else {}
    q = record.get("quantity") if isinstance(record.get("quantity"), dict) else {}
    norm = q.get("normalized") if isinstance(q.get("normalized"), dict) else {}
    supply = record.get("supply_mode") if isinstance(record.get("supply_mode"), dict) else {}
    mapping = record.get("mapping") if isinstance(record.get("mapping"), dict) else {}
    audit = record.get("audit") if isinstance(record.get("audit"), dict) else {}
    amount, unit = _record_amount_unit(record)
    include, reason, route = _mapping_decision(record, amount)

    flow_name = str(sem.get("flow_name_canonical") or raw.get("flow_name") or rid)
    direction = str(sem.get("direction") or raw.get("direction") or "input")
    flow_type = str(raw.get("flow_type") or sem.get("flow_family") or "material")
    category = str(raw.get("category") or sem.get("category") or "")
    stage = str(raw.get("stage") or "unspecified")
    process_name = str(raw.get("process_name") or stage)

    semantic_contract = _n56_build_semantic_contract(record, rid, flow_name, include, reason, route)

    metadata = {
        "semantic_contract": semantic_contract,
        "lci_sg": {
            "schema_version": "lci_semantic_graph_v1",
            "record_id": rid,
            "mapping_eligible": include,
            "mapping_route": route,
            "mapping_exclusion_reason": reason if not include else None,
            "net_external_amount": amount,
            "net_external_unit": unit,
        },
        "raw_row": {
            "record_id": rid,
            "flow_name": raw.get("flow_name") or flow_name,
            "stage": raw.get("stage") or stage,
            "process_name": raw.get("process_name") or process_name,
            "direction": raw.get("direction") or direction,
            "flow_type": raw.get("flow_type") or flow_type,
            "category": raw.get("category") or category,
            "value": raw.get("amount"),
            "units": raw.get("unit"),
            "notes": raw.get("notes"),
        },
        "normalization_audit": {
            "record_id": rid,
            "flow_name": flow_name,
            "status": norm.get("status"),
            "target_functional_unit": norm.get("per"),
            "normalized_amount": norm.get("amount"),
            "normalized_unit": norm.get("unit"),
        },
        "supply_mode_planning": {
            "record_id": rid,
            "supply_mode": supply.get("mode"),
            "recommended_action": supply.get("recommended_action"),
            "linked_records": supply.get("linked_records") or [],
            "confidence": supply.get("confidence"),
            "assumption_required": supply.get("assumption_required"),
            "requires_user_review_later": supply.get("requires_user_review_later"),
        },
        "lci_sg_mapping": mapping,
        "audit": audit,
        "calculation_policy": {
            "include_in_mapping": semantic_contract["mapping_eligible"],
            "include_in_calculation": semantic_contract["requires_calculation"],
            "calculation_route": route,
            "mapping_quality": mapping.get("mapping_quality") if include else "not_external_technosphere_input",
            "risk_level": mapping.get("risk_level"),
            "policy_source": "lci_semantic_graph_v1_executor",
            "veto_reason": None if include else reason,
        },
    }
    is_contract_excluded = not bool(semantic_contract["mapping_eligible"]) and not bool(semantic_contract["biosphere_route"])
    is_n55a_internal_connector = route == "lci_sg_internal_subsystem_connector_excluded"

    return {
        "record_id": rid,
        "stage": stage,
        "flow_name": flow_name,
        "flow_type": flow_type,
        "category": category,
        "direction": direction,
        "amount": f"{amount:.12g}",
        "unit": unit,
        "process_name": process_name,
        "notes": raw.get("notes") or "",
        "semantic_contract": semantic_contract,
        "record_role": semantic_contract["record_role"],
        "semantic_class": semantic_contract["semantic_class"],
        "mapping_eligible": semantic_contract["mapping_eligible"],
        "requires_provider": semantic_contract["requires_provider"],
        "requires_calculation": semantic_contract["requires_calculation"],
        "role_hint": "foreground_internal_subsystem_connector" if is_n55a_internal_connector else semantic_contract["record_role"],
        "review_state": "lci_sg_internal_or_structural_excluded" if is_contract_excluded else "",
        "object_type": "lci_sg_excluded_non_external_exchange" if is_contract_excluded else "",
        "metadata": metadata,
    }


def build_bundle_from_lci_sg(graph: dict[str, Any], *, output: Path) -> dict[str, Any]:
    if graph.get("schema_version") != "lci_semantic_graph_v1":
        raise SystemExit("Unsupported or missing schema_version; expected lci_semantic_graph_v1")
    records = graph.get("records") if isinstance(graph.get("records"), list) else []
    product = graph.get("product") if isinstance(graph.get("product"), dict) else {}
    fu = graph.get("functional_unit") if isinstance(graph.get("functional_unit"), dict) else {}
    resolved = fu.get("resolved") if isinstance(fu.get("resolved"), dict) else {}
    scope = graph.get("goal_and_scope") if isinstance(graph.get("goal_and_scope"), dict) else {}
    out_records = [_record_to_bundle_record(r, i) for i, r in enumerate(records, start=1) if isinstance(r, dict)]
    include_count = sum(1 for r in out_records if ((r.get("metadata") or {}).get("calculation_policy") or {}).get("include_in_mapping"))
    excluded_count = len(out_records) - include_count
    bundle = {
        "metadata": {
            "bundle_created_by": "src.lci_sg.execute_lci_semantic_graph",
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source_semantic_graph_schema": graph.get("schema_version"),
            "source_semantic_graph_status": (graph.get("metadata") or {}).get("status"),
            "run_tag": (graph.get("metadata") or {}).get("run_tag"),
            "mapping_input_mode": "lci_sg_net_external_exchanges",
            "records_total": len(out_records),
            "records_eligible_for_external_mapping": include_count,
            "records_excluded_before_mapping": excluded_count,
        },
        "structured_lci": {
            "product_name": product.get("name"),
            "functional_unit": resolved.get("node") or resolved.get("display") or fu.get("display") or "",
            "functional_unit_decision": fu,
            "system_boundary": scope.get("system_boundary"),
            "records": out_records,
            "metadata": {
                "lci_semantic_graph_v1": {
                    "assumption_count": len(graph.get("assumptions") or []),
                    "review_item_count": len(graph.get("review_items") or []),
                    "result_class": (graph.get("validity") or {}).get("result_class"),
                }
            },
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    return bundle


def main() -> None:
    ap = argparse.ArgumentParser(description="Execute LCI-SG v1 planning artifact into deterministic downstream pipeline inputs.")
    ap.add_argument("--input", required=True, help="LCI Semantic Graph v1 JSON")
    ap.add_argument("--output-bundle", required=True, help="Pipeline bundle JSON derived from LCI-SG net external exchanges")
    ap.add_argument("--summary", help="Optional execution summary JSON")
    args = ap.parse_args()

    graph = _read_json(args.input)
    bundle = build_bundle_from_lci_sg(graph, output=Path(args.output_bundle))
    md = bundle.get("metadata") or {}
    summary = {
        "input": args.input,
        "output_bundle": args.output_bundle,
        "records_total": md.get("records_total"),
        "records_eligible_for_external_mapping": md.get("records_eligible_for_external_mapping"),
        "records_excluded_before_mapping": md.get("records_excluded_before_mapping"),
        "mapping_input_mode": md.get("mapping_input_mode"),
    }
    if args.summary:
        p = Path(args.summary)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("LCI-SG execution bundle written:", args.output_bundle)
    print("  records_total:", summary["records_total"])
    print("  records_eligible_for_external_mapping:", summary["records_eligible_for_external_mapping"])
    print("  records_excluded_before_mapping:", summary["records_excluded_before_mapping"])


if __name__ == "__main__":
    main()

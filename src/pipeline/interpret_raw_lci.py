from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

from src.input_ingestion.lci_semantic_planner import build_semantic_plan
from src.mapping.category_policies import (
    looks_like_bio_process_input,
    looks_like_commodity_chemical,
    looks_like_energy_carrier,
    looks_like_nutrient,
    looks_like_transport_service,
)


CANONICAL_COLUMNS = [
    "record_id",
    "stage",
    "flow_name",
    "flow_type",
    "category",
    "direction",
    "amount",
    "unit",
    "process_name",
    "notes",
    "source_basis",
    "metadata",
]


COLUMN_ALIASES = {
    "record_id": ["record_id", "id", "row_id", "record"],
    "stage": ["stage", "life_cycle_stage", "lifecycle_stage", "process_stage", "section"],
    "flow_name": ["flow_name", "flow", "name", "item", "input", "output", "exchange", "flow"],
    "flow_type": ["flow_type", "type", "category", "exchange_type"],
    "category": ["category", "compartment", "subcompartment", "environmental_compartment"],
    "direction": ["direction", "io", "input_output", "exchange_direction"],
    "amount": ["amount", "value", "quantity", "qty"],
    "unit": ["unit", "units"],
    "process_name": ["process_name", "process", "activity", "operation"],
    "notes": ["notes", "note", "comment", "comments", "description"],
    "source_basis": ["source_basis", "basis", "reference_basis", "per", "denominator"],
    "metadata": ["metadata", "meta"],
}


def _norm_key(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())


def _read_csv(path: str | Path) -> tuple[list[dict[str, Any]], list[str]]:
    p = Path(path)
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = [dict(r) for r in reader]
        fieldnames = list(reader.fieldnames or [])
    return rows, fieldnames


def _write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(CANONICAL_COLUMNS)
    extra = []
    for row in rows:
        for k in row.keys():
            if k not in fieldnames and k not in extra:
                extra.append(k)
    fieldnames.extend(extra)

    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            safe = {}
            for k in fieldnames:
                value = row.get(k, "")
                if isinstance(value, (dict, list)):
                    safe[k] = json.dumps(value, ensure_ascii=False)
                else:
                    safe[k] = value
            writer.writerow(safe)


def _write_json(path: str | Path, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _column_map(fieldnames: list[str]) -> dict[str, str]:
    norm_to_original = {_norm_key(c): c for c in fieldnames}
    out = {}

    for target, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            key = _norm_key(alias)
            if key in norm_to_original:
                out[target] = norm_to_original[key]
                break

    return out


def _infer_direction(flow_name: str, flow_type: str, raw_direction: str) -> str:
    d = _clean(raw_direction).lower()
    ft = _clean(flow_type).lower()
    fn = _clean(flow_name).lower()

    if d in {"input", "output", "emission"}:
        return d

    if (
        ft in {"elementary_flow", "elementary flow", "biosphere", "direct_emission", "environmental_emission"}
        or "emission" in ft
        or ft.startswith("emission_")
        or ft.endswith("_emission")
    ):
        return "emission"

    if "emission" in ft or "emission" in fn or fn in {"co2", "co₂", "n2o", "n₂o", "ch4", "ch₄"}:
        return "emission"

    if "co_product" in ft or "co-product" in fn or "co product" in fn:
        return "output"

    if "product" in ft or "main product" in fn:
        return "output"

    return "input"


def _infer_flow_type(flow_name: str, raw_type: str, direction: str, unit: str) -> str:
    ft = _clean(raw_type).lower()
    fn = _clean(flow_name).lower()
    u = _clean(unit).lower()

    if ft:
        if ft in {"elementary flow", "elementary-flow"}:
            return "elementary_flow"
        if ft in {"co-product", "coproduct"}:
            return "co_product"
        return ft

    if direction == "emission" or "emission" in fn:
        return "emission"

    if "co-product" in fn or "co product" in fn or "coproduct" in fn:
        return "co_product"

    if direction == "output":
        return "product"

    if looks_like_transport_service(fn, unit=u, flow_type=ft) or u in {"miles", "mile", "km"}:
        return "transport"

    if looks_like_energy_carrier(fn):
        # Keep legacy output vocabulary: electricity/power rows are "energy",
        # combustible carriers are "fuel".
        return "energy" if any(x in fn for x in ["electricity", "power", "heat", "steam"]) else "fuel"

    if looks_like_nutrient(fn):
        return "nutrient"

    if looks_like_commodity_chemical(fn) or looks_like_bio_process_input(fn):
        return "chemical"

    return "material"


def _basis_from_unit(unit: str) -> str:
    unit = _clean(unit)
    if "/" in unit:
        return unit.split("/", 1)[1].strip()
    return ""


def _canonicalize_rows(
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    cmap = _column_map(fieldnames)
    warnings = []
    errors = []

    if "flow_name" not in cmap:
        errors.append("Missing required flow_name-like column.")
    if "amount" not in cmap:
        errors.append("Missing required amount-like column.")
    if "unit" not in cmap:
        errors.append("Missing required unit-like column.")

    canonical_rows = []

    for i, row in enumerate(rows, start=1):
        record_id = _clean(row.get(cmap.get("record_id", ""), "")) or f"row_{i}"
        flow_name = _clean(row.get(cmap.get("flow_name", ""), ""))
        amount = _clean(row.get(cmap.get("amount", ""), ""))
        unit = _clean(row.get(cmap.get("unit", ""), ""))

        stage = _clean(row.get(cmap.get("stage", ""), "")) or "unspecified_stage"
        process_name = _clean(row.get(cmap.get("process_name", ""), "")) or stage
        raw_type = _clean(row.get(cmap.get("flow_type", ""), ""))
        raw_category = _clean(row.get(cmap.get("category", ""), ""))
        raw_direction = _clean(row.get(cmap.get("direction", ""), ""))
        notes = _clean(row.get(cmap.get("notes", ""), ""))
        source_basis = _clean(row.get(cmap.get("source_basis", ""), "")) or _basis_from_unit(unit)

        direction = _infer_direction(flow_name, " ".join(x for x in [raw_type, raw_category] if x), raw_direction)
        flow_type = _infer_flow_type(flow_name, raw_type, direction, unit)

        metadata_raw = row.get(cmap.get("metadata", ""), "")
        metadata = {}
        if metadata_raw:
            try:
                parsed = json.loads(str(metadata_raw))
                metadata = parsed if isinstance(parsed, dict) else {"raw_metadata": metadata_raw}
            except Exception:
                metadata = {"raw_metadata": metadata_raw}

        metadata["raw_row"] = row
        metadata["raw_column_map"] = cmap

        canonical_rows.append(
            {
                "record_id": record_id,
                "stage": stage,
                "flow_name": flow_name,
                "flow_type": flow_type,
                "category": raw_category,
                "direction": direction,
                "amount": amount,
                "unit": unit,
                "process_name": process_name,
                "notes": notes,
                "source_basis": source_basis,
                "metadata": metadata,
            }
        )

    return canonical_rows, warnings, errors


def _count_plan_records(plan: dict[str, Any]) -> dict[str, int]:
    sb = plan.get("system_boundary_guidance") or {}
    return {
        "input_records": len(sb.get("input_records") or []),
        "product_output_records": len(sb.get("product_output_records") or []),
        "co_product_records": len(sb.get("co_product_records") or []),
        "direct_emission_records": len(sb.get("direct_emission_records") or []),
        "transport_records": len(sb.get("transport_records") or []),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--semantic-plan", required=True)
    parser.add_argument("--input-kind", default="csv", choices=["csv", "pdf", "image", "text"])
    parser.add_argument("--product-name", default=None)
    parser.add_argument("--functional-unit", default=None)
    parser.add_argument("--system-boundary", default=None)
    parser.add_argument("--use-llm", action="store_true")
    args = parser.parse_args()

    if args.input_kind != "csv":
        raise SystemExit(
            f"ERROR: input-kind={args.input_kind} is not implemented yet. "
            "Current interpreter supports CSV only."
        )

    raw_rows, fieldnames = _read_csv(args.input)
    canonical_rows, validation_warnings, validation_errors = _canonicalize_rows(raw_rows, fieldnames)

    semantic_plan = build_semantic_plan(
        canonical_rows,
        product_name=args.product_name,
        functional_unit=args.functional_unit,
        system_boundary=args.system_boundary,
        input_kind=args.input_kind,
        use_llm=bool(args.use_llm),
    )

    plan_meta = semantic_plan.get("metadata") if isinstance(semantic_plan.get("metadata"), dict) else {}
    llm_used = bool(semantic_plan.get("llm_used") or plan_meta.get("llm_used"))
    llm_requested = bool(semantic_plan.get("llm_requested") or plan_meta.get("llm_requested") or args.use_llm)

    product_context = semantic_plan.get("product_context") or {}
    inventory_context = semantic_plan.get("inventory_context") or {}
    allocation_guidance = semantic_plan.get("allocation_guidance") or {}

    report = {
        "input": args.input,
        "output_csv": args.output,
        "semantic_plan": args.semantic_plan,
        "input_kind": args.input_kind,
        "used_llm_requested": llm_requested,
        "llm_used": llm_used,
        "llm_client": plan_meta.get("llm_client"),
        "llm_provider": plan_meta.get("llm_provider"),
        "llm_model": plan_meta.get("llm_model"),
        "llm_failure_reason": semantic_plan.get("llm_failure_reason") or plan_meta.get("llm_failure_reason"),
        "product_name": product_context.get("product_name"),
        "functional_unit": product_context.get("functional_unit"),
        "functional_unit_type": product_context.get("functional_unit_type"),
        "product_family": product_context.get("product_family"),
        "system_boundary": product_context.get("system_boundary"),
        "inventory_basis_type": inventory_context.get("inventory_basis_type"),
        "normalization_strategy": inventory_context.get("normalization_strategy"),
        "allocation_recommendation": allocation_guidance,
        "records_total": len(canonical_rows),
        "validation_errors": validation_errors,
        "validation_warnings": validation_warnings,
        "semantic_record_counts": _count_plan_records(semantic_plan),
    }

    _write_csv(args.output, canonical_rows)
    _write_json(args.report, report)
    _write_json(args.semantic_plan, semantic_plan)

    print("Raw LCI interpretation complete")
    print("  input:", args.input)
    print("  output_csv:", args.output)
    print("  report_json:", args.report)
    print("  semantic_plan:", args.semantic_plan)
    print("  used_llm_requested:", report["used_llm_requested"])
    print("  llm_used:", report["llm_used"])
    print("  llm_client:", report.get("llm_client"))
    print("  llm_provider:", report.get("llm_provider"))
    print("  llm_model:", report.get("llm_model"))
    if report.get("llm_failure_reason"):
        print("  llm_failure_reason:", report.get("llm_failure_reason"))
    print("  product_name:", report.get("product_name"))
    print("  functional_unit:", report.get("functional_unit"))
    print("  functional_unit_type:", report.get("functional_unit_type"))
    print("  product_family:", report.get("product_family"))
    print("  system_boundary:", report.get("system_boundary"))
    print("  inventory_basis_type:", report.get("inventory_basis_type"))
    print("  normalization_strategy:", report.get("normalization_strategy"))
    print("  allocation_recommendation:", report.get("allocation_recommendation"))
    print("  records_total:", report.get("records_total"))
    print("  validation_errors:", len(validation_errors))
    print("  validation_warnings:", len(validation_warnings))


if __name__ == "__main__":
    main()

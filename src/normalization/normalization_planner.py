"""LLM-guided generic normalization planner and executor.

This module consumes the upstream semantic_plan.json. The plan provides
machine-readable guidance; this module validates and executes normalization via
a generic conversion graph.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from src.normalization.conversion_graph import ConversionEdge, ConversionGraph
    from src.normalization.unit_basis_parser import parse_functional_unit, parse_ratio_unit
except Exception:  # pragma: no cover
    from normalization.conversion_graph import ConversionEdge, ConversionGraph
    from normalization.unit_basis_parser import parse_functional_unit, parse_ratio_unit


PASSTHROUGH_DIRECTIONS = {"output", "emission"}


def normalize_records_with_semantic_plan(
    records: List[Dict[str, Any]],
    *,
    functional_unit: str,
    semantic_plan: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fu = parse_functional_unit(functional_unit)
    semantic_plan = semantic_plan or {}
    graph = _build_graph_from_semantic_plan(records, fu, semantic_plan)

    normalized: List[Dict[str, Any]] = []
    normalized_records: List[Dict[str, Any]] = []
    passthrough_records: List[Dict[str, Any]] = []
    failed_records: List[Dict[str, Any]] = []
    issues: List[Dict[str, Any]] = []

    for idx, record in enumerate(records, start=1):
        r = dict(record)
        rid = str(r.get("record_id") or f"row_{idx}")
        flow = str(r.get("flow_name") or "").strip()
        raw_unit = str(r.get("unit") or "").strip()
        amount = _safe_float(r.get("amount"))
        direction = str(r.get("direction") or "").lower().strip()
        ftype = str(r.get("flow_type") or "").lower().strip()
        parsed = parse_ratio_unit(raw_unit)

        metadata = _metadata_dict(r)
        metadata.setdefault("normalization_audit", {})
        metadata["normalization_audit"].update({
            "target_functional_unit": functional_unit,
            "semantic_plan_version": semantic_plan.get("semantic_plan_version"),
            "normalization_strategy": semantic_plan.get("inventory_context", {}).get("normalization_strategy", "conversion_graph"),
            "raw_amount": amount,
            "raw_unit": raw_unit,
            "raw_denominator_basis": parsed.denominator_basis,
        })

        if amount is None:
            failed_records.append({"record_id": rid, "flow_name": flow, "reason": "amount_not_numeric", "raw_amount": r.get("amount")})
            metadata["normalization_audit"].update({"status": "failed", "reason": "amount_not_numeric"})
            r["metadata"] = json.dumps(metadata, ensure_ascii=False)
            normalized.append(r)
            continue

        if parsed.is_ratio:
            basis = parsed.denominator_basis
            path = graph.factor_per_fu(basis or "")
            if path is None:
                failed_records.append({
                    "record_id": rid,
                    "flow_name": flow,
                    "reason": "missing_conversion_path",
                    "required_basis": basis,
                    "raw_unit": raw_unit,
                })
                metadata["normalization_audit"].update({
                    "status": "failed",
                    "reason": "missing_conversion_path",
                    "required_basis": basis,
                })
                r["metadata"] = json.dumps(metadata, ensure_ascii=False)
                normalized.append(r)
                continue
            norm_amount = amount * path.factor_per_functional_unit
            r["amount"] = _format_number(norm_amount)
            r["unit"] = parsed.normalized_output_unit
            r["source_basis"] = functional_unit
            metadata["normalization_audit"].update({
                "status": "normalized",
                "method": "conversion_graph",
                "basis_per_functional_unit": path.factor_per_functional_unit,
                "conversion_path": path.to_dict(),
                "normalized_amount": norm_amount,
                "normalized_unit": parsed.normalized_output_unit,
            })
            normalized_records.append({
                "record_id": rid,
                "flow_name": flow,
                "raw_amount": amount,
                "raw_unit": raw_unit,
                "normalized_amount": norm_amount,
                "normalized_unit": parsed.normalized_output_unit,
                "basis_per_functional_unit": path.factor_per_functional_unit,
                "required_basis": basis,
            })
            issues.append({"level": "info", "record_id": rid, "flow_name": flow, "message": f"Normalized using conversion graph: {amount} {raw_unit} -> {norm_amount:g} {parsed.normalized_output_unit} per {functional_unit}."})
        else:
            # If the record is already simple-unit and source_basis/FU indicates it is per target FU, pass through.
            r["source_basis"] = functional_unit if not r.get("source_basis") else r.get("source_basis")
            metadata["normalization_audit"].update({
                "status": "passthrough",
                "reason": "simple_unit_or_already_normalized",
                "normalized_amount": amount,
                "normalized_unit": parsed.normalized_output_unit,
            })
            passthrough_records.append({"record_id": rid, "flow_name": flow, "amount": amount, "unit": raw_unit})

        r["metadata"] = json.dumps(metadata, ensure_ascii=False)
        normalized.append(r)

    report = {
        "normalization_report_version": "llm_guided_conversion_graph_normalization_v1",
        "target_functional_unit": functional_unit,
        "functional_unit_parsed": fu.to_dict(),
        "semantic_plan_used": bool(semantic_plan),
        "semantic_plan_version": semantic_plan.get("semantic_plan_version"),
        "product_context": semantic_plan.get("product_context"),
        "inventory_context": semantic_plan.get("inventory_context"),
        "graph": graph.to_dict(),
        "records_in": len(records),
        "records_out": len(normalized),
        "normalized_records_count": len(normalized_records),
        "passthrough_records_count": len(passthrough_records),
        "failed_records_count": len(failed_records),
        "normalized_records": normalized_records,
        "passthrough_records": passthrough_records,
        "failed_records": failed_records,
        "issues": issues,
        "missing_relations": semantic_plan.get("normalization_guidance", {}).get("missing_conversion_relations", []),
        "allocation_guidance": semantic_plan.get("allocation_guidance"),
    }
    return normalized, report


def normalize_csv_with_semantic_plan(input_csv: str, output_csv: str, report_json: str, functional_unit: str, semantic_plan_path: Optional[str] = None) -> Dict[str, Any]:
    records = _read_csv(input_csv)
    semantic_plan = _read_json(semantic_plan_path) if semantic_plan_path else {}
    normalized, report = normalize_records_with_semantic_plan(records, functional_unit=functional_unit, semantic_plan=semantic_plan)
    _write_csv(output_csv, normalized)
    Path(report_json).parent.mkdir(parents=True, exist_ok=True)
    Path(report_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _build_graph_from_semantic_plan(records: List[Dict[str, Any]], fu: Any, semantic_plan: Dict[str, Any]) -> ConversionGraph:
    graph = ConversionGraph(target_node=fu.node, target_amount_per_fu=fu.amount)
    candidate_relations = semantic_plan.get("normalization_guidance", {}).get("candidate_conversion_relations") or []

    # 1) Add relations from semantic plan.
    for rel in candidate_relations:
        edge = _edge_from_relation(rel)
        if edge:
            try:
                graph.add_edge(edge)
            except Exception:
                pass

    # 2) Fallback: extract all ratio-unit records as candidate edges.
    existing = {(e.from_node.lower(), e.to_node.lower(), e.source_record_id) for e in graph.edges}
    for r in records:
        unit = str(r.get("unit") or "")
        amount = _safe_float(r.get("amount"))
        parsed = parse_ratio_unit(unit)
        if not parsed.is_ratio or amount is None:
            continue
        to_node = f"{parsed.numerator_unit} {str(r.get('flow_name') or '').strip()}".strip()
        from_node = parsed.denominator_basis or ""
        key = (from_node.lower(), to_node.lower(), str(r.get("record_id") or ""))
        if key in existing:
            continue
        role = "rule_fallback_ratio_relation"
        direction = str(r.get("direction") or "").lower()
        ftype = str(r.get("flow_type") or "").lower()
        if direction == "output" and ftype in {"product", "co_product"}:
            role = "output_relation"
        elif direction == "emission" or ftype == "emission":
            role = "emission_intensity_relation"
        edge = ConversionEdge(
            from_node=from_node,
            to_node=to_node,
            factor=amount,
            source_record_id=str(r.get("record_id") or ""),
            source_flow_name=str(r.get("flow_name") or ""),
            source_unit=unit,
            role=role,
            confidence="medium",
            source="rule_fallback_extracted_from_ratio_unit",
        )
        try:
            graph.add_edge(edge)
        except Exception:
            pass
    return graph


def _edge_from_relation(rel: Dict[str, Any]) -> Optional[ConversionEdge]:
    try:
        from_node = rel.get("from_node") or rel.get("from")
        to_node = rel.get("to_node") or rel.get("to")
        factor = rel.get("factor")
        if from_node is None or to_node is None or factor is None:
            return None
        return ConversionEdge(
            from_node=str(from_node),
            to_node=str(to_node),
            factor=float(factor),
            source_record_id=str(rel.get("source_record_id") or rel.get("source_record") or "") or None,
            source_flow_name=rel.get("source_flow_name") or rel.get("source_record_hint"),
            source_unit=rel.get("raw_unit") or rel.get("source_unit"),
            role=rel.get("role"),
            confidence=rel.get("confidence", "medium"),
            source=rel.get("source", "semantic_plan"),
        )
    except Exception:
        return None


def _metadata_dict(record: Dict[str, Any]) -> Dict[str, Any]:
    meta = record.get("metadata")
    if isinstance(meta, dict):
        return dict(meta)
    if isinstance(meta, str) and meta.strip():
        try:
            obj = json.loads(meta)
            return obj if isinstance(obj, dict) else {"raw_metadata": meta}
        except Exception:
            return {"raw_metadata": meta}
    return {}


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None or str(value).strip() == "":
            return None
        return float(str(value).replace(",", ""))
    except Exception:
        return None


def _format_number(value: float) -> str:
    return f"{value:.12g}"


def _read_csv(path: str) -> List[Dict[str, Any]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_json(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))

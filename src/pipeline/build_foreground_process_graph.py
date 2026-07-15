#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from src.pipeline.normalize_original_lci_csv import (
    _canonical_text,
    _derive_basis_relations,
    _display_text,
    _is_coproduct_record,
    _is_structural_output_relation,
    _load_csv,
    _parse_functional_unit,
    _parse_ratio_unit,
    _read_json,
    _record_display_node,
    _record_node_key,
    _safe_float,
    _write_json,
)


def _role_from_structure(row: dict[str, Any], fu: dict[str, Any], connector_ids: set[str]) -> str:
    """Classify a row from structural columns only.

    This deliberately avoids flow-specific patches such as a specific named intermediate flow. A record becomes a foreground connector only when the
    conversion graph uses its output relation as an internal bridge.
    """
    rid = str(row.get("record_id") or "")
    role_hint = _canonical_text(row.get("role_hint"))
    direction = _canonical_text(row.get("direction"))
    flow_type = _canonical_text(row.get("flow_type"))

    if rid in connector_ids:
        return "foreground_connector"
    if "co_product" in role_hint or "coproduct" in role_hint or "co-product" in role_hint:
        return "co_product_output"
    if "target_product" in role_hint:
        return "target_product_output"
    if "emission" in role_hint or "emission" in flow_type:
        return "biosphere_or_direct_emission"
    if direction == "output":
        if "product" in flow_type or "output" in flow_type or "biomass" in flow_type:
            return "structural_output"
    return "external_technosphere_input"


def _build_node_index(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    nodes: dict[str, dict[str, Any]] = {}
    for rec in records:
        node_key = rec.get("node_key")
        if not node_key:
            continue
        node = nodes.setdefault(
            node_key,
            {
                "node_key": node_key,
                "display_node": rec.get("display_node"),
                "flow_name": rec.get("flow_name"),
                "unit": (rec.get("ratio_parse") or {}).get("numerator_unit"),
                "record_ids": [],
                "roles": [],
                "produced_by_records": [],
                "parameterized_by_records": [],
            },
        )
        rid = rec.get("record_id")
        if rid and rid not in node["record_ids"]:
            node["record_ids"].append(rid)
        role = rec.get("graph_role")
        if role and role not in node["roles"]:
            node["roles"].append(role)
        if _canonical_text(rec.get("direction")) == "output":
            node["produced_by_records"].append(rid)
        else:
            node["parameterized_by_records"].append(rid)
    return nodes


def _trace_conversion_chains(edges: list[dict[str, Any]], target_node_key: str | None) -> list[dict[str, Any]]:
    """Return auditable foreground conversion-chain edges.

    This is not a graph solver; the solver is in normalize_original_lci_csv.
    Here we expose the structural conversion edges that made the normalization
    possible, excluding ordinary external exchange rows. This avoids flow-name
    assumptions and avoids cycles from bidirectional yield equations.
    """
    structural_kinds = {
        "target_product_output_relation",
        "inverse_output_relation",
        "structural_output_relation",
    }
    chain_edges = [e for e in edges if isinstance(e, dict) and e.get("kind") in structural_kinds]
    if not chain_edges:
        return []
    return [
        {
            "chain_type": "solved_structural_conversion_edges",
            "end_node_key": target_node_key,
            "edges": chain_edges,
        }
    ]

def _connector_ids_from_edges(edges: list[dict[str, Any]]) -> set[str]:
    """Foreground connectors are output/yield rows used in reverse by the graph.

    This is the key fully structure-driven rule: the record is not marked as a
    connector because of its name, but because it was necessary to bridge a known
    downstream product basis to an upstream production basis.
    """
    out: set[str] = set()
    for e in edges:
        if not isinstance(e, dict):
            continue
        if e.get("kind") == "inverse_output_relation" and e.get("record_id"):
            out.add(str(e.get("record_id")))
    return out


def build_graph(rows: list[dict[str, Any]], functional_unit: str, semantic_plan: dict[str, Any]) -> dict[str, Any]:
    fu = _parse_functional_unit(functional_unit)
    per_fu, edges, issues = _derive_basis_relations(rows, fu, semantic_plan)
    connector_ids = _connector_ids_from_edges(edges)

    records: list[dict[str, Any]] = []
    for row in rows:
        parsed = _parse_ratio_unit(row.get("unit") or row.get("units") or "", row.get("denominator_flow"))
        numerator_unit = parsed.get("numerator_unit") or ""
        rid = str(row.get("record_id") or "")
        graph_role = _role_from_structure(row, fu, connector_ids)
        records.append(
            {
                "record_id": rid,
                "flow_name": row.get("flow_name") or row.get("input"),
                "stage": row.get("stage"),
                "process_name": row.get("process_name") or row.get("unit_process"),
                "direction": row.get("direction"),
                "flow_type": row.get("flow_type"),
                "role_hint": row.get("role_hint"),
                "graph_role": graph_role,
                "amount": _safe_float(row.get("amount")) if "amount" in row else _safe_float(row.get("value")),
                "unit": row.get("unit") or row.get("units"),
                "denominator_flow": row.get("denominator_flow"),
                "ratio_parse": parsed,
                "node_key": _record_node_key(row, numerator_unit),
                "display_node": _record_display_node(row, numerator_unit),
                "is_foreground_connector": rid in connector_ids,
                "is_structural_output_relation": _is_structural_output_relation(row, fu),
                "is_coproduct": _is_coproduct_record(row),
            }
        )

    nodes = _build_node_index(records)
    conversion_chains = _trace_conversion_chains(edges, fu.get("node_key"))

    return {
        "graph_backend": "structure_driven_foreground_process_graph_v2_no_flow_specific_patches",
        "target_functional_unit": functional_unit,
        "functional_unit_parse": fu,
        "semantic_plan_used": bool(semantic_plan),
        "records_total": len(rows),
        "nodes": list(nodes.values()),
        "records": records,
        "conversion_edges": edges,
        "conversion_chains_to_functional_unit": conversion_chains,
        "basis_amounts_per_functional_unit": per_fu,
        "foreground_connector_record_ids": sorted(connector_ids),
        "issues": issues,
        "design_note": (
            "Foreground connectors and conversion chains are inferred from structural table fields, "
            "ratio units, output roles, and graph closure. No record_id or flow-name-specific patches are used."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a structure-driven foreground process graph from interpreted LCI CSV.")
    ap.add_argument("--input", required=True, help="Interpreted LCI CSV")
    ap.add_argument("--functional-unit", required=True)
    ap.add_argument("--semantic-plan", default=None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    rows, _ = _load_csv(args.input)
    semantic_plan = _read_json(args.semantic_plan)
    graph = build_graph(rows, args.functional_unit, semantic_plan)
    _write_json(args.output, graph)

    print("Foreground process graph built")
    print("  output:", args.output)
    print("  graph_backend:", graph.get("graph_backend"))
    print("  records_total:", graph.get("records_total"))
    print("  conversion_edges:", len(graph.get("conversion_edges") or []))
    print("  conversion_chains_to_functional_unit:", len(graph.get("conversion_chains_to_functional_unit") or []))
    print("  foreground_connector_record_ids:", graph.get("foreground_connector_record_ids"))
    for e in graph.get("conversion_edges", []):
        if e.get("kind") == "target_functional_unit":
            continue
        print(f"    - {e.get('from_node')} -> {e.get('to_node')}: {e.get('factor')} | {e.get('kind')} | {e.get('flow_name')}")


if __name__ == "__main__":
    main()

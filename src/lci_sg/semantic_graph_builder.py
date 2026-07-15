#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from src.mapping.category_policies import agrochemical_proxy_policy, looks_like_agrochemical_or_pesticide
except Exception:  # pragma: no cover
    agrochemical_proxy_policy = None
    looks_like_agrochemical_or_pesticide = None

SCHEMA_VERSION = "lci_semantic_graph_v1"


def _read_json(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _read_csv(path: str | Path | None) -> list[dict[str, Any]]:
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except Exception:
        return None


def _safe_metadata(row: dict[str, Any]) -> dict[str, Any]:
    md = row.get("metadata")
    if isinstance(md, dict):
        return md
    if isinstance(md, str) and md.strip():
        try:
            data = json.loads(md)
            return data if isinstance(data, dict) else {"raw_metadata": md}
        except Exception:
            return {"raw_metadata": md}
    return {}


def _list_from_dict(data: dict[str, Any], keys: list[str]) -> list[dict[str, Any]]:
    for k in keys:
        v = data.get(k)
        if isinstance(v, list):
            return [x for x in v if isinstance(x, dict)]
    return []


def _flatten_records_from_bundle(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    structured = bundle.get("structured_lci") if isinstance(bundle.get("structured_lci"), dict) else {}
    records = structured.get("records") if isinstance(structured.get("records"), list) else []
    return [x for x in records if isinstance(x, dict)]


def _record_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out = {}
    for i, row in enumerate(rows, start=1):
        rid = str(row.get("record_id") or row.get("source_record_id") or f"row_{i}")
        out[rid] = row
    return out


def _supply_record_index(plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if isinstance(plan.get("records"), list):
        records.extend([x for x in plan["records"] if isinstance(x, dict)])
    smp = plan.get("supply_mode_plan") if isinstance(plan.get("supply_mode_plan"), dict) else {}
    if isinstance(smp.get("records"), list):
        records.extend([x for x in smp["records"] if isinstance(x, dict)])
    actions = plan.get("adjustment_actions") if isinstance(plan.get("adjustment_actions"), list) else []
    records.extend([x for x in actions if isinstance(x, dict)])
    idx: dict[str, dict[str, Any]] = {}
    for r in records:
        rid = str(r.get("record_id") or "")
        if rid:
            merged = dict(idx.get(rid) or {})
            merged.update(r)
            idx[rid] = merged
    return idx


def _mapping_index(mapping: dict[str, Any]) -> dict[str, dict[str, Any]]:
    recs = []
    for key in ["records", "requests", "mapping_records", "items"]:
        if isinstance(mapping.get(key), list):
            recs = [x for x in mapping[key] if isinstance(x, dict)]
            break
    if not recs:
        # Find first nested list with record_id-like entries.
        for v in mapping.values():
            if isinstance(v, list) and any(isinstance(x, dict) and x.get("record_id") for x in v):
                recs = [x for x in v if isinstance(x, dict)]
                break
    return {str(r.get("record_id") or r.get("source_record_id") or ""): r for r in recs if (r.get("record_id") or r.get("source_record_id"))}


def _conversion_edges_from_foreground_graph(graph: dict[str, Any]) -> list[dict[str, Any]]:
    edges = []
    candidates = graph.get("conversion_edges")
    if not isinstance(candidates, list):
        candidates = graph.get("edges")
    if isinstance(candidates, list):
        for i, e in enumerate(candidates, start=1):
            if not isinstance(e, dict):
                continue
            edges.append({
                "edge_id": e.get("edge_id") or f"edge_{i}",
                "from": e.get("from") or e.get("source") or e.get("from_node") or e.get("source_node"),
                "to": e.get("to") or e.get("target") or e.get("to_node") or e.get("target_node"),
                "factor": _safe_float(e.get("factor") or e.get("amount") or e.get("conversion_factor")),
                "relation_type": e.get("relation_type") or e.get("edge_type") or e.get("type"),
                "source": e.get("source") or e.get("source_type") or e.get("evidence_source"),
                "linked_record_id": e.get("record_id") or e.get("linked_record_id"),
                "flow": e.get("flow") or e.get("flow_name"),
                "assumption_required": bool(e.get("assumption_required") or "assumption" in str(e.get("relation_type") or e.get("type") or "").lower()),
            })
    return edges


def _collect_assumptions(*docs: dict[str, Any]) -> list[dict[str, Any]]:
    assumptions: list[dict[str, Any]] = []
    seen = set()
    for doc in docs:
        for key in ["assumptions", "supply_mode_assumptions", "conversion_assumptions"]:
            vals = doc.get(key)
            if isinstance(vals, list):
                for a in vals:
                    if not isinstance(a, dict):
                        continue
                    aid = a.get("assumption_id") or a.get("gap_id") or f"A{len(assumptions)+1:04d}"
                    sig = json.dumps(a, sort_keys=True, ensure_ascii=False)
                    if sig in seen:
                        continue
                    seen.add(sig)
                    b = dict(a)
                    b.setdefault("assumption_id", aid)
                    b.setdefault("requires_user_review_later", True)
                    assumptions.append(b)
        # supply-mode adjustment actions are assumptions when they change external amount.
        actions = doc.get("adjustment_actions") if isinstance(doc.get("adjustment_actions"), list) else []
        for act in actions:
            if not isinstance(act, dict):
                continue
            rid = act.get("record_id")
            old_amt = act.get("old_amount") or act.get("original_amount") or act.get("from_amount")
            new_amt = act.get("new_amount") or act.get("adjusted_amount") or act.get("to_amount")
            if old_amt is None and new_amt is None:
                continue
            a = {
                "assumption_id": f"SUPPLY_{rid or len(assumptions)+1}",
                "type": "foreground_supply_mode_assumption",
                "record_id": rid,
                "description": act.get("reason") or act.get("action") or act.get("recommended_action") or "Foreground supply-mode adjustment applied.",
                "source": "supply_mode_planner",
                "confidence": act.get("confidence") or act.get("supply_mode_confidence"),
                "evidence_level": act.get("evidence_level"),
                "requires_user_review_later": True,
                "affects_result_class": "screening_lca_with_assumption",
            }
            sig = json.dumps(a, sort_keys=True, ensure_ascii=False)
            if sig not in seen:
                seen.add(sig)
                assumptions.append(a)
    # normalize ids
    for i, a in enumerate(assumptions, start=1):
        a.setdefault("assumption_id", f"A{i:03d}")
    return assumptions


def _review_items_from_assumptions(assumptions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for i, a in enumerate(assumptions, start=1):
        topic = a.get("type") or a.get("relation_type") or "assumption"
        rid = a.get("record_id")
        desc = a.get("description") or a.get("action") or a.get("status") or "Review model assumption."
        priority = "high" if str(a.get("confidence") or "").lower() in {"low", "medium"} else "medium"
        items.append({
            "review_id": f"R{i:03d}",
            "priority": priority,
            "topic": topic,
            "record_id": rid,
            "question": f"Review assumption for {rid or 'record'}: {desc}",
            "llm_or_model_recommendation": a.get("status") or a.get("recommended_action") or a.get("action"),
            "default_action_taken": a.get("action") or a.get("status"),
            "impact_sensitivity": a.get("materiality") or a.get("impact_sensitivity"),
        })
    return items



def _norm_text(value: Any) -> str:
    return " ".join(str(value or "").lower().replace("_", " ").split())


def _method_review_items(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Generate method-sensitive review items that do not directly alter results.

    These are intentionally audit/review hints, not hard-coded corrections.
    """
    items: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for rec in records:
        rid = str(rec.get("record_id") or "")
        raw = rec.get("raw") if isinstance(rec.get("raw"), dict) else {}
        sem = rec.get("semantic") if isinstance(rec.get("semantic"), dict) else {}
        mapping = rec.get("mapping") if isinstance(rec.get("mapping"), dict) else {}
        provider = mapping.get("provider") if isinstance(mapping.get("provider"), dict) else {}
        flow = _norm_text(raw.get("flow_name") or sem.get("flow_name_canonical"))
        provider_text = _norm_text(" ".join(str(provider.get(k) or "") for k in ["name", "reference_product", "unit"]))
        risk = _norm_text(mapping.get("risk_level"))

        if ("potassium" in flow or flow in {"k", "k fertilizer"}) and ("k2o" in provider_text or "potassium fertiliser" in provider_text):
            key = (rid, "nutrient_equivalent_unit_semantics")
            if key not in seen:
                seen.add(key)
                items.append({
                    "review_id": f"METHOD_{len(items)+1:03d}",
                    "priority": "high",
                    "topic": "nutrient_equivalent_unit_semantics",
                    "record_id": rid,
                    "question": "Confirm whether the potassium inventory amount is elemental K, K2O-equivalent, or fertilizer product mass before using an ecoinvent provider reported as K2O.",
                    "llm_or_model_recommendation": "treat_as_method_sensitive_until_confirmed",
                    "default_action_taken": "no_amount_change; audit flag only",
                    "impact_sensitivity": "high",
                })

        if "phosphorus" in flow and ("p2o5" in provider_text or "phosphorus fertiliser" in provider_text):
            key = (rid, "nutrient_equivalent_unit_semantics")
            if key not in seen:
                seen.add(key)
                items.append({
                    "review_id": f"METHOD_{len(items)+1:03d}",
                    "priority": "medium",
                    "topic": "nutrient_equivalent_unit_semantics",
                    "record_id": rid,
                    "question": "Confirm whether the phosphorus inventory amount is elemental P, P2O5-equivalent, or fertilizer product mass before using a P2O5 provider.",
                    "llm_or_model_recommendation": "treat_as_method_sensitive_until_confirmed",
                    "default_action_taken": "no_amount_change; audit flag only",
                    "impact_sensitivity": "medium",
                })

        if "cobalt" in flow or (risk == "high" and "cobalt" in provider_text):
            key = (rid, "catalyst_or_critical_material_treatment")
            if key not in seen:
                seen.add(key)
                items.append({
                    "review_id": f"METHOD_{len(items)+1:03d}",
                    "priority": "high",
                    "topic": "catalyst_or_critical_material_treatment",
                    "record_id": rid,
                    "question": "Confirm whether cobalt is a one-pass input, catalyst inventory makeup, or catalyst stock/lifetime allocation. High-risk catalyst/material assumptions can materially affect screening results.",
                    "llm_or_model_recommendation": "review catalyst lifetime/recycling or provider choice",
                    "default_action_taken": "no_amount_change; audit flag only",
                    "impact_sensitivity": "high",
                })

    return items

def build_lci_semantic_graph(
    *,
    product_name: str,
    system_boundary: str,
    functional_unit: str,
    run_tag: str,
    semantic_plan: dict[str, Any],
    interpretation_report: dict[str, Any],
    normalized_rows: list[dict[str, Any]],
    adjusted_rows: list[dict[str, Any]],
    foreground_graph: dict[str, Any],
    normalization_report: dict[str, Any],
    supply_mode_plan: dict[str, Any],
    bundle: dict[str, Any],
    mapping: dict[str, Any],
    conversion_resolution: dict[str, Any],
    governance_report: dict[str, Any],
    result: dict[str, Any],
    validity: dict[str, Any],
) -> dict[str, Any]:
    product_context = semantic_plan.get("product_context") if isinstance(semantic_plan.get("product_context"), dict) else {}
    fu_decision = product_context.get("functional_unit_decision") or (bundle.get("structured_lci", {}) if isinstance(bundle.get("structured_lci"), dict) else {}).get("functional_unit_decision") or interpretation_report.get("functional_unit_decision") or {}
    supply_idx = _supply_record_index(supply_mode_plan)
    mapping_idx = _mapping_index(mapping)
    raw_bundle_idx = _record_index(_flatten_records_from_bundle(bundle))
    adjusted_idx = _record_index(adjusted_rows or normalized_rows)

    records = []
    base_rows = adjusted_rows or normalized_rows or _flatten_records_from_bundle(bundle)
    for i, row in enumerate(base_rows, start=1):
        rid = str(row.get("record_id") or f"row_{i}")
        md = _safe_metadata(row)
        raw_row = md.get("raw_row") if isinstance(md.get("raw_row"), dict) else {}
        audit = md.get("normalization_audit") if isinstance(md.get("normalization_audit"), dict) else {}
        supply = dict(supply_idx.get(rid) or {})
        mapping_rec = dict(mapping_idx.get(rid) or {})
        bundle_rec = raw_bundle_idx.get(rid) or {}
        amount = _safe_float(row.get("amount"))
        raw_amount = _safe_float(raw_row.get("value") or raw_row.get("amount") or audit.get("raw_amount"))
        flow_name = row.get("flow_name") or row.get("name") or raw_row.get("flow_name") or mapping_rec.get("raw_flow_name")
        direction = row.get("direction") or raw_row.get("direction") or bundle_rec.get("direction")
        flow_type = row.get("flow_type") or raw_row.get("flow_type") or bundle_rec.get("flow_type")
        category = row.get("category") or raw_row.get("category") or bundle_rec.get("category")
        is_output = str(direction).lower() == "output"
        role_hint = str(raw_row.get("role_hint") or bundle_rec.get("role_hint") or mapping_rec.get("review_state") or "").lower()
        is_coproduct = "co_product" in role_hint or "co-product" in str(flow_name).lower()
        is_target = "target_product" in role_hint
        is_connector = bool(rid in (foreground_graph.get("foreground_connector_record_ids") or []))
        flow_type_l = str(flow_type or "").lower()
        flow_name_l = str(flow_name or "").lower()
        category_l = str(category or "").lower()
        direction_l = str(direction or "").lower()
        is_biosphere = (
            "biosphere" in str(mapping_rec.get("review_state") or "").lower()
            or "biosphere" in role_hint
            or "emission" in flow_type_l
            or flow_type_l in {"elementary_flow", "elementary flow", "biosphere", "direct_emission", "environmental_emission"}
            or "emission" in category_l
            or direction_l in {"emission", "output_to_environment", "air", "water", "soil"}
            or "emissions" in flow_name_l
            or flow_name_l in {"co2", "carbon dioxide", "ch4", "methane", "n2o", "nitrous oxide"}
        )
        external_candidate = (
            bool(is_biosphere)
            or (str(direction).lower() == "input" and not is_connector and not supply.get("net_external_amount") == 0)
        )
        context_for_family = " ".join(str(x or "") for x in [flow_name, row.get("stage"), row.get("process_name"), row.get("notes"), raw_row.get("notes"), mapping_rec.get("semantic_class")])
        agro_policy = agrochemical_proxy_policy(flow_name, stage=row.get("stage") or raw_row.get("stage"), context=context_for_family) if agrochemical_proxy_policy else {}
        is_agrochemical = bool(agro_policy.get("proxy_allowed")) or bool(looks_like_agrochemical_or_pesticide and looks_like_agrochemical_or_pesticide(context_for_family, stage=row.get("stage") or raw_row.get("stage"), context=context_for_family))
        rec = {
            "record_id": rid,
            "raw": {
                "flow_name": raw_row.get("flow_name") or flow_name,
                "amount": raw_amount,
                "unit": raw_row.get("units") or raw_row.get("unit") or audit.get("raw_unit") or row.get("unit"),
                "stage": raw_row.get("stage") or row.get("stage"),
                "process_name": raw_row.get("process_name") or row.get("process_name"),
                "direction": raw_row.get("direction") or direction,
                "flow_type": raw_row.get("flow_type") or flow_type,
                "category": raw_row.get("category") or category,
                "notes": raw_row.get("notes") or row.get("notes"),
            },
            "semantic": {
                "flow_name_canonical": mapping_rec.get("canonical_flow_name") or flow_name,
                "flow_family": "agrochemical_or_pesticide" if is_agrochemical else (supply.get("carrier") or mapping_rec.get("target_semantic_family") or flow_type),
                "chemical_use_role": "crop_protection" if is_agrochemical else None,
                "flow_role": role_hint or ("foreground_output" if is_output else "foreground_input"),
                "direction": direction,
                "record_kind": audit.get("normalization_type") or ("ratio_record" if audit else None),
                "is_external_exchange_candidate": bool(external_candidate),
                "is_structural_relation": bool(is_connector or is_output),
                "is_foreground_connector": bool(is_connector),
                "is_target_product": bool(is_target),
                "is_co_product": bool(is_coproduct),
                "is_biosphere_emission": bool(is_biosphere),
                "confidence": mapping_rec.get("confidence") or product_context.get("confidence"),
            },
            "quantity": {
                "raw_amount": raw_amount,
                "raw_unit": raw_row.get("units") or audit.get("raw_unit") or row.get("unit"),
                "numerator": {
                    "amount": raw_amount,
                    "unit": row.get("unit") or raw_row.get("units"),
                    "flow": flow_name,
                    "node": audit.get("numerator_node") or f"{row.get('unit') or ''} {flow_name or ''}".strip(),
                },
                "denominator": {
                    "amount": 1,
                    "unit": raw_row.get("denominator_unit") or None,
                    "flow": raw_row.get("denominator_flow") or bundle_rec.get("denominator_flow"),
                    "node": audit.get("denominator_node_key") or audit.get("denominator_display_node"),
                },
                "normalized": {
                    "amount": amount,
                    "unit": row.get("unit"),
                    "per": functional_unit,
                    "status": audit.get("status") or "normalized",
                },
            },
            "supply_mode": {
                "mode": supply.get("supply_mode") or supply.get("mode"),
                "recommended_action": supply.get("recommended_action") or supply.get("action"),
                "linked_records": supply.get("linked_records") or supply.get("linked_output_records") or supply.get("linked_input_records") or [],
                "evidence": supply.get("evidence") or [],
                "confidence": supply.get("confidence") or supply.get("supply_mode_confidence"),
                "assumption_required": bool(supply.get("assumption_required") or supply.get("requires_user_review_later")),
                "requires_user_review_later": bool(supply.get("requires_user_review_later") or supply.get("assumption_required")),
            },
            "mapping": {
                "eligible_for_database_mapping": bool(
                    is_biosphere
                    or (mapping_rec and str(mapping_rec.get("decision") or mapping_rec.get("resolution_decision") or "").lower() in {"accept", "proxy_accept"})
                    or external_candidate
                ),
                "reason": mapping_rec.get("manual_review_reason") or mapping_rec.get("rejection_reason") or mapping_rec.get("review_state"),
                "net_external_amount": supply.get("net_external_amount") if supply.get("net_external_amount") is not None else amount,
                "mapping_status": mapping_rec.get("review_state") or mapping_rec.get("provider_resolution_status"),
                "provider": {
                    "name": mapping_rec.get("provider_name") or mapping_rec.get("canonical_provider_name"),
                    "reference_product": mapping_rec.get("provider_reference_product"),
                    "location": mapping_rec.get("provider_location"),
                    "unit": mapping_rec.get("provider_unit"),
                    "id": mapping_rec.get("provider_id"),
                },
                "mapping_quality": mapping_rec.get("mapping_quality"),
                "risk_level": mapping_rec.get("risk_level") or agro_policy.get("proxy_risk"),
                "proxy_allowed": bool(mapping_rec.get("proxy_allowed") or agro_policy.get("proxy_allowed")),
                "proxy_family": mapping_rec.get("proxy_family") or agro_policy.get("proxy_family"),
                "proxy_strategy": mapping_rec.get("proxy_strategy") or agro_policy.get("proxy_strategy"),
                "fallback_provider_strategy": mapping_rec.get("fallback_provider_strategy") or agro_policy.get("fallback_provider_strategy"),
                "preferred_query_terms": list(agro_policy.get("preferred_query_terms") or []),
            },
            "audit": {
                "result_effect": supply.get("result_class_effect") or conversion_resolution.get("result_class_effect"),
                "warnings": mapping_rec.get("semantic_warnings") or [],
            },
        }
        records.append(rec)

    conv_edges = _conversion_edges_from_foreground_graph(foreground_graph)
    nodes = sorted({str(e.get("from")) for e in conv_edges if e.get("from")} | {str(e.get("to")) for e in conv_edges if e.get("to")})
    assumptions = _collect_assumptions(supply_mode_plan, conversion_resolution, normalization_report)
    review_items = _review_items_from_assumptions(assumptions)
    review_items.extend(_method_review_items(records))
    for i, item in enumerate(review_items, start=1):
        item["review_id"] = item.get("review_id") or f"R{i:03d}"

    process_nodes = []
    process_edges = []
    stages = sorted({str(r.get("raw", {}).get("stage")) for r in records if r.get("raw", {}).get("stage")})
    for st in stages:
        process_nodes.append({"node_id": f"process_{st}", "type": "foreground_process", "name": st})
    for rid in foreground_graph.get("foreground_connector_record_ids") or []:
        rec = next((r for r in records if r.get("record_id") == rid), None)
        if rec:
            process_edges.append({
                "from": None,
                "to": None,
                "carrier": rec.get("quantity", {}).get("normalized", {}).get("unit") + " " + str(rec.get("raw", {}).get("flow_name")),
                "record_id": rid,
            })

    return {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "run_tag": run_tag,
            "builder": "src.lci_sg.semantic_graph_builder",
            "status": "final" if result or validity else "planning",
        },
        "product": {
            "name": product_name,
            "product_family": product_context.get("product_family") or semantic_plan.get("product_family"),
            "technology_pathway": product_context.get("technology_pathway") or product_context.get("pathway") or product_name,
            "target_product_records": [r["record_id"] for r in records if r.get("semantic", {}).get("is_target_product")],
            "co_product_records": [r["record_id"] for r in records if r.get("semantic", {}).get("is_co_product")],
            "intermediate_product_records": list(foreground_graph.get("foreground_connector_record_ids") or []),
        },
        "goal_and_scope": {
            "system_boundary": system_boundary,
            "geography": {
                "target_location": semantic_plan.get("target_location"),
                "fallback": semantic_plan.get("location_fallback") or [],
            },
            "intended_result_level": "screening_lca",
            "impact_method": result.get("impact_method") or result.get("method") or "unspecified",
        },
        "functional_unit": {
            "requested_by_user": fu_decision.get("requested_functional_unit"),
            "resolved": {
                "amount": 1,
                "unit": str(functional_unit).split(" ", 1)[0] if functional_unit else None,
                "product": product_name,
                "node": functional_unit,
            },
            "source": fu_decision.get("functional_unit_source"),
            "semantic_fit": fu_decision.get("semantic_fit"),
            "goal_fit": fu_decision.get("goal_fit"),
            "confidence": fu_decision.get("confidence"),
            "reason": fu_decision.get("recommendation_reason"),
            "alternatives": fu_decision.get("alternative_functional_units") or [],
            "required_conversion_relations": fu_decision.get("required_conversion_relations") or [],
        },
        "process_graph": {"nodes": process_nodes, "edges": process_edges},
        "records": records,
        "conversion_graph": {
            "target_node": functional_unit,
            "nodes": nodes,
            "edges": conv_edges,
            "missing_edges": conversion_resolution.get("unresolved_gaps") or [],
            "assumption_edges": [e.get("edge_id") for e in conv_edges if e.get("assumption_required")],
            "validation": {
                "has_path_to_fu": bool(foreground_graph.get("conversion_chains_to_functional_unit") or foreground_graph.get("chains_to_functional_unit")),
                "dimension_checks_passed": not bool(conversion_resolution.get("unresolved_conversion_gap_count")),
                "unresolved_conversion_gaps": conversion_resolution.get("unresolved_conversion_gap_count", 0),
            },
        },
        "supply_mode_plan": supply_mode_plan or {"strategy": "not_available"},
        "allocation_plan": {
            "recommended_method": (semantic_plan.get("allocation_recommendation") or {}).get("recommended_method") if isinstance(semantic_plan.get("allocation_recommendation"), dict) else None,
            "source": "semantic_plan_auto",
            "requires_user_review_later": True,
            "applied_method": (result.get("metadata") or {}).get("allocation_method") if isinstance(result.get("metadata"), dict) else None,
            "co_products": [r for r in records if r.get("semantic", {}).get("is_co_product")],
            "credit_candidates": (supply_mode_plan.get("credit_candidates") if isinstance(supply_mode_plan.get("credit_candidates"), list) else []),
        },
        "mapping_plan": {
            "eligible_records": [r for r in records if r.get("mapping", {}).get("eligible_for_database_mapping")],
            "excluded_from_mapping": [
                {"record_id": r.get("record_id"), "reason": r.get("mapping", {}).get("reason") or "not_eligible"}
                for r in records if not r.get("mapping", {}).get("eligible_for_database_mapping")
            ],
            "provider_unit_alignment": conversion_resolution.get("assumptions") or [],
        },
        "assumptions": assumptions,
        "review_items": review_items,
        "validity": {
            "result_class": validity.get("result_class") or conversion_resolution.get("result_class_effect") or supply_mode_plan.get("result_class_effect"),
            "can_report_final_lca": validity.get("can_report_final_lca", validity.get("can_be_used_as_final_lca")),
            "cannot_report_as_verified_lca_reason": validity.get("cannot_report_as_verified_lca_reason") or [],
            "unresolved_required_count": validity.get("unresolved_required_count") or governance_report.get("unresolved_required_count") or 0,
            "assumption_count": len(assumptions),
            "proxy_mapping_count": validity.get("proxy_database_mapping_count") or governance_report.get("proxy_database_mapping_count"),
            "high_materiality_proxy_count": validity.get("high_materiality_proxy_count"),
            "total_impact": result.get("total_impact"),
            "impact_unit": result.get("impact_unit"),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build or update an LCI Semantic Graph v1 artifact from pipeline artifacts.")
    ap.add_argument("--product-name", required=True)
    ap.add_argument("--system-boundary", required=True)
    ap.add_argument("--functional-unit", required=True)
    ap.add_argument("--run-tag", required=True)
    ap.add_argument("--semantic-plan")
    ap.add_argument("--interpretation-report")
    ap.add_argument("--normalized-csv")
    ap.add_argument("--adjusted-csv")
    ap.add_argument("--foreground-graph")
    ap.add_argument("--normalization-report")
    ap.add_argument("--supply-mode-plan")
    ap.add_argument("--bundle")
    ap.add_argument("--mapping")
    ap.add_argument("--conversion-resolution")
    ap.add_argument("--governance-report")
    ap.add_argument("--result")
    ap.add_argument("--validity")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    normalized_rows = _read_csv(args.normalized_csv)
    adjusted_rows = _read_csv(args.adjusted_csv)
    graph = build_lci_semantic_graph(
        product_name=args.product_name,
        system_boundary=args.system_boundary,
        functional_unit=args.functional_unit,
        run_tag=args.run_tag,
        semantic_plan=_read_json(args.semantic_plan),
        interpretation_report=_read_json(args.interpretation_report),
        normalized_rows=normalized_rows,
        adjusted_rows=adjusted_rows,
        foreground_graph=_read_json(args.foreground_graph),
        normalization_report=_read_json(args.normalization_report),
        supply_mode_plan=_read_json(args.supply_mode_plan),
        bundle=_read_json(args.bundle),
        mapping=_read_json(args.mapping),
        conversion_resolution=_read_json(args.conversion_resolution),
        governance_report=_read_json(args.governance_report),
        result=_read_json(args.result),
        validity=_read_json(args.validity),
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    print("LCI Semantic Graph written:", out)
    print("  schema_version:", graph.get("schema_version"))
    print("  records:", len(graph.get("records") or []))
    print("  assumptions:", len(graph.get("assumptions") or []))
    print("  result_class:", (graph.get("validity") or {}).get("result_class"))


if __name__ == "__main__":
    main()

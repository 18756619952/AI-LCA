from __future__ import annotations

from src.pipeline.semantic_execution_contract import infer_execution_contract

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Optional

from src.lci_sg.exclusion_policy import is_lci_sg_excluded, exclusion_reason, exclusion_route


ACCEPTED_REVIEW_STATES = {
    "direct_accept",
    "proxy_review_accept",
    "manual_review_conservative_accept",
}

EXTERNAL_FACTOR_ROUTES = {
    "literature_imputed_factor",
    "engineering_estimate_factor",
    "source_alignment_external_factor",
}


def _load_json(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _write_json(path: str | Path, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())


def _safe_json_loads(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        return None


def _ensure_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    parsed = _safe_json_loads(value)
    return parsed if isinstance(parsed, dict) else {}


def _first_nonempty(*values: Any) -> Any:
    for v in values:
        if v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        return v
    return None


def _bundle_record_index(input_bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    structured = input_bundle.get("structured_lci") or {}
    records = structured.get("records") or []
    out: dict[str, dict[str, Any]] = {}
    for r in records:
        if not isinstance(r, dict):
            continue
        rid = str(r.get("record_id") or "").strip()
        if rid:
            out[rid] = r
    return out


def _normalization_relation_ids(normalization_report: dict[str, Any]) -> set[str]:
    """Detect intermediate conversion records from normalization graph.

    Example:
      one product-output row creates a canonical mass node that is also used as a denominator
      for upstream foreground records; therefore it should be treated as a
      normalization relation, not a technosphere input.
    """
    edges = normalization_report.get("conversion_edges") or []
    if not isinstance(edges, list):
        return set()

    from_nodes: set[str] = set()
    to_node_by_record: dict[str, str] = {}

    for e in edges:
        if not isinstance(e, dict):
            continue
        rid = str(e.get("record_id") or "").strip()
        kind = str(e.get("kind") or "")
        from_node = _norm(e.get("from_node_key") or e.get("from_node"))
        to_node = _norm(e.get("to_node_key") or e.get("to_node"))

        if from_node:
            from_nodes.add(from_node)

        if rid and to_node and kind in {"ratio_record_relation", "target_product_output_relation"}:
            to_node_by_record[rid] = to_node

    return {rid for rid, to_node in to_node_by_record.items() if to_node in from_nodes}


def _get_req_record(req: dict[str, Any]) -> dict[str, Any]:
    r = req.get("record")
    if isinstance(r, dict):
        return r
    return {}


def _merged_record(req: dict[str, Any], bundle_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    req_record = _get_req_record(req)
    rid = str(
        _first_nonempty(
            req.get("record_id"),
            req_record.get("record_id"),
        )
        or ""
    ).strip()

    bundle_record = bundle_index.get(rid, {})

    merged = {}
    for source in [bundle_record, req_record, req]:
        if isinstance(source, dict):
            merged.update({k: v for k, v in source.items() if v is not None})

    # Preserve important aliases from mapping JSON.
    if not merged.get("flow_name"):
        merged["flow_name"] = _first_nonempty(
            req.get("flow_name"),
            req.get("raw_flow_name"),
            req.get("canonical_flow_name"),
            req_record.get("flow_name"),
            req_record.get("raw_flow_name"),
            req_record.get("canonical_flow_name"),
            bundle_record.get("flow_name"),
        )

    if not merged.get("flow_type"):
        merged["flow_type"] = _first_nonempty(
            req.get("flow_type"),
            req_record.get("flow_type"),
            bundle_record.get("flow_type"),
        )

    if not merged.get("direction"):
        merged["direction"] = _first_nonempty(
            req.get("direction"),
            req_record.get("direction"),
            bundle_record.get("direction"),
        )

    if not merged.get("stage"):
        merged["stage"] = _first_nonempty(req.get("stage"), req_record.get("stage"), bundle_record.get("stage"))

    if not merged.get("amount"):
        merged["amount"] = _first_nonempty(req.get("amount"), req_record.get("amount"), bundle_record.get("amount"))

    if not merged.get("unit"):
        merged["unit"] = _first_nonempty(req.get("unit"), req_record.get("unit"), bundle_record.get("unit"))

    if rid:
        merged["record_id"] = rid

    return merged


def _extract_llm_reviewer(req: dict[str, Any]) -> dict[str, Any]:
    llm = req.get("llm_reviewer_result")
    if isinstance(llm, dict):
        return llm
    review_packet = _ensure_dict(req.get("review_packet"))
    llm = review_packet.get("llm_reviewer_result")
    return llm if isinstance(llm, dict) else {}


def _extract_candidate_metadata(req: dict[str, Any]) -> dict[str, Any]:
    selected = req.get("selected_candidate")
    if isinstance(selected, dict):
        meta = selected.get("metadata")
        if isinstance(meta, dict):
            return meta

    meta = req.get("candidate_metadata")
    if isinstance(meta, dict):
        return meta

    result = _ensure_dict(req.get("resolution_result"))
    meta = result.get("candidate_metadata")
    if isinstance(meta, dict):
        return meta

    return {}


def _extract_decision_fields(req: dict[str, Any]) -> dict[str, Any]:
    result = _ensure_dict(req.get("resolution_result"))
    transition = _ensure_dict(req.get("transition_decision"))
    llm = _extract_llm_reviewer(req)
    cand_meta = _extract_candidate_metadata(req)

    decision = _first_nonempty(
        req.get("resolution_decision"),
        req.get("decision"),
        result.get("decision"),
        transition.get("decision"),
    )

    review_state = _first_nonempty(
        req.get("review_state"),
        req.get("final_review_state"),
        result.get("review_state"),
    )

    mapping_path = _first_nonempty(
        req.get("mapping_path"),
        req.get("path"),
        result.get("mapping_path"),
    )

    mapped_candidate_id = _first_nonempty(
        req.get("mapped_candidate_id"),
        result.get("mapped_candidate_id"),
    )

    provider_status = _first_nonempty(
        req.get("provider_resolution_status"),
        result.get("provider_resolution_status"),
    )

    return {
        "resolution_decision": _clean(decision),
        "review_state": _clean(review_state),
        "mapping_path": _clean(mapping_path),
        "mapped_candidate_id": _clean(mapped_candidate_id),
        "provider_resolution_status": _clean(provider_status),
        "llm_reviewer_decision": _clean(llm.get("decision")),
        "llm_reviewer_match_type": _clean(llm.get("match_type")),
        "llm_reviewer_confidence": _clean(llm.get("confidence")),
        "llm_reviewer_used": bool(llm.get("used_llm")) if "used_llm" in llm else None,
        "llm_reviewer_backend": _clean(llm.get("reviewer_backend") or llm.get("backend")),
        "llm_client": _clean(llm.get("llm_client")),
        "candidate_metadata": cand_meta,
    }


def _is_direct_emission(record: dict[str, Any]) -> bool:
    """Return True for foreground elementary/emission rows that must be audited as biosphere exchanges."""
    metadata = _ensure_dict(record.get("metadata"))
    semantic_profile = _ensure_dict(metadata.get("semantic_profile"))
    context_pack = _ensure_dict(metadata.get("context_pack"))
    biosphere_flag = _ensure_dict(metadata.get("biosphere_exchange_candidate"))

    flow_name = _norm(record.get("flow_name") or record.get("name"))
    flow_type = _norm(record.get("flow_type") or metadata.get("flow_type"))
    direction = _norm(record.get("direction") or metadata.get("direction"))
    object_type = _norm(record.get("object_type") or metadata.get("object_type"))
    category = _norm(record.get("category") or metadata.get("category"))
    semantic_class = _norm(
        record.get("semantic_class")
        or metadata.get("semantic_class")
        or semantic_profile.get("semantic_class")
        or context_pack.get("semantic_class")
    )
    review_state = _norm(metadata.get("review_state"))
    mapping_path = _norm(metadata.get("mapping_path"))

    biosphere_classes = {
        "biosphere_emission",
        "biosphere",
        "direct_emission",
        "elementary_flow",
        "environmental_emission",
    }
    emission_directions = {"emission", "output_to_environment", "air", "water", "soil"}
    emission_types = {"emission", "biosphere", "direct_emission", "elementary_flow", "environmental_emission"}

    if semantic_class in biosphere_classes:
        return True
    if direction in emission_directions:
        return True
    if flow_type in emission_types or object_type in emission_types:
        return True
    if category.startswith("emission") or category in {"emission_air", "emission_water", "emission_soil", "air", "water", "soil"}:
        return True
    if "emission" in category or "emission" in flow_type or "emission" in object_type:
        return True
    if review_state == "biosphere_exchange_candidate" or mapping_path == "biosphere_path" or biosphere_flag:
        return True
    if "emission" in flow_name or "emissions" in flow_name:
        return True

    return False

def _is_product_or_coproduct_output(record: dict[str, Any]) -> bool:
    direction = _norm(record.get("direction"))
    flow_type = _norm(record.get("flow_type"))
    flow_name = _norm(record.get("flow_name"))

    if direction != "output":
        return False
    if "product" in flow_type:
        return True
    if "co-product" in flow_name or "co product" in flow_name or "coproduct" in flow_name:
        return True
    return True


def _is_external_factor_record(record: dict[str, Any]) -> bool:
    metadata = _ensure_dict(record.get("metadata"))
    policy = _ensure_dict(metadata.get("calculation_policy")) or _ensure_dict(record.get("calculation_policy"))
    contract = _ensure_dict(record.get("semantic_contract")) or _ensure_dict(metadata.get("semantic_contract"))
    factor = _ensure_dict(record.get("external_factor")) or _ensure_dict(metadata.get("external_factor"))
    return bool(
        factor.get("factor_value") is not None
        or factor.get("value") is not None
        or contract.get("external_factor_route") is True
        or _norm(metadata.get("bw2_inclusion_status")) == "included_external_factor"
        or _norm(policy.get("calculation_route")) in EXTERNAL_FACTOR_ROUTES
    )


def _classify_summary_row(
    req: dict[str, Any],
    *,
    bundle_index: dict[str, dict[str, Any]],
    normalization_relation_ids: set[str],
) -> dict[str, Any]:
    record = _merged_record(req, bundle_index)
    fields = _extract_decision_fields(req)
    cand_meta = fields.get("candidate_metadata") or {}
    metadata = _ensure_dict(record.get("metadata"))
    policy = _ensure_dict(metadata.get("calculation_policy")) or _ensure_dict(record.get("calculation_policy"))
    contract = _ensure_dict(record.get("semantic_contract")) or _ensure_dict(metadata.get("semantic_contract"))

    record_id = _clean(record.get("record_id"))
    flow_name = _clean(record.get("flow_name"))
    stage = _clean(record.get("stage"))
    flow_type = _clean(record.get("flow_type"))
    direction = _clean(record.get("direction"))
    amount = _clean(record.get("amount"))
    unit = _clean(record.get("unit"))

    is_emission = _is_direct_emission(record)
    is_output = _is_product_or_coproduct_output(record)
    is_norm_relation = record_id in normalization_relation_ids
    is_external_factor = _is_external_factor_record(record)
    is_lci_sg_exclusion = is_lci_sg_excluded(req) or is_lci_sg_excluded(record)

    if is_external_factor:
        fields["resolution_decision"] = _clean(
            _first_nonempty(
                metadata.get("resolution_decision"),
                record.get("resolution_decision"),
                fields["resolution_decision"],
                "accept",
            )
        )
        fields["review_state"] = _clean(
            _first_nonempty(
                metadata.get("review_state"),
                record.get("review_state"),
                fields["review_state"],
                "external_factor_imputed",
            )
        )
        fields["mapping_path"] = _clean(
            _first_nonempty(
                policy.get("calculation_route"),
                contract.get("calculation_route"),
                metadata.get("bw2_inclusion_reason"),
                fields["mapping_path"],
                "external_factor_path",
            )
        )

    decision_l = _norm(fields["resolution_decision"])
    review_state_l = _norm(fields["review_state"])

    summary_class = "technosphere_input"
    final_status = ""
    final_path = fields["mapping_path"] or ""
    needs_attention = False
    attention_reason = ""
    risk_level = _clean(cand_meta.get("risk_level"))
    manual_review_reason = _clean(cand_meta.get("manual_review_reason"))
    included_in_technosphere_summary = True
    handled_downstream = False
    included_in_lcia = False

    if is_external_factor:
        summary_class = "external_factor_calculation"
        final_status = "accept"
        final_path = fields["mapping_path"] or "external_factor_path"
        needs_attention = bool(policy.get("required_human_check", True))
        attention_reason = "source_alignment_external_factor"
        risk_level = _clean(policy.get("risk_level") or metadata.get("risk_level") or contract.get("risk_level") or "high")
        manual_review_reason = _clean(
            metadata.get("manual_review_reason")
            or _ensure_dict(metadata.get("external_factor")).get("calculation_note")
            or _ensure_dict(record.get("external_factor")).get("calculation_note")
        )
        handled_downstream = True
        included_in_technosphere_summary = False
        included_in_lcia = True

    elif is_lci_sg_exclusion:
        summary_class = "lci_sg_internal_or_structural_excluded"
        final_status = "lci_sg_excluded"
        final_path = exclusion_route(req) or exclusion_route(record)
        attention_reason = ""
        needs_attention = False
        handled_downstream = True
        included_in_technosphere_summary = False
        included_in_lcia = False

    elif is_emission:
        summary_class = "biosphere_direct_emission"
        final_status = "biosphere_candidate"
        final_path = "biosphere_path"
        handled_downstream = True
        included_in_technosphere_summary = False
        included_in_lcia = True

    elif is_output:
        summary_class = "product_or_coproduct_output"
        final_status = "system_boundary_output_excluded"
        final_path = "system_boundary_output_path"
        handled_downstream = True
        included_in_technosphere_summary = False
        included_in_lcia = False

    elif is_norm_relation:
        summary_class = "normalization_intermediate_relation"
        final_status = "normalization_relation_excluded"
        final_path = "normalization_relation_path"
        handled_downstream = True
        included_in_technosphere_summary = False
        included_in_lcia = False

    else:
        included_in_lcia = decision_l == "accept" and review_state_l in ACCEPTED_REVIEW_STATES
        if included_in_lcia:
            final_status = "accept"
            final_path = fields["mapping_path"] or "technosphere_mapping_path"

            if review_state_l == "manual_review_conservative_accept":
                needs_attention = True
                attention_reason = cand_meta.get("attention_reason") or "manual_review_path"
                risk_level = risk_level or "high"
            elif review_state_l == "proxy_review_accept":
                needs_attention = True
                attention_reason = cand_meta.get("attention_reason") or "proxy_path"
                risk_level = risk_level or "medium"
            else:
                needs_attention = bool(cand_meta.get("needs_attention", False))
                attention_reason = cand_meta.get("attention_reason") or ""
                risk_level = risk_level or ""

        else:
            final_status = decision_l or "unresolved"
            final_path = fields["mapping_path"] or "unresolved"
            needs_attention = True
            if decision_l and decision_l != "accept":
                attention_reason = "non_accept_decision"
            elif review_state_l not in ACCEPTED_REVIEW_STATES:
                attention_reason = "non_accept_review_state"
            elif not fields["mapped_candidate_id"]:
                attention_reason = "missing_mapped_candidate_id"
            else:
                attention_reason = "needs_review"

    return {
        "record_id": record_id,
        "flow_name": flow_name,
        "stage": stage,
        "flow_type": flow_type,
        "direction": direction,
        "amount": amount,
        "unit": unit,
        "summary_class": summary_class,
        "resolution_decision": fields["resolution_decision"],
        "review_state": fields["review_state"],
        "mapping_path": fields["mapping_path"],
        "mapped_candidate_id": fields["mapped_candidate_id"],
        "provider_resolution_status": fields["provider_resolution_status"],
        "final_status": final_status,
        "final_path": final_path,
        "included_in_lcia": included_in_lcia,
        "needs_attention": needs_attention,
        "attention_reason": attention_reason,
        "risk_level": risk_level,
        "proxy_family": _clean(cand_meta.get("proxy_family") or cand_meta.get("fallback_kind")),
        "proxy_family_label": _clean(cand_meta.get("proxy_family_label")),
        "manual_review_reason": manual_review_reason,
        "handled_downstream": handled_downstream,
        "included_in_technosphere_summary": included_in_technosphere_summary,
        "llm_reviewer_decision": fields["llm_reviewer_decision"],
        "llm_reviewer_match_type": fields["llm_reviewer_match_type"],
        "llm_reviewer_confidence": fields["llm_reviewer_confidence"],
        "llm_reviewer_used": fields["llm_reviewer_used"],
        "llm_reviewer_backend": fields["llm_reviewer_backend"],
        "llm_client": fields["llm_client"],
    }


def _write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "record_id",
        "flow_name",
        "stage",
        "flow_type",
        "direction",
        "amount",
        "unit",
        "summary_class",
        "resolution_decision",
        "review_state",
        "mapping_path",
        "mapped_candidate_id",
        "provider_resolution_status",
        "final_status",
        "final_path",
        "included_in_lcia",
        "needs_attention",
        "attention_reason",
        "risk_level",
        "proxy_family",
        "proxy_family_label",
        "manual_review_reason",
        "handled_downstream",
        "included_in_technosphere_summary",
        "llm_reviewer_decision",
        "llm_reviewer_match_type",
        "llm_reviewer_confidence",
        "llm_reviewer_used",
        "llm_reviewer_backend",
        "llm_client",
    ]

    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def export_mapping_summary(
    input_path: str | Path,
    input_bundle_path: str | Path | None = None,
    normalization_report_path: str | Path | None = None,
) -> dict[str, Any]:
    data = _load_json(input_path)
    input_bundle = _load_json(input_bundle_path)
    normalization_report = _load_json(normalization_report_path)

    bundle_index = _bundle_record_index(input_bundle)
    norm_relation_ids = _normalization_relation_ids(normalization_report)

    requests = data.get("requests") or []
    rows = []
    for req in requests:
        if isinstance(req, dict):
            rows.append(
                _classify_summary_row(
                    req,
                    bundle_index=bundle_index,
                    normalization_relation_ids=norm_relation_ids,
                )
            )

    technosphere_rows = [r for r in rows if r["summary_class"] == "technosphere_input"]
    biosphere_rows = [r for r in rows if r["summary_class"] == "biosphere_direct_emission"]
    external_factor_rows = [r for r in rows if r["summary_class"] == "external_factor_calculation"]
    output_rows = [r for r in rows if r["summary_class"] == "product_or_coproduct_output"]
    norm_relation_rows = [r for r in rows if r["summary_class"] == "normalization_intermediate_relation"]
    lci_sg_excluded_rows = [r for r in rows if r["summary_class"] == "lci_sg_internal_or_structural_excluded"]

    technosphere_accept = [
        r for r in technosphere_rows
        if _norm(r["final_status"]) == "accept"
    ]

    hard_attention = [
        r for r in rows
        if r["needs_attention"]
        and r["summary_class"] == "technosphere_input"
        and not r["included_in_lcia"]
    ]

    soft_attention = [
        r for r in rows
        if r["needs_attention"]
        and r["included_in_lcia"]
    ]

    all_attention = [r for r in rows if r["needs_attention"]]

    return {
        "summary_schema": "mapping_summary_v6_proxy_family_registry_no_auto_cutoff",
        "records_total": len(rows),
        "records_technosphere_total": len(technosphere_rows),
        "records_technosphere_accept": len(technosphere_accept),
        "records_biosphere_direct_emission": len(biosphere_rows),
        "records_external_factor_calculation": len(external_factor_rows),
        "records_product_or_coproduct_output": len(output_rows),
        "records_normalization_relation": len(norm_relation_rows),
        "records_lci_sg_internal_or_structural_excluded": len(lci_sg_excluded_rows),
        "records_cutoff_or_cutoff_like": 0,
        "records_needing_attention": len(all_attention),
        "records_hard_attention": len(hard_attention),
        "records_soft_attention": len(soft_attention),
        "mapping_backend": data.get("mapping_backend"),
        "target_location": data.get("target_location"),
        "location_fallback": data.get("location_fallback"),
        "rows": rows,
        "needs_attention_records": all_attention,
        "hard_attention_records": hard_attention,
        "soft_attention_records": soft_attention,
        "biosphere_records": biosphere_rows,
        "external_factor_records": external_factor_rows,
        "product_or_coproduct_output_records": output_rows,
        "normalization_relation_records": norm_relation_rows,
        "lci_sg_internal_or_structural_excluded_records": lci_sg_excluded_rows,
        "cutoff_records": [],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--input-bundle", default=None)
    parser.add_argument("--normalization-report", default=None)
    args = parser.parse_args()

    summary = export_mapping_summary(
        args.input,
        input_bundle_path=args.input_bundle,
        normalization_report_path=args.normalization_report,
    )
    rows = summary.get("rows") or []

    _write_json(args.output_json, summary)
    _write_csv(args.output_csv, rows)

    print("records_total:", summary.get("records_total"))
    print("records_technosphere_total:", summary.get("records_technosphere_total"))
    print("records_technosphere_accept:", summary.get("records_technosphere_accept"))
    print("records_biosphere_direct_emission:", summary.get("records_biosphere_direct_emission"))
    print("records_external_factor_calculation:", summary.get("records_external_factor_calculation"))
    print("records_product_or_coproduct_output:", summary.get("records_product_or_coproduct_output"))
    print("records_normalization_relation:", summary.get("records_normalization_relation"))
    print("records_lci_sg_internal_or_structural_excluded:", summary.get("records_lci_sg_internal_or_structural_excluded"))
    print("records_cutoff_or_cutoff_like:", summary.get("records_cutoff_or_cutoff_like"))
    print("records_needing_attention:", summary.get("records_needing_attention"))
    print("records_hard_attention:", summary.get("records_hard_attention"))
    print("records_soft_attention:", summary.get("records_soft_attention"))

    biosphere = summary.get("biosphere_records") or []
    external_factors = summary.get("external_factor_records") or []
    outputs = summary.get("product_or_coproduct_output_records") or []
    norm_rel = summary.get("normalization_relation_records") or []
    lci_sg_excluded = summary.get("lci_sg_internal_or_structural_excluded_records") or []
    hard = summary.get("hard_attention_records") or []
    soft = summary.get("soft_attention_records") or []

    if biosphere:
        print("\nbiosphere direct-emission records:")
        for r in biosphere:
            print(f"- {r.get('record_id')} | {r.get('flow_name')} | {r.get('final_status')} | {r.get('final_path')}")

    if external_factors:
        print("\nexternal-factor calculation records:")
        for r in external_factors:
            print(f"- {r.get('record_id')} | {r.get('flow_name')} | {r.get('final_status')} | {r.get('final_path')} | risk={r.get('risk_level')}")

    if outputs:
        print("\nproduct/co-product output records:")
        for r in outputs:
            print(f"- {r.get('record_id')} | {r.get('flow_name')} | {r.get('final_status')} | {r.get('final_path')}")

    if norm_rel:
        print("\nnormalization relation records:")
        for r in norm_rel:
            print(f"- {r.get('record_id')} | {r.get('flow_name')} | {r.get('final_status')} | {r.get('final_path')}")

    if lci_sg_excluded:
        print("\nLCI-SG internal/structural excluded records:")
        for r in lci_sg_excluded:
            print(f"- {r.get('record_id')} | {r.get('flow_name')} | {r.get('final_status')} | {r.get('final_path')}")

    if hard:
        print("\nhard needs_attention records:")
        for r in hard:
            print(
                f"- {r.get('record_id')} | {r.get('flow_name')} | "
                f"{r.get('resolution_decision')} | {r.get('review_state')} | "
                f"{r.get('attention_reason')}"
            )

    if soft:
        print("\nsoft review records:")
        for r in soft:
            extra = ""
            if r.get("risk_level"):
                extra = f" | risk={r.get('risk_level')}"
            print(
                f"- {r.get('record_id')} | {r.get('flow_name')} | "
                f"{r.get('resolution_decision')} | {r.get('review_state')} | "
                f"{r.get('attention_reason')}{extra}"
            )

    print("\nSaved JSON summary to:", args.output_json)
    print("Saved CSV summary to: ", args.output_csv)


if __name__ == "__main__":
    main()


# --- semantic execution contract summary helper ---
def _llm_lca_add_execution_contract_fields(row):
    try:
        c = infer_execution_contract(row)
        row["contract_execution_role"] = c.execution_role
        row["contract_include_in_lcia"] = c.include_in_lcia
        row["contract_mapping_eligible"] = c.mapping_eligible
        row["contract_bw2_action"] = c.bw2_action
        row["contract_exclusion_reason"] = c.exclusion_reason
    except Exception:
        pass
    return row
# --- end semantic execution contract summary helper ---

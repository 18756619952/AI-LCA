#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def n(x: Any) -> str:
    return str(x or "").lower()


def flow_name(r: dict[str, Any]) -> str:
    return r.get("raw_flow_name") or r.get("canonical_flow_name") or r.get("flow_name") or ""


def is_output_or_coproduct(r: dict[str, Any]) -> bool:
    flow_type = n(r.get("flow_type"))
    direction = n(r.get("direction"))
    name = n(flow_name(r))
    return (
        flow_type in {"product", "co_product", "coproduct", "output"}
        or direction == "output"
        or "co-product" in name
        or "coproduct" in name
    )


def build_bundle_by_id(bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(rec.get("record_id")): rec
        for rec in (bundle.get("structured_lci") or {}).get("records", [])
        if isinstance(rec, dict) and rec.get("record_id")
    }


def ratio_relation_ids(norm_report: dict[str, Any]) -> set[str]:
    return {
        str(edge["record_id"])
        for edge in norm_report.get("conversion_edges", [])
        if isinstance(edge, dict)
        and edge.get("kind") == "ratio_record_relation"
        and edge.get("record_id")
    }


def foreground_connector_ids_from_reports(norm_report: dict[str, Any], foreground_graph: dict[str, Any] | None = None) -> set[str]:
    ids: set[str] = set()
    for source in [norm_report, foreground_graph or {}]:
        for rid in source.get("foreground_connector_record_ids", []) or []:
            if rid:
                ids.add(str(rid))
        for edge in source.get("conversion_edges", []) or []:
            if isinstance(edge, dict) and edge.get("kind") == "inverse_output_relation" and edge.get("record_id"):
                ids.add(str(edge.get("record_id")))
    return ids


def is_explicit_foreground_connector(
    r: dict[str, Any],
    bundle_by_id: dict[str, dict[str, Any]],
    ratio_ids: set[str],
    foreground_connector_ids: set[str],
) -> tuple[bool, str | None]:
    rid = str(r.get("record_id"))

    # New generic path: foreground graph / normalization graph marks this record
    # as an inverse output relation, e.g. an intermediate product yield expressed as product per upstream basis. Such records
    # are foreground intermediate connectors even when direction=output.
    if rid in foreground_connector_ids:
        return True, "foreground_graph_intermediate_connector"

    if rid not in ratio_ids:
        return False, None
    if is_output_or_coproduct(r):
        return False, None

    rec = bundle_by_id.get(rid, {})
    notes = n(rec.get("notes"))
    context_pack = r.get("context_pack") or {}
    has_stage_bridge = bool(context_pack.get("upstream_stage")) and bool(context_pack.get("downstream_stage"))

    explicit_connector = (
        "connects" in notes
        and (
            "conversion" in notes
            or "stage" in notes
            or "farming" in notes
            or "upstream" in notes
            or "downstream" in notes
        )
    )

    if has_stage_bridge and explicit_connector:
        return True, "explicit_foreground_stage_connector"

    return False, None


def exclude_foreground_connector(r: dict[str, Any], reason: str) -> None:
    r["selected_candidate"] = None
    r.pop("mapped_candidate_id", None)
    r.pop("provider_id", None)
    r["resolution_decision"] = "exclude"
    r["decision"] = "exclude"
    r["review_state"] = "foreground_connector_excluded"
    r["mapping_path"] = f"foreground_transfer_or_normalization_bridge_not_background_input:{reason}"
    r["needs_attention"] = False
    r["risk_level"] = None
    r["calculation_policy"] = {
        "include_in_calculation": False,
        "calculation_route": "excluded_foreground_connector",
        "mapping_quality": "foreground_transfer_not_background_input",
        "risk_level": None,
        "policy_source": "strict_explicit_connector_exclusion_formal_pipeline_v1",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--normalization-report", required=True)
    parser.add_argument("--foreground-graph", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    mapping = load_json(Path(args.mapping))
    bundle = load_json(Path(args.bundle))
    norm_report = load_json(Path(args.normalization_report))
    foreground_graph = load_json(Path(args.foreground_graph)) if args.foreground_graph else {}

    bundle_by_id = build_bundle_by_id(bundle)
    ratio_ids = ratio_relation_ids(norm_report)
    foreground_connector_ids = foreground_connector_ids_from_reports(norm_report, foreground_graph)

    changed = []
    for r in mapping.get("requests", []):
        if not isinstance(r, dict):
            continue
        ok, reason = is_explicit_foreground_connector(r, bundle_by_id, ratio_ids, foreground_connector_ids)
        if not ok:
            continue
        before = {
            "record_id": r.get("record_id"),
            "flow_name": flow_name(r),
            "decision": r.get("resolution_decision") or r.get("decision"),
            "review_state": r.get("review_state"),
            "selected_candidate": r.get("selected_candidate"),
        }
        exclude_foreground_connector(r, reason or "explicit_foreground_stage_connector")
        after = {
            "record_id": r.get("record_id"),
            "flow_name": flow_name(r),
            "decision": r.get("resolution_decision") or r.get("decision"),
            "review_state": r.get("review_state"),
            "selected_candidate": r.get("selected_candidate"),
            "mapping_path": r.get("mapping_path"),
        }
        changed.append({"before": before, "after": after})

    out = Path(args.output)
    save_json(out, mapping)

    report = {
        "backend": "strict_explicit_connector_exclusion_formal_pipeline_v1",
        "input": args.mapping,
        "output": args.output,
        "foreground_connector_ids": sorted(foreground_connector_ids),
        "changed_count": len(changed),
        "changed": changed,
    }
    report_path = Path(args.report) if args.report else out.with_suffix(".foreground_cleanup_report.json")
    save_json(report_path, report)

    print("Saved cleaned mapping:", out)
    print("Saved cleanup report:", report_path)
    print("foreground connector cleanup changed:", len(changed))
    for item in changed:
        b = item["before"]
        print("-", b.get("record_id"), "|", b.get("flow_name"), "| before_decision:", b.get("decision"), "| before_state:", b.get("review_state"))


if __name__ == "__main__":
    main()

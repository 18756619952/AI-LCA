#!/usr/bin/env python3
from __future__ import annotations

"""
Post-process audit metadata only, v3.

Does NOT:
- change mapping decisions;
- choose candidates;
- rerun Brightway2;
- change LCIA numeric values.

Does:
- propagate mapping risk/review metadata to bundle/result records;
- read nested coproduct policy audit from:
    metadata.system_boundary_audit.coproduct_policy_audit
    metadata.system_boundary_audit.allocation_audit.coproduct_policy_v2
  and synchronize obsolete allocation_audit fields;
- update per-record metadata.allocation_audit from metadata.coproduct_allocation.
"""

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def mapping_by_record_id(mapping: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(req["record_id"]): req
        for req in mapping.get("requests", [])
        if isinstance(req, dict) and req.get("record_id")
    }


def get_record_id(obj: Any) -> str | None:
    if not isinstance(obj, dict):
        return None
    for key in ("record_id", "source_record_id", "raw_record_id", "id"):
        if obj.get(key):
            return str(obj[key])
    md = obj.get("metadata")
    if isinstance(md, dict):
        for key in ("record_id", "source_record_id", "raw_record_id", "id"):
            if md.get(key):
                return str(md[key])
    return None


def metadata_from_mapping(req: dict[str, Any]) -> dict[str, Any]:
    md: dict[str, Any] = {}

    for key in (
        "record_id",
        "raw_flow_name",
        "canonical_flow_name",
        "flow_type",
        "stage",
        "resolution_decision",
        "decision",
        "review_state",
        "mapping_path",
        "risk_level",
        "needs_attention",
    ):
        if req.get(key) is not None:
            md[key] = req[key]

    cp = req.get("calculation_policy")
    if isinstance(cp, dict):
        md["calculation_policy"] = cp
        if cp.get("mapping_quality") is not None:
            md["mapping_quality"] = cp["mapping_quality"]
        if cp.get("calculation_route") is not None:
            md["calculation_route"] = cp["calculation_route"]
        if cp.get("risk_level") is not None:
            md["risk_level"] = cp["risk_level"]

    selected = req.get("selected_candidate")
    if isinstance(selected, dict):
        cid = req.get("mapped_candidate_id") or req.get("provider_id") or selected.get("candidate_id")
        provider = {
            "provider_name": selected.get("candidate_name"),
            "provider_reference_product": selected.get("reference_product_name"),
            "provider_location": selected.get("location"),
            "provider_unit": selected.get("reference_unit"),
            "provider_resolution_status": selected.get("provider_resolution_status"),
            "mapped_candidate_id": cid,
            "provider_id": cid,
        }
        md.update({k: v for k, v in provider.items() if v is not None})

    return md


def iter_non_metadata_containers(root: Any):
    stack = [root]
    while stack:
        obj = stack.pop()
        if isinstance(obj, dict):
            yield obj
            for key, value in obj.items():
                if key == "metadata":
                    continue
                if isinstance(value, (dict, list)):
                    stack.append(value)
        elif isinstance(obj, list):
            for value in obj:
                if isinstance(value, (dict, list)):
                    stack.append(value)


def enrich_bundle_metadata(bundle: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> int:
    changed = 0
    for obj in iter_non_metadata_containers(bundle):
        rid = get_record_id(obj)
        if not rid or rid not in by_id:
            continue
        add = metadata_from_mapping(by_id[rid])
        if not add:
            continue
        md = obj.setdefault("metadata", {})
        if not isinstance(md, dict):
            obj["metadata"] = md = {}

        before = dict(md)
        for key, value in add.items():
            if value is not None:
                md.setdefault(key, value)
        if md != before:
            changed += 1
    return changed


def find_coproduct_policy(bundle: dict[str, Any]) -> dict[str, Any]:
    md = bundle.get("metadata") if isinstance(bundle.get("metadata"), dict) else {}
    sba = md.get("system_boundary_audit") if isinstance(md.get("system_boundary_audit"), dict) else {}

    candidates = []

    cpa = sba.get("coproduct_policy_audit")
    if isinstance(cpa, dict):
        candidates.append(cpa)

    aa = sba.get("allocation_audit")
    if isinstance(aa, dict):
        cpv2 = aa.get("coproduct_policy_v2")
        if isinstance(cpv2, dict):
            candidates.append(cpv2)

    # Fall back to top-level or metadata-level fields.
    for obj in (bundle, md):
        if isinstance(obj, dict):
            status = obj.get("coproduct_policy_status") or obj.get("allocation_policy_status")
            method = obj.get("coproduct_method") or obj.get("allocation_method") or obj.get("allocation_mode")
            apply_flag = obj.get("coproduct_apply_allocation") or obj.get("apply_coproduct_allocation") or obj.get("allocation_applied")
            scaled = obj.get("coproduct_records_scaled") or obj.get("records_scaled_by_allocation")
            if status or method or apply_flag or scaled:
                candidates.append({
                    "status": status,
                    "resolved_method": method,
                    "apply_allocation": apply_flag,
                    "records_scaled": scaled,
                })

    for c in candidates:
        applied = (
            c.get("status") == "applied"
            or c.get("apply_allocation") is True
            or (isinstance(c.get("records_scaled"), int) and c.get("records_scaled") > 0)
        )
        if applied:
            return c

    return {}


def sync_global_allocation_audit(bundle: dict[str, Any]) -> dict[str, Any]:
    policy = find_coproduct_policy(bundle)
    if not policy:
        return {}

    method = policy.get("resolved_method") or policy.get("method") or policy.get("allocation_method") or "stage_energy"
    records_scaled = policy.get("records_scaled")
    stage_factors = policy.get("stage_factors")

    md = bundle.setdefault("metadata", {})
    if not isinstance(md, dict):
        bundle["metadata"] = md = {}

    sba = md.setdefault("system_boundary_audit", {})
    if not isinstance(sba, dict):
        md["system_boundary_audit"] = sba = {}

    aa = sba.setdefault("allocation_audit", {})
    if not isinstance(aa, dict):
        sba["allocation_audit"] = aa = {}

    # Top-level and metadata-level summary fields
    for obj in (bundle, md):
        obj["coproduct_policy_status"] = "applied"
        obj["coproduct_apply_allocation"] = True
        obj["coproduct_method"] = method
        obj["allocation_mode"] = method
        obj["allocation_method"] = method
        obj["allocation_applied"] = True
        obj["allocation_warning"] = None
        if records_scaled is not None:
            obj["coproduct_records_scaled"] = records_scaled

    # System boundary audit fields
    aa["mode"] = method
    aa["method"] = method
    aa["status"] = "applied"
    aa["applied"] = True
    aa["warning"] = None
    if records_scaled is not None:
        aa["records_scaled"] = records_scaled
    if stage_factors is not None:
        aa["stage_factors"] = stage_factors
    aa["coproduct_policy_v2"] = policy

    return {
        "method": method,
        "records_scaled": records_scaled,
        "stage_factors": stage_factors,
        "policy": policy,
    }


def sync_per_record_allocation_audit(bundle: dict[str, Any]) -> int:
    changed = 0

    records = ((bundle.get("structured_lci") or {}).get("records") or [])
    for rec in records:
        if not isinstance(rec, dict):
            continue
        md = rec.get("metadata")
        if not isinstance(md, dict):
            continue

        ca = md.get("coproduct_allocation")
        if not isinstance(ca, dict):
            continue

        method = ca.get("method") or "stage_energy"
        factor = ca.get("factor")
        status = ca.get("status") or "applied"
        factor_info = ca.get("factor_info") if isinstance(ca.get("factor_info"), dict) else {}

        aa = md.setdefault("allocation_audit", {})
        if not isinstance(aa, dict):
            md["allocation_audit"] = aa = {}

        before = dict(aa)

        aa["mode"] = method
        aa["method"] = method
        aa["allocation_factor"] = factor
        aa["factor"] = factor
        aa["status"] = status
        aa["applied"] = True
        aa["warning"] = None
        aa["coproduct_allocation"] = ca

        if factor_info:
            aa["factor_info"] = factor_info
            for key in (
                "main_product_energy_MJ",
                "co_product_energy_MJ",
                "linked_allocation_stage",
                "main_energy_source",
            ):
                if key in factor_info:
                    aa[key] = factor_info[key]

        if aa != before:
            changed += 1

    return changed


def collect_bundle_metadata_by_record_id(bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for obj in iter_non_metadata_containers(bundle):
        rid = get_record_id(obj)
        if not rid:
            continue
        md: dict[str, Any] = {}
        if isinstance(obj.get("metadata"), dict):
            md.update(obj["metadata"])
        for key in (
            "risk_level",
            "review_state",
            "mapping_path",
            "mapping_quality",
            "calculation_policy",
            "calculation_route",
            "needs_attention",
            "provider_name",
            "provider_reference_product",
            "provider_location",
            "provider_unit",
            "mapped_candidate_id",
            "provider_id",
        ):
            if obj.get(key) is not None:
                md.setdefault(key, obj[key])
        if md:
            out.setdefault(str(rid), {}).update(md)
    return out


def backfill_result_metadata(result: dict[str, Any], bundle: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> int:
    bundle_by_id = collect_bundle_metadata_by_record_id(bundle)
    changed = 0

    for fc in result.get("flow_contributions") or []:
        if not isinstance(fc, dict):
            continue
        md = fc.setdefault("metadata", {})
        if not isinstance(md, dict):
            fc["metadata"] = md = {}

        rid = md.get("record_id") or fc.get("record_id") or md.get("source_record_id")
        if rid is None:
            continue
        rid = str(rid)

        merged: dict[str, Any] = {}
        if rid in by_id:
            merged.update(metadata_from_mapping(by_id[rid]))
        if rid in bundle_by_id:
            merged.update(bundle_by_id[rid])

        before = dict(md)
        for key, value in merged.items():
            if value is not None:
                md.setdefault(key, value)

        cp = md.get("calculation_policy")
        if isinstance(cp, dict):
            if cp.get("mapping_quality") is not None:
                md.setdefault("mapping_quality", cp["mapping_quality"])
            if cp.get("calculation_route") is not None:
                md.setdefault("calculation_route", cp["calculation_route"])
            if cp.get("risk_level") is not None:
                md.setdefault("risk_level", cp["risk_level"])

        if md != before:
            changed += 1

    return changed


def default_output_path(path: Path) -> Path:
    if path.suffix.lower() == ".json":
        return path.with_name(path.stem + "_auditfixed.json")
    return path.with_name(path.name + "_auditfixed.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--output-bundle", default=None)
    parser.add_argument("--output-result", default=None)
    args = parser.parse_args()

    mapping_path = Path(args.mapping)
    bundle_path = Path(args.bundle)
    result_path = Path(args.result)

    mapping = load_json(mapping_path)
    bundle = load_json(bundle_path)
    result = load_json(result_path)

    by_id = mapping_by_record_id(mapping)

    bundle_enriched = enrich_bundle_metadata(bundle, by_id)
    global_policy = sync_global_allocation_audit(bundle)
    record_alloc_enriched = sync_per_record_allocation_audit(bundle)
    result_enriched = backfill_result_metadata(result, bundle, by_id)

    output_bundle = Path(args.output_bundle) if args.output_bundle else default_output_path(bundle_path)
    output_result = Path(args.output_result) if args.output_result else default_output_path(result_path)

    save_json(output_bundle, bundle)
    save_json(output_result, result)

    print("Saved audit-fixed bundle:", output_bundle)
    print("Saved audit-fixed result:", output_result)
    print("bundle records enriched:", bundle_enriched)
    print("per-record allocation audit enriched:", record_alloc_enriched)
    print("result flow metadata enriched:", result_enriched)

    print("\nGlobal allocation policy:")
    print(json.dumps(global_policy, ensure_ascii=False, indent=2)[:2000])

    print("\nAllocation fields:")
    md = bundle.get("metadata") if isinstance(bundle.get("metadata"), dict) else {}
    sba = md.get("system_boundary_audit") if isinstance(md.get("system_boundary_audit"), dict) else {}
    aa = sba.get("allocation_audit") if isinstance(sba.get("allocation_audit"), dict) else {}

    for key in (
        "coproduct_method",
        "coproduct_apply_allocation",
        "coproduct_policy_status",
        "coproduct_records_scaled",
        "allocation_mode",
        "allocation_method",
        "allocation_applied",
        "allocation_warning",
    ):
        value = bundle.get(key)
        if value is None:
            value = md.get(key)
        print(f"{key}: {value}")

    print("system_boundary_audit.allocation_audit.status:", aa.get("status"))
    print("system_boundary_audit.allocation_audit.mode:", aa.get("mode"))
    print("system_boundary_audit.allocation_audit.warning:", aa.get("warning"))
    print("system_boundary_audit.allocation_audit.records_scaled:", aa.get("records_scaled"))

    print("\nProxy/risk contribution metadata:")
    for fc in result.get("flow_contributions") or []:
        md = fc.get("metadata") or {}
        if md.get("record_id") in {"row_4", "row_12", "row_13", "row_14"}:
            print(
                md.get("record_id"),
                "| risk:", md.get("risk_level"),
                "| review_state:", md.get("review_state"),
                "| mapping_quality:", md.get("mapping_quality"),
                "| path:", md.get("mapping_path"),
            )


if __name__ == "__main__":
    main()

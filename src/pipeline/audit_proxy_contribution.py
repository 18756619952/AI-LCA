#!/usr/bin/env python3
"""
Audit contribution importance of proxy/high-risk mappings in a governed LLM-LCA/BW2 result.

This script is intentionally read-only. It does not modify mapping, BW2 bundle, or LCIA result files.

Inputs:
  --mapping: BW2-ready or governed mapping JSON with requests/records.
  --result:  BW2 result JSON after run_bundle.py and optionally postprocess_audit_metadata_v3.py.
  --governance-report: optional lifecycle governance JSON for calculation_path/risk summary.

Outputs:
  --output-csv: per-record proxy/risk contribution audit table.
  --output-json: machine-readable audit report with summary statistics.

Design principles:
  1. Proxy status is determined generically from calculation_path, review_state, mapping_quality,
     risk_level, and audit metadata. It is not flow-name-specific.
  2. Contribution matching uses record_id first, then several fallback metadata keys.
  3. Missing contribution values are reported explicitly instead of silently treated as zero.
  4. The report separates mapping risk from materiality: a high-risk proxy with tiny contribution
     is different from a high-risk proxy dominating the result.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


RISK_ORDER = {
    "none": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
    "very_high": 4,
    "critical": 5,
}

PROXY_KEYWORDS = (
    "proxy",
    "functional_proxy",
    "contextual_proxy",
    "literature_imputed",
    "engineering_estimate",
)


def load_json(path: str | Path) -> Any:
    p = Path(path)
    with p.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def first_present(d: Dict[str, Any], keys: Iterable[str], default: Any = None) -> Any:
    for k in keys:
        if isinstance(d, dict) and k in d and d[k] not in (None, ""):
            return d[k]
    return default


def nested_get(d: Any, path: Iterable[str], default: Any = None) -> Any:
    cur = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def extract_mapping_records(mapping: Any) -> List[Dict[str, Any]]:
    if isinstance(mapping, list):
        return [x for x in mapping if isinstance(x, dict)]
    if not isinstance(mapping, dict):
        return []
    for key in ("requests", "records", "mapping_records", "items", "data"):
        val = mapping.get(key)
        if isinstance(val, list):
            return [x for x in val if isinstance(x, dict)]
    # Some files may be dict keyed by record_id
    if all(isinstance(v, dict) for v in mapping.values()):
        return list(mapping.values())
    return []


def extract_governance_rows(report: Any) -> Dict[str, Dict[str, Any]]:
    if not report:
        return {}
    rows: List[Dict[str, Any]] = []
    if isinstance(report, list):
        rows = [x for x in report if isinstance(x, dict)]
    elif isinstance(report, dict):
        for key in ("records", "rows", "governance_records", "items"):
            if isinstance(report.get(key), list):
                rows = [x for x in report[key] if isinstance(x, dict)]
                break
        if not rows and isinstance(report.get("record_reports"), list):
            rows = [x for x in report["record_reports"] if isinstance(x, dict)]
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        rid = str(first_present(r, ("record_id", "id", "row_id"), ""))
        if rid:
            out[rid] = r
    return out


def recursively_find_lists(obj: Any, likely_keys: Tuple[str, ...]) -> List[List[Dict[str, Any]]]:
    found: List[List[Dict[str, Any]]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in likely_keys and isinstance(v, list) and all(isinstance(x, dict) for x in v):
                found.append(v)
            found.extend(recursively_find_lists(v, likely_keys))
    elif isinstance(obj, list):
        for x in obj:
            found.extend(recursively_find_lists(x, likely_keys))
    return found


def extract_total_impact(result: Dict[str, Any]) -> Tuple[Optional[float], str]:
    candidates = [
        result.get("total_impact"),
        result.get("baseline_total_impact"),
        nested_get(result, ("result", "total_impact")),
        nested_get(result, ("lcia", "total_impact")),
        nested_get(result, ("summary", "total_impact")),
    ]
    total = None
    for x in candidates:
        try:
            if x is not None:
                total = float(x)
                break
        except Exception:
            pass
    unit = str(
        result.get("impact_unit")
        or nested_get(result, ("result", "impact_unit"))
        or nested_get(result, ("lcia", "impact_unit"))
        or ""
    )
    return total, unit


def contribution_value_from_record(r: Dict[str, Any]) -> Optional[float]:
    keys = (
        "contribution_value",
        "impact",
        "impact_value",
        "score",
        "lcia_score",
        "absolute_contribution",
        "allocated_contribution_value",
    )
    for k in keys:
        if k in r:
            try:
                return float(r[k])
            except Exception:
                continue
    for path in (
        ("contribution", "value"),
        ("impact", "value"),
        ("lcia", "score"),
        ("metadata", "contribution_value"),
    ):
        x = nested_get(r, path)
        try:
            if x is not None:
                return float(x)
        except Exception:
            pass
    return None


def record_id_candidates(r: Dict[str, Any]) -> List[str]:
    vals = []
    keys = (
        "record_id",
        "source_record_id",
        "input_record_id",
        "row_id",
        "id",
        "lci_record_id",
    )
    for k in keys:
        x = r.get(k)
        if x:
            vals.append(str(x))
    md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
    for k in keys:
        x = md.get(k)
        if x:
            vals.append(str(x))
    for path in (
        ("record", "record_id"),
        ("input_record", "record_id"),
        ("exchange", "record_id"),
        ("audit", "record_id"),
        ("provider_audit", "record_id"),
        ("allocation_audit", "record_id"),
    ):
        x = nested_get(r, path)
        if x:
            vals.append(str(x))
    # preserve order unique
    seen = set()
    out = []
    for v in vals:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def extract_contributions(result: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    likely = (
        "flow_contributions",
        "provider_audit_records",
        "provider_audit",
        "contributions",
        "exchange_contributions",
        "records",
    )
    lists = recursively_find_lists(result, likely)
    by_record: Dict[str, Dict[str, Any]] = {}
    # Prefer lists with records that have contribution values and record ids
    scored_lists = []
    for lst in lists:
        score = 0
        for item in lst:
            if contribution_value_from_record(item) is not None:
                score += 2
            if record_id_candidates(item):
                score += 1
        scored_lists.append((score, lst))
    for _, lst in sorted(scored_lists, key=lambda x: x[0], reverse=True):
        for item in lst:
            val = contribution_value_from_record(item)
            if val is None:
                continue
            for rid in record_id_candidates(item):
                if rid not in by_record:
                    by_record[rid] = item
    return by_record


def extract_provider_fields(r: Dict[str, Any]) -> Dict[str, Any]:
    selected = r.get("selected_candidate") if isinstance(r.get("selected_candidate"), dict) else {}
    provider = r.get("provider") if isinstance(r.get("provider"), dict) else {}
    md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
    first_candidate = None
    if isinstance(r.get("resolution_candidates"), list) and r["resolution_candidates"]:
        first_candidate = next((x for x in r["resolution_candidates"] if isinstance(x, dict)), {})
    if first_candidate is None:
        first_candidate = {}

    def pick(*paths_or_keys: Any) -> Any:
        for item in paths_or_keys:
            if isinstance(item, tuple):
                root, key = item
                source = {"selected": selected, "provider": provider, "candidate": first_candidate, "metadata": md}.get(root, {})
                val = source.get(key) if isinstance(source, dict) else None
            else:
                val = r.get(item)
            if val not in (None, ""):
                return val
        return ""

    return {
        "mapped_candidate_id": pick("mapped_candidate_id", "candidate_id", "provider_id", ("selected", "candidate_id"), ("selected", "provider_id"), ("provider", "activity_id"), ("candidate", "candidate_id"), ("candidate", "provider_id")),
        "provider_name": pick("provider_name", "mapped_dataset", ("selected", "candidate_name"), ("provider", "activity_name"), ("candidate", "candidate_name")),
        "reference_product": pick("reference_product_name", "reference_product", ("selected", "reference_product_name"), ("provider", "reference_product"), ("candidate", "reference_product_name")),
        "provider_unit": pick("reference_unit", "provider_unit", ("selected", "reference_unit"), ("provider", "unit"), ("candidate", "reference_unit")),
        "provider_location": pick("provider_location", "location", ("selected", "location"), ("provider", "location"), ("candidate", "location")),
        "provider_resolution_status": pick("provider_resolution_status", ("selected", "provider_resolution_status"), ("provider", "status"), ("candidate", "provider_resolution_status")),
    }


def classify_proxy_or_risk(mapping_record: Dict[str, Any], gov: Optional[Dict[str, Any]]) -> Tuple[bool, str, str, str]:
    gov = gov or {}
    calculation_path = str(gov.get("calculation_path") or mapping_record.get("calculation_path") or "").strip()
    review_state = str(mapping_record.get("review_state") or gov.get("review_state") or "").strip()
    mapping_quality = str(mapping_record.get("mapping_quality") or gov.get("mapping_quality") or "").strip()
    risk_level = str(gov.get("risk_level") or mapping_record.get("risk_level") or "").strip().lower() or "none"

    joined = " ".join([calculation_path, review_state, mapping_quality]).lower()
    is_proxy = any(k in joined for k in PROXY_KEYWORDS) or calculation_path == "proxy_database_mapping"
    is_high_risk = RISK_ORDER.get(risk_level, 0) >= RISK_ORDER["high"]
    reason_bits = []
    if is_proxy:
        reason_bits.append("proxy_path")
    if is_high_risk:
        reason_bits.append(f"risk_{risk_level}")
    return is_proxy or is_high_risk, calculation_path, risk_level, ";".join(reason_bits)


def materiality(abs_share: Optional[float], thresholds: Tuple[float, float, float]) -> str:
    if abs_share is None:
        return "unknown_missing_contribution"
    low, med, high = thresholds
    pct = abs_share * 100.0
    if pct >= high:
        return "high_materiality"
    if pct >= med:
        return "medium_materiality"
    if pct >= low:
        return "low_materiality"
    return "minor_materiality"


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit proxy/high-risk contribution materiality in LLM-LCA BW2 results.")
    ap.add_argument("--mapping", required=True, help="Governed/BW2-ready mapping JSON")
    ap.add_argument("--result", required=True, help="BW2 LCIA result JSON, preferably audit-fixed")
    ap.add_argument("--governance-report", default="", help="Optional lifecycle governance JSON")
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--include-all", action="store_true", help="Include all records, not just proxy/high-risk records")
    ap.add_argument("--materiality-thresholds", default="0.1,1,5", help="Percent thresholds for low, medium, high materiality; default 0.1,1,5")
    ap.add_argument("--fail-if-high-risk-material", action="store_true", help="Exit nonzero if high/very_high/critical risk record has medium/high materiality")
    args = ap.parse_args()

    thresholds = tuple(float(x.strip()) for x in args.materiality_thresholds.split(","))
    if len(thresholds) != 3:
        raise ValueError("--materiality-thresholds must contain three comma-separated percent values")

    mapping = load_json(args.mapping)
    result = load_json(args.result)
    gov_report = load_json(args.governance_report) if args.governance_report else None

    records = extract_mapping_records(mapping)
    gov_by_id = extract_governance_rows(gov_report)
    contrib_by_id = extract_contributions(result if isinstance(result, dict) else {})
    total_impact, impact_unit = extract_total_impact(result if isinstance(result, dict) else {})

    output_rows: List[Dict[str, Any]] = []
    risk_counter = Counter()
    materiality_counter = Counter()
    contribution_sum_by_risk = defaultdict(float)
    missing_contribution_count = 0

    for r in records:
        rid = str(first_present(r, ("record_id", "id", "row_id"), ""))
        if not rid:
            continue
        gov = gov_by_id.get(rid, {})
        include, calculation_path, risk_level, include_reason = classify_proxy_or_risk(r, gov)
        if not args.include_all and not include:
            continue

        flow_name = str(first_present(r, ("raw_flow_name", "canonical_flow_name", "flow_name", "name"), ""))
        stage = str(first_present(r, ("stage", "process_stage"), gov.get("stage", "")))
        record_role = str(gov.get("record_role") or r.get("record_role") or r.get("flow_type") or "")
        review_state = str(r.get("review_state") or gov.get("review_state") or "")
        mapping_quality = str(r.get("mapping_quality") or gov.get("mapping_quality") or "")
        decision = str(r.get("decision") or r.get("resolution_decision") or "")
        amount = first_present(r, ("amount", "normalized_amount"), "")
        unit = first_present(r, ("unit", "normalized_unit"), "")
        provider = extract_provider_fields(r)

        contrib_record = contrib_by_id.get(rid)
        contrib_val = contribution_value_from_record(contrib_record) if contrib_record else None
        if contrib_val is None:
            missing_contribution_count += 1
            share = None
            abs_share = None
        else:
            share = contrib_val / total_impact if total_impact not in (None, 0) else None
            abs_share = abs(contrib_val) / abs(total_impact) if total_impact not in (None, 0) else None
            contribution_sum_by_risk[risk_level] += contrib_val

        mat = materiality(abs_share, thresholds)
        risk_counter[risk_level] += 1
        materiality_counter[mat] += 1

        output_rows.append({
            "record_id": rid,
            "flow_name": flow_name,
            "stage": stage,
            "record_role": record_role,
            "decision": decision,
            "review_state": review_state,
            "calculation_path": calculation_path,
            "mapping_quality": mapping_quality,
            "risk_level": risk_level,
            "include_reason": include_reason,
            "amount": amount,
            "unit": unit,
            "mapped_candidate_id": provider["mapped_candidate_id"],
            "provider_name": provider["provider_name"],
            "reference_product": provider["reference_product"],
            "provider_unit": provider["provider_unit"],
            "provider_location": provider["provider_location"],
            "provider_resolution_status": provider["provider_resolution_status"],
            "contribution_value": "" if contrib_val is None else contrib_val,
            "contribution_unit": impact_unit,
            "share_of_total": "" if share is None else share,
            "abs_share_of_total": "" if abs_share is None else abs_share,
            "share_percent": "" if share is None else share * 100.0,
            "abs_share_percent": "" if abs_share is None else abs_share * 100.0,
            "materiality_class": mat,
            "contribution_match_found": contrib_val is not None,
        })

    output_rows.sort(key=lambda x: (-(abs(float(x["abs_share_of_total"])) if x["abs_share_of_total"] != "" else -1), x["record_id"]))

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "record_id", "flow_name", "stage", "record_role", "decision", "review_state",
        "calculation_path", "mapping_quality", "risk_level", "include_reason",
        "amount", "unit", "mapped_candidate_id", "provider_name", "reference_product",
        "provider_unit", "provider_location", "provider_resolution_status",
        "contribution_value", "contribution_unit", "share_of_total", "abs_share_of_total",
        "share_percent", "abs_share_percent", "materiality_class", "contribution_match_found",
    ]
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in output_rows:
            w.writerow(row)

    high_risk_material = [
        r for r in output_rows
        if RISK_ORDER.get(str(r["risk_level"]).lower(), 0) >= RISK_ORDER["high"]
        and r["materiality_class"] in {"medium_materiality", "high_materiality"}
    ]

    summary = {
        "input_mapping": str(args.mapping),
        "input_result": str(args.result),
        "governance_report": str(args.governance_report) if args.governance_report else None,
        "total_impact": total_impact,
        "impact_unit": impact_unit,
        "records_total_in_mapping": len(records),
        "records_reported": len(output_rows),
        "missing_contribution_count": missing_contribution_count,
        "risk_level_counts": dict(risk_counter),
        "materiality_counts": dict(materiality_counter),
        "contribution_sum_by_risk": dict(contribution_sum_by_risk),
        "high_risk_material_count": len(high_risk_material),
        "high_risk_material_records": high_risk_material,
        "top_records": output_rows[:10],
        "interpretation": {
            "minor_materiality": f"abs share < {thresholds[0]}% of total",
            "low_materiality": f"{thresholds[0]}% <= abs share < {thresholds[1]}% of total",
            "medium_materiality": f"{thresholds[1]}% <= abs share < {thresholds[2]}% of total",
            "high_materiality": f"abs share >= {thresholds[2]}% of total",
        },
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Proxy/risk contribution audit complete")
    print(f"  mapping_records: {len(records)}")
    print(f"  reported_records: {len(output_rows)}")
    print(f"  total_impact: {total_impact} {impact_unit}")
    print(f"  output_csv: {out_csv}")
    print(f"  output_json: {out_json}")
    print(f"  missing_contribution_count: {missing_contribution_count}")
    print(f"  risk_level_counts: {dict(risk_counter)}")
    print(f"  materiality_counts: {dict(materiality_counter)}")
    print(f"  high_risk_material_count: {len(high_risk_material)}")
    if high_risk_material:
        print("\nHigh-risk material records:")
        for r in high_risk_material[:20]:
            print(f"  - {r['record_id']} | {r['flow_name']} | risk={r['risk_level']} | abs_share={r['abs_share_percent']}% | contribution={r['contribution_value']} {impact_unit}")

    if args.fail_if_high_risk_material and high_risk_material:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

from .flow_semantics import is_fuel_inventory_exchange, is_transport_service_exchange
from .io import first_existing, read_json, write_json
from .schema import BaselineRecord


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_case_model(
    *,
    source_full_pipeline: Path,
    output_dir: Path,
    case_id: str,
    max_hotspots: int = 12,
    hotspot_coverage_threshold: float = 0.90,
    min_hotspots: int = 3,
) -> dict[str, Any]:
    baseline_dir = output_dir / "00_baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    source_snapshot = source_full_pipeline / "00_baseline_snapshot"
    if not source_snapshot.exists():
        source_snapshot = source_full_pipeline / "00_baseline"
    source_inputs = source_full_pipeline / "00_inputs"
    if not source_inputs.exists():
        source_inputs = source_snapshot / "inputs"
    copied: dict[str, dict[str, str]] = {}
    for src in sorted(source_snapshot.glob("*.json")):
        dst = baseline_dir / src.name
        shutil.copy2(src, dst)
        copied[src.name] = {"source": str(src), "path": str(dst), "sha256": sha256_file(dst)}
    if source_inputs.exists():
        inputs_dst = baseline_dir / "inputs"
        inputs_dst.mkdir(exist_ok=True)
        for src in sorted(source_inputs.glob("*.json")):
            dst = inputs_dst / src.name
            shutil.copy2(src, dst)
            copied[f"inputs/{src.name}"] = {"source": str(src), "path": str(dst), "sha256": sha256_file(dst)}

    bundle_path = first_existing(
        list(baseline_dir.glob("bw2_ready_bundle_*.json")),
        "BW2-ready baseline bundle",
    )
    result_path = first_existing(
        list(baseline_dir.glob("bw2_result_*.json")),
        "baseline LCIA result",
    )
    mapping_path = first_existing(
        list(baseline_dir.glob("mapping_*.json")),
        "baseline mapping",
    )
    hotspot_path = _find_hotspot_attribution(source_full_pipeline, baseline_dir)

    bundle = read_json(bundle_path)
    result = read_json(result_path)
    mapping = read_json(mapping_path)
    hotspot_doc = read_json(hotspot_path) if hotspot_path else {"hotspots": []}

    structured_lci = bundle.get("structured_lci") or {}
    records = structured_lci.get("records") or []
    contributions_by_record = _contributions_by_record(result)
    baseline_records = [
        _record_from_baseline(row, contributions_by_record.get(str(row.get("record_id") or ""), {}))
        for row in records
        if isinstance(row, dict)
    ]
    baseline_records = [r for r in baseline_records if r.record_id]
    baseline_records.extend(
        _contribution_only_records(
            result=result,
            existing_record_ids={r.record_id for r in baseline_records},
        )
    )
    hotspots, hotspot_selection = _hotspot_rows(
        hotspot_doc,
        max_hotspots=max_hotspots,
        coverage_threshold=hotspot_coverage_threshold,
        min_hotspots=min_hotspots,
    )
    if not hotspots:
        hotspots, hotspot_selection = _hotspot_rows_from_records(
            baseline_records,
            max_hotspots=max_hotspots,
            coverage_threshold=hotspot_coverage_threshold,
            min_hotspots=min_hotspots,
        )
    hotspot_ids = {str(h.get("record_id") or "") for h in hotspots}

    case_model = {
        "schema_version": "baseline_driven_optimization_case_model_v1",
        "case_id": case_id,
        "product_name": structured_lci.get("product_name") or mapping.get("product_name") or "",
        "functional_unit": structured_lci.get("functional_unit") or mapping.get("functional_unit") or "",
        "system_boundary": structured_lci.get("system_boundary") or mapping.get("system_boundary") or "",
        "baseline_total_impact": result.get("total_impact"),
        "impact_unit": result.get("impact_unit"),
        "method_name": result.get("method_name"),
        "impact_method": _impact_method(result),
        "baseline_artifacts": {
            "bundle": str(bundle_path),
            "result": str(result_path),
            "mapping": str(mapping_path),
            "hotspot_attribution": str(hotspot_path) if hotspot_path else "",
            "copied": copied,
        },
        "hotspot_selection": hotspot_selection,
        "records": [r.to_dict() for r in baseline_records],
        "hotspots": [
            {
                **h,
                "case_model_record": next((r.to_dict() for r in baseline_records if r.record_id == str(h.get("record_id") or "")), None),
            }
            for h in hotspots
        ],
        "selected_hotspot_record_ids": sorted(hotspot_ids),
    }
    write_json(output_dir / "01_case_model" / "case_model.json", case_model)
    return case_model


def _find_hotspot_attribution(source_full_pipeline: Path, baseline_dir: Path) -> Path | None:
    candidates = [
        source_full_pipeline / "01_hotspots" / "hotspot_attribution.json",
        baseline_dir / "hotspot_attribution.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _contributions_by_record(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in result.get("flow_contributions") or []:
        if not isinstance(row, dict):
            continue
        meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        rid = str(meta.get("record_id") or "").strip()
        if rid:
            out[rid] = row
    return out


def _hotspot_rows(
    doc: dict[str, Any],
    *,
    max_hotspots: int,
    coverage_threshold: float,
    min_hotspots: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = doc.get("hotspots") or doc.get("rows") or []
    normalized = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        rid = str(row.get("record_id") or meta.get("record_id") or "").strip()
        if not rid:
            continue
        normalized.append({
            "record_id": rid,
            "flow_name": row.get("flow_name") or row.get("name") or meta.get("raw_flow_name") or "",
            "impact": _float(row.get("impact") or row.get("contribution_value")),
            "impact_share": _float(row.get("impact_share") or row.get("contribution_share")),
            "provider_name": row.get("provider_name") or meta.get("provider_name") or "",
            "reference_product": row.get("reference_product") or meta.get("reference_product") or "",
            "location": row.get("location") or meta.get("location") or "",
        })
    normalized.sort(key=lambda r: abs(float(r.get("impact_share") or 0)), reverse=True)
    selected, audit = _select_hotspots_by_coverage(
        normalized,
        max_hotspots=max_hotspots,
        coverage_threshold=coverage_threshold,
        min_hotspots=min_hotspots,
        source=str(doc.get("schema_version") or "hotspot_attribution"),
    )
    return selected, audit


def _hotspot_rows_from_records(
    records: list[BaselineRecord],
    *,
    max_hotspots: int,
    coverage_threshold: float,
    min_hotspots: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    for record in records:
        if not record.record_id or not record.impact:
            continue
        rows.append({
            "record_id": record.record_id,
            "flow_name": record.flow_name,
            "impact": record.impact,
            "impact_share": record.impact_share,
            "provider_name": record.provider_name,
            "reference_product": record.reference_product,
            "location": record.provider_location,
            "hotspot_source": "derived_from_baseline_lcia_contribution",
        })
    rows.sort(key=lambda r: abs(float(r.get("impact_share") or 0)), reverse=True)
    selected, audit = _select_hotspots_by_coverage(
        rows,
        max_hotspots=max_hotspots,
        coverage_threshold=coverage_threshold,
        min_hotspots=min_hotspots,
        source="derived_from_baseline_lcia_contribution",
    )
    return selected, audit


def _select_hotspots_by_coverage(
    rows: list[dict[str, Any]],
    *,
    max_hotspots: int,
    coverage_threshold: float,
    min_hotspots: int,
    source: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eligible = [
        row
        for row in rows
        if str(row.get("record_id") or "").strip()
        and abs(float(row.get("impact_share") or 0)) > 0
    ]
    max_count = max(1, int(max_hotspots or len(eligible) or 1))
    min_count = max(0, min(int(min_hotspots or 0), max_count))
    threshold = float(coverage_threshold or 0.90)
    threshold = min(max(threshold, 0.0), 1.0)
    selected: list[dict[str, Any]] = []
    cumulative = 0.0
    total_abs_share = sum(abs(float(row.get("impact_share") or 0)) for row in eligible)

    for row in eligible:
        if len(selected) >= max_count:
            break
        selected.append(row)
        cumulative += abs(float(row.get("impact_share") or 0))
        if len(selected) >= min_count and cumulative >= threshold:
            break

    audit = {
        "policy": "cumulative_absolute_impact_share_threshold_with_min_and_max",
        "source": source,
        "coverage_threshold": threshold,
        "min_hotspots": min_count,
        "max_hotspots": max_count,
        "available_hotspot_count": len(eligible),
        "selected_hotspot_count": len(selected),
        "selected_absolute_impact_share": cumulative,
        "available_absolute_impact_share": total_abs_share,
        "threshold_reached": cumulative >= threshold,
        "truncated_by_max_hotspots": bool(selected and len(selected) >= max_count and cumulative < threshold),
    }
    return selected, audit


def _record_from_baseline(row: dict[str, Any], contribution: dict[str, Any]) -> BaselineRecord:
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    semantic = row.get("semantic_contract") if isinstance(row.get("semantic_contract"), dict) else {}
    contrib_meta = contribution.get("metadata") if isinstance(contribution.get("metadata"), dict) else {}
    record_id = str(row.get("record_id") or metadata.get("record_id") or semantic.get("record_id") or contrib_meta.get("record_id") or "").strip()
    provider_name = _first(
        contrib_meta.get("provider_name"),
        metadata.get("provider_name"),
        _nested(metadata, "resolution_result", "selected_candidate", "candidate_name"),
    )
    reference_product = _first(
        contrib_meta.get("reference_product"),
        contrib_meta.get("provider_reference_product"),
        metadata.get("provider_reference_product"),
    )
    provider_location = _first(
        contrib_meta.get("location"),
        contrib_meta.get("provider_location"),
        metadata.get("provider_location"),
    )
    provider_key = contrib_meta.get("provider_key")
    biosphere_key = contrib_meta.get("biosphere_key")
    input_key = _input_key(provider_key or biosphere_key)
    converted_amount = _float(
        contrib_meta.get("converted_amount")
        or metadata.get("converted_amount")
        or row.get("amount")
        or row.get("value")
    )
    return BaselineRecord(
        record_id=record_id,
        flow_name=str(row.get("flow_name") or contrib_meta.get("raw_flow_name") or contribution.get("name") or ""),
        flow_type=str(row.get("flow_type") or contrib_meta.get("flow_type") or ""),
        flow_class=_flow_class(row, contrib_meta),
        stage=str(row.get("stage") or contrib_meta.get("stage") or ""),
        amount=_float(row.get("amount") or row.get("value") or contrib_meta.get("converted_amount")),
        unit=str(row.get("unit") or row.get("units") or contrib_meta.get("provider_unit") or ""),
        provider_name=str(provider_name or ""),
        reference_product=str(reference_product or ""),
        provider_location=str(provider_location or ""),
        provider_unit=str(contrib_meta.get("provider_unit") or metadata.get("provider_unit") or ""),
        provider_id=str(contrib_meta.get("provider_id") or contrib_meta.get("mapped_candidate_id") or metadata.get("provider_id") or ""),
        impact=_float(contribution.get("contribution_value")),
        impact_share=_float(contribution.get("contribution_share")),
        exchange_type=str(contrib_meta.get("exchange_type") or ""),
        input_key=input_key,
        converted_amount=converted_amount,
        raw=row,
    )


def _contribution_only_records(*, result: dict[str, Any], existing_record_ids: set[str]) -> list[BaselineRecord]:
    records: list[BaselineRecord] = []
    for contribution in result.get("flow_contributions") or []:
        if not isinstance(contribution, dict):
            continue
        meta = contribution.get("metadata") if isinstance(contribution.get("metadata"), dict) else {}
        rid = str(meta.get("record_id") or "").strip()
        if not rid or rid in existing_record_ids:
            continue
        input_key = _input_key(meta.get("provider_key") or meta.get("biosphere_key"))
        if not input_key:
            continue
        records.append(_record_from_contribution_only(contribution))
    return records


def _record_from_contribution_only(contribution: dict[str, Any]) -> BaselineRecord:
    meta = contribution.get("metadata") if isinstance(contribution.get("metadata"), dict) else {}
    rid = str(meta.get("record_id") or "").strip()
    exchange_type = str(meta.get("exchange_type") or "")
    provider_key = meta.get("provider_key")
    biosphere_key = meta.get("biosphere_key")
    raw_row = {
        "record_id": rid,
        "flow_name": contribution.get("name") or meta.get("raw_flow_name") or meta.get("biosphere_name") or meta.get("provider_name") or rid,
        "flow_type": meta.get("flow_type") or ("emission" if exchange_type == "biosphere" else "input"),
        "unit": meta.get("provider_unit") or "",
        "metadata": meta,
        "source": "baseline_result_flow_contribution_only",
    }
    return BaselineRecord(
        record_id=rid,
        flow_name=str(raw_row["flow_name"] or ""),
        flow_type=str(raw_row["flow_type"] or ""),
        flow_class=_flow_class(raw_row, meta),
        stage=str(meta.get("stage") or ""),
        amount=_float(meta.get("converted_amount")),
        unit=str(meta.get("provider_unit") or ""),
        provider_name=str(meta.get("provider_name") or meta.get("biosphere_name") or ""),
        reference_product=str(meta.get("reference_product") or meta.get("provider_reference_product") or ""),
        provider_location=str(meta.get("location") or meta.get("provider_location") or ""),
        provider_unit=str(meta.get("provider_unit") or ""),
        provider_id=str(meta.get("provider_id") or meta.get("mapped_candidate_id") or ""),
        impact=_float(contribution.get("contribution_value")),
        impact_share=_float(contribution.get("contribution_share")),
        exchange_type=exchange_type,
        input_key=_input_key(provider_key or biosphere_key),
        converted_amount=_float(meta.get("converted_amount")),
        raw=raw_row,
    )


def _input_key(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return [str(value[0]), str(value[1])]
    return []


def _flow_class(row: dict[str, Any], meta: dict[str, Any]) -> str:
    text = " ".join(
        str(x or "").lower()
        for x in [
            row.get("flow_name"),
            row.get("flow_type"),
            row.get("category"),
            meta.get("flow_type"),
            meta.get("reference_product"),
            meta.get("provider_name"),
        ]
    )
    unit_text = str(row.get("unit") or row.get("units") or meta.get("provider_unit") or "").lower()
    if "electricity" in text:
        return "electricity"
    if _is_direct_emission_exchange(row, meta, text):
        return "direct_emission"
    if is_fuel_inventory_exchange(text, unit_text):
        return "fuel_or_heat"
    if is_transport_service_exchange(text, unit_text):
        return "transport"
    if any(x in text for x in ["carbon dioxide", "co2", "methane", "nitrogen oxides", "sulfur oxides"]):
        return "chemical_or_material"
    if any(x in text for x in ["chemical", "acid", "glycol", "ethylene", "sodium hydroxide", "retention aid"]):
        return "chemical_or_material"
    if any(x in text for x in ["pulp", "paper", "polyethylene", "pet", "hdpe", "bauxite", "bitumen"]):
        return "material"
    return str(row.get("category") or meta.get("flow_type") or "material")


def _is_direct_emission_exchange(row: dict[str, Any], meta: dict[str, Any], text: str) -> bool:
    flow_type = str(row.get("flow_type") or meta.get("flow_type") or "").lower()
    exchange_type = str(meta.get("exchange_type") or "").lower()
    if not (exchange_type == "biosphere" or "emission" in flow_type or "elementary" in flow_type):
        return False
    return any(
        marker in text
        for marker in [
            "carbon dioxide",
            "co2",
            "methane",
            "dinitrogen monoxide",
            "nitrous oxide",
            "nitrogen oxides",
            "nitric oxide",
            "nitrogen dioxide",
            "sulfur dioxide",
            "sulphur dioxide",
            "particulate",
            "nmvoc",
            "hydrogen chloride",
            "fluoride",
            "arsenic",
            "cadmium",
            "chromium",
            "mercury",
            "nickel",
            "lead",
            "zinc",
            "copper",
        ]
    )


def _nested(obj: dict[str, Any], *keys: str) -> Any:
    cur: Any = obj
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _first(*values: Any) -> Any:
    for value in values:
        if value not in (None, "", [], {}):
            return value
    return ""


def _float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def _impact_method(result: dict[str, Any]) -> list[str]:
    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    method = metadata.get("impact_method") or result.get("impact_method") or result.get("method")
    if isinstance(method, (list, tuple)):
        return [str(x) for x in method]
    method_name = str(result.get("method_name") or "")
    if "/" in method_name:
        return [part.strip() for part in method_name.split("/") if part.strip()]
    return [method_name] if method_name else []

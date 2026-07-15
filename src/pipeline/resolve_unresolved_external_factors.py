#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from src.llm.openai_compatible_client import call_openai_compatible_chat
except Exception:  # pragma: no cover - import failure is reported at runtime
    call_openai_compatible_chat = None


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def records_container(mapping: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    for key in ("records", "mappings", "rows", "requests"):
        val = mapping.get(key)
        if isinstance(val, list):
            return val, key
    raise RuntimeError(f"No records/mappings/rows list found in mapping; keys={list(mapping.keys())}")


def set_records(mapping: dict[str, Any], key: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    out = dict(mapping)
    out[key] = records
    return out


def clean_json_text(text: str) -> dict[str, Any]:
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except Exception:
        match = re.search(r"\{.*\}", raw, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(0))


def _as_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except Exception:
        return None


def build_prompt(
    *,
    task: dict[str, Any],
    record: dict[str, Any],
    case_id: str,
    product_name: str,
    functional_unit: str,
    system_boundary: str,
) -> list[dict[str, str]]:
    factor_metric = (
        "the same climate metric used by the case. Use kg CO2-eq per input unit for GWP cases "
        "or kg CO2 per input unit for direct-CO2 cases if the case/source explicitly uses direct CO2."
    )
    user = {
        "case_id": case_id,
        "product_name": product_name,
        "functional_unit": functional_unit,
        "system_boundary": system_boundary,
        "unresolved_record": {
            "record_id": task.get("record_id") or record.get("record_id"),
            "flow_name": task.get("flow_name") or record.get("flow_name"),
            "amount": task.get("amount") if task.get("amount") is not None else record.get("amount"),
            "unit": task.get("unit") or record.get("unit"),
            "stage": task.get("stage") or record.get("stage"),
            "reason": task.get("reason"),
            "required_factor_type": task.get("required_factor_type") or factor_metric,
        },
        "database_resolution_status": "No acceptable provider candidate passed the mapping/reviewer/provider-family gates.",
        "required_output_schema": {
            "record_id": "same record id",
            "status": "factor_provided or insufficient_evidence",
            "factor_value": "numeric factor per one input unit, not multiplied by the row amount",
            "factor_unit": "for example kg CO2-eq/kg, kg CO2/kg, kg CO2-eq/MJ, kg CO2-eq/kWh",
            "source_basis": "short explanation of how the factor was selected or derived",
            "source_claim": {
                "title": "source title/report/database/EPD/standard/name",
                "doi": "DOI if available, otherwise empty string",
                "url": "URL if available, otherwise empty string",
                "source_type": "journal_article/report/database/EPD/standard/supplier/other",
                "year_or_version": "year or version if available",
            },
            "system_boundary": "boundary represented by the factor",
            "geography": "geographic representativeness",
            "applicability_reason": "why the factor is applicable to this unresolved input",
            "uncertainty_note": "uncertainty or quality limitation",
        },
    }
    return [
        {
            "role": "system",
            "content": (
                "You are supporting an automated LCA baseline inventory. A foreground input could not be mapped to "
                "the background database. Search for a defensible climate-impact factor for the unresolved input. "
                "Return JSON only. Do not invent a database provider. Do not multiply by the row amount. If you cannot "
                "find a usable factor with a source claim, return status='insufficient_evidence'. External source claims "
                "will be recorded for human review; you do not need to verify truth beyond reporting the claim."
            ),
        },
        {"role": "user", "content": json.dumps(user, ensure_ascii=False, indent=2)},
    ]


def normalize_factor_response(response: dict[str, Any], *, task: dict[str, Any], search_info: dict[str, Any] | None) -> dict[str, Any] | None:
    status = str(response.get("status") or "").strip().lower()
    factor_value = _as_float(response.get("factor_value"))
    factor_unit = str(response.get("factor_unit") or response.get("unit") or "").strip()
    if status != "factor_provided" or factor_value is None or not factor_unit:
        return None
    source_claim = response.get("source_claim") if isinstance(response.get("source_claim"), dict) else {}
    return {
        "schema_version": "unresolved_external_factor_v1",
        "factor_value": factor_value,
        "factor_unit": factor_unit,
        "unit": factor_unit,
        "source_basis": str(response.get("source_basis") or "").strip(),
        "source_claim": source_claim,
        "system_boundary": str(response.get("system_boundary") or "").strip(),
        "geography": str(response.get("geography") or "").strip(),
        "year_or_version": str(response.get("year_or_version") or source_claim.get("year_or_version") or "").strip(),
        "applicability_reason": str(response.get("applicability_reason") or "").strip(),
        "uncertainty_note": str(response.get("uncertainty_note") or "").strip(),
        "source_verification": "not_performed",
        "human_review_required": True,
        "parameter_source_type": "llm_search_external_claim",
        "imputation_reason": task.get("reason") or "unresolved_required_record_no_database_provider",
        "search_info": search_info or {},
    }


def apply_external_factor(record: dict[str, Any], factor: dict[str, Any]) -> dict[str, Any]:
    out = dict(record)
    md = out.get("metadata") if isinstance(out.get("metadata"), dict) else {}
    md = dict(md)
    md["external_factor"] = factor
    md["imputed_factor"] = factor
    md["resolution_decision"] = "accept"
    md["review_state"] = "external_factor_imputed"
    md["mapping_quality"] = "source_alignment_external_factor"
    md["risk_level"] = "very_high"
    md["bw2_inclusion_status"] = "included_external_factor"
    md["bw2_inclusion_reason"] = "unresolved_provider_external_factor_imputation"
    policy = md.get("calculation_policy") if isinstance(md.get("calculation_policy"), dict) else {}
    policy = dict(policy)
    policy.update(
        {
            "include_in_mapping": False,
            "include_in_calculation": True,
            "calculation_route": "literature_imputed_factor",
            "mapping_quality": "source_alignment_external_factor",
            "risk_level": "very_high",
            "required_human_check": True,
            "policy_source": "unresolved_external_factor_resolver",
        }
    )
    md["calculation_policy"] = policy
    contract = md.get("semantic_contract") if isinstance(md.get("semantic_contract"), dict) else {}
    contract = dict(contract)
    contract.update(
        {
            "external_factor_route": True,
            "requires_provider": False,
            "provider_allowed": False,
            "mapping_eligible": False,
            "requires_calculation": True,
            "calculation_route": "literature_imputed_factor",
            "contract_source": "unresolved_external_factor_resolver",
        }
    )
    md["semantic_contract"] = contract
    out["metadata"] = md
    out["external_factor"] = factor
    out["imputed_factor"] = factor
    out["semantic_contract"] = contract
    out["calculation_policy"] = policy
    out["decision"] = "accept"
    out["resolution_decision"] = "accept"
    out["review_state"] = "external_factor_imputed"
    out["mapping_quality"] = "source_alignment_external_factor"
    out["risk_level"] = "very_high"
    out["provider_resolution_status"] = "external_factor_available"
    out["needs_attention"] = True
    out["required_human_check"] = True
    out["selected_candidate"] = None
    out["final_selected_provider"] = None
    out["provider"] = {}
    return out


def resolve_task(
    *,
    task: dict[str, Any],
    record: dict[str, Any],
    case_id: str,
    product_name: str,
    functional_unit: str,
    system_boundary: str,
    enable_search: bool,
    dry_run: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    audit: dict[str, Any] = {
        "record_id": task.get("record_id") or record.get("record_id"),
        "flow_name": task.get("flow_name") or record.get("flow_name"),
        "status": "not_attempted",
        "enable_search": enable_search,
    }
    if dry_run:
        audit["status"] = "dry_run"
        return None, audit
    if call_openai_compatible_chat is None:
        audit["status"] = "llm_client_unavailable"
        return None, audit
    try:
        base_messages = build_prompt(
            task=task,
            record=record,
            case_id=case_id,
            product_name=product_name,
            functional_unit=functional_unit,
            system_boundary=system_boundary,
        )
        search_info: dict[str, Any] = {}
        search_content = ""
        if enable_search:
            search_result = call_openai_compatible_chat(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an LCA evidence search assistant. Search for source claims and concise notes. "
                            "Do not worry about final JSON; collect candidate source titles, DOI/URL, and factor clues."
                        ),
                    },
                    base_messages[-1],
                ],
                temperature=0,
                max_tokens=1200,
                enable_search=True,
                return_search_info=True,
                require_web_sources=True,
                search_options={"max_uses": 5},
                timeout=int(os.getenv("LLM_EXTERNAL_FACTOR_SEARCH_TIMEOUT_SECONDS", "180")),
            )
            if isinstance(search_result, dict):
                search_content = str(search_result.get("content") or "")
                search_info = search_result.get("search_info") if isinstance(search_result.get("search_info"), dict) else {}
            else:
                search_content = str(search_result or "")

        synthesis_payload = {
            "original_task": json.loads(base_messages[-1]["content"]),
            "search_content": search_content,
            "search_results": (search_info or {}).get("search_results") or [],
            "instruction": (
                "Using the search evidence above if useful, return one strict JSON object following required_output_schema. "
                "If the evidence does not support a numeric factor, return status='insufficient_evidence'."
            ),
        }
        result = call_openai_compatible_chat(
            messages=[
                base_messages[0],
                {"role": "user", "content": json.dumps(synthesis_payload, ensure_ascii=False, indent=2)},
            ],
            temperature=0,
            max_tokens=2200,
            response_format={"type": "json_object"},
            enable_search=False,
            timeout=int(os.getenv("LLM_EXTERNAL_FACTOR_TIMEOUT_SECONDS", "180")),
        )
        content = str(result.get("content") if isinstance(result, dict) and "content" in result else result or "")
        parsed = clean_json_text(content)
        factor = normalize_factor_response(parsed, task=task, search_info=search_info)
        audit.update(
            {
                "status": "resolved" if factor else "not_resolved",
                "search_content_preview": search_content[:2000],
                "raw_response": parsed,
                "search_info": search_info,
                "factor": factor,
            }
        )
        return factor, audit
    except Exception as exc:
        audit.update({"status": "llm_error", "error": str(exc)})
        return None, audit


def main() -> int:
    ap = argparse.ArgumentParser(description="Resolve unresolved required mapping rows as explicit external-factor contributions.")
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--imputation-tasks", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--case-id", default="")
    ap.add_argument("--product-name", default="")
    ap.add_argument("--functional-unit", default="")
    ap.add_argument("--system-boundary", default="")
    ap.add_argument("--enable-search", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    mapping = load_json(args.mapping)
    tasks_doc = load_json(args.imputation_tasks)
    tasks = tasks_doc.get("tasks") if isinstance(tasks_doc.get("tasks"), list) else []
    records, key = records_container(mapping)
    by_id = {str(r.get("record_id") or ""): r for r in records if isinstance(r, dict)}
    resolved_by_id: dict[str, dict[str, Any]] = {}
    audit_records: list[dict[str, Any]] = []

    for task in tasks:
        if not isinstance(task, dict):
            continue
        rid = str(task.get("record_id") or "").strip()
        record = by_id.get(rid)
        if not record:
            audit_records.append({"record_id": rid, "status": "record_not_found"})
            continue
        factor, audit = resolve_task(
            task=task,
            record=record,
            case_id=args.case_id,
            product_name=args.product_name,
            functional_unit=args.functional_unit,
            system_boundary=args.system_boundary,
            enable_search=args.enable_search,
            dry_run=args.dry_run,
        )
        audit_records.append(audit)
        if factor:
            resolved_by_id[rid] = factor

    out_records = [
        apply_external_factor(r, resolved_by_id[str(r.get("record_id") or "")])
        if str(r.get("record_id") or "") in resolved_by_id
        else r
        for r in records
    ]
    dump_json(args.output, set_records(mapping, key, out_records))
    report = {
        "schema_version": "unresolved_external_factor_resolution_v1",
        "mapping_path": args.mapping,
        "imputation_tasks_path": args.imputation_tasks,
        "output_mapping": args.output,
        "case_id": args.case_id,
        "task_count": len(tasks),
        "resolved_count": len(resolved_by_id),
        "unresolved_count": len(tasks) - len(resolved_by_id),
        "enable_search": bool(args.enable_search),
        "records": audit_records,
    }
    dump_json(args.audit, report)
    print("Unresolved external-factor resolution complete")
    print(f"  tasks: {len(tasks)}")
    print(f"  resolved: {len(resolved_by_id)}")
    print(f"  output: {args.output}")
    print(f"  audit: {args.audit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

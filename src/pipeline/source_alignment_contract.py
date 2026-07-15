from __future__ import annotations
# N62E_BYPASS_STAGE_FACTORS_WHEN_SOURCE_CREDIT_APPLIED_V1
# N62D_SOURCE_CREDIT_ALLOCATION_GATE_V1
# N62B_SOURCE_CREDIT_RETRIEVAL_PROFILE_V1

"""Source-alignment and allocation contract utilities for LLM-LCA benchmark cases.

This module is intentionally defensive. It supports benchmark-locked source
allocation while preserving generic LCI operation. For stage-level allocation,
it requires explicit row-stage assignment from YAML, semantic plan, record
fields, or conservative deterministic inference; it never silently assigns all
unspecified rows to the first stage factor.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
import copy
import json
import os
import re

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None


ALLOWED_ALLOCATION_STATES = {
    "unknown",
    "normalized_unallocated",
    "normalized_allocated",
    "mixed_or_uncertain",
    "not_applicable",
    "needs_case_csv_check",
    "target_metric_unresolved",
}

ALLOCATABLE_AMOUNT_KEYS = [
    "amount",
    "normalized_amount",
    "amount_normalized",
    "amount_to_functional_unit",
    "amount_per_functional_unit",
    "exchange_amount",
    "bw2_amount",
]

EXCLUDED_ROLE_TERMS = [
    "foreground_product_output",
    "co_product_output",
    "coproduct_output",
    "foreground_internal_connector",
    "conversion_or_yield_relation",
    "coproduct_allocation_relation",
    "informational_record",
]

UNSPECIFIED_STAGE_VALUES = {
    "",
    "none",
    "null",
    "unknown",
    "unspecified",
    "unspecified_stage",
    "not_specified",
    "na",
    "n/a",
}


def _as_bool(v: Any, default: bool = False) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    s = str(v).strip().lower()
    if s in {"true", "yes", "y", "1", "on", "required"}:
        return True
    if s in {"false", "no", "n", "0", "off", "none"}:
        return False
    return default


def _safe_lower(v: Any) -> str:
    return "" if v is None else str(v).strip().lower()


def _stage_key(v: Any) -> str:
    s = _safe_lower(v)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def _is_unspecified_stage(v: Any) -> bool:
    return _stage_key(v) in UNSPECIFIED_STAGE_VALUES


def _first_nonempty(*values: Any) -> Any:
    for v in values:
        if v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        return v
    return None


def _get_nested(d: Dict[str, Any], path: Iterable[str], default: Any = None) -> Any:
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _load_yaml_or_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    if yaml is None:
        return {}
    data = yaml.safe_load(text) or {}
    return data if isinstance(data, dict) else {}


def infer_case_id_from_paths(*paths: Any) -> Optional[str]:
    patterns = [
        r"bw2_ready_bundle_([^/\\]+?)(?:_auditfixed)?\.json$",
        r"mapping_([^/\\]+?)_bw2ready",
        r"pipeline_result_bundle_([^/\\]+?)\.json$",
        r"semantic_plan_([^/\\]+?)\.json$",
        r"normalization_report_([^/\\]+?)\.json$",
        r"conversion_gap_resolution_([^/\\]+?)\.json$",
    ]
    for p in paths:
        if not p:
            continue
        s = str(p)
        for pat in patterns:
            m = re.search(pat, s)
            if m:
                return m.group(1)
    env = os.environ.get("LLM_LCA_CASE_ID") or os.environ.get("CASE") or os.environ.get("CASE_ID")
    return env or None


def find_case_config(case_id: Optional[str], project_root: Path | str = ".") -> Optional[Path]:
    if not case_id:
        return None
    root = Path(project_root)
    candidates = [
        root / "benchmark_suite" / "configs" / f"{case_id}.yaml",
        root / "benchmark_suite" / "configs" / f"{case_id}.yml",
        root / f"{case_id}.yaml",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


@dataclass
class AllocationContract:
    required: bool = False
    method: str = "none"
    inventory_allocation_state: str = "unknown"
    fail_if_required_but_not_applied: bool = False
    stage_factors: Dict[str, float] = None  # type: ignore[assignment]
    stage_aliases: Dict[str, str] = None  # type: ignore[assignment]
    row_stage_map: Dict[str, str] = None  # type: ignore[assignment]
    excluded_roles: List[str] = None  # type: ignore[assignment]
    source: str = "missing"
    note: str = ""

    def __post_init__(self) -> None:
        if self.stage_factors is None:
            self.stage_factors = {}
        if self.stage_aliases is None:
            self.stage_aliases = {}
        if self.row_stage_map is None:
            self.row_stage_map = {}
        if self.excluded_roles is None:
            self.excluded_roles = list(EXCLUDED_ROLE_TERMS)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _normalize_state(raw_state: Any) -> str:
    s = _safe_lower(raw_state)
    if not s:
        return "unknown"
    if "normalized_unallocated" in s:
        return "normalized_unallocated"
    if "normalized_allocated" in s:
        return "normalized_allocated"
    if "target_metric" in s or "depends_on_selected" in s or "selected_source_metric" in s:
        return "target_metric_unresolved"
    if "needs_case_csv" in s or "check" in s or "unresolved" in s:
        return "needs_case_csv_check"
    if "not_applicable" in s or s in {"none", "na", "n/a"}:
        return "not_applicable"
    if s in ALLOWED_ALLOCATION_STATES:
        return s
    return "unknown"


def _extract_stage_factors(sf_raw: Any) -> Tuple[Dict[str, float], Dict[str, str]]:
    factors: Dict[str, float] = {}
    aliases: Dict[str, str] = {}
    if not isinstance(sf_raw, dict):
        return factors, aliases
    for k, v in sf_raw.items():
        stage_key = _stage_key(k)
        if not stage_key:
            continue
        if isinstance(v, dict):
            factor = v.get("factor")
            linked = v.get("linked_to") or v.get("alias_of")
            if linked:
                aliases[stage_key] = _stage_key(linked)
        else:
            factor = v
        try:
            if factor is not None:
                factors[stage_key] = float(factor)
        except Exception:
            pass
    return factors, aliases


def _extract_row_stage_map(raw: Dict[str, Any]) -> Dict[str, str]:
    candidates = [
        raw.get("row_stage_map"),
        raw.get("record_stage_map"),
        raw.get("row_allocation_stage_map"),
        raw.get("allocation_stage_map"),
    ]
    out: Dict[str, str] = {}
    for obj in candidates:
        if isinstance(obj, dict):
            for rid, stage in obj.items():
                if rid and stage and not _is_unspecified_stage(stage):
                    out[str(rid)] = _stage_key(stage)
        elif isinstance(obj, list):
            for item in obj:
                if not isinstance(item, dict):
                    continue
                rid = item.get("record_id") or item.get("row_id") or item.get("id")
                stage = item.get("allocation_stage") or item.get("stage") or item.get("process_stage")
                if rid and stage and not _is_unspecified_stage(stage):
                    out[str(rid)] = _stage_key(stage)
    return out


def extract_allocation_contract(config: Dict[str, Any]) -> AllocationContract:
    candidates = [
        _get_nested(config, ["source_alignment_profile", "allocation"]),
        _get_nested(config, ["source_alignment", "allocation"]),
        _get_nested(config, ["benchmark", "source_alignment_profile", "allocation"]),
        _get_nested(config, ["validation", "source_alignment_profile", "allocation"]),
        _get_nested(config, ["allocation"]),
    ]
    raw = next((x for x in candidates if isinstance(x, dict)), None)
    runtime_config = config.get("runtime_config") if isinstance(config.get("runtime_config"), dict) else {}
    if not raw:
        return AllocationContract(source="missing")

    method = str(_first_nonempty(
        raw.get("method"),
        raw.get("required_method"),
        raw.get("source_method"),
        raw.get("runtime_coproduct_method"),
        runtime_config.get("coproduct_method"),
        "none",
    )).strip()
    required = _as_bool(raw.get("required"), default=_stage_key(method) not in {"", "none", "not_applicable", "na"})
    state = _normalize_state(raw.get("inventory_allocation_state") or raw.get("inventory_state") or "unknown")

    sf_raw = raw.get("stage_factors") or raw.get("stages") or runtime_config.get("stage_factors") or {}
    factors, aliases = _extract_stage_factors(sf_raw)

    explicit_aliases = raw.get("stage_aliases") or runtime_config.get("stage_aliases") or {}
    if isinstance(explicit_aliases, dict):
        for k, v in explicit_aliases.items():
            aliases[_stage_key(k)] = _stage_key(v)

    row_stage_map = _extract_row_stage_map(raw)
    rc_row_map = runtime_config.get("row_stage_map") or runtime_config.get("record_stage_map")
    if isinstance(rc_row_map, dict):
        for rid, stage in rc_row_map.items():
            if stage and not _is_unspecified_stage(stage):
                row_stage_map[str(rid)] = _stage_key(stage)

    excluded_roles = raw.get("excluded_roles") or list(EXCLUDED_ROLE_TERMS)
    if not isinstance(excluded_roles, list):
        excluded_roles = list(EXCLUDED_ROLE_TERMS)

    return AllocationContract(
        required=required,
        method=method,
        inventory_allocation_state=state,
        fail_if_required_but_not_applied=_as_bool(
            _first_nonempty(raw.get("fail_if_required_but_not_applied"), raw.get("fail_fast_expected_if_run_without_engine_support")),
            default=required,
        ),
        stage_factors=factors,
        stage_aliases=aliases,
        row_stage_map=row_stage_map,
        excluded_roles=[str(x) for x in excluded_roles],
        source="config",
        note=str(raw.get("note") or ""),
    )


def load_allocation_contract_for_case(case_id: Optional[str], project_root: Path | str = ".") -> Tuple[AllocationContract, Optional[Path], Dict[str, Any]]:
    cfg_path = find_case_config(case_id, project_root=project_root)
    if not cfg_path:
        return AllocationContract(source="missing_config"), None, {}
    cfg = _load_yaml_or_json(cfg_path)
    return extract_allocation_contract(cfg), cfg_path, cfg


def _record_id(record: Dict[str, Any]) -> str:
    return str(record.get("record_id") or record.get("id") or _get_nested(record, ["metadata", "record_id"], ""))


def _flow_name(record: Dict[str, Any]) -> str:
    return str(record.get("flow_name") or record.get("name") or _get_nested(record, ["metadata", "flow_name"], ""))


def _record_role(record: Dict[str, Any]) -> str:
    fields = [
        record.get("execution_role"), record.get("record_role"), record.get("summary_class"),
        record.get("semantic_category"), record.get("category"),
        _get_nested(record, ["metadata", "execution_role"]),
        _get_nested(record, ["metadata", "record_role"]),
        _get_nested(record, ["metadata", "semantic_category"]),
        _get_nested(record, ["metadata", "category"]),
        _get_nested(record, ["metadata", "raw_row", "category"]),
        _get_nested(record, ["metadata", "raw_row", "semantic_category"]),
    ]
    return " | ".join(_safe_lower(x) for x in fields if x not in (None, ""))


def _should_exclude_from_allocation(record: Dict[str, Any], contract: AllocationContract) -> bool:
    role = _record_role(record)
    name = _safe_lower(_flow_name(record))
    rid = _record_id(record)
    flow_type = _safe_lower(record.get("flow_type") or _get_nested(record, ["metadata", "raw_row", "flow_type"]))
    category = _safe_lower(record.get("category") or _get_nested(record, ["metadata", "raw_row", "category"]))
    md = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    sem = record.get("semantic_contract") if isinstance(record.get("semantic_contract"), dict) else {}
    if not sem and isinstance(md, dict):
        sem = md.get("semantic_contract") if isinstance(md.get("semantic_contract"), dict) else {}
    if (
        bool(sem.get("external_factor_route"))
        or isinstance(record.get("external_factor"), dict)
        or (isinstance(md, dict) and isinstance(md.get("external_factor"), dict))
        or _safe_lower(record.get("object_type")) == "source_alignment_external_factor_input"
        or _safe_lower(record.get("semantic_class")) == "source_alignment_external_factor_input"
        or _safe_lower(record.get("category")) == "source_alignment_external_factor"
        or (isinstance(md, dict) and isinstance(md.get("source_alignment_external_factor_rule"), dict))
    ):
        return True
    if flow_type in {
        "product",
        "co_product",
        "coproduct",
        "by_product",
        "internal_intermediate_input",
        "internal_connector",
        "intermediate_product",
    }:
        return True
    if category in {
        "product",
        "co_product",
        "coproduct",
        "by_product",
        "internal_feedstock",
        "internal_connector",
        "internal_intermediate",
    }:
        return True
    if any(_safe_lower(term) and _safe_lower(term) in role for term in contract.excluded_roles):
        return True
    if any(s in name for s in ["co-product", "coproduct", "by-product", "byproduct", "ddgs", "distillers dried grains"]):
        return True
    if rid in {"row_001", "row_1"} and any(s in name for s in ["saf", "jet fuel", "product"]):
        return True
    return False


def _resolve_stage_key(stage: str, contract: AllocationContract) -> Optional[str]:
    key = _stage_key(stage)
    if not key or key in UNSPECIFIED_STAGE_VALUES:
        return None
    if key in contract.stage_factors:
        return key
    alias = contract.stage_aliases.get(key)
    if alias and alias in contract.stage_factors:
        return alias
    return None


def _semantic_row_stage_map(semantic_plan: Optional[Dict[str, Any]]) -> Dict[str, str]:
    if not isinstance(semantic_plan, dict):
        return {}
    candidates = [
        semantic_plan.get("row_stage_assignments"),
        _get_nested(semantic_plan, ["allocation_guidance", "row_stage_assignments"]),
        _get_nested(semantic_plan, ["normalization_guidance", "row_stage_assignments"]),
    ]
    out: Dict[str, str] = {}
    for obj in candidates:
        if isinstance(obj, dict):
            for rid, stage in obj.items():
                if rid and stage and not _is_unspecified_stage(stage):
                    out[str(rid)] = _stage_key(stage)
        elif isinstance(obj, list):
            for item in obj:
                if not isinstance(item, dict):
                    continue
                rid = item.get("record_id") or item.get("row_id") or item.get("id")
                stage = item.get("allocation_stage") or item.get("stage") or item.get("process_stage")
                if rid and stage and not _is_unspecified_stage(stage):
                    out[str(rid)] = _stage_key(stage)
    return out


def _explicit_stage_candidates(record: Dict[str, Any]) -> List[str]:
    fields: List[Any] = [
        record.get("allocation_stage"), record.get("unit_process"), record.get("process_stage"), record.get("stage"), record.get("stage_name"),
        _get_nested(record, ["metadata", "allocation_stage"]),
        _get_nested(record, ["metadata", "unit_process"]),
        _get_nested(record, ["metadata", "process_stage"]),
        _get_nested(record, ["metadata", "stage"]),
        _get_nested(record, ["metadata", "stage_name"]),
        _get_nested(record, ["metadata", "raw_row", "allocation_stage"]),
        _get_nested(record, ["metadata", "raw_row", "unit_process"]),
        _get_nested(record, ["metadata", "raw_row", "process_stage"]),
        _get_nested(record, ["metadata", "raw_row", "stage"]),
    ]
    out: List[str] = []
    for c in fields:
        if c is None or _is_unspecified_stage(c):
            continue
        key = _stage_key(c)
        if key and key not in out:
            out.append(key)
    return out


def _record_stage_text(record: Dict[str, Any]) -> str:
    raw = _get_nested(record, ["metadata", "raw_row"], {})
    pieces = [
        record.get("flow_name"), record.get("name"), record.get("process_name"), record.get("notes"),
    ]
    if isinstance(raw, dict):
        pieces.extend([raw.get("flow_name"), raw.get("process_name"), raw.get("notes")])
    return _safe_lower(" | ".join(str(x) for x in pieces if x not in (None, "")))


def _deterministic_stage_candidate(record: Dict[str, Any], contract: AllocationContract) -> Optional[Tuple[str, str]]:
    """Conservative local inference from row text only, not from the full JSON blob."""
    text = _record_stage_text(record)
    if not text:
        return None

    rules: List[Tuple[str, List[str], str]] = [
        ("alcohol_upgrading", ["alcohol upgrading", "upgrading", "hydrogen for alcohol", "natural gas for alcohol", "electricity for alcohol"], "row text indicates alcohol upgrading"),
        ("fermentation_to_ethanol", ["ethanol production", "fermentation", "per mj ethanol", "/mj ethanol", "mj ethanol", "yeast", "amylase", "gluco", "urea", "sodium hydroxide", "sulfuric acid"], "row text indicates ethanol/fermentation stage"),
        ("corn_transportation", ["freight transportation, corn", "corn transportation", "transport distance", "ton kilometer", "tkm"], "row text indicates corn transport"),
        ("corn_farming", ["corn cultivation", "for corn cultivation", "fertilizer", "herbicide", "pesticide", "atrazine", "field emission", "field emissions", "kg corn grain", "calcium carbonate", "dinitrogen monoxide"], "row text indicates corn farming/cultivation"),
    ]
    for stage, terms, reason in rules:
        resolved = _resolve_stage_key(stage, contract)
        if resolved and any(t in text for t in terms):
            return resolved, reason
    return None


def _factor_for_record(
    record: Dict[str, Any],
    contract: AllocationContract,
    semantic_stage_map: Optional[Dict[str, str]] = None,
) -> Optional[Tuple[str, float, str, str]]:
    rid = _record_id(record)

    if rid and rid in contract.row_stage_map:
        resolved = _resolve_stage_key(contract.row_stage_map[rid], contract)
        if resolved:
            return resolved, contract.stage_factors[resolved], "yaml_row_stage_map", f"record_id={rid}"

    semantic_stage_map = semantic_stage_map or {}
    if rid and rid in semantic_stage_map:
        resolved = _resolve_stage_key(semantic_stage_map[rid], contract)
        if resolved:
            return resolved, contract.stage_factors[resolved], "semantic_plan_row_stage_assignment", f"record_id={rid}"

    for stage in _explicit_stage_candidates(record):
        resolved = _resolve_stage_key(stage, contract)
        if resolved:
            return resolved, contract.stage_factors[resolved], "record_stage_field", f"stage={stage}"

    inferred = _deterministic_stage_candidate(record, contract)
    if inferred:
        stage, reason = inferred
        return stage, contract.stage_factors[stage], "deterministic_row_text_inference", reason

    if len(contract.stage_factors) == 1:
        only_stage = next(iter(contract.stage_factors))
        return only_stage, contract.stage_factors[only_stage], "single_stage_factor_fallback", "only one stage factor declared"

    return None


def _multiply_numeric_amounts(record: Dict[str, Any], factor: float) -> List[str]:
    changed: List[str] = []
    for key in ALLOCATABLE_AMOUNT_KEYS:
        if key in record:
            try:
                record[key] = float(record[key]) * factor
                changed.append(key)
            except Exception:
                pass
    for path in [
        ["metadata", "amount"],
        ["metadata", "normalized_amount"],
        ["metadata", "amount_to_functional_unit"],
        ["metadata", "raw_row", "amount"],
        ["metadata", "raw_row", "normalized_amount"],
    ]:
        cur = record
        ok = True
        for k in path[:-1]:
            if not isinstance(cur, dict) or k not in cur:
                ok = False
                break
            cur = cur[k]
        if ok and isinstance(cur, dict) and path[-1] in cur:
            try:
                cur[path[-1]] = float(cur[path[-1]]) * factor
                changed.append(".".join(path))
            except Exception:
                pass
    return changed


def apply_source_allocation_contract_to_records(
    records: List[Dict[str, Any]],
    *,
    case_id: Optional[str] = None,
    config_path: Optional[str | Path] = None,
    project_root: Path | str = ".",
    semantic_plan: Optional[Dict[str, Any]] = None,
    dry_run: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Apply source stage-allocation factors to eligible records.

    Stage assignment priority:
      1. YAML row_stage_map / record_stage_map
      2. semantic_plan.row_stage_assignments
      3. explicit row stage/process fields
      4. conservative deterministic row-text inference
      5. single-stage-factor fallback only when exactly one factor exists
    """
    if config_path:
        cfg = _load_yaml_or_json(Path(config_path))
        contract = extract_allocation_contract(cfg)
        cfg_path = Path(config_path)
    else:
        contract, cfg_path, cfg = load_allocation_contract_for_case(case_id, project_root=project_root)

    semantic_stage_map = _semantic_row_stage_map(semantic_plan)

    audit: Dict[str, Any] = {
        "schema_version": "source_allocation_contract_audit_v2",
        "case_id": case_id,
        "config_path": str(cfg_path) if cfg_path else None,
        "contract": contract.to_dict(),
        "semantic_stage_assignment_count": len(semantic_stage_map),
        "records_total": len(records),
        "records_scaled": 0,
        "records_skipped_excluded_role": 0,
        "records_without_matching_stage_factor": 0,
        "records_without_stage_assignment": 0,
        "stage_factor_counts": {},
        "stage_assignment_source_counts": {},
        "stage_assignment_details": [],
        "scaled_record_ids": [],
        "status": "not_required",
        "warnings": [],
    }

    state = contract.inventory_allocation_state
    method = _stage_key(contract.method)
    if not contract.required or method in {"", "none", "not_applicable", "na"}:
        return records, audit
    if state == "normalized_allocated":
        audit["status"] = "not_applied_inventory_declared_preallocated"
        return records, audit
    if state not in {"normalized_unallocated", "mixed_or_uncertain"}:
        audit["status"] = "not_applied_allocation_state_unknown"
        msg = "Source allocation is required, but inventory_allocation_state is not normalized_unallocated or normalized_allocated."
        audit["warnings"].append(msg)
        if contract.fail_if_required_but_not_applied:
            raise RuntimeError(msg)
        return records, audit
    # N62_GENERAL_SOURCE_CREDIT_ENGINE_V1
    if _n62_contract_method_is_credit_like(contract.method):
        credit_audit = source_credit_audit_from_records(records)
        audit["source_credit_rule_audit"] = credit_audit
        if credit_audit.get("generated_record_count", 0) > 0:
            audit["status"] = "source_credit_rules_already_applied_pre_mapping"
            audit["records_scaled"] = 0
            audit["warnings"].append(
                "Source method is credit-like; N62 generated credit exchanges before retrieval, so stage factor scaling is not required."
            )
            return records, audit

    # N62E_BYPASS_STAGE_FACTORS_WHEN_SOURCE_CREDIT_APPLIED_V1
    # Credit-like source methods do not necessarily use stage_factors. If N62
    # already generated and mapped source_credit_* records, the source method has
    # been executed through explicit avoided-product exchanges. Do not require
    # stage_factors in that case.
    source_credit_gate_audit = source_credit_audit_from_records(records)
    audit["source_credit_rule_audit"] = source_credit_gate_audit

    method_text = _stage_key(getattr(contract, "method", None))
    method_is_credit_like = any(tok in method_text for tok in [
        "system_expansion",
        "avoided",
        "credit",
        "displacement",
        "substitution",
        "export",
        "recycling",
        "virgin",
    ])

    if method_is_credit_like and int(source_credit_gate_audit.get("generated_record_count") or 0) > 0:
        audit["status"] = "source_credit_rules_already_applied_pre_bw2_bundle"
        audit["records_scaled"] = 0
        audit["warnings"].append(
            "Source allocation method is credit-like and N62 source-credit records are already present; "
            "stage_factors are not required."
        )
        return records, audit

    if not contract.stage_factors:
        audit["status"] = "not_applied_missing_stage_factors"
        msg = "Source allocation is required, but no stage_factors are declared in YAML."
        audit["warnings"].append(msg)
        if contract.fail_if_required_but_not_applied:
            raise RuntimeError(msg)
        return records, audit

    new_records = records if dry_run else copy.deepcopy(records)
    audit["status"] = "applied" if not dry_run else "dry_run"
    multi_stage = len(contract.stage_factors) > 1

    for rec in new_records:
        if _should_exclude_from_allocation(rec, contract):
            audit["records_skipped_excluded_role"] += 1
            continue
        hit = _factor_for_record(rec, contract, semantic_stage_map=semantic_stage_map)
        if not hit:
            audit["records_without_matching_stage_factor"] += 1
            audit["records_without_stage_assignment"] += 1
            audit["stage_assignment_details"].append({
                "record_id": _record_id(rec),
                "flow_name": _flow_name(rec),
                "status": "missing_stage_assignment",
                "row_stage": rec.get("stage"),
                "process_name": rec.get("process_name"),
            })
            continue
        stage, factor, assignment_source, evidence = hit
        changed_keys = [] if dry_run else _multiply_numeric_amounts(rec, factor)
        if dry_run or changed_keys:
            rid = _record_id(rec)
            audit["records_scaled"] += 1
            audit["scaled_record_ids"].append(rid)
            audit["stage_factor_counts"][stage] = audit["stage_factor_counts"].get(stage, 0) + 1
            audit["stage_assignment_source_counts"][assignment_source] = audit["stage_assignment_source_counts"].get(assignment_source, 0) + 1
            audit["stage_assignment_details"].append({
                "record_id": rid,
                "flow_name": _flow_name(rec),
                "stage": stage,
                "factor": factor,
                "assignment_source": assignment_source,
                "evidence": evidence,
            })
            md = rec.setdefault("metadata", {}) if isinstance(rec, dict) else {}
            if isinstance(md, dict):
                md["source_allocation_contract"] = {
                    "applied": not dry_run,
                    "method": contract.method,
                    "stage": stage,
                    "factor": factor,
                    "assignment_source": assignment_source,
                    "evidence": evidence,
                    "changed_amount_keys": changed_keys,
                    "config_path": str(cfg_path) if cfg_path else None,
                }

    if multi_stage and audit["records_without_stage_assignment"] > 0:
        msg = (
            "Multi-stage source allocation requires row-level stage assignment; "
            f"{audit['records_without_stage_assignment']} records could not be assigned."
        )
        audit["warnings"].append(msg)
        audit["status"] = "failed_missing_stage_assignment"
        if contract.fail_if_required_but_not_applied:
            raise RuntimeError(msg)

    if contract.required and state == "normalized_unallocated" and audit["records_scaled"] == 0:
        msg = "Source allocation is required for an unallocated inventory, but zero records were scaled."
        audit["warnings"].append(msg)
        audit["status"] = "failed_zero_records_scaled"
        if contract.fail_if_required_but_not_applied:
            raise RuntimeError(msg)

    return new_records, audit


def audit_config_allocation_contract(config_path: Path) -> Dict[str, Any]:
    cfg = _load_yaml_or_json(config_path)
    c = extract_allocation_contract(cfg)
    return {
        "config_path": str(config_path),
        "case_id": config_path.stem,
        "allocation_required": c.required,
        "allocation_method": c.method,
        "inventory_allocation_state": c.inventory_allocation_state,
        "fail_if_required_but_not_applied": c.fail_if_required_but_not_applied,
        "stage_factor_count": len(c.stage_factors),
        "stage_factors": json.dumps(c.stage_factors, ensure_ascii=False, sort_keys=True),
        "row_stage_map_count": len(c.row_stage_map),
        "contract_source": c.source,
        "status": (
            "missing_allocation_contract" if c.source.startswith("missing") else
            "required_but_missing_stage_factors" if c.required and c.inventory_allocation_state == "normalized_unallocated" and not c.stage_factors else
            "ok"
        ),
    }


# N62_GENERAL_SOURCE_CREDIT_ENGINE_V1

SOURCE_CREDIT_RULE_CONTAINER_KEYS = [
    "source_credit_rules",
    "coproduct_credit_rules",
    "avoided_product_credit_rules",
    "displacement_credit_rules",
    "export_credit_rules",
    "recycling_credit_rules",
]

ZERO_BURDEN_RULE_CONTAINER_KEYS = [
    "zero_burden_input_rules",
    "cutoff_zero_burden_input_rules",
    "burden_free_input_rules",
    "waste_feedstock_rules",
    "recycling_cutoff_input_rules",
]

EXTERNAL_FACTOR_RULE_CONTAINER_KEYS = [
    "external_factor_rules",
    "source_external_factor_rules",
    "imputed_factor_rules",
    "literature_factor_rules",
    "source_factor_rules",
]

COMPONENT_RECIPE_RULE_CONTAINER_KEYS = [
    "source_component_recipe_rules",
    "component_recipe_rules",
    "decomposition_recipe_rules",
    "source_decomposition_rules",
    "literature_component_recipe_rules",
]


def _n62_profile(config: Dict[str, Any]) -> Dict[str, Any]:
    for path in [
        ["source_alignment_profile"],
        ["source_alignment"],
        ["benchmark", "source_alignment_profile"],
        ["validation", "source_alignment_profile"],
    ]:
        obj = _get_nested(config, path, {})
        if isinstance(obj, dict):
            return obj
    return {}


def _n62_rule_id(rule: Dict[str, Any], i: int) -> str:
    raw = rule.get("rule_id") or rule.get("id") or rule.get("name") or f"source_credit_rule_{i+1}"
    s = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw).strip()).strip("_")
    return s or f"source_credit_rule_{i+1}"


def extract_source_credit_rules(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract executable source-alignment credit rules from YAML.

    Generic supported pattern:
      trigger record amount × substitution/credit factor → generated negative exchange.

    Rule containers can live at:
      source_alignment_profile.source_credit_rules
      source_alignment_profile.coproduct_credit_rules
      source_alignment_profile.allocation.source_credit_rules
      source_alignment_profile.allocation.coproduct_credit_rules
      source_alignment.source_credit_rules
      allocation.source_credit_rules
    """
    profile = _n62_profile(config)
    allocation = profile.get("allocation") if isinstance(profile.get("allocation"), dict) else {}
    top_allocation = config.get("allocation") if isinstance(config.get("allocation"), dict) else {}

    containers: List[Any] = []
    for root in [profile, allocation, top_allocation, config]:
        if not isinstance(root, dict):
            continue
        for key in SOURCE_CREDIT_RULE_CONTAINER_KEYS:
            containers.append(root.get(key))

    rules: List[Dict[str, Any]] = []
    for obj in containers:
        if isinstance(obj, dict):
            iterable = list(obj.values())
        elif isinstance(obj, list):
            iterable = obj
        else:
            continue

        for item in iterable:
            if not isinstance(item, dict):
                continue
            enabled = _as_bool(item.get("enabled"), default=True)
            if not enabled:
                continue
            rule = dict(item)
            rule["rule_id"] = _n62_rule_id(rule, len(rules))
            rules.append(rule)

    return rules


def extract_zero_burden_input_rules(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract executable cutoff / zero-burden input rules from YAML.

    These rules do not generate new exchanges. They mark source-boundary inputs
    such as waste feedstocks or recycled-content scrap as audited zero-burden
    foreground inputs, preventing database mapping to virgin material providers.
    """
    profile = _n62_profile(config)
    allocation = profile.get("allocation") if isinstance(profile.get("allocation"), dict) else {}
    top_allocation = config.get("allocation") if isinstance(config.get("allocation"), dict) else {}

    containers: List[Any] = []
    for root in [profile, allocation, top_allocation, config]:
        if not isinstance(root, dict):
            continue
        for key in ZERO_BURDEN_RULE_CONTAINER_KEYS:
            containers.append(root.get(key))

    rules: List[Dict[str, Any]] = []
    for obj in containers:
        if isinstance(obj, dict):
            iterable = list(obj.values())
        elif isinstance(obj, list):
            iterable = obj
        else:
            continue
        for item in iterable:
            if not isinstance(item, dict):
                continue
            enabled = _as_bool(item.get("enabled"), default=True)
            if not enabled:
                continue
            rule = dict(item)
            raw = rule.get("rule_id") or rule.get("id") or rule.get("name") or f"zero_burden_input_rule_{len(rules)+1}"
            rule["rule_id"] = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw).strip()).strip("_") or f"zero_burden_input_rule_{len(rules)+1}"
            rules.append(rule)
    return rules


def _n62_text_from_record(record: Dict[str, Any]) -> str:
    parts: List[str] = []
    for key in [
        "record_id",
        "flow_name",
        "name",
        "category",
        "semantic_class",
        "semantic_category",
        "record_role",
        "role_hint",
        "flow_type",
        "direction",
        "notes",
    ]:
        value = record.get(key)
        if value not in (None, "", [], {}):
            parts.append(str(value))
    md = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    raw = md.get("raw_row") if isinstance(md.get("raw_row"), dict) else {}
    for key in ["flow_name", "name", "category", "semantic_class", "record_role", "notes"]:
        value = raw.get(key) if raw else md.get(key)
        if value not in (None, "", [], {}):
            parts.append(str(value))
    return _n62_norm(" ".join(parts))


def _n62_source_profile_text(config: Dict[str, Any]) -> str:
    profile = _n62_profile(config)
    allocation = profile.get("allocation") if isinstance(profile.get("allocation"), dict) else {}
    execution_policy = profile.get("execution_policy") if isinstance(profile.get("execution_policy"), dict) else {}
    pieces: List[str] = []
    for root in [profile, allocation, execution_policy, config.get("allocation") if isinstance(config.get("allocation"), dict) else {}]:
        if not isinstance(root, dict):
            continue
        for key in [
            "source_method",
            "method",
            "feedstock_burden_rule",
            "recycling_or_waste_rule",
            "system_boundary",
            "target_impact",
            "evidence",
            "notes",
        ]:
            value = root.get(key)
            if isinstance(value, dict):
                pieces.extend(str(v) for v in value.values() if v not in (None, "", [], {}))
            elif value not in (None, "", [], {}):
                pieces.append(str(value))
    return _n62_norm(" ".join(pieces))


def _n62_profile_supports_inferred_zero_burden_feedstock(config: Dict[str, Any]) -> bool:
    text = _n62_source_profile_text(config)
    if not text:
        return False
    has_cutoff = any(term in text for term in ["cutoff", "cut off", "cut-off", "zero burden", "zero-burden", "burden free"])
    has_recycling = any(term in text for term in ["recycled", "recycling", "postconsumer", "post-consumer", "recovered", "waste feedstock"])
    has_feedstock_scope = any(term in text for term in ["feedstock", "first use", "virgin material production burdens", "begins with postconsumer recovery"])
    return has_cutoff and has_recycling and has_feedstock_scope


def _n62_is_input_like_record(record: Dict[str, Any]) -> bool:
    joined = _n62_text_from_record(record)
    if any(term in joined for term in ["foreground_product_output", "co product output", "coproduct output", "product output"]):
        return False
    direction = _n62_norm(record.get("direction"))
    flow_type = _n62_norm(record.get("flow_type"))
    role = _n62_norm(record.get("record_role") or record.get("role_hint"))
    if any(term in direction for term in ["output", "emission"]) or "output" in flow_type:
        return False
    if "input" in direction or "input" in flow_type or "technosphere_input" in role:
        return True
    return not direction and not flow_type and "input" in joined


def _n62_is_recycled_cutoff_feedstock_record(record: Dict[str, Any]) -> bool:
    if not _n62_is_input_like_record(record):
        return False
    text = _n62_text_from_record(record)
    if not text:
        return False
    # Boundary-source connectors are usually named as collected/recovered/waste
    # feedstocks. Plain "recycled PET/HDPE/PP resin" can be a legitimate material
    # replacement product and must not be excluded just because it is recycled.
    has_boundary_source = any(
        term in text
        for term in [
            "postconsumer",
            "post consumer",
            "post-consumer",
            "collected",
            "sorted",
            "recovered",
            "recovery",
            "waste",
            "scrap",
            "secondary feedstock",
            "recyclate feedstock",
        ]
    )
    has_material_context = any(
        term in text
        for term in [
            "feedstock",
            "resin",
            "plastic",
            "polymer",
            "polypropylene",
            "polyethylene",
            "pet",
            "hdpe",
            "pp",
            "pulp",
            "paper",
            "fiber",
            "fibre",
            "aluminium scrap",
            "aluminum scrap",
            "steel scrap",
        ]
    )
    if not (has_boundary_source and has_material_context):
        return False
    if any(term in text for term in ["market for ", "production of ", "electricity", "fuel", "transport", "water", "waste treatment"]):
        return False
    return True


def infer_zero_burden_input_rules(config: Dict[str, Any], records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Infer executable zero-burden feedstock rules from a source profile.

    This is intentionally narrow: it only activates when the source-alignment
    profile explicitly declares a recycling/cut-off/zero-burden feedstock method,
    and only for input-like records that look like boundary-source recycled or
    waste feedstocks. It prevents those connectors from being mapped to virgin
    material providers or negative waste-market credits.
    """
    if not _n62_profile_supports_inferred_zero_burden_feedstock(config):
        return []

    rules: List[Dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        rid = str(record.get("record_id") or "").strip()
        if not rid or not _n62_is_recycled_cutoff_feedstock_record(record):
            continue
        rules.append({
            "rule_id": f"inferred_cutoff_zero_burden_{re.sub(r'[^A-Za-z0-9_]+', '_', rid).strip('_')}",
            "trigger_record_id": rid,
            "method": "recycling_cutoff_zero_burden_feedstock",
            "evidence": "Inferred from source-alignment profile declaring recycled/cut-off zero-burden feedstock handling.",
            "source_reference": "source_alignment_profile",
            "requires_review": True,
            "risk_level": "medium",
            "inference_source": "source_alignment_profile_recycling_cutoff_feedstock",
        })
    return rules


def extract_external_factor_rules(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract executable external-factor rules from source-alignment YAML.

    These rules attach a source-claimed or literature-claimed LCIA factor to an
    existing foreground record when no database provider exists or when the
    source benchmark intentionally requires a non-BW2 factor. They do not create
    provider exchanges and they keep verification/review metadata explicit.
    """
    profile = _n62_profile(config)
    allocation = profile.get("allocation") if isinstance(profile.get("allocation"), dict) else {}
    top_allocation = config.get("allocation") if isinstance(config.get("allocation"), dict) else {}

    containers: List[Any] = []
    for root in [profile, allocation, top_allocation, config]:
        if not isinstance(root, dict):
            continue
        for key in EXTERNAL_FACTOR_RULE_CONTAINER_KEYS:
            containers.append(root.get(key))

    rules: List[Dict[str, Any]] = []
    for obj in containers:
        if isinstance(obj, dict):
            iterable = list(obj.values())
        elif isinstance(obj, list):
            iterable = obj
        else:
            continue
        for item in iterable:
            if not isinstance(item, dict):
                continue
            enabled = _as_bool(item.get("enabled"), default=True)
            if not enabled:
                continue
            rule = dict(item)
            raw = rule.get("rule_id") or rule.get("id") or rule.get("name") or f"external_factor_rule_{len(rules)+1}"
            rule["rule_id"] = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw).strip()).strip("_") or f"external_factor_rule_{len(rules)+1}"
            rules.append(rule)
    return rules


def extract_component_recipe_rules(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract executable source/component recipe rules from YAML.

    These rules decompose a foreground input that has no acceptable database
    provider into source-claimed component inputs, for example a specialty
    chemical represented by its source-reported raw-material and utility recipe.
    The trigger record itself is excluded from ordinary provider mapping so it
    cannot be silently replaced by an invalid same-family proxy.
    """
    profile = _n62_profile(config)
    allocation = profile.get("allocation") if isinstance(profile.get("allocation"), dict) else {}
    top_allocation = config.get("allocation") if isinstance(config.get("allocation"), dict) else {}

    containers: List[Any] = []
    for root in [profile, allocation, top_allocation, config]:
        if not isinstance(root, dict):
            continue
        for key in COMPONENT_RECIPE_RULE_CONTAINER_KEYS:
            containers.append(root.get(key))

    rules: List[Dict[str, Any]] = []
    for obj in containers:
        if isinstance(obj, dict):
            iterable = list(obj.values())
        elif isinstance(obj, list):
            iterable = obj
        else:
            continue
        for item in iterable:
            if not isinstance(item, dict):
                continue
            enabled = _as_bool(item.get("enabled"), default=True)
            if not enabled:
                continue
            rule = dict(item)
            raw = rule.get("rule_id") or rule.get("id") or rule.get("name") or f"component_recipe_rule_{len(rules)+1}"
            rule["rule_id"] = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw).strip()).strip("_") or f"component_recipe_rule_{len(rules)+1}"
            rules.append(rule)
    return rules


def _n62_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        s = str(x).strip().replace(",", "")
        if not s:
            return None
        return float(s)
    except Exception:
        return None


def _n62_norm(x: Any) -> str:
    return re.sub(r"\s+", " ", str(x or "").strip().lower())


def _n62_record_amount(record: Dict[str, Any]) -> Optional[float]:
    for key in ["amount", "normalized_amount", "amount_per_functional_unit", "amount_to_functional_unit"]:
        v = _n62_float(record.get(key))
        if v is not None:
            return v
    md = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    for key in ["amount", "normalized_amount", "amount_per_functional_unit", "amount_to_functional_unit"]:
        v = _n62_float(md.get(key))
        if v is not None:
            return v
    return None


def _n62_records(bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    structured = bundle.get("structured_lci") if isinstance(bundle.get("structured_lci"), dict) else {}
    records = structured.get("records")
    return records if isinstance(records, list) else []


def _n62_find_trigger_record(records: List[Dict[str, Any]], rule: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    trigger_id = str(rule.get("trigger_record_id") or rule.get("coproduct_record_id") or rule.get("source_record_id") or "").strip()
    if trigger_id:
        for r in records:
            if isinstance(r, dict) and str(r.get("record_id") or "").strip() == trigger_id:
                return r

    names = []
    for key in ["trigger_flow_name", "coproduct_name", "source_flow_name", "trigger_name"]:
        if rule.get(key):
            names.append(_n62_norm(rule.get(key)))
    aliases = rule.get("trigger_flow_aliases") or rule.get("coproduct_aliases") or []
    if isinstance(aliases, list):
        names.extend(_n62_norm(x) for x in aliases if x)

    names = [x for x in names if x]
    if not names:
        return None

    for r in records:
        if not isinstance(r, dict):
            continue
        flow = _n62_norm(r.get("flow_name") or r.get("name"))
        if any(n == flow or n in flow or flow in n for n in names):
            return r
    return None


def _n62_substitution_factor(rule: Dict[str, Any]) -> Optional[float]:
    for key in [
        "substitution_ratio",
        "credit_factor",
        "replacement_ratio",
        "displacement_ratio",
        "substitution_factor",
        "avoided_product_factor",
    ]:
        v = _n62_float(rule.get(key))
        if v is not None:
            return v
    return None


def _n62_generated_flow_name(rule: Dict[str, Any]) -> str:
    gen = rule.get("generated_exchange") if isinstance(rule.get("generated_exchange"), dict) else {}
    return str(
        gen.get("flow_name")
        or rule.get("generated_flow_name")
        or rule.get("avoided_product_name")
        or rule.get("avoided_product_query")
        or rule.get("displaced_product_name")
        or rule.get("substituted_product_name")
        or "avoided product credit"
    )


def _n62_generated_unit(rule: Dict[str, Any], trigger: Dict[str, Any]) -> str:
    gen = rule.get("generated_exchange") if isinstance(rule.get("generated_exchange"), dict) else {}
    return str(
        gen.get("unit")
        or rule.get("generated_exchange_unit")
        or rule.get("avoided_product_unit")
        or rule.get("unit")
        or trigger.get("unit")
        or "kg"
    )


def _n62_generated_semantic_class(rule: Dict[str, Any]) -> str:
    gen = rule.get("generated_exchange") if isinstance(rule.get("generated_exchange"), dict) else {}
    explicit = gen.get("semantic_class") or rule.get("semantic_class") or rule.get("provider_family")
    if explicit:
        return str(explicit)
    method = _n62_norm(rule.get("method") or rule.get("source_method") or "")
    if any(x in method for x in ["avoided", "credit", "displacement", "substitution", "export", "recycling"]):
        return "source_alignment_avoided_product_credit"
    return "generic_technosphere_input"


def _n62_generated_queries(rule: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    for key in [
        "avoided_product_queries",
        "provider_queries",
        "search_queries",
        "retrieval_queries",
        "candidate_queries",
    ]:
        v = rule.get(key)
        if isinstance(v, list):
            out.extend(str(x) for x in v if str(x).strip())
        elif isinstance(v, str) and v.strip():
            out.append(v.strip())

    for key in ["avoided_product_query", "avoided_product_name", "displaced_product_name", "substituted_product_name"]:
        v = rule.get(key)
        if isinstance(v, str) and v.strip():
            out.append(v.strip())

    # stable dedupe
    seen = set()
    deduped = []
    for x in out:
        k = _n62_norm(x)
        if k and k not in seen:
            seen.add(k)
            deduped.append(x)
    return deduped


def _n62_rule_list(rule: Dict[str, Any], *keys: str) -> List[str]:
    out: List[str] = []
    gen = rule.get("generated_exchange") if isinstance(rule.get("generated_exchange"), dict) else {}
    for obj in (rule, gen):
        for key in keys:
            v = obj.get(key)
            if isinstance(v, list):
                out.extend(str(x) for x in v if str(x).strip())
            elif isinstance(v, str) and v.strip():
                out.append(v.strip())
    seen = set()
    deduped = []
    for x in out:
        k = _n62_norm(x)
        if k and k not in seen:
            seen.add(k)
            deduped.append(x)
    return deduped


def _n62_credit_target_reference_product(rule: Dict[str, Any], queries: List[str], flow_name: str) -> str:
    gen = rule.get("generated_exchange") if isinstance(rule.get("generated_exchange"), dict) else {}
    for value in [
        rule.get("target_reference_product"),
        rule.get("avoided_product_reference_product"),
        rule.get("preferred_reference_product"),
        gen.get("target_reference_product"),
        gen.get("reference_product"),
    ]:
        s = str(value or "").strip()
        if s:
            return s
    return str(queries[0] if queries else flow_name).strip()


def _n62_make_credit_record(
    *,
    rule: Dict[str, Any],
    trigger: Dict[str, Any],
    amount: float,
    case_id: Optional[str],
    index: int,
) -> Dict[str, Any]:
    rid = str(rule.get("generated_record_id") or f"source_credit_{_n62_rule_id(rule, index)}")
    flow_name = _n62_generated_flow_name(rule)
    unit = _n62_generated_unit(rule, trigger)
    sem = _n62_generated_semantic_class(rule)
    queries = _n62_generated_queries(rule)
    target_reference_product = _n62_credit_target_reference_product(rule, queries, flow_name)
    forbidden_candidate_patterns = _n62_rule_list(
        rule,
        "forbidden_candidate_patterns",
        "forbidden_provider_patterns",
        "forbidden_patterns",
        "hard_forbidden_patterns",
    )

    contract = {
        "schema_version": "semantic_contract_spine_v1",
        "record_id": rid,
        "flow_name": flow_name,
        "record_role": "technosphere_input",
        "semantic_class": sem,
        "mapping_eligible": True,
        "requires_provider": True,
        "requires_calculation": True,
        "provider_allowed": True,
        "biosphere_route": False,
        "calculation_route": "source_alignment_generated_credit_exchange",
        "exclusion_reason": None,
        "review_required": False,
        "risk_level": rule.get("risk_level") or "medium",
        "contract_source": "n62_source_alignment_credit_engine",
    }
    if target_reference_product:
        contract["target_reference_product"] = target_reference_product
    if forbidden_candidate_patterns:
        contract["forbidden_candidate_patterns"] = forbidden_candidate_patterns

    meta = {
        "semantic_contract": contract,
        "source_alignment_credit_rule": {
            "schema_version": "source_alignment_credit_rule_execution_v1",
            "rule_id": rule.get("rule_id"),
            "method": rule.get("method") or rule.get("source_method") or "avoided_product_credit",
            "case_id": case_id,
            "trigger_record_id": trigger.get("record_id"),
            "trigger_flow_name": trigger.get("flow_name") or trigger.get("name"),
            "trigger_amount": _n62_record_amount(trigger),
            "trigger_unit": trigger.get("unit"),
            "substitution_factor": _n62_substitution_factor(rule),
            "generated_amount": amount,
            "generated_unit": unit,
            "generated_flow_name": flow_name,
            "generated_queries": queries,
            "target_reference_product": target_reference_product,
            "forbidden_candidate_patterns": forbidden_candidate_patterns,
            "evidence": rule.get("evidence"),
            "source_reference": rule.get("source_reference"),
        },
        "raw_row": {
            "record_id": rid,
            "flow_name": flow_name,
            "amount": amount,
            "unit": unit,
            "category": "source_alignment_generated_credit",
        },
        "calculation_policy": {
            "include_in_mapping": True,
            "include_in_calculation": True,
            "calculation_route": "source_alignment_generated_credit_exchange",
            "mapping_quality": "source_alignment_generated_credit_requires_provider_mapping",
            "risk_level": rule.get("risk_level") or "medium",
            "policy_source": "n62_source_alignment_credit_engine",
        },
    }

    if queries:
        meta["source_alignment_retrieval_hints"] = {
            "query_names": queries,
            "preferred_query": queries[0],
        }
        if target_reference_product:
            meta["source_alignment_retrieval_hints"]["target_reference_product"] = target_reference_product
        if forbidden_candidate_patterns:
            meta["source_alignment_retrieval_hints"]["forbidden_candidate_patterns"] = forbidden_candidate_patterns

    return {
        "record_id": rid,
        "stage": str(rule.get("stage") or trigger.get("stage") or "source_alignment_credit"),
        "flow_name": flow_name,
        "flow_type": "technosphere_input",
        "direction": "input",
        "amount": f"{amount:.12g}",
        "unit": unit,
        "process_name": str(rule.get("process_name") or "source_alignment_credit"),
        "notes": str(rule.get("notes") or rule.get("evidence") or "Generated by source-alignment credit rule."),
        "semantic_contract": contract,
        "record_role": "technosphere_input",
        "semantic_class": sem,
        "mapping_eligible": True,
        "requires_provider": True,
        "requires_calculation": True,
        "target_reference_product": target_reference_product,
        "role_hint": "technosphere_input",
        "review_state": "",
        "object_type": "source_alignment_generated_credit_exchange",
        "metadata": meta,
    }


def _n62_component_recipe_items(rule: Dict[str, Any]) -> List[Dict[str, Any]]:
    obj = rule.get("components")
    if obj is None:
        obj = rule.get("generated_components")
    if obj is None:
        obj = rule.get("generated_exchanges")
    if isinstance(obj, dict):
        iterable = list(obj.values())
    elif isinstance(obj, list):
        iterable = obj
    else:
        iterable = []
    return [x for x in iterable if isinstance(x, dict)]


def _n62_component_amount(trigger_amount: float, component: Dict[str, Any]) -> Optional[float]:
    fixed = _n62_float(component.get("amount") or component.get("generated_amount") or component.get("fixed_amount"))
    if fixed is not None:
        return fixed
    ratio = _n62_float(
        component.get("amount_per_trigger_unit")
        or component.get("ratio")
        or component.get("component_ratio")
        or component.get("input_per_output")
        or component.get("input_per_trigger_amount")
    )
    if ratio is not None:
        return trigger_amount * ratio
    per_ref = _n62_float(
        component.get("amount_per_reference")
        or component.get("amount_per_reference_amount")
        or component.get("amount_per_recipe_reference")
    )
    ref_amount = _n62_float(
        component.get("reference_amount")
        or component.get("recipe_reference_amount")
        or component.get("per_amount")
    )
    if per_ref is not None and ref_amount not in (None, 0):
        return trigger_amount * per_ref / float(ref_amount)
    return None


def _n62_component_queries(component: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    for key in ["provider_queries", "search_queries", "retrieval_queries", "candidate_queries"]:
        v = component.get(key)
        if isinstance(v, list):
            out.extend(str(x) for x in v if str(x).strip())
        elif isinstance(v, str) and v.strip():
            out.append(v.strip())
    for key in ["provider_query", "provider_name", "flow_name", "name"]:
        v = component.get(key)
        if isinstance(v, str) and v.strip():
            out.append(v.strip())
    seen = set()
    deduped: List[str] = []
    for x in out:
        k = _n62_norm(x)
        if k and k not in seen:
            seen.add(k)
            deduped.append(x)
    return deduped


def _n62_strip_query_prefix(value: Any) -> str:
    s = str(value or "").strip()
    if not s:
        return ""
    return re.sub(r"^(market group for|market for|production of)\s+", "", s, flags=re.IGNORECASE).strip()


def _n62_component_target_reference_product(component: Dict[str, Any], queries: List[str], flow_name: str) -> str:
    explicit = (
        component.get("target_reference_product")
        or component.get("reference_product")
        or component.get("provider_reference_product")
    )
    if explicit:
        return str(explicit).strip()
    for q in queries:
        stripped = _n62_strip_query_prefix(q)
        if stripped:
            return stripped
    return _n62_strip_query_prefix(flow_name) or flow_name


def _n62_make_component_recipe_record(
    *,
    rule: Dict[str, Any],
    trigger: Dict[str, Any],
    component: Dict[str, Any],
    amount: float,
    case_id: Optional[str],
    index: int,
) -> Dict[str, Any]:
    rule_id = str(rule.get("rule_id") or "component_recipe_rule")
    component_id = re.sub(
        r"[^A-Za-z0-9_]+",
        "_",
        str(component.get("component_id") or component.get("id") or component.get("name") or f"component_{index+1}").strip(),
    ).strip("_") or f"component_{index+1}"
    rid = str(component.get("generated_record_id") or f"source_component_{rule_id}_{component_id}")
    flow_name = str(component.get("flow_name") or component.get("name") or component.get("provider_name") or component_id)
    unit = str(component.get("unit") or component.get("generated_unit") or trigger.get("unit") or "kg")
    sem = _n62_component_recipe_component_contract(rule, component, rid, flow_name)
    queries = _n62_component_queries(component)
    target_reference_product = _n62_component_target_reference_product(component, queries, flow_name)
    if target_reference_product:
        sem["target_reference_product"] = target_reference_product
    source_claim = component.get("source_claim") or rule.get("source_claim") or rule.get("source_reference") or rule.get("source")

    meta = {
        "semantic_contract": sem,
        "source_alignment_component_recipe_generated": {
            "schema_version": "source_alignment_component_recipe_generated_v1",
            "rule_id": rule_id,
            "method": rule.get("method") or rule.get("source_method") or "source_component_recipe",
            "case_id": case_id,
            "trigger_record_id": trigger.get("record_id"),
            "trigger_flow_name": trigger.get("flow_name") or trigger.get("name"),
            "trigger_amount": _n62_record_amount(trigger),
            "trigger_unit": trigger.get("unit"),
            "component_id": component_id,
            "component_amount": amount,
            "component_unit": unit,
            "target_reference_product": target_reference_product,
            "source_claim": source_claim,
            "source_basis": component.get("source_basis") or rule.get("source_basis") or rule.get("evidence"),
            "source_verification": component.get("source_verification") or rule.get("source_verification") or "not_performed",
            "human_review_required": bool(component.get("requires_review") if component.get("requires_review") is not None else rule.get("requires_review", True)),
        },
        "raw_row": {
            "record_id": rid,
            "flow_name": flow_name,
            "amount": amount,
            "unit": unit,
            "category": "source_alignment_component_recipe",
        },
        "calculation_policy": {
            "include_in_mapping": True,
            "include_in_calculation": True,
            "calculation_route": "source_alignment_component_recipe_exchange",
            "mapping_quality": "source_alignment_component_recipe_requires_provider_mapping",
            "risk_level": sem["risk_level"],
            "required_human_check": sem["review_required"],
            "policy_source": "n62_source_alignment_component_recipe_engine",
        },
        "resolution_decision": "pending_mapping",
        "review_state": "",
        "mapping_quality": "source_alignment_component_recipe_requires_provider_mapping",
        "risk_level": sem["risk_level"],
    }
    if queries:
        meta["source_alignment_retrieval_hints"] = {
            "query_names": queries,
            "preferred_query": queries[0],
            "target_reference_product": target_reference_product,
        }

    return {
        "record_id": rid,
        "stage": str(component.get("stage") or rule.get("stage") or trigger.get("stage") or "source_alignment_component_recipe"),
        "flow_name": flow_name,
        "flow_type": "technosphere_input",
        "direction": "input",
        "amount": f"{amount:.12g}",
        "unit": unit,
        "process_name": str(component.get("process_name") or rule.get("process_name") or "source_alignment_component_recipe"),
        "notes": str(component.get("notes") or component.get("source_basis") or rule.get("source_basis") or "Generated by source-alignment component recipe rule."),
        "semantic_contract": sem,
        "record_role": "technosphere_input",
        "semantic_class": sem["semantic_class"],
        "mapping_eligible": True,
        "requires_provider": True,
        "requires_calculation": True,
        "role_hint": "technosphere_input",
        "review_state": "",
        "object_type": "source_alignment_component_recipe_exchange",
        "metadata": meta,
    }

def _n62_existing_credit_rule_ids(records: List[Dict[str, Any]]) -> set[str]:
    out: set[str] = set()
    for r in records:
        if not isinstance(r, dict):
            continue
        md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
        cr = md.get("source_alignment_credit_rule") if isinstance(md.get("source_alignment_credit_rule"), dict) else {}
        if cr.get("rule_id"):
            out.add(str(cr.get("rule_id")))
    return out


def _n62_existing_zero_burden_rule_ids(records: List[Dict[str, Any]]) -> set[str]:
    out: set[str] = set()
    for r in records:
        if not isinstance(r, dict):
            continue
        md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
        zb = md.get("source_alignment_zero_burden_input_rule") if isinstance(md.get("source_alignment_zero_burden_input_rule"), dict) else {}
        if zb.get("rule_id"):
            out.add(str(zb.get("rule_id")))
    return out


def _n62_existing_external_factor_rule_ids(records: List[Dict[str, Any]]) -> set[str]:
    out: set[str] = set()
    for r in records:
        if not isinstance(r, dict):
            continue
        md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
        ef = md.get("source_alignment_external_factor_rule") if isinstance(md.get("source_alignment_external_factor_rule"), dict) else {}
        if ef.get("rule_id"):
            out.add(str(ef.get("rule_id")))
    return out


def _n62_existing_component_recipe_rule_ids(records: List[Dict[str, Any]]) -> set[str]:
    out: set[str] = set()
    for r in records:
        if not isinstance(r, dict):
            continue
        md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
        recipe = md.get("source_alignment_component_recipe_rule")
        if isinstance(recipe, dict) and recipe.get("rule_id"):
            out.add(str(recipe.get("rule_id")))
        generated = md.get("source_alignment_component_recipe_generated")
        if isinstance(generated, dict) and generated.get("rule_id"):
            out.add(str(generated.get("rule_id")))
    return out


def _n62_zero_burden_contract(record: Dict[str, Any], rule: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema_version": "semantic_contract_spine_v1",
        "record_id": str(record.get("record_id") or ""),
        "flow_name": str(record.get("flow_name") or record.get("name") or ""),
        "record_role": "informational_record",
        "semantic_class": "source_alignment_zero_burden_input",
        "mapping_eligible": False,
        "requires_provider": False,
        "requires_calculation": False,
        "provider_allowed": False,
        "biosphere_route": False,
        "calculation_route": "source_alignment_zero_burden_input_excluded",
        "exclusion_reason": "source_alignment_cutoff_or_zero_burden_input_rule",
        "review_required": bool(rule.get("requires_review") if rule.get("requires_review") is not None else True),
        "risk_level": rule.get("risk_level") or "medium",
        "contract_source": "n62_source_alignment_zero_burden_input_engine",
    }


def _n62_component_recipe_trigger_contract(record: Dict[str, Any], rule: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema_version": "semantic_contract_spine_v1",
        "record_id": str(record.get("record_id") or ""),
        "flow_name": str(record.get("flow_name") or record.get("name") or ""),
        "record_role": "informational_record",
        "semantic_class": "source_alignment_component_recipe_trigger",
        "mapping_eligible": False,
        "requires_provider": False,
        "requires_calculation": False,
        "provider_allowed": False,
        "biosphere_route": False,
        "calculation_route": "source_alignment_component_recipe_decomposed",
        "exclusion_reason": "source_alignment_component_recipe_replaces_trigger_with_components",
        "review_required": bool(rule.get("requires_review") if rule.get("requires_review") is not None else True),
        "risk_level": rule.get("risk_level") or "high",
        "contract_source": "n62_source_alignment_component_recipe_engine",
    }


def _n62_component_recipe_component_contract(rule: Dict[str, Any], component: Dict[str, Any], rid: str, flow_name: str) -> Dict[str, Any]:
    return {
        "schema_version": "semantic_contract_spine_v1",
        "record_id": rid,
        "flow_name": flow_name,
        "record_role": "technosphere_input",
        "semantic_class": str(
            component.get("semantic_class")
            or component.get("provider_family")
            or rule.get("component_semantic_class")
            or "source_alignment_component_recipe_input"
        ),
        "mapping_eligible": True,
        "requires_provider": True,
        "requires_calculation": True,
        "provider_allowed": True,
        "biosphere_route": False,
        "calculation_route": "source_alignment_component_recipe_exchange",
        "exclusion_reason": None,
        "review_required": bool(component.get("requires_review") if component.get("requires_review") is not None else rule.get("requires_review", True)),
        "risk_level": component.get("risk_level") or rule.get("risk_level") or "high",
        "contract_source": "n62_source_alignment_component_recipe_engine",
    }


def _n62_external_factor_value(rule: Dict[str, Any]) -> Optional[float]:
    factor_obj = rule.get("external_factor") if isinstance(rule.get("external_factor"), dict) else {}
    for key in [
        "factor_value",
        "value",
        "kg_co2e_per_unit",
        "kg_co2_eq_per_unit",
        "kg_co2e_per_input_unit",
        "emission_factor",
        "lcia_factor",
    ]:
        v = _n62_float(rule.get(key))
        if v is not None:
            return v
        v = _n62_float(factor_obj.get(key))
        if v is not None:
            return v
    return None


def _n62_external_factor_unit(rule: Dict[str, Any], trigger: Dict[str, Any]) -> str:
    factor_obj = rule.get("external_factor") if isinstance(rule.get("external_factor"), dict) else {}
    return str(
        factor_obj.get("factor_unit")
        or factor_obj.get("unit")
        or rule.get("factor_unit")
        or rule.get("external_factor_unit")
        or f"kg CO2-Eq/{trigger.get('unit') or 'unit'}"
    )


def _n62_external_factor_contract(record: Dict[str, Any], rule: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema_version": "semantic_contract_spine_v1",
        "record_id": str(record.get("record_id") or ""),
        "flow_name": str(record.get("flow_name") or record.get("name") or ""),
        "record_role": "technosphere_input",
        "semantic_class": str(record.get("semantic_class") or record.get("semantic_category") or "source_alignment_external_factor_input"),
        "mapping_eligible": False,
        "requires_provider": False,
        "requires_calculation": True,
        "provider_allowed": False,
        "biosphere_route": False,
        "external_factor_route": True,
        "calculation_route": "literature_imputed_factor",
        "exclusion_reason": None,
        "review_required": bool(rule.get("requires_review") if rule.get("requires_review") is not None else True),
        "risk_level": rule.get("risk_level") or "very_high",
        "contract_source": "n62_source_alignment_external_factor_engine",
    }


def _n62_external_factor_additive_mode(rule: Dict[str, Any]) -> bool:
    factor_obj = rule.get("external_factor") if isinstance(rule.get("external_factor"), dict) else {}
    mode = _n62_norm(
        rule.get("application_mode")
        or rule.get("external_factor_application_mode")
        or factor_obj.get("application_mode")
        or factor_obj.get("external_factor_application_mode")
    )
    if mode in {
        "additive",
        "additive_to_provider",
        "preserve_provider",
        "preserve_trigger_provider",
        "provider_plus_external_factor",
        "additional_foreground_factor",
        "additional_direct_emission",
    }:
        return True
    for key in [
        "preserve_trigger_provider",
        "preserve_provider",
        "include_trigger_provider",
        "include_upstream_provider",
        "additive_to_provider",
    ]:
        if _as_bool(rule.get(key), default=False) or _as_bool(factor_obj.get(key), default=False):
            return True
    return False


def _n62_make_external_factor_record(
    *,
    rule: Dict[str, Any],
    trigger: Dict[str, Any],
    factor_value: float,
    factor_unit: str,
    amount: float,
    case_id: Optional[str],
) -> Dict[str, Any]:
    rule_id = str(rule.get("rule_id") or "external_factor_rule")
    factor_obj = rule.get("external_factor") if isinstance(rule.get("external_factor"), dict) else {}
    rid = str(
        rule.get("generated_record_id")
        or factor_obj.get("generated_record_id")
        or f"source_external_factor_{rule_id}"
    )
    flow_name = str(
        rule.get("generated_flow_name")
        or factor_obj.get("generated_flow_name")
        or f"{trigger.get('flow_name') or trigger.get('name') or 'foreground input'} - source-aligned external factor"
    )
    unit = str(
        rule.get("factor_base_unit")
        or rule.get("generated_unit")
        or factor_obj.get("factor_base_unit")
        or factor_obj.get("generated_unit")
        or trigger.get("unit")
        or "unit"
    )
    stage = str(rule.get("stage") or trigger.get("stage") or "source_alignment_external_factor")
    process_name = str(rule.get("process_name") or trigger.get("process_name") or "source_alignment_external_factor")

    contract = {
        "schema_version": "semantic_contract_spine_v1",
        "record_id": rid,
        "flow_name": flow_name,
        "record_role": "technosphere_input",
        "semantic_class": str(rule.get("semantic_class") or factor_obj.get("semantic_class") or "source_alignment_external_factor_input"),
        "mapping_eligible": False,
        "requires_provider": False,
        "requires_calculation": True,
        "provider_allowed": False,
        "biosphere_route": False,
        "external_factor_route": True,
        "calculation_route": "literature_imputed_factor",
        "exclusion_reason": None,
        "review_required": bool(rule.get("requires_review") if rule.get("requires_review") is not None else True),
        "risk_level": rule.get("risk_level") or factor_obj.get("risk_level") or "very_high",
        "contract_source": "n62_source_alignment_external_factor_engine",
    }

    source_claim = (
        rule.get("source_claim")
        or rule.get("source_reference")
        or rule.get("source")
        or factor_obj.get("source_claim")
    )
    external_factor = {
        "schema_version": "source_alignment_external_factor_v1",
        "factor_value": factor_value,
        "factor_unit": factor_unit,
        "source": rule.get("source") or source_claim,
        "source_claim": source_claim,
        "source_basis": rule.get("source_basis") or rule.get("evidence"),
        "system_boundary": rule.get("system_boundary"),
        "geography": rule.get("geography"),
        "year_or_version": rule.get("year_or_version"),
        "uncertainty_range_or_quality_score": rule.get("uncertainty_range_or_quality_score") or rule.get("uncertainty"),
        "applicability_reason": rule.get("applicability_reason"),
        "source_verification": rule.get("source_verification") or "not_performed",
        "human_review_required": bool(rule.get("requires_review") if rule.get("requires_review") is not None else True),
        "calculation_note": rule.get("calculation_note") or rule.get("notes"),
    }
    external_factor = {k: v for k, v in external_factor.items() if v not in (None, "", [], {})}

    metadata = {
        "semantic_contract": contract,
        "external_factor": external_factor,
        "source_alignment_external_factor_rule": {
            "schema_version": "source_alignment_external_factor_rule_execution_v1",
            "rule_id": rule_id,
            "method": rule.get("method") or rule.get("source_method") or "source_alignment_external_factor",
            "case_id": case_id,
            "trigger_record_id": trigger.get("record_id"),
            "trigger_flow_name": trigger.get("flow_name") or trigger.get("name"),
            "trigger_amount": _n62_record_amount(trigger),
            "trigger_unit": trigger.get("unit"),
            "factor_value": factor_value,
            "factor_unit": factor_unit,
            "estimated_contribution": amount * factor_value,
            "evidence": rule.get("evidence"),
            "source_reference": rule.get("source_reference"),
            "human_review_required": external_factor.get("human_review_required"),
            "application_mode": "additive_to_provider",
        },
        "raw_row": {
            "record_id": rid,
            "flow_name": flow_name,
            "amount": amount,
            "unit": unit,
            "category": "source_alignment_external_factor",
        },
        "calculation_policy": {
            "include_in_mapping": False,
            "include_in_calculation": True,
            "calculation_route": "literature_imputed_factor",
            "mapping_quality": "source_alignment_external_factor",
            "risk_level": contract["risk_level"],
            "required_human_check": external_factor.get("human_review_required", True),
            "policy_source": "n62_source_alignment_external_factor_engine",
        },
        "resolution_decision": "accept",
        "review_state": "external_factor_imputed",
        "mapping_quality": "source_alignment_external_factor",
        "risk_level": contract["risk_level"],
        "bw2_inclusion_status": "included_external_factor",
        "bw2_inclusion_reason": "source_alignment_external_factor_rule",
    }

    return {
        "record_id": rid,
        "stage": stage,
        "flow_name": flow_name,
        "flow_type": "input",
        "category": "source_alignment_external_factor",
        "direction": "input",
        "amount": f"{amount:.12g}",
        "unit": unit,
        "process_name": process_name,
        "notes": str(rule.get("notes") or rule.get("source_basis") or "Generated additive source-alignment external factor."),
        "semantic_contract": contract,
        "record_role": "technosphere_input",
        "semantic_class": contract["semantic_class"],
        "mapping_eligible": False,
        "requires_provider": False,
        "requires_calculation": True,
        "role_hint": "technosphere_input",
        "review_state": "external_factor_imputed",
        "object_type": "source_alignment_external_factor_input",
        "external_factor": external_factor,
        "calculation_policy": metadata["calculation_policy"],
        "decision": "accept",
        "resolution_decision": "accept",
        "mapping_quality": "source_alignment_external_factor",
        "risk_level": contract["risk_level"],
        "metadata": metadata,
    }


def _n62_apply_external_factor_rules(records: List[Dict[str, Any]], rules: List[Dict[str, Any]], *, case_id: Optional[str]) -> Dict[str, Any]:
    audit: Dict[str, Any] = {
        "schema_version": "source_alignment_external_factor_rule_audit_v1",
        "case_id": case_id,
        "rules_total": len(rules),
        "rules_applied": 0,
        "matched_record_count": 0,
        "matched_records": [],
        "warnings": [],
        "errors": [],
        "status": "no_rules",
    }
    existing_rule_ids = _n62_existing_external_factor_rule_ids(records)

    for rule in rules:
        rule_id = str(rule.get("rule_id") or "")
        if rule_id in existing_rule_ids:
            audit["warnings"].append(f"external factor rule {rule_id} already applied; skipped duplicate")
            continue
        trigger = _n62_find_trigger_record(records, rule)
        if not trigger:
            audit["errors"].append(f"external factor rule {rule_id} trigger record not found")
            continue

        factor_value = _n62_external_factor_value(rule)
        if factor_value is None:
            audit["errors"].append(f"external factor rule {rule_id} lacks factor_value")
            continue

        trigger_amount = _n62_record_amount(trigger)
        if trigger_amount is None:
            audit["errors"].append(f"external factor rule {rule_id} trigger amount not numeric")
            continue

        factor_unit = _n62_external_factor_unit(rule, trigger)
        factor_base_amount = _n62_float(rule.get("factor_base_amount") or rule.get("generated_amount"))
        amount_for_factor = factor_base_amount if factor_base_amount is not None else trigger_amount

        if _n62_external_factor_additive_mode(rule):
            generated_record = _n62_make_external_factor_record(
                rule=rule,
                trigger=trigger,
                factor_value=factor_value,
                factor_unit=factor_unit,
                amount=amount_for_factor,
                case_id=case_id,
            )
            records.append(generated_record)
            audit["rules_applied"] += 1
            audit["matched_record_count"] += 1
            audit["matched_records"].append({
                "record_id": generated_record.get("record_id"),
                "flow_name": generated_record.get("flow_name"),
                "amount": generated_record.get("amount"),
                "unit": generated_record.get("unit"),
                "rule_id": rule_id,
                "trigger_record_id": trigger.get("record_id"),
                "trigger_flow_name": trigger.get("flow_name"),
                "trigger_amount": trigger.get("amount"),
                "trigger_unit": trigger.get("unit"),
                "factor_value": factor_value,
                "factor_unit": factor_unit,
                "estimated_contribution": amount_for_factor * factor_value,
                "application_mode": "additive_to_provider",
            })
            existing_rule_ids.add(rule_id)
            continue

        contract = _n62_external_factor_contract(trigger, rule)
        trigger["semantic_contract"] = contract
        trigger["record_role"] = contract["record_role"]
        trigger["semantic_class"] = contract["semantic_class"]
        trigger["mapping_eligible"] = False
        trigger["requires_provider"] = False
        trigger["requires_calculation"] = True
        trigger["review_state"] = "external_factor_imputed"
        trigger["object_type"] = trigger.get("object_type") or "source_alignment_external_factor_input"

        md = trigger.get("metadata") if isinstance(trigger.get("metadata"), dict) else {}
        source_claim = (
            rule.get("source_claim")
            or rule.get("source_reference")
            or rule.get("source")
            or (rule.get("external_factor") if isinstance(rule.get("external_factor"), dict) else {}).get("source_claim")
        )
        external_factor = {
            "schema_version": "source_alignment_external_factor_v1",
            "factor_value": factor_value,
            "factor_unit": factor_unit,
            "source": rule.get("source") or source_claim,
            "source_claim": source_claim,
            "source_basis": rule.get("source_basis") or rule.get("evidence"),
            "system_boundary": rule.get("system_boundary"),
            "geography": rule.get("geography"),
            "year_or_version": rule.get("year_or_version"),
            "uncertainty_range_or_quality_score": rule.get("uncertainty_range_or_quality_score") or rule.get("uncertainty"),
            "applicability_reason": rule.get("applicability_reason"),
            "source_verification": rule.get("source_verification") or "not_performed",
            "human_review_required": bool(rule.get("requires_review") if rule.get("requires_review") is not None else True),
            "calculation_note": rule.get("calculation_note") or rule.get("notes"),
        }
        external_factor = {k: v for k, v in external_factor.items() if v not in (None, "", [], {})}

        md["semantic_contract"] = contract
        md["external_factor"] = external_factor
        md["source_alignment_external_factor_rule"] = {
            "schema_version": "source_alignment_external_factor_rule_execution_v1",
            "rule_id": rule_id,
            "method": rule.get("method") or rule.get("source_method") or "source_alignment_external_factor",
            "case_id": case_id,
            "trigger_record_id": trigger.get("record_id"),
            "trigger_flow_name": trigger.get("flow_name") or trigger.get("name"),
            "trigger_amount": trigger_amount,
            "trigger_unit": trigger.get("unit"),
            "factor_value": factor_value,
            "factor_unit": factor_unit,
            "estimated_contribution": trigger_amount * factor_value,
            "evidence": rule.get("evidence"),
            "source_reference": rule.get("source_reference"),
            "human_review_required": external_factor.get("human_review_required"),
        }
        md["calculation_policy"] = {
            "include_in_mapping": False,
            "include_in_calculation": True,
            "calculation_route": "literature_imputed_factor",
            "mapping_quality": "source_alignment_external_factor",
            "risk_level": rule.get("risk_level") or "very_high",
            "required_human_check": external_factor.get("human_review_required", True),
            "policy_source": "n62_source_alignment_external_factor_engine",
        }
        md["resolution_decision"] = "accept"
        md["review_state"] = "external_factor_imputed"
        md["mapping_quality"] = "source_alignment_external_factor"
        md["risk_level"] = rule.get("risk_level") or "very_high"
        md["bw2_inclusion_status"] = "included_external_factor"
        md["bw2_inclusion_reason"] = "source_alignment_external_factor_rule"
        trigger["metadata"] = md
        trigger["external_factor"] = external_factor
        trigger["calculation_policy"] = md["calculation_policy"]
        trigger["decision"] = "accept"
        trigger["resolution_decision"] = "accept"
        trigger["mapping_quality"] = "source_alignment_external_factor"
        trigger["risk_level"] = md["risk_level"]

        audit["rules_applied"] += 1
        audit["matched_record_count"] += 1
        audit["matched_records"].append({
            "record_id": trigger.get("record_id"),
            "flow_name": trigger.get("flow_name"),
            "amount": trigger.get("amount"),
            "unit": trigger.get("unit"),
            "rule_id": rule_id,
            "factor_value": factor_value,
            "factor_unit": factor_unit,
            "estimated_contribution": trigger_amount * factor_value,
        })
        existing_rule_ids.add(rule_id)

    if audit["rules_total"] == 0:
        audit["status"] = "no_rules"
    elif audit["errors"] and audit["matched_record_count"] == 0:
        audit["status"] = "failed_no_external_factor_matched"
    elif audit["errors"]:
        audit["status"] = "partial_with_errors"
    else:
        audit["status"] = "applied"
    return audit


def _n62_apply_zero_burden_input_rules(records: List[Dict[str, Any]], rules: List[Dict[str, Any]], *, case_id: Optional[str]) -> Dict[str, Any]:
    audit: Dict[str, Any] = {
        "schema_version": "source_alignment_zero_burden_input_rule_audit_v1",
        "case_id": case_id,
        "rules_total": len(rules),
        "rules_applied": 0,
        "matched_record_count": 0,
        "matched_records": [],
        "warnings": [],
        "errors": [],
        "status": "no_rules",
    }
    existing_rule_ids = _n62_existing_zero_burden_rule_ids(records)

    for rule in rules:
        rule_id = str(rule.get("rule_id") or "")
        if rule_id in existing_rule_ids:
            audit["warnings"].append(f"rule {rule_id} already applied; skipped duplicate")
            continue
        trigger = _n62_find_trigger_record(records, rule)
        if not trigger:
            audit["errors"].append(f"zero-burden input rule {rule_id} trigger record not found")
            continue

        contract = _n62_zero_burden_contract(trigger, rule)
        trigger["semantic_contract"] = contract
        trigger["record_role"] = contract["record_role"]
        trigger["semantic_class"] = contract["semantic_class"]
        trigger["mapping_eligible"] = False
        trigger["requires_provider"] = False
        trigger["requires_calculation"] = False
        trigger["review_state"] = "source_alignment_zero_burden_input_excluded"
        trigger["object_type"] = "source_alignment_zero_burden_input"

        md = trigger.get("metadata") if isinstance(trigger.get("metadata"), dict) else {}
        md["semantic_contract"] = contract
        md["source_alignment_zero_burden_input_rule"] = {
            "schema_version": "source_alignment_zero_burden_input_rule_execution_v1",
            "rule_id": rule_id,
            "method": rule.get("method") or rule.get("source_method") or "cutoff_zero_burden_input",
            "case_id": case_id,
            "trigger_record_id": trigger.get("record_id"),
            "trigger_flow_name": trigger.get("flow_name") or trigger.get("name"),
            "trigger_amount": _n62_record_amount(trigger),
            "trigger_unit": trigger.get("unit"),
            "evidence": rule.get("evidence"),
            "source_reference": rule.get("source_reference"),
            "human_review_required": bool(rule.get("requires_review") if rule.get("requires_review") is not None else True),
        }
        md["calculation_policy"] = {
            "include_in_mapping": False,
            "include_in_calculation": False,
            "calculation_route": "source_alignment_zero_burden_input_excluded",
            "mapping_quality": "source_alignment_cutoff_or_zero_burden_input",
            "risk_level": rule.get("risk_level") or "medium",
            "required_human_check": bool(rule.get("requires_review") if rule.get("requires_review") is not None else True),
            "policy_source": "n62_source_alignment_zero_burden_input_engine",
            "veto_reason": "source_alignment_cutoff_or_zero_burden_input_rule",
        }
        trigger["metadata"] = md
        trigger["calculation_policy"] = md["calculation_policy"]

        audit["rules_applied"] += 1
        audit["matched_record_count"] += 1
        audit["matched_records"].append({
            "record_id": trigger.get("record_id"),
            "flow_name": trigger.get("flow_name"),
            "amount": trigger.get("amount"),
            "unit": trigger.get("unit"),
            "rule_id": rule_id,
            "method": md["source_alignment_zero_burden_input_rule"]["method"],
        })
        existing_rule_ids.add(rule_id)

    if audit["rules_total"] == 0:
        audit["status"] = "no_rules"
    elif audit["errors"] and audit["matched_record_count"] == 0:
        audit["status"] = "failed_no_zero_burden_input_matched"
    elif audit["errors"]:
        audit["status"] = "partial_with_errors"
    else:
        audit["status"] = "applied"
    return audit


def _n62_apply_component_recipe_rules(records: List[Dict[str, Any]], rules: List[Dict[str, Any]], *, case_id: Optional[str]) -> Dict[str, Any]:
    audit: Dict[str, Any] = {
        "schema_version": "source_alignment_component_recipe_rule_audit_v1",
        "case_id": case_id,
        "rules_total": len(rules),
        "rules_applied": 0,
        "matched_record_count": 0,
        "generated_record_count": 0,
        "matched_records": [],
        "generated_records": [],
        "warnings": [],
        "errors": [],
        "status": "no_rules",
    }
    existing_rule_ids = _n62_existing_component_recipe_rule_ids(records)

    for rule in rules:
        rule_id = str(rule.get("rule_id") or "")
        if rule_id in existing_rule_ids:
            audit["warnings"].append(f"component recipe rule {rule_id} already applied; skipped duplicate")
            continue
        trigger = _n62_find_trigger_record(records, rule)
        if not trigger:
            audit["errors"].append(f"component recipe rule {rule_id} trigger record not found")
            continue
        trigger_amount = _n62_record_amount(trigger)
        if trigger_amount is None:
            audit["errors"].append(f"component recipe rule {rule_id} trigger amount not numeric")
            continue
        components = _n62_component_recipe_items(rule)
        if not components:
            audit["errors"].append(f"component recipe rule {rule_id} has no components")
            continue

        generated_for_rule: List[Dict[str, Any]] = []
        for i, component in enumerate(components):
            amount = _n62_component_amount(float(trigger_amount), component)
            if amount is None:
                audit["errors"].append(f"component recipe rule {rule_id} component {i+1} lacks amount or ratio")
                continue
            if abs(float(amount)) == 0:
                audit["warnings"].append(f"component recipe rule {rule_id} component {i+1} generated zero amount; skipped")
                continue
            generated_for_rule.append(
                _n62_make_component_recipe_record(
                    rule=rule,
                    trigger=trigger,
                    component=component,
                    amount=float(amount),
                    case_id=case_id,
                    index=i,
                )
            )

        if not generated_for_rule:
            audit["errors"].append(f"component recipe rule {rule_id} generated no component records")
            continue

        contract = _n62_component_recipe_trigger_contract(trigger, rule)
        trigger["semantic_contract"] = contract
        trigger["record_role"] = contract["record_role"]
        trigger["semantic_class"] = contract["semantic_class"]
        trigger["mapping_eligible"] = False
        trigger["requires_provider"] = False
        trigger["requires_calculation"] = False
        trigger["review_state"] = "source_alignment_component_recipe_decomposed"
        trigger["object_type"] = "source_alignment_component_recipe_trigger"

        md = trigger.get("metadata") if isinstance(trigger.get("metadata"), dict) else {}
        md["semantic_contract"] = contract
        md["source_alignment_component_recipe_rule"] = {
            "schema_version": "source_alignment_component_recipe_rule_execution_v1",
            "rule_id": rule_id,
            "method": rule.get("method") or rule.get("source_method") or "source_component_recipe",
            "case_id": case_id,
            "trigger_record_id": trigger.get("record_id"),
            "trigger_flow_name": trigger.get("flow_name") or trigger.get("name"),
            "trigger_amount": trigger_amount,
            "trigger_unit": trigger.get("unit"),
            "generated_record_ids": [r.get("record_id") for r in generated_for_rule],
            "source_claim": rule.get("source_claim") or rule.get("source_reference") or rule.get("source"),
            "source_basis": rule.get("source_basis") or rule.get("evidence"),
            "source_verification": rule.get("source_verification") or "not_performed",
            "human_review_required": bool(rule.get("requires_review") if rule.get("requires_review") is not None else True),
        }
        md["calculation_policy"] = {
            "include_in_mapping": False,
            "include_in_calculation": False,
            "calculation_route": "source_alignment_component_recipe_decomposed",
            "mapping_quality": "source_alignment_component_recipe_trigger_replaced_by_components",
            "risk_level": contract["risk_level"],
            "required_human_check": md["source_alignment_component_recipe_rule"]["human_review_required"],
            "policy_source": "n62_source_alignment_component_recipe_engine",
            "veto_reason": "source_alignment_component_recipe_replaces_trigger_with_components",
        }
        md["handled_downstream"] = True
        trigger["metadata"] = md
        trigger["calculation_policy"] = md["calculation_policy"]

        records.extend(generated_for_rule)
        existing_rule_ids.add(rule_id)
        audit["rules_applied"] += 1
        audit["matched_record_count"] += 1
        audit["generated_record_count"] += len(generated_for_rule)
        audit["matched_records"].append({
            "record_id": trigger.get("record_id"),
            "flow_name": trigger.get("flow_name"),
            "amount": trigger.get("amount"),
            "unit": trigger.get("unit"),
            "rule_id": rule_id,
            "generated_record_ids": [r.get("record_id") for r in generated_for_rule],
        })
        for rec in generated_for_rule:
            audit["generated_records"].append({
                "record_id": rec.get("record_id"),
                "flow_name": rec.get("flow_name"),
                "amount": rec.get("amount"),
                "unit": rec.get("unit"),
                "rule_id": rule_id,
                "trigger_record_id": trigger.get("record_id"),
                "trigger_flow_name": trigger.get("flow_name"),
            })

    if audit["rules_total"] == 0:
        audit["status"] = "no_rules"
    elif audit["errors"] and audit["generated_record_count"] == 0:
        audit["status"] = "failed_no_component_recipe_generated"
    elif audit["errors"]:
        audit["status"] = "partial_with_errors"
    else:
        audit["status"] = "applied"
    return audit


def _n62_contract_method_is_credit_like(method: Any) -> bool:
    m = _stage_key(method)
    return any(tok in m for tok in [
        "system_expansion",
        "avoided",
        "credit",
        "displacement",
        "substitution",
        "export",
        "recycling",
        "virgin",
    ])



# N62D_SOURCE_CREDIT_ALLOCATION_GATE_V1

def _n62d_norm(x: Any) -> str:
    return re.sub(r"\s+", " ", str(x or "").strip().lower())


def _n62d_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        s = str(x).strip().replace(",", "")
        if not s:
            return None
        return float(s)
    except Exception:
        return None


def _n62d_credit_marker(record: Dict[str, Any]) -> Tuple[bool, str]:
    """Recognize generated source-credit records even after export layers strip metadata."""
    if not isinstance(record, dict):
        return False, "not_dict"

    md = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    cr = md.get("source_alignment_credit_rule") if isinstance(md.get("source_alignment_credit_rule"), dict) else {}
    if cr:
        return True, "metadata.source_alignment_credit_rule"

    rid = _n62d_norm(record.get("record_id") or record.get("row_id"))
    if rid.startswith("source_credit_"):
        return True, "record_id_prefix_source_credit"

    sem_parts = [
        record.get("semantic_category"),
        record.get("semantic_class"),
    ]

    sc = record.get("semantic_contract") if isinstance(record.get("semantic_contract"), dict) else {}
    sem_parts.extend([sc.get("semantic_class"), sc.get("calculation_route")])

    cp = record.get("calculation_policy") if isinstance(record.get("calculation_policy"), dict) else {}
    sem_parts.extend([cp.get("calculation_route"), cp.get("mapping_quality"), cp.get("policy_source")])

    fmg = record.get("final_mapping_gate") if isinstance(record.get("final_mapping_gate"), dict) else {}
    sem_parts.extend([fmg.get("mapping_quality"), fmg.get("reason")])

    joined = _n62d_norm(" ".join(str(x or "") for x in sem_parts))
    if "source_alignment_avoided_product_credit" in joined:
        return True, "semantic_source_alignment_credit"
    if "source_alignment_generated_credit_exchange" in joined:
        return True, "calculation_route_source_alignment_credit"

    return False, "no_source_credit_marker"


def source_credit_audit_from_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    generated = []

    for r in records:
        if not isinstance(r, dict):
            continue

        ok, marker_reason = _n62d_credit_marker(r)
        if not ok:
            continue

        md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
        cr = md.get("source_alignment_credit_rule") if isinstance(md.get("source_alignment_credit_rule"), dict) else {}

        amount = _n62d_float(r.get("amount"))
        if amount is None:
            amount = _n62d_float(cr.get("generated_amount"))

        generated.append({
            "record_id": r.get("record_id") or r.get("row_id"),
            "flow_name": r.get("flow_name") or r.get("raw_flow_name") or cr.get("generated_flow_name"),
            "amount": amount,
            "unit": r.get("unit") or cr.get("generated_unit"),
            "rule_id": cr.get("rule_id") or r.get("record_id") or r.get("row_id"),
            "method": cr.get("method") or "source_alignment_generated_credit",
            "trigger_record_id": cr.get("trigger_record_id"),
            "detection_source": marker_reason,
            "mapped_candidate_id": r.get("mapped_candidate_id"),
            "decision": r.get("decision") or r.get("resolution_decision"),
            "review_state": r.get("review_state"),
            "can_enter_bw2": r.get("can_enter_bw2"),
        })

    return {
        "schema_version": "source_credit_audit_from_records_v2_n62d",
        "generated_record_count": len(generated),
        "records": generated,
        "status": "applied" if generated else "not_applied_no_generated_credit_records",
    }


def apply_source_credit_rules_to_bundle(
    bundle: Dict[str, Any],
    *,
    case_id: Optional[str] = None,
    config_path: Optional[str | Path] = None,
    project_root: Path | str = ".",
    strict: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Apply executable source-alignment credit rules to a pipeline bundle.

    This runs before retrieval/mapping. Generated credit exchanges therefore go
    through the normal retrieval → selector → gate → governance → BW2 path.
    """
    if config_path:
        cfg_path = Path(config_path)
        cfg = _load_yaml_or_json(cfg_path)
    else:
        cfg_path = find_case_config(case_id, project_root=project_root)
        cfg = _load_yaml_or_json(cfg_path) if cfg_path else {}

    rules = extract_source_credit_rules(cfg)
    zero_burden_rules = extract_zero_burden_input_rules(cfg)
    external_factor_rules = extract_external_factor_rules(cfg)
    component_recipe_rules = extract_component_recipe_rules(cfg)
    payload = copy.deepcopy(bundle)
    structured = payload.setdefault("structured_lci", {})
    records = structured.setdefault("records", [])
    if not isinstance(records, list):
        raise RuntimeError("pipeline bundle structured_lci.records is not a list")
    inferred_zero_burden_rules = infer_zero_burden_input_rules(cfg, records)
    explicit_zero_rule_ids = {str(rule.get("rule_id") or "") for rule in zero_burden_rules}
    for rule in inferred_zero_burden_rules:
        rule_id = str(rule.get("rule_id") or "")
        if rule_id and rule_id not in explicit_zero_rule_ids:
            zero_burden_rules.append(rule)
            explicit_zero_rule_ids.add(rule_id)

    audit: Dict[str, Any] = {
        "schema_version": "source_alignment_credit_rule_audit_v1",
        "case_id": case_id,
        "config_path": str(cfg_path) if cfg_path else None,
        "rules_total": len(rules),
        "zero_burden_input_rules_total": len(zero_burden_rules),
        "zero_burden_input_rules_inferred": len(inferred_zero_burden_rules),
        "external_factor_rules_total": len(external_factor_rules),
        "component_recipe_rules_total": len(component_recipe_rules),
        "rules_applied": 0,
        "generated_record_count": 0,
        "generated_records": [],
        "zero_burden_input_rule_audit": {},
        "external_factor_rule_audit": {},
        "component_recipe_rule_audit": {},
        "warnings": [],
        "errors": [],
        "status": "no_rules",
    }

    existing_rule_ids = _n62_existing_credit_rule_ids(records)
    zero_audit = _n62_apply_zero_burden_input_rules(records, zero_burden_rules, case_id=case_id)
    external_factor_audit = _n62_apply_external_factor_rules(records, external_factor_rules, case_id=case_id)
    component_recipe_audit = _n62_apply_component_recipe_rules(records, component_recipe_rules, case_id=case_id)
    audit["zero_burden_input_rule_audit"] = zero_audit
    audit["external_factor_rule_audit"] = external_factor_audit
    audit["component_recipe_rule_audit"] = component_recipe_audit

    for i, rule in enumerate(rules):
        rule_id = str(rule.get("rule_id"))
        if rule_id in existing_rule_ids:
            audit["warnings"].append(f"rule {rule_id} already generated; skipped duplicate")
            continue

        trigger = _n62_find_trigger_record(records, rule)
        if not trigger:
            msg = f"source credit rule {rule_id} trigger record not found"
            audit["errors"].append(msg)
            continue

        trigger_amount = _n62_record_amount(trigger)
        factor = _n62_substitution_factor(rule)
        fixed_amount = _n62_float(rule.get("generated_amount") or rule.get("credit_amount") or rule.get("avoided_amount"))

        if fixed_amount is not None:
            generated_amount = fixed_amount
        elif trigger_amount is not None and factor is not None:
            sign = _n62_norm(
                (rule.get("generated_exchange") if isinstance(rule.get("generated_exchange"), dict) else {}).get("sign")
                or rule.get("generated_exchange_sign")
                or "negative"
            )
            base = abs(trigger_amount) * factor
            generated_amount = -base if sign in {"negative", "minus", "credit", "avoided"} else base
        else:
            msg = f"source credit rule {rule_id} lacks fixed amount or trigger amount × substitution factor"
            audit["errors"].append(msg)
            continue

        if abs(float(generated_amount)) == 0:
            msg = f"source credit rule {rule_id} generated zero amount"
            audit["errors"].append(msg)
            continue

        rec = _n62_make_credit_record(
            rule=rule,
            trigger=trigger,
            amount=float(generated_amount),
            case_id=case_id,
            index=i,
        )
        records.append(rec)
        existing_rule_ids.add(rule_id)
        audit["rules_applied"] += 1
        audit["generated_record_count"] += 1
        audit["generated_records"].append({
            "record_id": rec.get("record_id"),
            "flow_name": rec.get("flow_name"),
            "amount": rec.get("amount"),
            "unit": rec.get("unit"),
            "rule_id": rule_id,
            "trigger_record_id": trigger.get("record_id"),
            "trigger_flow_name": trigger.get("flow_name"),
        })

    if (
        audit["rules_total"] == 0
        and zero_audit.get("rules_total", 0) == 0
        and external_factor_audit.get("rules_total", 0) == 0
        and component_recipe_audit.get("rules_total", 0) == 0
    ):
        audit["status"] = "no_rules"
    elif audit["rules_total"] == 0:
        statuses = [
            s for s in [
                zero_audit.get("status"),
                external_factor_audit.get("status"),
                component_recipe_audit.get("status"),
            ]
            if s and s != "no_rules"
        ]
        audit["status"] = "applied" if any(s == "applied" for s in statuses) else (statuses[0] if statuses else "no_credit_rules")
    elif audit["errors"] and audit["generated_record_count"] == 0:
        audit["status"] = "failed_no_credit_generated"
    elif audit["errors"]:
        audit["status"] = "partial_with_errors"
    else:
        audit["status"] = "applied"

    md = payload.setdefault("metadata", {})
    if isinstance(md, dict):
        md["source_alignment_credit_rule_audit"] = audit
        md["source_alignment_credit_rules_applied"] = audit["generated_record_count"]
        md["source_alignment_zero_burden_input_rule_audit"] = zero_audit
        md["source_alignment_external_factor_rule_audit"] = external_factor_audit
        md["source_alignment_component_recipe_rule_audit"] = component_recipe_audit

    if strict and audit["rules_total"] > 0 and audit["generated_record_count"] == 0:
        raise RuntimeError("Source credit rules were declared but no credit exchange was generated: " + "; ".join(audit["errors"]))
    if strict and zero_audit.get("rules_total", 0) > 0 and zero_audit.get("matched_record_count", 0) == 0:
        raise RuntimeError("Zero-burden input rules were declared but no input record was matched: " + "; ".join(zero_audit.get("errors") or []))
    if strict and external_factor_audit.get("rules_total", 0) > 0 and external_factor_audit.get("matched_record_count", 0) == 0:
        raise RuntimeError("External-factor rules were declared but no input record was matched: " + "; ".join(external_factor_audit.get("errors") or []))
    if strict and component_recipe_audit.get("rules_total", 0) > 0 and component_recipe_audit.get("generated_record_count", 0) == 0:
        raise RuntimeError("Component recipe rules were declared but no component record was generated: " + "; ".join(component_recipe_audit.get("errors") or []))

    return payload, audit

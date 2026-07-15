from __future__ import annotations

"""N62_GENERAL_SOURCE_CREDIT_ENGINE_V1\n\nSource-alignment adapter for generic LLM-LCA execution.

This module is deliberately case-agnostic. It reads optional benchmark/source
alignment profiles from YAML, normalizes them into a small execution contract,
and emits a source-faithfulness audit that can be attached to BW2 bundles,
validation reports, and expert-review artifacts.

It does not encode any of the 24 benchmark case IDs. The 24 cases are only one
benchmark suite used to exercise the generic methods below.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import json
import os
import re

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None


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


def _safe_str(v: Any) -> str:
    return "" if v is None else str(v)


def _first_nonempty(*values: Any) -> Any:
    for v in values:
        if v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        return v
    return None


def _lower(v: Any) -> str:
    return _safe_str(v).strip().lower()


def _as_bool(v: Any, default: bool = False) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return bool(v)
    s = str(v).strip().lower()
    if s in {"true", "yes", "y", "1", "required", "on"}:
        return True
    if s in {"false", "no", "n", "0", "none", "off", "not_required"}:
        return False
    return default


def _read_config(path: Path | str | None) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    try:
        if p.suffix.lower() == ".json":
            obj = json.loads(p.read_text(encoding="utf-8"))
        else:
            if yaml is None:
                return {}
            obj = yaml.safe_load(p.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _get_nested(d: Dict[str, Any], path: list[str], default: Any = None) -> Any:
    cur: Any = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def infer_case_id_from_paths(*paths: Any) -> Optional[str]:
    patterns = [
        r"bw2_ready_bundle_([^/\\]+?)(?:_auditfixed)?\.json$",
        r"mapping_([^/\\]+?)_bw2ready",
        r"pipeline_result_bundle_([^/\\]+?)\.json$",
        r"semantic_plan_([^/\\]+?)\.json$",
        r"normalization_report_([^/\\]+?)\.json$",
        r"conversion_gap_resolution_([^/\\]+?)\.json$",
        r"case_validation_([^/\\]+?)_[^/\\]+?\.(?:csv|json)$",
    ]
    for p in paths:
        if not p:
            continue
        s = str(p)
        for pat in patterns:
            m = re.search(pat, s)
            if m:
                return m.group(1)
    return os.environ.get("LLM_LCA_CASE_ID") or os.environ.get("CASE") or os.environ.get("CASE_ID")


def find_case_config(case_id: Optional[str], project_root: Path | str = ".") -> Optional[Path]:
    if not case_id:
        return None
    root = Path(project_root)
    for rel in [
        Path("benchmark_suite") / "configs" / f"{case_id}.yaml",
        Path("benchmark_suite") / "configs" / f"{case_id}.yml",
        Path(f"{case_id}.yaml"),
        Path(f"{case_id}.yml"),
    ]:
        p = root / rel
        if p.exists():
            return p
    return None


def resolve_source_alignment_config(
    *,
    case_id: Optional[str] = None,
    config_path: Optional[str | Path] = None,
    project_root: Path | str = ".",
) -> Tuple[Optional[str], Optional[Path], Dict[str, Any]]:
    """Return (case_id, config_path, config_dict)."""
    cfg_path = Path(config_path) if config_path else None
    if cfg_path and not cfg_path.exists():
        cfg_path = None
    cid = case_id
    if cfg_path and not cid:
        cid = cfg_path.stem
    if not cfg_path:
        cfg_path = find_case_config(cid, project_root=project_root)
    cfg = _read_config(cfg_path) if cfg_path else {}
    if not cid:
        cid = str(_get_nested(cfg, ["benchmark_case", "case_id"], cfg_path.stem if cfg_path else "") or "") or None
    return cid, cfg_path, cfg


def get_source_alignment_profile(config: Dict[str, Any]) -> Dict[str, Any]:
    for path in [
        ["source_alignment_profile"],
        ["source_alignment"],
        ["benchmark", "source_alignment_profile"],
        ["validation", "source_alignment_profile"],
    ]:
        obj = _get_nested(config, path, {})
        if isinstance(obj, dict) and obj:
            return obj
    return {}


def _method_family(method: str) -> str:
    m = _lower(method)
    if not m or m == "unknown":
        return "unknown"
    if m in {"manual_review", "manual review"}:
        return "manual_review"
    if m.startswith("none") or "no product coproduct allocation" in m or "no ghg allocation" in m:
        return "none"
    if "stage_energy" in m or "stage energy" in m or "energy_allocation" in m or m == "energy":
        return "energy_allocation"
    if "mass_allocation" in m or "mass allocation" in m:
        return "mass_allocation"
    if "economic" in m:
        return "economic_allocation"
    if "hybrid" in m:
        return "process_level_hybrid_allocation"
    if "system_expansion" in m or "avoided" in m or "displacement" in m or "credit" in m:
        return "system_expansion_or_credit"
    if "recycled" in m or "recycling" in m or "cutoff" in m or "cut-off" in m or "zero" in m:
        return "recycling_or_cutoff"
    return "other"


def _state_family(state: str) -> str:
    s = _lower(state)
    if not s or s == "unknown":
        return "unknown"
    if "normalized_unallocated" in s:
        return "normalized_unallocated"
    if "normalized_allocated" in s:
        return "normalized_allocated"
    if "target_metric_unresolved" in s or "depends_on_selected" in s or "selected_source_metric" in s:
        return "target_metric_unresolved"
    if "needs_case_csv" in s or "check" in s or "unresolved" in s:
        return "needs_case_csv_state_check"
    if "not_applicable" in s or s == "none":
        return "not_applicable"
    return s


@dataclass
class SourceAlignmentDecision:
    profile_present: bool
    review_status: str
    allocation_required: bool
    allocation_method: str
    allocation_method_family: str
    inventory_allocation_state: str
    inventory_allocation_state_family: str
    fail_if_required_but_not_applied: bool
    support_level: str
    source_faithfulness_status: str
    strict_failure: bool
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_source_alignment_profile(
    profile: Dict[str, Any],
    *,
    source_allocation_audit: Optional[Dict[str, Any]] = None,
    strict: bool = True,
) -> SourceAlignmentDecision:
    alloc = profile.get("allocation") if isinstance(profile.get("allocation"), dict) else {}
    runtime_config = profile.get("_runtime_config") if isinstance(profile.get("_runtime_config"), dict) else {}
    review_status = _safe_str(alloc.get("review_status") or profile.get("readiness") or "")

    # Schema-compatible method resolution:
    # old schema: allocation.method
    # new benchmark preset schema: allocation.source_method / allocation.runtime_coproduct_method
    # runtime fallback: runtime_config.coproduct_method
    method = _safe_str(_first_nonempty(
        alloc.get("method"),
        alloc.get("source_method"),
        alloc.get("runtime_coproduct_method"),
        runtime_config.get("coproduct_method"),
        "unknown",
    ))

    state = _safe_str(alloc.get("inventory_allocation_state") or "unknown")
    method_family = _method_family(method)
    state_family = _state_family(state)
    required = _as_bool(alloc.get("required"), default=method_family not in {"none", "unknown"})
    fail_fast = _as_bool(_first_nonempty(alloc.get("fail_if_required_but_not_applied"), alloc.get("fail_fast_expected_if_run_without_engine_support")), default=required)
    saa = source_allocation_audit or {}
    saa_status = _lower(saa.get("status"))
    records_scaled = int(saa.get("records_scaled") or 0) if str(saa.get("records_scaled") or "").replace(".", "", 1).isdigit() else 0

    if not profile:
        return SourceAlignmentDecision(False, "missing", False, "none", "none", "unknown", "unknown", False,
                                       "no_profile", "not_checked_no_source_alignment_profile", False,
                                       "No source_alignment_profile was available; generic auto mode may still run.")

    # Pending benchmark configs should not be treated as executable source-faithful runs.
    if _lower(review_status) == "pending_source_check":
        return SourceAlignmentDecision(True, review_status, required, method, method_family, state, state_family, fail_fast,
                                       "pending", "fail_pending_source_check", bool(strict),
                                       "YAML source alignment is still pending source check.")

    if not required:
        if method_family in {"none", "recycling_or_cutoff"} or state_family in {"not_applicable", "normalized_allocated"}:
            status = "pass_not_required" if method_family != "recycling_or_cutoff" else "pass_recycling_or_cutoff_contract"
            return SourceAlignmentDecision(True, review_status, False, method, method_family, state, state_family, fail_fast,
                                           "supported", status, False,
                                           "Source declares no executable coproduct allocation requirement.")
        return SourceAlignmentDecision(True, review_status, False, method, method_family, state, state_family, fail_fast,
                                       "supported_with_warning", "warning_not_required_contract_noncanonical", False,
                                       "Allocation not required, but method/state text is non-canonical.")

    # Required + already allocated/source-specific preallocated is supported as pass-through.
    if state_family == "normalized_allocated":
        return SourceAlignmentDecision(True, review_status, True, method, method_family, state, state_family, fail_fast,
                                       "supported_preallocated", "pass_required_preallocated", False,
                                       "Source-required multifunctionality handling is declared embedded in source inventory/result.")

    # Required + executable allocation factors must have been actually applied.
    # Process-level hybrid allocation can be represented by row stage factors in
    # the same execution contract as ordinary stage/energy allocation. Once the
    # bundle builder has scaled records, do not keep the older preflight
    # "not executable" status.
    if state_family == "normalized_unallocated" and method_family in {"energy_allocation", "mass_allocation", "process_level_hybrid_allocation"}:
        if saa_status in {"applied", "dry_run"} and records_scaled > 0:
            return SourceAlignmentDecision(True, review_status, True, method, method_family, state, state_family, fail_fast,
                                           "supported_executable", "pass_required_allocation_applied", False,
                                           "Required source allocation was applied to records.")
        return SourceAlignmentDecision(True, review_status, True, method, method_family, state, state_family, fail_fast,
                                       "supported_executable", "fail_required_allocation_not_applied", bool(strict and fail_fast),
                                       "Required unallocated source inventory did not produce scaled records.")

    # N62_GENERAL_SOURCE_CREDIT_ENGINE_V1
    # Credit-like source methods can be executable when N62 has generated
    # source-alignment credit exchanges before retrieval/mapping.
    credit_audit = {}
    if isinstance(saa.get("source_credit_rule_audit"), dict):
        credit_audit = saa.get("source_credit_rule_audit") or {}
    elif isinstance(saa.get("source_alignment_credit_rule_audit"), dict):
        credit_audit = saa.get("source_alignment_credit_rule_audit") or {}

    generated_credit_count = int(credit_audit.get("generated_record_count") or 0) if str(credit_audit.get("generated_record_count") or "0").isdigit() else 0
    credit_status = _lower(credit_audit.get("status"))

    if method_family in {"system_expansion_or_credit", "process_level_hybrid_allocation", "economic_allocation", "manual_review", "mass_allocation"}:
        method_text = _lower(method)
        credit_like = any(tok in method_text for tok in ["system_expansion", "avoided", "credit", "displacement", "substitution", "export", "recycling", "virgin"])
        if credit_like and generated_credit_count > 0 and credit_status in {"applied", "partial_with_errors"}:
            return SourceAlignmentDecision(True, review_status, True, method, method_family, state, state_family, fail_fast,
                                           "supported_executable_credit_rules", "pass_required_credit_rules_applied", False,
                                           "Required source credit method was executed by generated source-alignment credit exchanges.")
        return SourceAlignmentDecision(True, review_status, True, method, method_family, state, state_family, fail_fast,
                                       "recognized_not_executable", f"fail_required_{method_family}_not_executable", bool(strict and fail_fast),
                                       "Source method is recognized but current execution layer cannot yet compute it unless preallocated or N62 credit rules are generated.")

    if method_family == "recycling_or_cutoff" or state_family == "target_metric_unresolved":
        return SourceAlignmentDecision(True, review_status, True, method, method_family, state, state_family, fail_fast,
                                       "recognized_target_unresolved", "fail_recycling_target_metric_unresolved", bool(strict and fail_fast),
                                       "Source reports alternative recycling metrics; benchmark target must be selected before final validation.")

    return SourceAlignmentDecision(True, review_status, True, method, method_family, state, state_family, fail_fast,
                                   "unknown_or_unsupported", "fail_required_method_unknown_or_unsupported", bool(strict and fail_fast),
                                   "Required source method is unknown or unsupported.")


def build_source_alignment_audit(
    *,
    case_id: Optional[str],
    config_path: Optional[str | Path],
    config: Optional[Dict[str, Any]],
    source_allocation_audit: Optional[Dict[str, Any]] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    cfg = config or _read_config(config_path)
    profile = get_source_alignment_profile(cfg)
    # Attach runtime_config as private context so the reader can fall back to
    # runtime_config.coproduct_method when allocation.method is absent.
    if isinstance(profile, dict):
        profile = dict(profile)
        if isinstance(cfg.get("runtime_config"), dict):
            profile["_runtime_config"] = cfg.get("runtime_config")
    decision = evaluate_source_alignment_profile(profile, source_allocation_audit=source_allocation_audit, strict=strict)
    return {
        "schema_version": "source_alignment_audit_v1",
        "case_id": case_id,
        "config_path": str(config_path) if config_path else None,
        "profile_present": decision.profile_present,
        "decision": decision.to_dict(),
        "source_faithfulness_status": decision.source_faithfulness_status,
        "strict_failure": decision.strict_failure,
        "readiness": profile.get("readiness") if isinstance(profile, dict) else None,
        "phase2_status": profile.get("phase2_status") if isinstance(profile, dict) else None,
        "allocation": profile.get("allocation") if isinstance(profile.get("allocation"), dict) else {},
        "execution_policy": profile.get("execution_policy") if isinstance(profile.get("execution_policy"), dict) else {},
        "source_validation_target": profile.get("source_validation_target") if isinstance(profile.get("source_validation_target"), dict) else {},
        "source_allocation_audit_summary": {
            "status": (source_allocation_audit or {}).get("status"),
            "records_scaled": (source_allocation_audit or {}).get("records_scaled"),
            "stage_factor_counts": (source_allocation_audit or {}).get("stage_factor_counts"),
            "warnings": (source_allocation_audit or {}).get("warnings"),
        },
    }


# N62C_RESTORE_SOURCE_ALIGNMENT_PREFLIGHT_V1

def _n62c_collect_source_credit_rules(config: Dict[str, Any]) -> list[Dict[str, Any]]:
    profile = get_source_alignment_profile(config)
    allocation = profile.get("allocation") if isinstance(profile.get("allocation"), dict) else {}
    roots = [profile, allocation, config]

    rules: list[Dict[str, Any]] = []
    for root in roots:
        if not isinstance(root, dict):
            continue
        for key in SOURCE_CREDIT_RULE_CONTAINER_KEYS:
            obj = root.get(key)
            if isinstance(obj, list):
                for r in obj:
                    if isinstance(r, dict) and _as_bool(r.get("enabled"), default=True):
                        rules.append(r)
            elif isinstance(obj, dict):
                for r in obj.values():
                    if isinstance(r, dict) and _as_bool(r.get("enabled"), default=True):
                        rules.append(r)
    return rules


def _n62c_collect_zero_burden_input_rules(config: Dict[str, Any]) -> list[Dict[str, Any]]:
    profile = get_source_alignment_profile(config)
    allocation = profile.get("allocation") if isinstance(profile.get("allocation"), dict) else {}
    roots = [profile, allocation, config]

    rules: list[Dict[str, Any]] = []
    for root in roots:
        if not isinstance(root, dict):
            continue
        for key in ZERO_BURDEN_RULE_CONTAINER_KEYS:
            obj = root.get(key)
            if isinstance(obj, list):
                for r in obj:
                    if isinstance(r, dict) and _as_bool(r.get("enabled"), default=True):
                        rules.append(r)
            elif isinstance(obj, dict):
                for r in obj.values():
                    if isinstance(r, dict) and _as_bool(r.get("enabled"), default=True):
                        rules.append(r)
    return rules


def _n62c_collect_external_factor_rules(config: Dict[str, Any]) -> list[Dict[str, Any]]:
    profile = get_source_alignment_profile(config)
    allocation = profile.get("allocation") if isinstance(profile.get("allocation"), dict) else {}
    roots = [profile, allocation, config]

    rules: list[Dict[str, Any]] = []
    for root in roots:
        if not isinstance(root, dict):
            continue
        for key in EXTERNAL_FACTOR_RULE_CONTAINER_KEYS:
            obj = root.get(key)
            if isinstance(obj, list):
                for r in obj:
                    if isinstance(r, dict) and _as_bool(r.get("enabled"), default=True):
                        rules.append(r)
            elif isinstance(obj, dict):
                for r in obj.values():
                    if isinstance(r, dict) and _as_bool(r.get("enabled"), default=True):
                        rules.append(r)
    return rules


def _n62c_collect_component_recipe_rules(config: Dict[str, Any]) -> list[Dict[str, Any]]:
    profile = get_source_alignment_profile(config)
    allocation = profile.get("allocation") if isinstance(profile.get("allocation"), dict) else {}
    roots = [profile, allocation, config]

    rules: list[Dict[str, Any]] = []
    for root in roots:
        if not isinstance(root, dict):
            continue
        for key in COMPONENT_RECIPE_RULE_CONTAINER_KEYS:
            obj = root.get(key)
            if isinstance(obj, list):
                for r in obj:
                    if isinstance(r, dict) and _as_bool(r.get("enabled"), default=True):
                        rules.append(r)
            elif isinstance(obj, dict):
                for r in obj.values():
                    if isinstance(r, dict) and _as_bool(r.get("enabled"), default=True):
                        rules.append(r)
    return rules


def _n62c_has_runtime_executable_credit_rules(config: Dict[str, Any]) -> bool:
    profile = get_source_alignment_profile(config)
    allocation = profile.get("allocation") if isinstance(profile.get("allocation"), dict) else {}

    rules = _n62c_collect_source_credit_rules(config)
    if not rules:
        return False

    engine = _lower(allocation.get("current_engine_support") or profile.get("current_engine_support") or "")
    readiness = _lower(profile.get("readiness") or profile.get("runtime_preset_status") or "")

    # Conservative: only treat rules as executable when YAML explicitly says the
    # N62 source-credit rule engine is expected, or when at least one rule has
    # all required execution fields.
    if "n62" in engine or "source_credit_rules" in engine or "credit_rules" in readiness:
        return True

    for r in rules:
        has_trigger = bool(r.get("trigger_record_id") or r.get("coproduct_record_id") or r.get("trigger_flow_name"))
        has_factor_or_amount = any(r.get(k) is not None for k in [
            "substitution_ratio",
            "credit_factor",
            "replacement_ratio",
            "displacement_ratio",
            "generated_amount",
            "credit_amount",
            "avoided_amount",
        ])
        has_provider_hint = bool(
            r.get("avoided_product_query")
            or r.get("avoided_product_name")
            or r.get("avoided_product_queries")
            or r.get("provider_queries")
            or r.get("search_queries")
        )
        if has_trigger and has_factor_or_amount and has_provider_hint:
            return True

    return False


def _n62c_has_runtime_executable_zero_burden_input_rules(config: Dict[str, Any]) -> bool:
    rules = _n62c_collect_zero_burden_input_rules(config)
    if not rules:
        return False
    for r in rules:
        has_trigger = bool(r.get("trigger_record_id") or r.get("trigger_flow_name") or r.get("flow_name_pattern"))
        has_method = bool(r.get("method") or r.get("source_method") or r.get("rule_id") or r.get("name"))
        if has_trigger and has_method:
            return True
    return False


def _n62c_has_runtime_executable_external_factor_rules(config: Dict[str, Any]) -> bool:
    rules = _n62c_collect_external_factor_rules(config)
    if not rules:
        return False
    for r in rules:
        has_trigger = bool(r.get("trigger_record_id") or r.get("trigger_flow_name") or r.get("flow_name_pattern"))
        factor_obj = r.get("external_factor") if isinstance(r.get("external_factor"), dict) else {}
        has_factor = any(
            source.get(k) is not None
            for source in [r, factor_obj]
            for k in [
                "factor_value",
                "value",
                "kg_co2e_per_unit",
                "kg_co2_eq_per_unit",
                "kg_co2e_per_input_unit",
                "emission_factor",
                "lcia_factor",
            ]
        )
        if has_trigger and has_factor:
            return True
    return False


def _n62c_has_runtime_executable_component_recipe_rules(config: Dict[str, Any]) -> bool:
    rules = _n62c_collect_component_recipe_rules(config)
    if not rules:
        return False
    for r in rules:
        has_trigger = bool(r.get("trigger_record_id") or r.get("trigger_flow_name") or r.get("flow_name_pattern"))
        components = r.get("components") or r.get("generated_components") or r.get("generated_exchanges")
        if isinstance(components, dict):
            components_iter = list(components.values())
        elif isinstance(components, list):
            components_iter = components
        else:
            components_iter = []
        has_component = False
        for c in components_iter:
            if not isinstance(c, dict):
                continue
            has_amount = any(
                c.get(k) is not None
                for k in [
                    "amount",
                    "generated_amount",
                    "fixed_amount",
                    "amount_per_trigger_unit",
                    "ratio",
                    "component_ratio",
                    "input_per_output",
                    "input_per_trigger_amount",
                    "amount_per_reference",
                    "amount_per_reference_amount",
                    "amount_per_recipe_reference",
                ]
            )
            has_name = bool(c.get("flow_name") or c.get("name") or c.get("provider_name"))
            if has_amount and has_name:
                has_component = True
                break
        if has_trigger and has_component:
            return True
    return False


def _n62c_iter_text_leaves(obj: Any, path: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            child = f"{path}.{k}" if path else str(k)
            out.extend(_n62c_iter_text_leaves(v, child))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(_n62c_iter_text_leaves(v, f"{path}[{i}]"))
    elif isinstance(obj, str) and obj.strip():
        out.append((path, obj.strip()))
    return out


def lint_source_alignment_executable_intent(config: Dict[str, Any]) -> Dict[str, Any]:
    """Detect source-alignment prose that looks actionable but is not executable.

    Benchmark YAMLs often contain human-readable guidance such as "exclude
    internal connectors" or "handle energy credits". That is useful context,
    but the runtime can only execute structured rule containers. This lint makes
    that gap explicit without case-specific logic.
    """
    profile = get_source_alignment_profile(config)
    credit_rules = _n62c_collect_source_credit_rules(config)
    zero_burden_rules = _n62c_collect_zero_burden_input_rules(config)
    external_factor_rules = _n62c_collect_external_factor_rules(config)
    component_recipe_rules = _n62c_collect_component_recipe_rules(config)
    has_rules = bool(credit_rules or zero_burden_rules or external_factor_rules or component_recipe_rules)

    actionable_keywords = {
        "credit": ["credit", "avoided", "displacement", "system expansion", "export"],
        "internal_connector": ["internal connector", "internal connectors", "do not also map", "foreground connector"],
        "recovery_or_recycling": ["recovery", "recovered", "recycling", "recycled"],
        "waste_rule": ["waste-to-energy", "waste to energy", "landfill", "incineration"],
    }

    findings: list[Dict[str, Any]] = []
    for path, text in _n62c_iter_text_leaves(profile):
        low = _lower(text)
        hits = [
            family
            for family, terms in actionable_keywords.items()
            if any(term in low for term in terms)
        ]
        if not hits:
            continue
        # Structured containers are handled separately; prose in these fields is
        # not itself an execution rule.
        if any(key in path for key in SOURCE_CREDIT_RULE_CONTAINER_KEYS + ZERO_BURDEN_RULE_CONTAINER_KEYS + EXTERNAL_FACTOR_RULE_CONTAINER_KEYS + COMPONENT_RECIPE_RULE_CONTAINER_KEYS):
            continue
        findings.append({
            "path": path,
            "intent_families": hits,
            "text_excerpt": text[:240],
            "executable_rule_present": has_rules,
            "severity": "warning" if has_rules else "action_required",
            "message": (
                "This source-alignment field contains actionable prose. "
                "Runtime will not execute it unless it is encoded as a structured source credit rule "
                "or captured by the central semantic taxonomy."
            ),
        })

    severity_counts: Dict[str, int] = {}
    for f in findings:
        sev = str(f.get("severity") or "unknown")
        severity_counts[sev] = severity_counts.get(sev, 0) + 1

    return {
        "schema_version": "source_alignment_executable_intent_lint_v1",
        "profile_present": bool(profile),
        "executable_credit_rule_count": len(credit_rules),
        "executable_zero_burden_input_rule_count": len(zero_burden_rules),
        "executable_external_factor_rule_count": len(external_factor_rules),
        "executable_component_recipe_rule_count": len(component_recipe_rules),
        "finding_count": len(findings),
        "severity_counts": severity_counts,
        "findings": findings,
    }


def preflight_source_alignment_config(
    *,
    case_id: Optional[str] = None,
    config_path: Optional[str | Path] = None,
    project_root: Path | str = ".",
    mode: str = "strict",
    output_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Fast source-alignment gate before long mapping/BW2 execution.

    This preflight does not execute credit rules. It checks whether the YAML
    either already declares a pass-through state, or declares executable N62
    source-credit rules that will be expanded later by
    apply_source_alignment_credit_rules.py.

    mode:
      strict    -> block source-unfaithful benchmark runs
      screening -> warn but allow engineering/smoke-test runs
      ignore    -> bypass source-alignment blocking for debugging only
    """
    mode_norm = _lower(mode or "strict")
    if mode_norm not in {"strict", "screening", "ignore"}:
        mode_norm = "strict"

    resolved_case_id, resolved_config_path, cfg = resolve_source_alignment_config(
        case_id=case_id,
        config_path=config_path,
        project_root=project_root,
    )

    if mode_norm == "ignore":
        audit = build_source_alignment_audit(
            case_id=resolved_case_id,
            config_path=resolved_config_path,
            config=cfg,
            source_allocation_audit={"status": "ignored_by_preflight_mode"},
            strict=False,
        )
        report = {
            "schema_version": "source_alignment_preflight_v1_n62c",
            "case_id": resolved_case_id,
            "config_path": str(resolved_config_path) if resolved_config_path else None,
            "mode": mode_norm,
            "status": "ignored",
            "exit_code": 0,
            "source_faithfulness_status": "ignored_by_preflight_mode",
            "strict_failure": False,
            "audit": audit,
            "message": "Source-alignment preflight was ignored. Results must not be used for source-faithful benchmark comparison.",
        }
    else:
        strict = mode_norm == "strict"
        has_credit_rules = _n62c_has_runtime_executable_credit_rules(cfg)
        has_zero_burden_rules = _n62c_has_runtime_executable_zero_burden_input_rules(cfg)
        has_external_factor_rules = _n62c_has_runtime_executable_external_factor_rules(cfg)
        has_component_recipe_rules = _n62c_has_runtime_executable_component_recipe_rules(cfg)

        audit = build_source_alignment_audit(
            case_id=resolved_case_id,
            config_path=resolved_config_path,
            config=cfg,
            source_allocation_audit={"status": "preflight_not_executed"},
            strict=strict,
        )

        underlying_strict_failure = bool(audit.get("strict_failure"))
        decision = audit.get("decision") if isinstance(audit.get("decision"), dict) else {}
        allocation = audit.get("allocation") if isinstance(audit.get("allocation"), dict) else {}

        if underlying_strict_failure and has_credit_rules:
            status = "pass_runtime_credit_rules_declared"
            exit_code = 0
            strict_failure = False
            source_faithfulness_status = "pass_pending_runtime_credit_rule_generation"
            message = (
                "Source-alignment strict preflight passed because executable N62 source-credit rules "
                "are declared in YAML. Runtime must generate and map the credit exchanges before BW2."
            )
        elif underlying_strict_failure and strict:
            status = "blocked_source_alignment_contract"
            exit_code = 2
            strict_failure = True
            source_faithfulness_status = audit.get("source_faithfulness_status")
            message = (
                "Source-alignment strict preflight blocked this case before runtime. "
                "The YAML declares source-required allocation/credit handling that is not executable "
                "unless the inventory is declared preallocated or executable source-credit rules are configured."
            )
        elif underlying_strict_failure and mode_norm == "screening":
            status = "warning_source_alignment_nonfaithful_screening"
            exit_code = 0
            strict_failure = False
            source_faithfulness_status = audit.get("source_faithfulness_status")
            message = (
                "Source-alignment would fail in strict benchmark mode, but screening mode allows the run. "
                "Do not compare this result to the source paper as source-faithful LCIA."
            )
        else:
            status = "pass"
            exit_code = 0
            strict_failure = False
            source_faithfulness_status = audit.get("source_faithfulness_status")
            message = "Source-alignment preflight passed."

        report = {
            "schema_version": "source_alignment_preflight_v1_n62c",
            "case_id": resolved_case_id,
            "config_path": str(resolved_config_path) if resolved_config_path else None,
            "mode": mode_norm,
            "status": status,
            "exit_code": exit_code,
            "source_faithfulness_status": source_faithfulness_status,
            "strict_failure": strict_failure,
            "underlying_strict_failure_without_runtime_credit_rules": underlying_strict_failure,
            "runtime_executable_credit_rules_declared": has_credit_rules,
            "runtime_executable_zero_burden_input_rules_declared": has_zero_burden_rules,
            "runtime_executable_external_factor_rules_declared": has_external_factor_rules,
            "runtime_executable_component_recipe_rules_declared": has_component_recipe_rules,
            "declared_credit_rule_count": len(_n62c_collect_source_credit_rules(cfg)),
            "declared_zero_burden_input_rule_count": len(_n62c_collect_zero_burden_input_rules(cfg)),
            "declared_external_factor_rule_count": len(_n62c_collect_external_factor_rules(cfg)),
            "declared_component_recipe_rule_count": len(_n62c_collect_component_recipe_rules(cfg)),
            "decision_reason": decision.get("reason"),
            "allocation_required": allocation.get("required"),
            "source_method": allocation.get("source_method") or allocation.get("method"),
            "runtime_coproduct_method": allocation.get("runtime_coproduct_method"),
            "inventory_allocation_state": allocation.get("inventory_allocation_state"),
            "current_engine_support": allocation.get("current_engine_support"),
            "fail_fast_expected_if_run_without_engine_support": allocation.get("fail_fast_expected_if_run_without_engine_support"),
            "audit": audit,
            "message": message,
            "required_runtime_followup": [
                "apply_source_alignment_credit_rules.py must apply structured source credit, zero-burden, and external-factor rules before retrieval.",
                "generated credit exchanges must be mapped and accepted before BW2 bundle construction.",
                "zero-burden, external-factor, and component-recipe trigger records must be excluded from ordinary provider mapping or marked as source-aligned calculation records.",
                "component-recipe generated exchanges must be mapped and accepted before BW2 bundle construction.",
                "build_bw2_ready_bundle.py must receive source_alignment_credit_rule_audit in bundle metadata.",
            ],
        }

    report["executable_intent_lint"] = lint_source_alignment_executable_intent(cfg)

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return report

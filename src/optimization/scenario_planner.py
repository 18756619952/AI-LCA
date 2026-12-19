from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from .flow_semantics import is_fuel_inventory_exchange, is_transport_service_exchange, record_unit
from .io import write_json
from .llm_client import call_chat_with_wall_timeout, call_llm_json
from src.llm.openai_compatible_client import call_openai_compatible_chat
from src.runtime_settings import FORMAL_DETERMINISTIC_AS_SCAFFOLD
from .schema import OptimizationScenario

_PLANNER_TRACE_ENV = "OPTIMIZATION_PLANNER_TRACE_PATH"


def _planner_trace_path() -> Path | None:
    raw = os.environ.get(_PLANNER_TRACE_ENV)
    if not raw:
        return None
    try:
        return Path(raw)
    except Exception:
        return None


def _append_planner_trace(event: dict[str, Any]) -> None:
    path = _planner_trace_path()
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **event,
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    except Exception:
        return


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _live_json_search_enabled(stage_env: str | None = None) -> bool:
    if stage_env and os.environ.get(stage_env) is not None:
        return _env_bool(stage_env, False)
    return _env_bool("OPTIMIZATION_LIVE_JSON_ENABLE_SEARCH", False)


def _search_counts(data: dict[str, Any]) -> dict[str, Any]:
    info = data.get("_search_info") or data.get("search_info") or {}
    if not isinstance(info, dict):
        info = {}
    return {
        "source_mode": data.get("_source_mode") or data.get("source_mode") or info.get("source_mode") or "",
        "search_result_count": len(info.get("search_results") or []),
        "server_tool_use_count": len(info.get("server_tool_uses") or []),
    }


def _compact_search_info(info: Any, *, limit: int = 12) -> dict[str, Any]:
    if not isinstance(info, dict):
        return {}
    results = info.get("search_results") if isinstance(info.get("search_results"), list) else []
    compact_results = []
    for row in results[:limit]:
        if not isinstance(row, dict):
            continue
        compact_results.append({
            "title": row.get("title") or "",
            "url": row.get("url") or "",
            "source": row.get("source") or "",
            "published_time": row.get("published_time") or "",
        })
    return {
        "source_mode": info.get("source_mode") or "",
        "search_result_count": len(results),
        "search_results": compact_results,
    }


def _compact_llm_search_context(value: Any, *, limit: int = 8) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    info = value.get("search_info") if isinstance(value.get("search_info"), dict) else {}
    results = info.get("search_results") if isinstance(info.get("search_results"), list) else []
    compact_results = []
    for row in results[:limit]:
        if not isinstance(row, dict):
            continue
        compact_results.append({
            "title": row.get("title") or "",
            "url": row.get("url") or "",
            "source": row.get("source") or "",
        })
    return {
        "status": value.get("status") or "",
        "source_mode": value.get("source_mode") or info.get("source_mode") or "",
        "content": str(value.get("content") or "")[: int(os.environ.get("OPTIMIZATION_SCHEMA_SYNTHESIS_EVIDENCE_CHARS", "4000"))],
        "search_results": compact_results,
    }


def _compact_llm_retry_payload(payload: dict[str, Any], *, list_limit: int | None = None) -> dict[str, Any]:
    limit = list_limit or int(os.environ.get("OPTIMIZATION_LLM_RETRY_LIST_LIMIT", "8"))

    def _first_list(name: str) -> list[Any]:
        value = payload.get(name)
        if isinstance(value, list):
            return value[:limit]
        return []

    compact = {
        "task": payload.get("task"),
        "case": payload.get("case"),
        "hotspots": _first_list("hotspots"),
        "foreground_records": _first_list("foreground_records"),
        "opportunity_space": _first_list("opportunity_space"),
        "missing_opportunity_reviews": _first_list("missing_opportunity_reviews"),
        "reviews_to_parameterize": _first_list("reviews_to_parameterize"),
        "strategy_parameterization_targets": _first_list("strategy_parameterization_targets"),
        "parameter_requirements_for_reviews": _first_list("parameter_requirements_for_reviews"),
        "database_presearch_context": _first_list("database_presearch_context"),
        "existing_scenarios": _first_list("existing_scenarios"),
        "required_output_schema": payload.get("required_output_schema"),
        "search_context": _compact_llm_search_context(payload.get("search_context")),
    }
    return {key: value for key, value in compact.items() if value not in (None, [], {}, "")}


def _planner_request_text(payload: dict[str, Any]) -> str:
    try:
        return json.dumps(payload, ensure_ascii=False)
    except Exception:
        return str(payload)


def _call_llm_json_traced(
    *,
    label: str,
    system_prompt: str,
    payload: dict[str, Any],
    model: str | None,
    enable_search: bool,
    require_web_sources: bool,
    timeout: int,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    user_prompt = json.dumps(payload, ensure_ascii=False)
    started = time.time()
    retry_attempts = int(os.environ.get("OPTIMIZATION_LLM_JSON_RETRY_ATTEMPTS", "1"))
    _append_planner_trace(
        {
            "event": "llm_call_start",
            "label": label,
            "model": model,
            "enable_search": bool(enable_search),
            "require_web_sources": bool(require_web_sources),
            "timeout_seconds": timeout,
            "max_tokens": max_tokens,
            "request_chars": len(user_prompt),
        }
    )
    attempt = 0
    while True:
        try:
            data = call_llm_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=model,
                enable_search=enable_search,
                require_web_sources=require_web_sources,
                timeout=timeout,
                max_tokens=max_tokens,
            )
            break
        except Exception as exc:
            transient = _is_transient_llm_transport_error(exc)
            if attempt < retry_attempts and transient:
                attempt += 1
                _append_planner_trace(
                    {
                        "event": "llm_call_retry",
                        "label": label,
                        "attempt": attempt,
                        "elapsed_seconds": round(time.time() - started, 3),
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:500],
                    }
                )
                continue
            _append_planner_trace(
                {
                    "event": "llm_call_error",
                    "label": label,
                    "elapsed_seconds": round(time.time() - started, 3),
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:500],
                }
            )
            raise
    _append_planner_trace(
        {
            "event": "llm_call_ok",
            "label": label,
            "elapsed_seconds": round(time.time() - started, 3),
            "attempts": attempt + 1,
            "response_keys": sorted(str(k) for k in data.keys())[:40] if isinstance(data, dict) else [],
            "scenario_row_count": len(_scenario_rows_from_llm_data(data)) if isinstance(data, dict) else 0,
            "opportunity_review_count": len(_opportunity_reviews_from_llm_data(data)) if isinstance(data, dict) else 0,
            **(_search_counts(data) if isinstance(data, dict) else {}),
        }
    )
    return data


def _is_transient_llm_transport_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(
        marker in text
        for marker in [
            "httperror 502",
            "httperror 503",
            "httperror 504",
            "httperror 524",
            "bad_response_status_code",
            "remotedisconnected",
            "remote end closed connection",
            "connection reset",
            "connection aborted",
            "temporarily unavailable",
            "timed out",
            "timeout",
            "ssl",
        ]
    )


def _llm_evidence_context(
    *,
    label: str,
    task: str,
    payload: dict[str, Any],
    model: str | None,
    timeout_env: str = "OPTIMIZATION_EVIDENCE_CONTEXT_TIMEOUT",
    timeout_default: str = "120",
    max_tokens_env: str = "OPTIMIZATION_EVIDENCE_CONTEXT_MAX_TOKENS",
    max_tokens_default: str = "1000",
    max_uses_env: str = "OPTIMIZATION_EVIDENCE_CONTEXT_MAX_USES",
    max_uses_default: str = "2",
) -> dict[str, Any]:
    if _env_bool("OPTIMIZATION_DISABLE_LLM_EVIDENCE_CONTEXT", False):
        _append_planner_trace({"event": "llm_evidence_context_disabled", "label": label})
        return {"status": "disabled", "content": "", "search_info": {}, "source_mode": "", "usage": {}}

    evidence_payload = {
        "task": task,
        "case": payload.get("case"),
        "hotspots": payload.get("hotspots"),
        "opportunity_space": payload.get("opportunity_space"),
        "missing_opportunity_reviews": payload.get("missing_opportunity_reviews"),
        "reviews_to_parameterize": payload.get("reviews_to_parameterize"),
        "strategy_parameterization_targets": payload.get("strategy_parameterization_targets"),
        "parameter_requirements_for_reviews": payload.get("parameter_requirements_for_reviews"),
        "database_presearch_context": payload.get("database_presearch_context"),
        "required_output": (
            "Concise evidence notes only. Do not return final scenario JSON. "
            "Include source claims/URLs/DOIs/report names, numeric parameter ranges when found, "
            "and explicit data gaps when not found."
        ),
    }
    request_text = json.dumps(evidence_payload, ensure_ascii=False)
    timeout_seconds = int(os.environ.get(timeout_env, os.environ.get("LLM_TIMEOUT_SECONDS", timeout_default)))
    max_tokens = int(os.environ.get(max_tokens_env, max_tokens_default))
    max_uses = int(os.environ.get(max_uses_env, max_uses_default))
    started = time.time()
    _append_planner_trace(
        {
            "event": "llm_call_start",
            "label": label,
            "model": model,
            "enable_search": True,
            "require_web_sources": True,
            "timeout_seconds": timeout_seconds,
            "max_tokens": max_tokens,
            "search_max_uses": max_uses,
            "request_chars": len(request_text),
        }
    )
    try:
        raw = call_openai_compatible_chat(
            messages=[
                {"role": "system", "content": "You are an LCA evidence search assistant. Return concise evidence notes with source claims."},
                {"role": "user", "content": request_text},
            ],
            model=model,
            enable_search=True,
            require_web_sources=True,
            return_search_info=True,
            timeout=timeout_seconds,
            max_tokens=max_tokens,
            search_options={"max_uses": max_uses},
        )
    except Exception as exc:
        _append_planner_trace(
            {
                "event": "llm_call_error",
                "label": label,
                "elapsed_seconds": round(time.time() - started, 3),
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
            }
        )
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}", "content": "", "search_info": {}, "source_mode": "", "usage": {}}

    if isinstance(raw, dict):
        info = raw.get("search_info") or {}
        content = str(raw.get("content") or "")
        _append_planner_trace(
            {
                "event": "llm_call_ok",
                "label": label,
                "elapsed_seconds": round(time.time() - started, 3),
                "source_mode": raw.get("source_mode") or info.get("source_mode") or "",
                "search_result_count": len(info.get("search_results") or []),
                "server_tool_use_count": len(info.get("server_tool_uses") or []),
                "content_chars": len(content),
                "usage": raw.get("usage") or {},
            }
        )
        return {
            "status": "ok",
            "content": content[: int(os.environ.get("OPTIMIZATION_EVIDENCE_CONTEXT_CONTENT_CHARS", "6000"))],
            "search_info": _compact_search_info(info),
            "source_mode": raw.get("source_mode") or info.get("source_mode") or "",
            "usage": raw.get("usage") or {},
        }

    content = str(raw or "")
    _append_planner_trace(
        {
            "event": "llm_call_ok",
            "label": label,
            "elapsed_seconds": round(time.time() - started, 3),
            "source_mode": "",
            "search_result_count": 0,
            "server_tool_use_count": 0,
            "content_chars": len(content),
        }
    )
    return {"status": "ok", "content": content[: int(os.environ.get("OPTIMIZATION_EVIDENCE_CONTEXT_CONTENT_CHARS", "6000"))], "search_info": {}, "source_mode": "", "usage": {}}


def build_scenarios(
    *,
    case_model: dict[str, Any],
    output_dir,
    model: str | None = None,
    use_llm: bool = True,
    project: str | None = None,
    database: str | None = None,
) -> dict[str, Any]:
    trace_path = Path(output_dir) / "02_scenarios" / "planner_llm_trace.jsonl"
    os.environ[_PLANNER_TRACE_ENV] = str(trace_path)
    _append_planner_trace(
        {
            "event": "scenario_design_start",
            "case_id": case_model.get("case_id"),
            "model": model,
            "use_llm": bool(use_llm),
        }
    )
    opportunity_space = _build_opportunity_space(case_model)
    deterministic = _deterministic_scenarios(case_model)
    scaffold_default = "1" if FORMAL_DETERMINISTIC_AS_SCAFFOLD else "0"
    llm_planner_enabled = use_llm and os.environ.get("OPTIMIZATION_DISABLE_LLM_SCENARIO_PLANNER", "0") != "1"
    deterministic_as_scaffold = os.environ.get("OPTIMIZATION_DETERMINISTIC_AS_SCAFFOLD", scaffold_default).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if not llm_planner_enabled:
        deterministic_as_scaffold = False
    deterministic_output = [] if deterministic_as_scaffold else deterministic
    deterministic_direct_output_count = len(deterministic_output)
    llm_scenarios: list[OptimizationScenario] = []
    llm_audit: dict[str, Any] = {"requested": bool(use_llm), "status": "not_requested", "scenario_count": 0}
    opportunity_reviews: list[dict[str, Any]] = []
    if llm_planner_enabled:
        llm_scenarios, llm_audit, opportunity_reviews = _llm_scenarios(
            case_model,
            opportunity_space=opportunity_space,
            model=model,
            deterministic_scaffold=deterministic if deterministic_as_scaffold else [],
        )
        scaffold_recovery = _deterministic_scaffold_recovery(
            deterministic=deterministic,
            enabled=deterministic_as_scaffold,
            opportunity_reviews=opportunity_reviews,
            llm_scenarios=llm_scenarios,
        )
        if scaffold_recovery:
            deterministic_output.extend(scaffold_recovery)
            llm_audit["deterministic_scaffold_recovery"] = {
                "requested": True,
                "scenario_count": len(scaffold_recovery),
                "scenario_ids": [s.scenario_id for s in scaffold_recovery],
                "reason": "llm_planner_returned_no_structured_opportunity_reviews",
                "policy": (
                    "Deterministic candidates are normally scaffold-only, but they are restored when the "
                    "LLM planner does not return structured opportunity reviews. This prevents a malformed "
                    "or generic planner response from silently deleting generic coverage."
                ),
            }
        product_family_recovery = _deterministic_product_family_coverage_recovery(
            deterministic=deterministic,
            enabled=deterministic_as_scaffold,
            llm_scenarios=llm_scenarios,
        )
        if product_family_recovery:
            deterministic_output.extend(product_family_recovery)
            llm_audit["deterministic_product_family_scaffold_recovery"] = {
                "requested": True,
                "scenario_count": len(product_family_recovery),
                "scenario_ids": [s.scenario_id for s in product_family_recovery],
                "reason": "llm_planner_did_not_cover_required_product_family_mechanism_and_mode",
                "policy": (
                    "Product-family scaffolds are restored when live LLM planning misses a major "
                    "cement, polymer, or metal mechanism or only covers it with a narrower calculation mode."
                ),
            }
        materialized, materialization_audit = _materialize_reviewed_opportunities(
            case_model,
            opportunity_space=opportunity_space,
            opportunity_reviews=opportunity_reviews,
            existing_scenarios=deterministic_output + llm_scenarios,
            model=model,
            project=project,
            database=database,
        )
        if materialization_audit.get("requested"):
            llm_audit["opportunity_materialization"] = materialization_audit
            llm_scenarios.extend(materialized)
    scenarios = _dedupe_scenarios(deterministic_output + llm_scenarios)
    scenarios, parameterization_audit = _parameterize_incomplete_strategies(
        case_model=case_model,
        opportunity_space=opportunity_space,
        scenarios=scenarios,
        model=model if use_llm else None,
        llm_enabled=use_llm,
        project=project,
        database=database,
    )
    if parameterization_audit.get("requested"):
        llm_audit["strategy_level_parameterization"] = parameterization_audit
    scenarios, coverage_audit = _ensure_reviewed_opportunities_have_scenarios(
        case_model=case_model,
        opportunity_space=opportunity_space,
        opportunity_reviews=opportunity_reviews,
        scenarios=scenarios,
    )
    if coverage_audit.get("created_placeholder_count"):
        llm_audit["opportunity_scenario_coverage"] = coverage_audit
        scenarios, coverage_parameterization_audit = _parameterize_incomplete_strategies(
            case_model=case_model,
            opportunity_space=opportunity_space,
            scenarios=scenarios,
            model=model if use_llm else None,
            llm_enabled=use_llm,
            project=project,
            database=database,
        )
        if coverage_parameterization_audit.get("requested"):
            llm_audit["coverage_strategy_level_parameterization"] = coverage_parameterization_audit
    if not opportunity_reviews:
        opportunity_reviews = _infer_opportunity_reviews(opportunity_space, scenarios)
    else:
        opportunity_reviews = _normalize_opportunity_reviews_against_scenarios(
            opportunity_reviews,
            scenarios,
            opportunity_space,
        )
    doc = {
        "schema_version": "baseline_driven_optimization_scenarios_v1",
        "case_id": case_model.get("case_id"),
        "planner_policy": (
            "general_opportunity_space_llm_selects_or_adds_scenarios_no_row_level_provider_default"
            if not deterministic_as_scaffold
            else "general_opportunity_space_plus_deterministic_scaffold_llm_selects_or_rejects_no_direct_scaffold_output"
        ),
        "deterministic_scaffold_mode": {
            "enabled": deterministic_as_scaffold,
            "scaffold_count": len(deterministic),
            "direct_output_count": deterministic_direct_output_count,
            "recovered_output_count": max(0, len(deterministic_output) - deterministic_direct_output_count),
        },
        "opportunity_space": opportunity_space,
        "opportunity_reviews": opportunity_reviews,
        "llm_planner_audit": llm_audit,
        "scenario_count": len(scenarios),
        "scenarios": [s.to_dict() for s in scenarios],
    }
    write_json(output_dir / "02_scenarios" / "optimization_scenarios.json", doc)
    write_json(output_dir / "02_scenarios" / "llm_planner_audit.json", llm_audit)
    return doc


def _deterministic_scaffold_recovery(
    *,
    deterministic: list[OptimizationScenario],
    enabled: bool,
    opportunity_reviews: list[dict[str, Any]],
    llm_scenarios: list[OptimizationScenario],
) -> list[OptimizationScenario]:
    if not enabled or not deterministic:
        return []
    if opportunity_reviews:
        return []
    recovered: list[OptimizationScenario] = []
    for scenario in deterministic:
        data = scenario.to_dict()
        data["generated_by"] = "deterministic_scaffold_recovery"
        recovered.append(OptimizationScenario(**data))
    return recovered


def _deterministic_product_family_coverage_recovery(
    *,
    deterministic: list[OptimizationScenario],
    enabled: bool,
    llm_scenarios: list[OptimizationScenario],
) -> list[OptimizationScenario]:
    if not enabled or not deterministic:
        return []
    covered: dict[str, set[str]] = {}
    for scenario in llm_scenarios:
        key = _product_family_scaffold_key(scenario)
        if not key:
            continue
        covered.setdefault(key, set()).add(str(scenario.calculation_mode or ""))

    recovered: list[OptimizationScenario] = []
    for scenario in deterministic:
        if scenario.generated_by != "deterministic_product_family_scaffold":
            continue
        key = _product_family_scaffold_key(scenario)
        if not key:
            continue
        modes = covered.get(key, set())
        # A row-level ratio replacement is not enough to cover a product/route
        # external-factor scaffold because it can miss route-wide reductions.
        if scenario.calculation_mode in modes:
            continue
        data = scenario.to_dict()
        data["generated_by"] = "deterministic_product_family_scaffold_recovery"
        recovered.append(OptimizationScenario(**data))
    return recovered


def _deterministic_scenarios(case_model: dict[str, Any]) -> list[OptimizationScenario]:
    records = case_model.get("records") or []
    product_text = " ".join(str(case_model.get(k) or "") for k in ["product_name", "functional_unit"]).lower()
    scenarios: list[OptimizationScenario] = []
    for record in records:
        is_hotspot = _is_hotspot(case_model, record)
        rid = str(record.get("record_id") or "")
        flow = str(record.get("flow_name") or "")
        text = _record_text(record, flow)
        impact_share = float(record.get("impact_share") or 0)
        if impact_share <= 0:
            continue

        if is_hotspot and "electricity" in text:
            scenarios.append(_scenario(
                f"{rid}_low_carbon_electricity",
                f"Low-carbon electricity for {flow}",
                "Replace the baseline electricity supply with renewable or otherwise low-carbon electricity.",
                "energy",
                [rid],
                "non-geography low-carbon provider replacement",
                "database_replacement",
                "database_exact",
                "strict",
                "low",
                [],
                ["renewable electricity", "market for electricity, renewable energy products", "wind electricity", "photovoltaic electricity", "hydro electricity"],
                target_scope="energy_system",
                target_material=flow,
                opportunity_family_id="energy:electricity",
            ))

        if is_hotspot and _is_heat_or_steam_record(record):
            scenarios.append(_scenario(
                f"{rid}_low_carbon_heat_or_steam",
                f"Low-carbon heat or steam for {flow}",
                "Replace the baseline heat or steam service with a lower-carbon functionally equivalent heat or steam provider when available.",
                "energy",
                [rid],
                "same service low-carbon heat or steam provider replacement",
                "database_replacement",
                "database_exact",
                "scenario",
                "medium",
                [],
                [
                    "market for heat, district or industrial, other than natural gas",
                    "market for heat, from steam, in chemical industry",
                    "market for steam, in chemical industry",
                    "heat, district or industrial, other than natural gas",
                    "steam, in chemical industry",
                ],
                target_scope="energy_system",
                target_material=flow,
                opportunity_family_id="energy:heat_steam",
                selection_rationale="Generic deterministic candidate for heat or steam utility hotspots; final acceptance depends on database mapping and methodology audit.",
            ))

        if is_hotspot and is_transport_service_exchange(text, record_unit(record)):
            scenarios.append(_scenario(
                f"{rid}_transport_decarbonization_data_gap",
                f"Transport decarbonization for {flow}",
                "Evaluate a lower-carbon freight service such as rail shift, electric road freight, or low-carbon marine fuel while preserving transport work.",
                "transport",
                [rid],
                "transport service decarbonization with source-supported mode or fuel intensity change",
                "not_computable",
                "assumption_only",
                "exploratory",
                "high",
                [],
                ["rail freight transport", "electric freight transport", "low-carbon freight transport"],
                target_scope="transport_service",
                target_material=flow,
                opportunity_family_id="transport:freight_decarbonization",
                source_requirements=[
                    "replacement_ratio or mode_shift_share for the baseline transport service",
                    "source-supported substitute intensity ratio or relative impact reduction",
                    "functional equivalence for the freight service and distance",
                ],
                not_computable_reason="Missing source-supported transport replacement share and substitute intensity ratio.",
            ))

        if is_hotspot and is_fuel_inventory_exchange(text, record_unit(record)):
            scenarios.append(_scenario(
                f"{rid}_fuel_switch_data_gap",
                f"Fuel switch for {flow}",
                "Evaluate a lower-carbon fuel or energy carrier substitution while preserving delivered energy service.",
                "energy",
                [rid],
                "fuel or energy carrier switch with source-supported replacement share and intensity change",
                "not_computable",
                "assumption_only",
                "exploratory",
                "high",
                [],
                _fuel_switch_search_terms(record),
                target_scope="energy_system",
                target_material=flow,
                opportunity_family_id="energy:fuel_switch",
                source_requirements=[
                    "fuel_replacement_share or energy_replacement_share",
                    "source-supported substitute intensity ratio or relative impact reduction",
                    "energy equivalence basis for the baseline fuel service",
                ],
                not_computable_reason="Missing source-supported fuel replacement share and substitute intensity ratio.",
            ))

        if _has_direct_naoh_route_candidate(record):
            scenarios.append(_scenario(
                f"{rid}_naoh_membrane_cell_route",
                "Membrane-cell sodium hydroxide route",
                "Use membrane-cell chlor-alkali sodium hydroxide instead of generic or higher-impact chlor-alkali routes.",
                "material",
                [rid],
                "same chemical, different production route",
                "database_replacement",
                "database_exact",
                "strict",
                "low",
                [],
                ["chlor-alkali electrolysis, membrane cell", "sodium hydroxide, without water, in 50% solution state"],
                target_scope="production_route",
                target_material="sodium hydroxide",
                opportunity_family_id="production_route:sodium_hydroxide",
            ))

        if is_hotspot and _material_recycling_terms(record):
            material_terms = _material_recycling_terms(record)
            scenarios.append(_scenario(
                f"{rid}_recycled_or_secondary_material",
                f"Recycled or secondary material route for {flow}",
                "Evaluate a recycled, secondary, or lower-burden material route for this foreground material hotspot while preserving functional equivalence.",
                "circularity",
                [rid],
                "material route substitution using database candidates when a functionally compatible recycled or secondary provider exists",
                "database_replacement",
                "database_exact",
                "scenario",
                "medium",
                [],
                material_terms,
                target_scope="production_route",
                target_product=str(case_model.get("product_name") or ""),
                target_material=flow,
                opportunity_family_id=f"production_route:{_generic_material_family(record)}",
                selection_rationale="Generic deterministic candidate for material hotspots; final acceptance depends on database mapping, functional equivalence, and methodology audit.",
                hotspot_basis=_record_hotspot_basis(record),
                technical_feasibility_rationale="Many material hotspots have same-material recycled, secondary, or lower-burden production-route datasets that can be evaluated without inventing external reduction percentages.",
                methodology_claims={
                    "functional_unit_consistency": "qualified",
                    "system_boundary_consistency": "qualified",
                    "allocation_consistency": "qualified",
                    "functional_equivalence": "qualified",
                },
                expected_boundary_change="foreground_substitution",
                allocation_assumption="ecoinvent cut-off allocation unless a selected candidate states otherwise",
                functional_equivalence_claim="The substitute must provide the same material function or a directly compatible precursor service.",
            ))

        if is_hotspot and _foreground_efficiency_candidate(record):
            scenarios.append(_scenario(
                f"{rid}_foreground_input_efficiency_data_gap",
                f"Foreground input efficiency for {flow}",
                "Evaluate a source-supported reduction in this foreground exchange amount per functional unit.",
                "process",
                [rid],
                "foreground input amount reduction through process efficiency, yield, dosage, or demand reduction",
                "not_computable",
                "assumption_only",
                "exploratory",
                "medium",
                [],
                _foreground_efficiency_search_terms(record, case_model),
                target_scope="foreground_exchange",
                target_product=str(case_model.get("product_name") or ""),
                target_material=flow,
                opportunity_family_id="process:efficiency_or_yield",
                selection_rationale="Generic deterministic data-gap candidate for ordinary foreground exchange hotspots; it requires a source-backed reduction parameter before calculation.",
                hotspot_basis=_record_hotspot_basis(record),
                technical_feasibility_rationale="A lower foreground input intensity can be meaningful only when the functional unit is preserved and the reduction applies to the recorded exchange.",
                source_requirements=[
                    "source-supported reduction percent for this foreground exchange",
                    "functional-unit preservation rationale",
                    "evidence that the change is foreground input intensity rather than an unobservable upstream provider change",
                ],
                not_computable_reason="Missing source-supported foreground input reduction parameter.",
            ))

    scenarios.extend(_product_family_deterministic_scenarios(case_model, records, product_text))
    return scenarios


def _llm_scenarios(
    case_model: dict[str, Any],
    *,
    opportunity_space: list[dict[str, Any]],
    model: str | None,
    deterministic_scaffold: list[OptimizationScenario] | None = None,
) -> tuple[list[OptimizationScenario], dict[str, Any], list[dict[str, Any]]]:
    scaffold_rows = [
        {
            "scenario_id": s.scenario_id,
            "name": s.name,
            "description": s.description,
            "affected_record_ids": s.affected_record_ids,
            "target_scope": s.target_scope,
            "target_material": s.target_material,
            "opportunity_family_id": s.opportunity_family_id or s.scenario_family_id,
            "calculation_mode": s.calculation_mode,
            "mechanism": s.mechanism,
            "database_search_terms": s.database_search_terms,
            "selection_rationale": s.selection_rationale,
            "not_computable_reason": s.not_computable_reason,
        }
        for s in (deterministic_scaffold or [])
    ]
    payload = {
        "task": (
            "Generate LCA optimization scenarios like a technical paper or consulting report. "
            "Do not generate pure same-product geography/provider swaps. "
            "Do not limit optimization to row-level provider substitution. First review the general opportunity_space, "
            "then select, reject, merge, or add scenarios. You may add technically justified scenarios beyond the provided opportunity families. "
            "Every selected, merged, or added_by_llm opportunity review must be implemented by at least one scenario object returned in scenarios; "
            "if you cannot provide the scenario object, mark the opportunity as data_gap rather than selected. "
            "Use target_scope to distinguish foreground_exchange, intermediate_material, product_composition, production_route, "
            "energy_system, transport_service, external_literature_factor, and system-level interventions. "
            "For dominant material/provider hotspots, explicitly consider upstream supplier or background-process decarbonization, "
            "including electricity-mix changes, fuel/heat switching, reductant/electrode changes, process route changes, and supplier-specific external factors. "
            "These provider-upstream scenarios can bind to the foreground provider row while documenting that the mechanism occurs inside the mapped background provider. "
            "For product-level circularity or recycled-content interventions, do not abandon the scenario just because the final product is not a foreground input row; "
            "bind the calculation to a defensible material-impact scope and state the boundary/allocation logic. "
            "For product_composition scenarios, affected_record_ids must point to product body, furnish, resin, metal, or feedstock records, "
            "not process chemicals, additives, utilities, or packaging auxiliaries unless the scenario is explicitly about additive dosage. "
            "For every scenario, explain why it is selected and provide auditable evidence/rationale. "
            "Use web/search evidence when possible and include concrete DOI, URL, report title, standard, EPD, supplier source, or other source claims. "
            "Do not invent model-default reduction percentages. For any amount_scaling, ratio_replacement, fuel_switch, "
            "transport_switch, or external_factor scenario, provide explicit parameter values in assumptions and explain their source basis. "
            "For ratio_replacement, fuel_switch, or transport_switch, replacement_ratio only states how much of the baseline flow changes; "
            "also provide a separate source-supported impact_reduction_percent, relative_impact_reduction_percent, or substitute_intensity_ratio parameter "
            "when the database may not contain a direct substitute. Without that second intensity/reduction parameter, the scenario must be treated as exploratory_data_gap. "
            "Each parameterized scenario must include conservative, central, and ambitious parameter values when evidence allows; "
            "if any bound cannot be supported, leave the scenario exploratory with an explicit data gap rather than filling a default. "
            "Evidence is not limited to literature: baseline hotspots, database process availability, engineering mechanism, "
            "mass/energy logic, industry practice, standards, reports, EPDs, supplier data, and explicit expert assumptions can all be evidence if labelled honestly. "
            "If a parameter is called literature_parameter, include a named source/citation/URL/DOI/report in evidence_packets or evidence_gaps must say source missing. "
            "If no external source is available, use assumption_only rather than literature_parameter. "
            "When deterministic_scaffold_candidates are provided, treat them as opportunities to review, not as mandatory answers. "
            "For every scaffold candidate, either implement it as a specific LLM scenario, merge it into a better scenario, reject it with a technical reason, "
            "or mark it as data_gap with the missing evidence. Do not copy generic scaffold wording as a final scenario when a more specific mechanism is available."
        ),
        "allowed_dimensions": {
            "intervention_level": ["process", "material", "energy", "transport", "circularity", "system"],
            "calculation_mode": ["amount_scaling", "database_replacement", "ratio_replacement", "fuel_switch", "transport_switch", "external_factor", "not_computable"],
            "evidence_level": ["database_exact", "database_proxy", "literature_parameter", "assumption_only"],
            "result_layer": ["strict", "scenario", "exploratory"],
            "boundary_risk": ["low", "medium", "high"],
            "target_scope": ["foreground_exchange", "intermediate_material", "product_composition", "production_route", "energy_system", "transport_service", "external_literature_factor", "system"],
            "opportunity_review_status": ["selected", "rejected", "data_gap", "merged", "added_by_llm"],
        },
        "case": {
            "product_name": case_model.get("product_name"),
            "functional_unit": case_model.get("functional_unit"),
            "system_boundary": case_model.get("system_boundary"),
        },
        "opportunity_space": opportunity_space,
        "deterministic_scaffold_policy": {
            "enabled": bool(scaffold_rows),
            "instruction": (
                "These are deterministic coverage candidates. They are not final strategies. "
                "Review each candidate for technical validity, duplicate/merge opportunities, and computability. "
                "Return final LLM scenarios only for technically meaningful selected opportunities."
            ),
        },
        "deterministic_scaffold_candidates": scaffold_rows,
        "hotspots": [
            {
                "record_id": r.get("record_id"),
                "flow_name": r.get("flow_name"),
                "flow_class": r.get("flow_class"),
                "provider_name": r.get("provider_name"),
                "reference_product": r.get("reference_product"),
                "impact_share": r.get("impact_share"),
            }
            for r in case_model.get("records", [])
            if _is_hotspot(case_model, r)
        ],
        "baseline_record_context": _record_context(case_model),
        "required_output_schema": {
            "opportunity_reviews": [
                {
                    "opportunity_family_id": "id from opportunity_space or new id for LLM-added family",
                    "status": "selected|rejected|data_gap|merged|added_by_llm",
                    "rationale": "why this opportunity was selected, rejected, merged, or left as a data gap",
                    "related_scenario_ids": ["scenario ids that implement or merge this opportunity"],
                    "evidence_or_data_needed": ["parameter/database/boundary evidence needed before headline use"]
                }
            ],
            "scenarios": [
                {
                    "scenario_id": "snake_case_id",
                    "name": "short scenario name",
                    "description": "technical scenario description",
                    "intervention_level": "process|material|energy|transport|circularity|system",
                    "target_scope": "foreground_exchange|intermediate_material|product_composition|production_route|energy_system|transport_service|external_literature_factor|system",
                    "target_product": "case product or product family when the scenario operates at product/composition level",
                    "target_material": "material, energy carrier, transport service, or process route targeted by the scenario",
                    "opportunity_family_id": "opportunity family id reviewed or added by LLM",
                    "affected_record_ids": ["row_001"],
                    "mechanism": "physical mechanism",
                    "calculation_mode": "amount_scaling|database_replacement|ratio_replacement|fuel_switch|transport_switch|external_factor|not_computable",
                    "evidence_level": "database_exact|database_proxy|literature_parameter|assumption_only",
                    "result_layer": "strict|scenario|exploratory",
                    "boundary_risk": "low|medium|high",
                    "assumptions": [
                        {
                            "name": "reduction_percent|replacement_ratio|energy_replacement_share|mode_shift_share|external_reduction_percent|relative_impact_reduction_percent|substitute_intensity_ratio",
                            "values": [10, 20, 30],
                            "parameter_value": 20,
                            "unit": "percent|fraction",
                            "parameter_set": {
                                "conservative": 10,
                                "central": 20,
                                "ambitious": 30
                            },
                            "source_basis": "named source, industry practice, supplier data, literature/report, or expert assumption",
                            "source_claim": "specific DOI/URL/report/standard/EPD/supplier source when available",
                            "source_verification": "not_performed",
                            "human_review_required": True,
                            "uncertainty_note": "why the range is uncertain"
                        },
                        {
                            "name": "relative_impact_reduction_percent",
                            "values": ["source-supported lower bound", "source-supported central estimate", "source-supported upper bound"],
                            "unit": "percent",
                            "source_basis": "required for literature-factor calculation when no direct database substitute is available",
                            "source_claim": "specific DOI/URL/report/EPD/supplier source",
                            "source_verification": "not_performed",
                            "human_review_required": True,
                            "uncertainty_note": "uncertainty in substitute-vs-baseline intensity"
                        }
                    ],
                    "database_search_terms": ["candidate terms"],
                    "scenario_family_id": "shared family for mutually exclusive or nested alternatives",
                    "pathway_id": "technical pathway branch id",
                    "parameter_set": {
                        "conservative": {"parameter_name": "replacement_ratio", "value": "source-supported lower bound", "unit": "fraction"},
                        "central": {"parameter_name": "replacement_ratio", "value": "source-supported central estimate", "unit": "fraction"},
                        "ambitious": {"parameter_name": "replacement_ratio", "value": "source-supported upper bound", "unit": "fraction"}
                    },
                    "methodology_claims": {
                        "functional_unit_consistency": "pass|qualified|fail",
                        "system_boundary_consistency": "pass|qualified|fail",
                        "allocation_consistency": "not_applicable|pass|qualified|fail",
                        "functional_equivalence": "exact|qualified|weak|fail"
                    },
                    "expected_boundary_change": "none|foreground_substitution|foreground_and_recycling_boundary|route_change|system_expansion_or_credit",
                    "allocation_assumption": "cut-off|substitution|avoided burden|allocation rule|not applicable",
                    "functional_equivalence_claim": "claim that the optimized system still provides the same functional unit",
                    "opportunity_review_status": "selected|merged|added_by_llm|data_gap",
                    "opportunity_review_rationale": "how this scenario relates to the opportunity review",
                    "selection_rationale": "why this intervention is selected for this case and these hotspots",
                    "hotspot_basis": "specific hotspot record/share/stage basis for choosing the scenario",
                    "technical_feasibility_rationale": "why the intervention is technically meaningful for this process/product",
                    "parameter_basis": "why the parameter values are appropriate; state assumption/source status",
                    "evidence_packets": [
                        {
                            "evidence_type": "baseline_hotspot|database_candidate|engineering_mechanism|mass_energy_logic|industry_practice|literature_or_report|standard_or_epd|supplier_data|expert_assumption|data_gap",
                            "source": "baseline_case_model|database_search_term|named report/article/standard/EPD/supplier source|expert_assumption",
                            "status": "available|proxy|assumption|missing|requires_verification",
                            "summary": "short auditable evidence statement",
                            "citation_or_url": "required when evidence_type is literature_or_report/standard_or_epd/supplier_data; empty otherwise"
                        }
                    ],
                    "evidence_gaps": ["missing source, missing database process, missing parameter, boundary mismatch, etc."],
                    "source_requirements": ["what source would be needed before using this in a headline result"],
                }
            ]
        },
    }
    search_context = _llm_search_context(payload, model=model)
    payload["search_context"] = search_context
    planner_json_search = _live_json_search_enabled("OPTIMIZATION_PLANNER_PRIMARY_ENABLE_SEARCH")
    planner_retry_audit: dict[str, Any] = {"requested": False}
    request_chars = len(_planner_request_text(payload))
    direct_request_limit = int(os.environ.get("OPTIMIZATION_PLANNER_DIRECT_REQUEST_CHAR_LIMIT", "0") or "0")
    use_compact_primary = direct_request_limit > 0 and request_chars > direct_request_limit
    if use_compact_primary:
        compact_payload = _compact_llm_retry_payload(payload)
        _append_planner_trace(
            {
                "event": "planner_primary_compact_selected",
                "reason": "request_chars_exceeds_direct_request_limit",
                "request_chars": request_chars,
                "direct_request_char_limit": direct_request_limit,
                "compact_request_chars": len(_planner_request_text(compact_payload)),
            }
        )
        planner_retry_audit = {
            "requested": True,
            "status": "ok",
            "mode": "compact_payload_primary_due_to_request_size",
            "request_chars": request_chars,
            "direct_request_char_limit": direct_request_limit,
            "list_limit": int(os.environ.get("OPTIMIZATION_LLM_RETRY_LIST_LIMIT", "8")),
        }
    else:
        compact_payload = None
    try:
        data = _call_llm_json_traced(
            label="planner.primary.compact" if use_compact_primary else "planner.primary",
            system_prompt="You are an LCA scenario optimization planner. Return strict JSON only.",
            payload=compact_payload if compact_payload is not None else payload,
            model=model,
            enable_search=planner_json_search,
            require_web_sources=planner_json_search,
            timeout=int(os.environ.get("LLM_TIMEOUT_SECONDS", "240")),
            max_tokens=int(
                os.environ.get("OPTIMIZATION_PLANNER_COMPACT_JSON_MAX_TOKENS", "3000")
                if use_compact_primary
                else os.environ.get("OPTIMIZATION_PLANNER_JSON_MAX_TOKENS", "4000")
            ),
        )
        data, synthesis_audit = _synthesize_scenario_json_if_needed(
            data,
            payload=compact_payload if compact_payload is not None else payload,
            model=model,
            expected="planner",
            reason="source_enabled_planner_response_missing_scenario_schema",
        )
    except Exception as exc:
        if _is_transient_llm_transport_error(exc) and _env_bool("OPTIMIZATION_PLANNER_COMPACT_RETRY_ON_TRANSPORT_ERROR", True):
            compact_payload = _compact_llm_retry_payload(payload)
            try:
                data = _call_llm_json_traced(
                    label="planner.primary.compact_retry",
                    system_prompt="You are an LCA scenario optimization planner. Return strict JSON only.",
                    payload=compact_payload,
                    model=model,
                    enable_search=planner_json_search,
                    require_web_sources=planner_json_search,
                    timeout=int(os.environ.get("LLM_TIMEOUT_SECONDS", "240")),
                    max_tokens=int(os.environ.get("OPTIMIZATION_PLANNER_COMPACT_JSON_MAX_TOKENS", "3000")),
                )
                data, synthesis_audit = _synthesize_scenario_json_if_needed(
                    data,
                    payload=compact_payload,
                    model=model,
                    expected="planner",
                    reason="planner_compact_retry_response_missing_scenario_schema",
                )
                planner_retry_audit = {
                    "requested": True,
                    "status": "ok",
                    "mode": "compact_payload_retry_after_transport_error",
                    "trigger_error": f"{type(exc).__name__}: {exc}",
                    "list_limit": int(os.environ.get("OPTIMIZATION_LLM_RETRY_LIST_LIMIT", "8")),
                }
            except Exception as compact_exc:
                return [], {
                    "requested": True,
                    "status": "error",
                    "scenario_count": 0,
                    "error": f"{type(exc).__name__}: {exc}",
                    "compact_retry_error": f"{type(compact_exc).__name__}: {compact_exc}",
                    "model": model,
                }, []
        else:
            return [], {
                "requested": True,
                "status": "error",
                "scenario_count": 0,
                "error": f"{type(exc).__name__}: {exc}",
                "model": model,
            }, []
    raw_rows = _scenario_rows_from_llm_data(data)
    opportunity_reviews = _opportunity_reviews_from_llm_data(data)
    scenarios, row_errors = _scenarios_from_llm_rows(raw_rows, generated_by="llm_scenario_planner")
    audit = {
        "requested": True,
        "status": "ok" if scenarios else "no_valid_scenarios",
        "scenario_count": len(scenarios),
        "raw_scenario_count": len(raw_rows),
        "opportunity_review_count": len(opportunity_reviews),
        "model": model,
        "source_mode": search_context.get("source_mode") or data.get("_source_mode") or "",
        "usage": search_context.get("usage") or {},
        "search_info": search_context.get("search_info") or data.get("_search_info") or {},
        "search_context_status": search_context.get("status") or "",
        "search_context_preview": str(search_context.get("content") or "")[:1000],
        "json_repair_applied": bool(data.get("_json_repair_applied")),
        "response_keys": sorted(str(k) for k in data.keys())[:30],
    }
    if synthesis_audit.get("requested"):
        audit["json_synthesis_recovery"] = synthesis_audit
    if planner_retry_audit.get("requested"):
        audit["transport_retry_recovery"] = planner_retry_audit
    if row_errors:
        audit["scenario_row_errors"] = row_errors[:20]
    if data.get("status") == "llm_json_error":
        audit["status"] = "json_error"
        audit["raw"] = str(data.get("raw") or "")[:2000]
        audit["repair_raw"] = str(data.get("repair_raw") or "")[:2000]
    return scenarios, audit, opportunity_reviews


def _materialize_reviewed_opportunities(
    case_model: dict[str, Any],
    *,
    opportunity_space: list[dict[str, Any]],
    opportunity_reviews: list[dict[str, Any]],
    existing_scenarios: list[OptimizationScenario],
    model: str | None,
    project: str | None = None,
    database: str | None = None,
) -> tuple[list[OptimizationScenario], dict[str, Any]]:
    missing_reviews = _reviews_needing_scenario_materialization(
        opportunity_reviews,
        opportunity_space=opportunity_space,
        existing_scenarios=existing_scenarios,
    )
    if not missing_reviews:
        return [], {
            "requested": False,
            "reason": "all_non_rejected_reviews_are_implemented_or_rejected",
            "missing_review_count": 0,
            "scenario_count": 0,
        }

    payload = {
        "task": (
            "Materialize LCA optimization opportunity reviews into executable or explicitly not-computable scenario objects. "
            "Every input opportunity review below must produce at least one scenario object unless it is clearly rejected. "
            "Do not drop strategies merely because a parameter or database mapping is uncertain. If source-supported parameters and "
            "source claims are available, return a computable scenario with conservative/central/ambitious assumptions. "
            "If parameters, source claims, target rows, or boundary logic are missing, return a formal scenario object with "
            "calculation_mode='not_computable', result_layer='exploratory', boundary_risk='high', evidence_gaps, and source_requirements. "
            "Do not invent model-default percentages. Parameter values must come from source claims, explicit assumptions labelled honestly, "
            "or the scenario must remain not_computable. Use the provided foreground records only for affected_record_ids. "
            "For product_composition scenarios, bind to product body, furnish, resin, metal, or feedstock rows; do not bind to utilities "
            "or process chemicals unless the scenario is explicitly about those additives. Preserve functional unit and boundary claims."
        ),
        "case": {
            "product_name": case_model.get("product_name"),
            "functional_unit": case_model.get("functional_unit"),
            "system_boundary": case_model.get("system_boundary"),
            "baseline_total_impact": case_model.get("baseline_total_impact"),
            "impact_unit": case_model.get("impact_unit"),
        },
        "foreground_records": _record_context(case_model),
        "missing_opportunity_reviews": missing_reviews,
        "existing_scenarios": [
            {
                "scenario_id": s.scenario_id,
                "name": s.name,
                "opportunity_family_id": s.opportunity_family_id or s.scenario_family_id,
                "calculation_mode": s.calculation_mode,
                "affected_record_ids": s.affected_record_ids,
            }
            for s in existing_scenarios
        ],
        "required_output_schema": {
            "scenarios": [
                {
                    "scenario_id": "snake_case_id",
                    "name": "short scenario name",
                    "description": "technical scenario description",
                    "intervention_level": "process|material|energy|transport|circularity|system",
                    "target_scope": "foreground_exchange|intermediate_material|product_composition|production_route|energy_system|transport_service|external_literature_factor|system",
                    "target_product": "case product or product family",
                    "target_material": "material, energy carrier, transport service, process route, or additive",
                    "opportunity_family_id": "copied from missing_opportunity_reviews",
                    "affected_record_ids": ["row id from foreground_records"],
                    "mechanism": "physical mechanism",
                    "calculation_mode": "amount_scaling|database_replacement|ratio_replacement|fuel_switch|transport_switch|external_factor|not_computable",
                    "evidence_level": "database_exact|database_proxy|literature_parameter|assumption_only",
                    "result_layer": "strict|scenario|exploratory",
                    "boundary_risk": "low|medium|high",
                    "assumptions": [
                        {
                            "name": "reduction_percent|replacement_ratio|energy_replacement_share|mode_shift_share|external_reduction_percent|relative_impact_reduction_percent|substitute_intensity_ratio",
                            "values": [10, 20, 30],
                            "parameter_value": 20,
                            "unit": "percent|fraction",
                            "parameter_set": {"conservative": 10, "central": 20, "ambitious": 30},
                            "source_basis": "named source, industry practice, supplier data, literature/report, or expert assumption",
                            "source_claim": "specific DOI/URL/report/standard/EPD/supplier source when available",
                            "source_verification": "not_performed",
                            "human_review_required": True,
                            "uncertainty_note": "why the range is uncertain"
                        }
                    ],
                    "database_search_terms": ["candidate terms"],
                    "scenario_family_id": "shared family id",
                    "pathway_id": "technical pathway id",
                    "parameter_set": {
                        "conservative": {"parameter_name": "replacement_ratio", "value": "source-supported lower bound", "unit": "fraction"},
                        "central": {"parameter_name": "replacement_ratio", "value": "source-supported central estimate", "unit": "fraction"},
                        "ambitious": {"parameter_name": "replacement_ratio", "value": "source-supported upper bound", "unit": "fraction"}
                    },
                    "methodology_claims": {
                        "functional_unit_consistency": "pass|qualified|fail",
                        "system_boundary_consistency": "pass|qualified|fail",
                        "allocation_consistency": "not_applicable|pass|qualified|fail",
                        "functional_equivalence": "exact|qualified|weak|fail"
                    },
                    "expected_boundary_change": "none|foreground_substitution|foreground_and_recycling_boundary|route_change|system_expansion_or_credit",
                    "allocation_assumption": "cut-off|substitution|avoided burden|allocation rule|not applicable",
                    "functional_equivalence_claim": "claim that the optimized system still provides the same functional unit",
                    "opportunity_review_status": "selected|merged|added_by_llm|data_gap",
                    "opportunity_review_rationale": "why this scenario implements the reviewed opportunity",
                    "selection_rationale": "why this intervention is selected for this case and hotspots",
                    "hotspot_basis": "specific hotspot record/share/stage basis",
                    "technical_feasibility_rationale": "technical feasibility or data gap rationale",
                    "parameter_basis": "why parameters are appropriate or why they are missing",
                    "evidence_packets": [
                        {
                            "evidence_type": "baseline_hotspot|database_candidate|engineering_mechanism|mass_energy_logic|industry_practice|literature_or_report|standard_or_epd|supplier_data|expert_assumption|data_gap",
                            "source": "baseline_case_model|database_search_term|named report/article/standard/EPD/supplier source|expert_assumption",
                            "status": "available|proxy|assumption|missing|requires_verification",
                            "summary": "short auditable evidence statement",
                            "citation_or_url": "URL/DOI/source claim where available"
                        }
                    ],
                    "evidence_gaps": ["missing parameter/database/boundary evidence"],
                    "source_requirements": ["what must be sourced before headline use"]
                }
            ]
        },
    }
    materializer_search_context = _llm_evidence_context(
        label="materializer.evidence_context",
        task=(
            "Collect source-backed evidence notes for materializing selected LCA optimization opportunity reviews. "
            "Focus on missing parameters, source claims, functional equivalence, and boundary gaps."
        ),
        payload=payload,
        model=model,
        max_tokens_env="OPTIMIZATION_MATERIALIZER_EVIDENCE_MAX_TOKENS",
        max_tokens_default="1000",
    )
    payload["search_context"] = materializer_search_context
    materializer_json_search = _live_json_search_enabled("OPTIMIZATION_MATERIALIZER_JSON_ENABLE_SEARCH")
    try:
        data = _call_llm_json_traced(
            label="materializer.reviewed_opportunities",
            system_prompt="You are an LCA opportunity-to-scenario materializer. Return strict JSON only.",
            payload=payload,
            model=model,
            enable_search=materializer_json_search,
            require_web_sources=materializer_json_search,
            timeout=int(os.environ.get("LLM_TIMEOUT_SECONDS", "240")),
            max_tokens=int(os.environ.get("OPTIMIZATION_MATERIALIZER_JSON_MAX_TOKENS", "4500")),
        )
        data, synthesis_audit = _synthesize_scenario_json_if_needed(
            data,
            payload=payload,
            model=model,
            expected="materializer",
            reason="source_enabled_materializer_response_missing_scenario_schema",
        )
    except Exception as exc:
        return [], {
            "requested": True,
            "status": "error",
            "missing_review_count": len(missing_reviews),
            "scenario_count": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }
    raw_rows = _scenario_rows_from_llm_data(data)
    scenarios, row_errors = _scenarios_from_llm_rows(raw_rows, generated_by="llm_opportunity_materializer")
    scenarios = _reconcile_materialized_scenarios_with_reviews(
        scenarios,
        missing_reviews=missing_reviews,
        case_model=case_model,
    )
    scenarios, shell_repair_audit = _repair_materialized_not_computable_shells(
        case_model=case_model,
        scenarios=scenarios,
        missing_reviews=missing_reviews,
    )
    fallback_scenarios, fallback_audit = _fallback_materialize_reviewed_opportunities(
        case_model=case_model,
        missing_reviews=missing_reviews,
        existing_scenarios=existing_scenarios + scenarios,
    )
    if fallback_scenarios:
        scenarios = _dedupe_scenarios(scenarios + fallback_scenarios)
    targeted_scenarios, targeted_audit = _targeted_parameterize_uncovered_reviews(
        case_model=case_model,
        missing_reviews=missing_reviews,
        existing_scenarios=existing_scenarios + scenarios,
        model=model,
        project=project,
        database=database,
    )
    if targeted_scenarios:
        scenarios = _merge_parameter_retry_scenarios(scenarios, targeted_scenarios)
    audit = {
        "requested": True,
        "status": "ok" if scenarios else "no_valid_scenarios",
        "missing_review_count": len(missing_reviews),
        "requested_opportunity_family_ids": [str(r.get("opportunity_family_id") or "") for r in missing_reviews],
        "scenario_count": len(scenarios),
        "raw_scenario_count": len(raw_rows),
        "response_keys": sorted(str(k) for k in data.keys())[:30],
        "json_repair_applied": bool(data.get("_json_repair_applied")),
    }
    if fallback_audit.get("requested"):
        audit["fallback_materialization"] = fallback_audit
    if targeted_audit.get("requested"):
        audit["targeted_parameterization"] = targeted_audit
    if shell_repair_audit.get("requested"):
        audit["not_computable_shell_repair"] = shell_repair_audit
    if synthesis_audit.get("requested"):
        audit["json_synthesis_recovery"] = synthesis_audit
    if row_errors:
        audit["scenario_row_errors"] = row_errors[:20]
    if data.get("status") == "llm_json_error":
        audit["status"] = "json_error"
        audit["raw"] = str(data.get("raw") or "")[:2000]
        audit["repair_raw"] = str(data.get("repair_raw") or "")[:2000]
    return scenarios, audit


def _repair_materialized_not_computable_shells(
    *,
    case_model: dict[str, Any],
    scenarios: list[OptimizationScenario],
    missing_reviews: list[dict[str, Any]],
) -> tuple[list[OptimizationScenario], dict[str, Any]]:
    if not scenarios:
        return scenarios, {"requested": False, "reason": "no_materialized_scenarios"}

    out: list[OptimizationScenario] = []
    repaired: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    unchanged: list[str] = []
    for scenario in scenarios:
        if not (
            scenario.generated_by == "llm_opportunity_materializer"
            and scenario.calculation_mode == "not_computable"
            and not scenario.assumptions
        ):
            out.append(scenario)
            continue
        review = _best_review_for_materialized_scenario(scenario, missing_reviews)
        replacement = _repair_single_not_computable_shell(
            case_model=case_model,
            scenario=scenario,
            review=review or {},
        )
        if replacement is not None:
            out.append(replacement)
            repaired.append({
                "old_scenario_id": scenario.scenario_id,
                "new_scenario_id": replacement.scenario_id,
                "calculation_mode": replacement.calculation_mode,
            })
            continue
        if _is_materializer_reference_shell(scenario):
            dropped.append({
                "scenario_id": scenario.scenario_id,
                "reason": "materializer_returned_source_or_baseline_reference_as_scenario",
            })
            continue
        unchanged.append(scenario.scenario_id)
        out.append(scenario)

    return out, {
        "requested": True,
        "input_scenario_count": len(scenarios),
        "output_scenario_count": len(out),
        "repaired_count": len(repaired),
        "dropped_reference_shell_count": len(dropped),
        "repaired": repaired,
        "dropped_reference_shells": dropped,
        "unchanged_not_computable_shells": unchanged,
        "policy": "not_computable_materializer_shells_are_repaired_only_when_explicit_parameters_or_source_intensity_pairs_are_present",
    }


def _repair_single_not_computable_shell(
    *,
    case_model: dict[str, Any],
    scenario: OptimizationScenario,
    review: dict[str, Any],
) -> OptimizationScenario | None:
    opportunity = review.get("opportunity_space_record") if isinstance(review.get("opportunity_space_record"), dict) else {}
    fid = str(scenario.opportunity_family_id or scenario.scenario_family_id or review.get("opportunity_family_id") or "")
    status = _enum(
        scenario.opportunity_review_status or review.get("status"),
        {"selected", "rejected", "data_gap", "merged", "added_by_llm"},
        "data_gap",
    )
    if status not in {"selected", "merged", "added_by_llm"}:
        return None
    text = _blob(_scenario_full_text(scenario), _review_full_text(review, opportunity))
    if _has_any(text, [
        "cannot confidently bind",
        "cannot reliably bind",
        "without disaggregating",
        "requires disaggregation",
        "data gap requiring",
        "data-gap requiring",
        "requires plant-specific",
        "require plant-specific",
        "plant-specific benchmarking",
        "cannot be assumed generically",
    ]):
        return None
    source_claim = _source_claim_from_review_text(text)
    if not source_claim:
        return None

    if _has_any(text, ["ccs", "carbon capture", "capture and storage", "amine scrubbing", "pre-combustion capture", "post-combustion"]):
        if _net_gwp_increase_claimed(text):
            return None
        values = _extract_source_supported_percent_values(
            text,
            keywords=["capture", "ccs", "scrubbing", "abatement", "storage"],
            exclude_keywords=["impact share", "baseline impact", "accounts for", "contributes", "vol%"],
        )
        affected = _direct_emission_record_ids(case_model)
        if values and affected:
            sid = _sid(f"{fid or scenario.scenario_id}_ccs_parameterized")
            return _scenario(
                sid,
                "Carbon capture and storage scenario",
                "Apply source-claimed carbon-capture reduction factors to compatible foreground CO2 emission records.",
                "process",
                affected,
                "source-claimed CO2 capture or abatement applied to foreground direct emissions",
                "external_factor",
                "literature_parameter",
                "scenario",
                "high",
                [_parameter_assumption(
                    "external_reduction_percent",
                    values,
                    "percent",
                    source_basis="LLM materializer/review cites CCS literature, reports, or industry sources",
                    source_claim=source_claim,
                    uncertainty_note="Recovered from a not-computable materializer shell; capture energy penalty, compression, transport, and storage boundary require human review.",
                )],
                ["carbon capture storage methanol", "CO2 capture steam methane reforming"],
                generated_by="llm_materializer_shell_repair",
                selection_rationale=scenario.selection_rationale or str(review.get("rationale") or ""),
                hotspot_basis=_fallback_hotspot_basis(case_model, affected),
                technical_feasibility_rationale=scenario.technical_feasibility_rationale or scenario.opportunity_review_rationale,
                parameter_basis="Parameter values were parsed from explicit capture-rate percentages in the materializer/review text; no default percentage was added.",
                evidence_packets=_fallback_evidence_packets(review, source_claim, "literature_or_report"),
                evidence_gaps=scenario.evidence_gaps or [str(x) for x in review.get("evidence_or_data_needed") or []],
                source_requirements=scenario.source_requirements or [str(x) for x in review.get("evidence_or_data_needed") or []],
                scenario_family_id=fid or "process:direct_emission",
                pathway_id=f"{_sid(fid or scenario.scenario_id)}_ccs",
                methodology_claims={
                    "functional_unit_consistency": "qualified",
                    "system_boundary_consistency": "qualified",
                    "allocation_consistency": "not_applicable",
                    "functional_equivalence": "qualified",
                },
                expected_boundary_change="foreground_substitution",
                allocation_assumption="not applicable",
                functional_equivalence_claim="The same methanol functional unit is assumed; additional CCS energy and storage burdens require review.",
                target_scope="external_literature_factor",
                target_product=str(case_model.get("product_name") or ""),
                target_material="foreground CO2 emissions",
                opportunity_family_id=fid,
                opportunity_review_status=status,
                opportunity_review_rationale=scenario.opportunity_review_rationale or str(review.get("rationale") or ""),
            )

    if _has_any(text, ["efficiency", "yield", "dosage", "heat integration", "catalyst", "pre-reforming", "consumption by", "bat"]):
        values = _extract_source_supported_percent_values(
            text,
            keywords=["reduce", "reduction", "improvement", "efficiency", "yield", "dosage", "consumption", "savings"],
            exclude_keywords=_non_reduction_percent_exclusions(),
        )
        affected = _process_efficiency_record_ids(
            case_model,
            text,
            opportunity=opportunity,
            scenario_hint=_blob(
                scenario.scenario_id,
                scenario.name,
                scenario.description,
                scenario.target_material,
            ),
        )
        if values and affected:
            return _scenario(
                scenario.scenario_id,
                scenario.name or "Process efficiency or yield scenario",
                scenario.description or "Reduce source-claimed foreground input consumption while preserving the functional unit.",
                "process",
                affected,
                "foreground amount reduction through process efficiency, yield improvement, dosage reduction, or heat integration",
                "amount_scaling",
                "literature_parameter",
                "scenario",
                "medium",
                [_parameter_assumption(
                    "reduction_percent",
                    values,
                    "percent",
                    source_basis="LLM materializer/review cites industry benchmark, BAT, report, or literature parameter",
                    source_claim=source_claim,
                    uncertainty_note="Recovered from a not-computable materializer shell; site-specific engineering feasibility requires human review.",
                )],
                scenario.database_search_terms,
                generated_by="llm_materializer_shell_repair",
                selection_rationale=scenario.selection_rationale or str(review.get("rationale") or ""),
                hotspot_basis=_fallback_hotspot_basis(case_model, affected),
                technical_feasibility_rationale=scenario.technical_feasibility_rationale or scenario.opportunity_review_rationale,
                parameter_basis="Parameter values were parsed from explicit efficiency/reduction percentages in the materializer/review text; no default percentage was added.",
                evidence_packets=_fallback_evidence_packets(review, source_claim, "literature_or_report"),
                evidence_gaps=scenario.evidence_gaps or [str(x) for x in review.get("evidence_or_data_needed") or []],
                source_requirements=scenario.source_requirements or [str(x) for x in review.get("evidence_or_data_needed") or []],
                scenario_family_id=fid or "process:efficiency_or_yield",
                pathway_id=f"{_sid(fid or scenario.scenario_id)}_efficiency",
                methodology_claims={
                    "functional_unit_consistency": "qualified",
                    "system_boundary_consistency": "qualified",
                    "allocation_consistency": "not_applicable",
                    "functional_equivalence": "qualified",
                },
                expected_boundary_change="foreground_substitution",
                allocation_assumption="not applicable",
                functional_equivalence_claim="The same functional unit is assumed because only foreground input intensity changes.",
                target_scope="foreground_exchange",
                target_product=str(case_model.get("product_name") or ""),
                target_material=str(opportunity.get("target_material") or scenario.target_material or "process inputs"),
                opportunity_family_id=fid,
                opportunity_review_status=status,
                opportunity_review_rationale=scenario.opportunity_review_rationale or str(review.get("rationale") or ""),
            )

    intensity_pair = _fuel_intensity_pair_from_text(text)
    if intensity_pair and _is_low_carbon_fuel_shell(text):
        baseline, substitute = intensity_pair
        if baseline > 0 and 0 <= substitute < baseline:
            reduction = (baseline - substitute) / baseline * 100.0
            affected = _fuel_switch_record_ids(case_model, scenario, review)
            if affected:
                return _scenario(
                    scenario.scenario_id,
                    scenario.name or "Lower-carbon fuel or feedstock route",
                    scenario.description or "Apply a source-claimed lower-carbon fuel/feedstock intensity to compatible foreground fuel records.",
                    "energy",
                    affected,
                    "energy-equivalent fuel or feedstock switch using source-claimed substitute-vs-baseline carbon intensity",
                    "external_factor",
                    "literature_parameter",
                    "scenario",
                    "high",
                    [
                        _parameter_assumption(
                            "external_reduction_percent",
                            [reduction, reduction, reduction],
                            "percent",
                            source_basis="Substitute and baseline fuel carbon intensities stated in LLM materializer output",
                            source_claim=source_claim,
                            uncertainty_note="Recovered from source-claimed intensity pair; biogenic carbon, leakage, and allocation treatment require human review.",
                        ),
                    ],
                    ["biomethane", "renewable natural gas", "biogas upgrading", "natural gas"],
                    generated_by="llm_materializer_shell_repair",
                    selection_rationale=scenario.selection_rationale or str(review.get("rationale") or ""),
                    hotspot_basis=_fallback_hotspot_basis(case_model, affected),
                    technical_feasibility_rationale=scenario.technical_feasibility_rationale or scenario.opportunity_review_rationale,
                    parameter_basis="Relative impact reduction was computed from explicit substitute and baseline intensity values in the materializer output; no default percentage was added.",
                    evidence_packets=_fallback_evidence_packets(review, source_claim, "literature_or_report"),
                    evidence_gaps=scenario.evidence_gaps or [str(x) for x in review.get("evidence_or_data_needed") or []],
                    source_requirements=scenario.source_requirements or [str(x) for x in review.get("evidence_or_data_needed") or []],
                    scenario_family_id=fid or "energy:fuel",
                    pathway_id=f"{_sid(fid or scenario.scenario_id)}_fuel_switch",
                    methodology_claims={
                        "functional_unit_consistency": "qualified",
                        "system_boundary_consistency": "qualified",
                        "allocation_consistency": "not_applicable",
                        "functional_equivalence": "qualified",
                    },
                    expected_boundary_change="foreground_substitution",
                    allocation_assumption="not applicable; biogenic carbon accounting requires review",
                    functional_equivalence_claim="Fuel/feedstock service is assumed energy-equivalent; LHV/HHV basis requires review.",
                    target_scope="energy_system",
                    target_product=str(case_model.get("product_name") or ""),
                    target_material=str(scenario.target_material or "fuel"),
                    opportunity_family_id=fid,
                    opportunity_review_status=status,
                    opportunity_review_rationale=scenario.opportunity_review_rationale or str(review.get("rationale") or ""),
                )

    return None


def _scenario_full_text(scenario: OptimizationScenario) -> str:
    return _blob(
        scenario.scenario_id,
        scenario.name,
        scenario.description,
        scenario.mechanism,
        scenario.target_scope,
        scenario.target_material,
        scenario.selection_rationale,
        scenario.technical_feasibility_rationale,
        scenario.parameter_basis,
        scenario.opportunity_review_rationale,
        " ".join(scenario.evidence_gaps or []),
        " ".join(scenario.source_requirements or []),
    )


def _is_materializer_reference_shell(scenario: OptimizationScenario) -> bool:
    text = _scenario_full_text(scenario)
    if scenario.assumptions or scenario.database_search_terms:
        return False
    if _has_any(text, ["best available", "biomethane-based", "bio-based", "renewable", "recycled", "ccs", "capture"]):
        return False
    return _has_any(text, [
        "conventional ",
        "ecoinvent ",
        "default value",
        "carbon footprint of",
        "according to",
        "baseline reference",
    ])


def _fuel_intensity_pair_from_text(text: str) -> tuple[float, float] | None:
    values: list[tuple[str, float]] = []
    pattern = re.compile(
        r"(\d+(?:\.\d+)?)\s*g\s*(?:co2|co2[- ]?eq|co₂|carbon dioxide)[^.;,\n]{0,80}?(?:/|per)\s*mj",
        re.IGNORECASE,
    )
    for match in pattern.finditer(text):
        value = float(match.group(1))
        window = text[max(0, match.start() - 140): match.end() + 140]
        if _has_any(window, ["biomethane", "biogas", "renewable natural gas", " rng ", "waste"]):
            values.append(("substitute", value))
        elif _has_any(window, ["natural gas", "fossil", "ecoinvent", "baseline"]):
            values.append(("baseline", value))
    baseline_values = [v for label, v in values if label == "baseline"]
    substitute_values = [v for label, v in values if label == "substitute"]
    if baseline_values and substitute_values:
        return max(baseline_values), min(substitute_values)
    return None


def _is_low_carbon_fuel_shell(text: str) -> bool:
    return _has_any(text, ["biomethane", "biogas", "renewable natural gas", " rng ", "biofuel", "lower-carbon fuel"])


def _fuel_switch_record_ids(
    case_model: dict[str, Any],
    scenario: OptimizationScenario,
    review: dict[str, Any],
) -> list[str]:
    linked = [str(x) for x in scenario.affected_record_ids or [] if x]
    if not linked:
        opportunity = review.get("opportunity_space_record") if isinstance(review.get("opportunity_space_record"), dict) else {}
        linked = [str(x) for x in opportunity.get("linked_record_ids") or [] if x]
    records_by_id = {str(r.get("record_id") or ""): r for r in case_model.get("records") or [] if isinstance(r, dict)}
    selected = []
    for rid in linked:
        record = records_by_id.get(rid)
        if not record:
            continue
        family = _record_family(record)
        if family == "fuel":
            selected.append(rid)
        elif str(record.get("exchange_type") or "").lower() == "biosphere" and _has_any(_record_text(record), ["carbon dioxide", "co2"]):
            selected.append(rid)
    if selected:
        return list(dict.fromkeys(selected))
    for rid, record in records_by_id.items():
        if _is_hotspot(case_model, record) and _record_family(record) == "fuel":
            selected.append(rid)
    return list(dict.fromkeys(selected))


def _route_level_record_ids(
    case_model: dict[str, Any],
    text: str,
    *,
    opportunity: dict[str, Any],
) -> list[str]:
    linked = [str(x) for x in opportunity.get("linked_record_ids") or [] if x]
    records_by_id = {str(r.get("record_id") or ""): r for r in case_model.get("records") or [] if isinstance(r, dict)}
    candidates = [
        records_by_id[rid]
        for rid in linked
        if rid in records_by_id and _is_hotspot(case_model, records_by_id[rid])
    ] or [
        r for r in records_by_id.values()
        if _is_hotspot(case_model, r)
    ]
    selected = []
    for record in candidates:
        family = _record_family(record)
        record_text = _record_text(record)
        if family in {"fuel", "material"} and not _record_is_water_service(record):
            selected.append(str(record.get("record_id")))
        elif str(record.get("exchange_type") or "").lower() == "biosphere" and _has_any(record_text, ["carbon dioxide", "co2"]):
            selected.append(str(record.get("record_id")))
    return [rid for rid in dict.fromkeys(selected) if rid]


def _net_gwp_increase_claimed(text: str) -> bool:
    return _has_any(text, [
        "gwp by 20",
        "gwp by 23",
        "gwp by 26",
        "gwp increase",
        "gwp increases",
        "increases net cradle-to-gate gwp",
        "net co2 intensity",
        "counterproductive",
        "rises by",
        "increase) due to",
    ])


def _percent_is_route_or_impact_factor(window: str) -> bool:
    return _has_any(window, [
        "gwp",
        "impact",
        "carbon footprint",
        "co2 intensity",
        "emission intensity",
        "route",
        "pathway",
        "substitution",
        "substitute",
        "vs natural gas",
        "compared to",
    ])


def _fallback_materialize_reviewed_opportunities(
    *,
    case_model: dict[str, Any],
    missing_reviews: list[dict[str, Any]],
    existing_scenarios: list[OptimizationScenario],
) -> tuple[list[OptimizationScenario], dict[str, Any]]:
    """Recover calculable scenarios from review text when schema materialization fails.

    This is deliberately conservative: it only uses parameter values and source
    claims already present in the LLM review/rationale text. It never fills model
    default percentages.
    """
    uncovered = _uncovered_materialization_reviews(missing_reviews, existing_scenarios)
    if not uncovered:
        return [], {"requested": False, "reason": "no_uncovered_reviews_after_materializer"}

    scenarios: list[OptimizationScenario] = []
    skipped: list[dict[str, Any]] = []
    existing_ids = {s.scenario_id for s in existing_scenarios}
    for review in uncovered:
        scenario = _parameterized_scenario_from_review(case_model=case_model, review=review, existing_ids=existing_ids)
        if scenario is None:
            skipped.append({
                "opportunity_family_id": review.get("opportunity_family_id"),
                "reason": "no_explicit_parameter_and_source_claim_in_review_text",
            })
            continue
        scenarios.append(scenario)
        existing_ids.add(scenario.scenario_id)

    return scenarios, {
        "requested": True,
        "review_count": len(uncovered),
        "scenario_count": len(scenarios),
        "created_scenario_ids": [s.scenario_id for s in scenarios],
        "skipped": skipped[:20],
        "policy": "recover_only_from_explicit_llm_review_parameters_and_source_claims_no_defaults",
    }


def _targeted_parameterize_uncovered_reviews(
    *,
    case_model: dict[str, Any],
    missing_reviews: list[dict[str, Any]],
    existing_scenarios: list[OptimizationScenario],
    model: str | None,
    project: str | None = None,
    database: str | None = None,
) -> tuple[list[OptimizationScenario], dict[str, Any]]:
    """Retry selected opportunity reviews whose only blocker is an incomplete parameter package.

    This remains part of opportunity materialization: it does not brainstorm new
    opportunities, and it does not fill defaults. The prompt is driven by the
    contract schema so it covers whatever parameter/source role is required for
    the selected calculation mode rather than relying on a few fixed phrases.
    """
    uncovered = _reviews_needing_targeted_parameterization(missing_reviews, existing_scenarios)
    if not uncovered:
        return [], {"requested": False, "reason": "no_selected_uncovered_reviews_after_fallback"}

    requirement_rows = [
        _parameter_requirements_for_review(case_model=case_model, review=review)
        for review in uncovered
    ]
    db_context = [
        _database_presearch_for_requirement(row, project=project, database=database)
        for row in requirement_rows
    ]
    payload = {
        "task": (
            "Retry parameterization for selected LCA optimization opportunity reviews that were already chosen by the planner "
            "but were not materialized as computable scenario objects. This is not a new strategy-generation pass. "
            "For each review, either return a complete source-backed scenario object or return an explicit not_computable/data-gap scenario. "
            "The required parameter/source coverage is defined by parameter_requirements_for_reviews, not by example wording. "
            "Satisfy the required semantic roles even if the source uses different terminology, and map the final values to the allowed schema names. "
            "Do not use model-default percentages, generic 1/2/3%, 5/10/15%, 25/50/100%, or assumed replacement ratios unless a source claim explicitly supports them. "
            "External DOI/URL/report/standard/EPD/supplier claims should be recorded, not verified; set source_verification='not_performed' and human_review_required=true. "
            "Baseline hotspots, database candidates, and LCIA results can support selection/mapping/calculation evidence, but they cannot be the sole source for ratio, "
            "reduction, LHV/HHV, mode split, distance, or external-factor parameters. "
            "If a complete parameter package cannot be found with search, keep the opportunity visible as calculation_mode='not_computable', "
            "result_layer='exploratory', with evidence_gaps and source_requirements."
        ),
        "case": {
            "product_name": case_model.get("product_name"),
            "functional_unit": case_model.get("functional_unit"),
            "system_boundary": case_model.get("system_boundary"),
            "baseline_total_impact": case_model.get("baseline_total_impact"),
            "impact_unit": case_model.get("impact_unit"),
        },
        "foreground_records": _record_context(case_model),
        "reviews_to_parameterize": uncovered,
        "parameter_requirements_for_reviews": requirement_rows,
        "database_presearch_context": db_context,
        "existing_scenarios": [
            {
                "scenario_id": s.scenario_id,
                "name": s.name,
                "opportunity_family_id": s.opportunity_family_id or s.scenario_family_id,
                "calculation_mode": s.calculation_mode,
                "affected_record_ids": s.affected_record_ids,
            }
            for s in existing_scenarios
        ],
        "required_output_schema": _targeted_parameterization_output_schema(),
    }
    targeted_search_context = _llm_evidence_context(
        label="targeted_parameterization.evidence_context",
        task=(
            "Collect source-backed evidence notes for parameterizing already-selected LCA optimization opportunities. "
            "Focus only on the required parameter roles, numeric ranges, source claims, and data gaps."
        ),
        payload=payload,
        model=model,
        max_tokens_env="OPTIMIZATION_TARGETED_EVIDENCE_MAX_TOKENS",
        max_tokens_default="1000",
    )
    payload["search_context"] = targeted_search_context
    targeted_json_search = _live_json_search_enabled("OPTIMIZATION_TARGETED_JSON_ENABLE_SEARCH")
    try:
        data = _call_llm_json_traced(
            label="materializer.targeted_parameterization",
            system_prompt="You are an LCA targeted parameterizer. Return strict JSON only.",
            payload=payload,
            model=model,
            enable_search=targeted_json_search,
            require_web_sources=targeted_json_search,
            timeout=int(os.environ.get("LLM_TIMEOUT_SECONDS", "240")),
            max_tokens=int(os.environ.get("OPTIMIZATION_TARGETED_JSON_MAX_TOKENS", "4000")),
        )
        data, synthesis_audit = _synthesize_scenario_json_if_needed(
            data,
            payload=payload,
            model=model,
            expected="materializer",
            reason="source_enabled_targeted_parameterizer_response_missing_scenario_schema",
        )
    except Exception as exc:
        return [], {
            "requested": True,
            "status": "error",
            "review_count": len(uncovered),
            "scenario_count": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }

    raw_rows = _scenario_rows_from_llm_data(data)
    scenarios, row_errors = _scenarios_from_llm_rows(raw_rows, generated_by="llm_opportunity_parameter_retry")
    scenarios = _reconcile_materialized_scenarios_with_reviews(
        scenarios,
        missing_reviews=uncovered,
        case_model=case_model,
    )
    for scenario in scenarios:
        _normalize_targeted_parameter_sources(scenario)

    audit = {
        "requested": True,
        "status": "ok" if scenarios else "no_valid_scenarios",
        "review_count": len(uncovered),
        "scenario_count": len(scenarios),
        "raw_scenario_count": len(raw_rows),
        "requested_opportunity_family_ids": [str(r.get("opportunity_family_id") or "") for r in uncovered],
        "created_scenario_ids": [s.scenario_id for s in scenarios],
        "parameter_requirement_summary": [
            {
                "opportunity_family_id": row.get("opportunity_family_id"),
                "candidate_calculation_modes": row.get("candidate_calculation_modes"),
                "required_parameter_roles": row.get("required_parameter_roles"),
                "required_source_roles": row.get("required_source_roles"),
            }
            for row in requirement_rows
        ],
        "database_presearch_summary": [
            {
                "target_id": row.get("target_id"),
                "database_available": (row.get("database_status") or {}).get("available"),
                "candidate_count": row.get("candidate_count"),
                "accepted_candidate_count": row.get("accepted_candidate_count"),
                "search_terms": row.get("search_terms"),
            }
            for row in db_context
        ],
        "response_keys": sorted(str(k) for k in data.keys())[:30],
        "json_repair_applied": bool(data.get("_json_repair_applied")),
        "policy": "selected_uncovered_reviews_are_retried_with_search_using_contract_parameter_requirements_no_defaults",
    }
    if synthesis_audit.get("requested"):
        audit["json_synthesis_recovery"] = synthesis_audit
    if row_errors:
        audit["scenario_row_errors"] = row_errors[:20]
    if data.get("status") == "llm_json_error":
        audit["status"] = "json_error"
        audit["raw"] = str(data.get("raw") or "")[:2000]
        audit["repair_raw"] = str(data.get("repair_raw") or "")[:2000]
    return scenarios, audit


def _parameter_requirements_for_review(*, case_model: dict[str, Any], review: dict[str, Any]) -> dict[str, Any]:
    opportunity = review.get("opportunity_space_record") if isinstance(review.get("opportunity_space_record"), dict) else {}
    fid = str(review.get("opportunity_family_id") or opportunity.get("opportunity_family_id") or "").strip()
    modes = [
        str(x)
        for x in opportunity.get("allowed_calculation_modes") or _candidate_modes_from_review(review, opportunity)
        if str(x)
    ]
    target_scope = str(opportunity.get("target_scope") or _scope_from_opportunity_family_id(fid) or "foreground_exchange")
    linked_ids = [str(x) for x in opportunity.get("linked_record_ids") or [] if x]
    records_by_id = {str(r.get("record_id") or ""): r for r in case_model.get("records") or [] if isinstance(r, dict)}
    linked_records = [
        {
            "record_id": rid,
            "flow_name": records_by_id.get(rid, {}).get("flow_name"),
            "flow_class": records_by_id.get(rid, {}).get("flow_class"),
            "amount": records_by_id.get(rid, {}).get("amount"),
            "unit": records_by_id.get(rid, {}).get("unit"),
            "provider_name": records_by_id.get(rid, {}).get("provider_name"),
            "reference_product": records_by_id.get(rid, {}).get("reference_product"),
            "impact_share": records_by_id.get(rid, {}).get("impact_share"),
        }
        for rid in linked_ids
        if rid in records_by_id
    ]
    mode_requirements = [_requirements_for_calculation_mode(mode, target_scope=target_scope) for mode in modes]
    return {
        "opportunity_family_id": fid,
        "review_status": review.get("status"),
        "targeted_retry_reason": review.get("targeted_retry_reason") or "",
        "review_rationale": review.get("rationale"),
        "candidate_calculation_modes": modes,
        "target_scope": target_scope,
        "target_product": opportunity.get("target_product") or case_model.get("product_name") or "",
        "target_material": opportunity.get("target_material") or _material_from_opportunity_family_id(fid),
        "linked_record_ids": linked_ids,
        "linked_records": linked_records,
        "review_requested_scenario_ids": review.get("related_scenario_ids") or [],
        "planner_evidence_or_data_needed": list(dict.fromkeys(
            [str(x) for x in review.get("evidence_or_data_needed") or []]
            + [str(x) for x in opportunity.get("evidence_or_data_needed") or []]
        )),
        "required_parameter_roles": _merge_requirement_lists(mode_requirements, "required_parameter_roles"),
        "required_source_roles": _merge_requirement_lists(mode_requirements, "required_source_roles"),
        "required_methodology_claims": _merge_requirement_lists(mode_requirements, "required_methodology_claims"),
        "mode_specific_requirements": mode_requirements,
        "output_rule": (
            "Return one or more scenarios only for this reviewed opportunity. Use the schema parameter names listed in mode_specific_requirements. "
            "A computable parameterized scenario must include conservative, central, and ambitious values when source-supported; otherwise return not_computable."
        ),
    }


def _database_presearch_for_requirement(
    requirement: dict[str, Any],
    *,
    project: str | None,
    database: str | None,
) -> dict[str, Any]:
    terms = _database_presearch_terms(requirement)
    status = _presearch_database_status(project=project, database=database)
    if not status.get("available"):
        return {
            "target_id": requirement.get("target_id") or requirement.get("scenario_id") or requirement.get("opportunity_family_id"),
            "opportunity_family_id": requirement.get("opportunity_family_id"),
            "search_terms": terms,
            "database_status": status,
            "candidate_count": 0,
            "accepted_candidate_count": 0,
            "accepted_candidates": [],
            "rejected_candidates": [],
            "note": "database pre-search unavailable; use source-backed parameterization if database mapping is not possible",
        }
    candidates = _presearch_candidates(terms, project=project, database=database)
    accepted = _presearch_accept_candidates(requirement, candidates)
    return {
        "target_id": requirement.get("target_id") or requirement.get("scenario_id") or requirement.get("opportunity_family_id"),
        "opportunity_family_id": requirement.get("opportunity_family_id"),
        "target_scope": requirement.get("target_scope"),
        "target_material": requirement.get("target_material"),
        "candidate_calculation_modes": requirement.get("candidate_calculation_modes") or [],
        "search_terms": terms,
        "database_status": status,
        "candidate_count": len(candidates),
        "accepted_candidate_count": len(accepted),
        "accepted_candidates": accepted[:12],
        "rejected_candidates": candidates[:12] if not accepted else [],
        "note": (
            "direct database candidates found; downstream system will still check functional/mechanism compatibility"
            if accepted
            else "no direct database candidate found in pre-search; a source-claimed parameter route may still be computable"
        ),
    }


def _database_presearch_terms(requirement: dict[str, Any]) -> list[str]:
    terms: list[str] = []
    for value in requirement.get("database_search_terms") or []:
        value = str(value or "").strip()
        if value:
            terms.append(value)
    for key in ["target_material", "target_product"]:
        value = str(requirement.get(key) or "").strip()
        if value:
            terms.append(value)
    for rid in requirement.get("linked_records") or []:
        if not isinstance(rid, dict):
            continue
        for key in ["flow_name", "provider_name", "reference_product"]:
            value = str(rid.get(key) or "").strip()
            if value:
                terms.append(value)
    text = _blob(
        requirement.get("review_rationale"),
        requirement.get("planner_evidence_or_data_needed"),
        requirement.get("required_parameter_roles"),
        requirement.get("target_material"),
    )
    if "electricity" in text:
        terms.extend(["renewable electricity", "wind electricity", "hydro electricity", "photovoltaic electricity"])
    if any(x in text for x in ["recycled", "secondary", "scrap"]):
        target = str(requirement.get("target_material") or "").strip()
        terms.extend([f"recycled {target}".strip(), f"secondary {target}".strip()])
    if any(x in text for x in ["bio-based", "bio based", "biomass"]):
        target = str(requirement.get("target_material") or "").strip()
        terms.extend([f"bio-based {target}".strip(), f"biomass {target}".strip()])
    if any(x in text for x in ["biomethane", "biogas"]):
        terms.extend(["biomethane", "biogas"])
    if "hydrogen" in text:
        terms.extend(["hydrogen, gaseous", "hydrogen production, electrolysis"])
    if any(x in text for x in ["rail", "ship", "transport", "freight"]):
        terms.extend(["transport, freight, train", "transport, freight, sea", "transport, freight, lorry"])
    if any(x in text for x in ["sodium hydroxide", "naoh", "chlor-alkali", "membrane"]):
        terms.extend(["sodium hydroxide membrane cell", "chlor-alkali electrolysis membrane cell"])
    return [t for t in dict.fromkeys(terms) if t and t.lower() not in {"material", "fuel", "transport", "process inputs"}][:20]


def _presearch_database_status(*, project: str | None, database: str | None) -> dict[str, Any]:
    if not database:
        database = "ecoinvent-3.9.1-cutoff"
    try:
        import bw2data as bd

        if project:
            bd.projects.set_current(project)
        if database not in bd.databases:
            return {
                "available": False,
                "reason": "brightway_database_not_registered_in_project",
                "project": project,
                "database": database,
            }
        db = bd.Database(database)
        return {"available": len(db) > 0, "project": project, "database": database, "activity_count": len(db)}
    except Exception as exc:
        return {
            "available": False,
            "reason": f"brightway_database_status_error:{type(exc).__name__}:{exc}",
            "project": project,
            "database": database,
        }


def _presearch_candidates(terms: list[str], *, project: str | None, database: str | None) -> list[dict[str, Any]]:
    if not database:
        database = "ecoinvent-3.9.1-cutoff"
    if not terms:
        return []
    try:
        import bw2data as bd

        if project:
            bd.projects.set_current(project)
        db = bd.Database(database)
        norm_terms = [str(t).lower() for t in terms if str(t).strip()]
        rows: list[dict[str, Any]] = []
        for act in db:
            text = " | ".join(str(act.get(k, "")).lower() for k in ["name", "reference product", "location", "unit"])
            score = 0.0
            for term in norm_terms:
                if term in text:
                    score += 100.0
                for token in [t for t in term.replace(",", " ").split() if len(t) > 2]:
                    if token in text:
                        score += 8.0
            if score <= 0:
                continue
            rows.append({
                "activity_id": act.get("code"),
                "database": act.get("database"),
                "name": act.get("name"),
                "reference_product": act.get("reference product"),
                "location": act.get("location"),
                "unit": act.get("unit"),
                "score": score,
            })
        rows.sort(key=lambda r: (-float(r.get("score") or 0), str(r.get("name") or "")))
        return rows[:80]
    except Exception as exc:
        return [{"status": "database_search_error", "error": f"{type(exc).__name__}: {exc}"}]


def _presearch_accept_candidates(requirement: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    target_scope = str(requirement.get("target_scope") or "").lower()
    text = _blob(
        requirement.get("target_material"),
        requirement.get("review_rationale"),
        requirement.get("required_parameter_roles"),
        requirement.get("candidate_calculation_modes"),
        requirement.get("planner_evidence_or_data_needed"),
    )
    out: list[dict[str, Any]] = []
    for candidate in candidates:
        if candidate.get("status") == "database_search_error":
            continue
        cand_text = _blob(candidate.get("name"), candidate.get("reference_product"), candidate.get("location"), candidate.get("unit"))
        if _has_any(text, ["electricity", "grid", "power"]):
            if "electricity" not in cand_text:
                continue
            if _has_any(cand_text, ["wind", "hydro", "photovoltaic", "solar", "renewable"]):
                out.append(candidate)
                continue
        if target_scope == "transport_service" or _has_any(text, ["transport", "freight", "rail", "ship", "lorry"]):
            if "transport" in cand_text:
                out.append(candidate)
                continue
        if _has_any(text, ["biomethane", "biogas"]):
            if _has_any(cand_text, ["biomethane", "biogas"]):
                out.append(candidate)
                continue
        if _has_any(text, ["hydrogen"]):
            if "hydrogen" in cand_text:
                out.append(candidate)
                continue
        if _has_any(text, ["recycled", "secondary", "scrap"]):
            if _has_any(cand_text, ["recycled", "secondary", "scrap"]):
                out.append(candidate)
                continue
        if target_scope in {"product_composition", "production_route"}:
            target_tokens = [t for t in str(requirement.get("target_material") or "").lower().replace(",", " ").split() if len(t) > 3]
            if target_tokens and any(token in cand_text for token in target_tokens):
                out.append(candidate)
                continue
        if not out and len(out) < 3 and float(candidate.get("score") or 0) >= 100:
            out.append(candidate)
    return out[:20]


def _presearch_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "target_id": row.get("target_id"),
            "database_available": (row.get("database_status") or {}).get("available"),
            "candidate_count": row.get("candidate_count"),
            "accepted_candidate_count": row.get("accepted_candidate_count"),
            "search_terms": row.get("search_terms"),
            "note": row.get("note"),
        }
        for row in rows
    ]


def _reviews_needing_targeted_parameterization(
    reviews: list[dict[str, Any]],
    scenarios: list[OptimizationScenario],
) -> list[dict[str, Any]]:
    if not reviews:
        return []
    by_id = {s.scenario_id: s for s in scenarios}
    by_family: dict[str, list[OptimizationScenario]] = {}
    for scenario in scenarios:
        family = str(scenario.opportunity_family_id or scenario.scenario_family_id or "")
        if family:
            by_family.setdefault(family, []).append(scenario)

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for review in reviews:
        if not isinstance(review, dict):
            continue
        status = _enum(
            review.get("status"),
            {"selected", "rejected", "data_gap", "merged", "added_by_llm"},
            "data_gap",
        )
        if status not in {"selected", "merged", "added_by_llm"}:
            continue
        fid = str(review.get("opportunity_family_id") or "").strip()
        related_ids = [
            str(x)
            for x in (review.get("related_scenario_ids") or []) + (review.get("missing_related_scenario_ids") or [])
            if x
        ]
        candidates = [by_id[sid] for sid in related_ids if sid in by_id]
        if fid:
            candidates.extend(by_family.get(fid, []))
        candidates = _dedupe_candidate_scenarios(candidates)
        incomplete = [
            s for s in candidates
            if _scenario_requires_targeted_retry(s)
        ]
        if candidates and not incomplete:
            continue
        key = fid or "|".join(related_ids) or str(len(out))
        if key in seen:
            continue
        seen.add(key)
        retry_review = dict(review)
        retry_review["targeted_retry_reason"] = (
            "no_materialized_scenario_for_selected_review"
            if not candidates
            else "strategy_level_parameter_retry_needed"
        )
        retry_review["materialized_scenario_ids_before_retry"] = [s.scenario_id for s in candidates]
        retry_review["strategy_retry_scenario_ids"] = [s.scenario_id for s in incomplete]
        out.append(retry_review)
    return out


def _scenario_requires_targeted_retry(scenario: OptimizationScenario) -> bool:
    mode = str(scenario.calculation_mode or "")
    if mode == "not_computable":
        return _scenario_has_any_parameter_or_source_signal(scenario)
    if mode in {"amount_scaling", "ratio_replacement", "fuel_switch", "transport_switch", "external_factor"}:
        return not _scenario_has_complete_parameter_package(scenario)
    return False


def _run_strategy_parameterization_batch(
    *,
    case_model: dict[str, Any],
    targets: list[dict[str, Any]],
    presearch_rows: list[dict[str, Any]],
    model: str | None,
    label_prefix: str,
    planning_context: dict[str, Any] | None = None,
) -> tuple[list[OptimizationScenario], dict[str, Any]]:
    coupled_requested = planning_context is not None and bool(re.search(
        r'热泵|heat\s+pump', json.dumps(planning_context.get('expert_submission_verbatim') or {},
                                      ensure_ascii=False), re.I))
    payload = {
        "task": (
            "Parameterize existing LCA optimization strategy skeletons after database pre-search. "
            "Do not invent new unrelated strategies and do not decide final computability. "
            "For each strategy, return the same scenario_id with the best system-usable calculation_mode and complete parameter package where source claims support it. "
            "If a direct database candidate is available, you may keep database_replacement and use database_search_terms; still document mechanism, functional equivalence, and boundary logic. "
            "If no direct database candidate is available but a source-supported replacement share plus relative impact reduction, substitute intensity ratio, or absolute substitute GWP/intensity is available, return a parameterized ratio_replacement, fuel_switch, transport_switch, or external_factor scenario. "
            "For parameterized strategies, provide conservative, central, and ambitious values when source-supported. Do not use hidden model defaults. "
            "If source claims do not support a required parameter role, keep the strategy visible as calculation_mode='not_computable' with evidence_gaps/source_requirements. "
            "External source claims are recorded, not verified; set source_verification='not_performed' and human_review_required=true. "
            "The downstream system will decide final computability after checking parameters, foreground records, database mapping, and methodology compliance."
        ),
        "case": {
            "product_name": case_model.get("product_name"),
            "functional_unit": case_model.get("functional_unit"),
            "system_boundary": case_model.get("system_boundary"),
            "baseline_total_impact": case_model.get("baseline_total_impact"),
            "impact_unit": case_model.get("impact_unit"),
        },
        "foreground_records": _record_context(case_model),
        "strategy_parameterization_targets": targets,
        "database_presearch_context": presearch_rows,
        "required_output_schema": _targeted_parameterization_output_schema(),
    }
    if planning_context is not None:
        payload["hitl_feedback_context"] = planning_context
        if coupled_requested:
            row_schema = payload['required_output_schema']['scenarios'][0]
            row_schema['calculation_mode'] += '|coupled_energy_balance'
            row_schema['parameter_set'] = {'coupled_energy_balance':{
                'fuel_record_id':'baseline gas ID','electricity_record_id':'baseline electricity ID',
                'combustion_record_ids':['all linked baseline combustion IDs']}}
        payload["task"] += (
            " This is an explicitly authorized HITL exploratory replan. "
            "System-retrieved values, transparent derivations, and explicit system assumptions are allowed "
            "where the expert has not fixed a value. Preserve the intervention, explicit expert ranges, "
            "functional unit, identities, and physically correct parameter denominators. "
            "Missing independent verification is a warning, not a reason to withhold a usable exploratory plan. "
            "Repair the actual supplied engine errors. You may split one request into disjoint material-specific "
            "child scenarios with IDs parent_id__suffix; every required hotspot must be covered. "
            "Use ONLY documented calculation modes. Every numeric assumption needs a completion_ledger entry "
            "per interval, with origin, reference, rationale, unit and denominator; never label an inferred "
            "value as expert-provided or a model source claim as retrieved text. "
            "Do not embed the full expert text, this prompt, or all case records in scenario text fields; "
            "those fields drive engine semantic scope matching. Keep them precise for the affected material. "
            "Unresolved source claims remain not_performed, human_review_required=true. "
            "Do not write expert approval or scientific acceptance."
        )
        payload["required_output_schema"]["completion_ledger"] = [{
            "scenario_id": "exact returned scenario ID", "parameter": "assumption name",
            "interval": "conservative|central|ambitious", "value": "numeric", "unit": "unit",
            "origin": "expert_provided|system_retrieved|system_derived|system_assumption|system_source_claim",
            "source_reference": "immutable expert field, actual retrieved source ID/URL, derivation, or explicit assumption",
            "rationale": "what was supplied and why; no invented measurement",
            "denominator": "affected_record_cradle_to_gate_gwp|affected_record_quantity|other exact basis",
            "verification_status": "not_performed",
        }]
    strategy_search_context = _llm_evidence_context(
        label=f"{label_prefix}.evidence_context",
        task=(
            "Collect source-backed evidence notes for parameterizing existing LCA optimization strategy skeletons. "
            "Focus on the required replacement, amount-reduction, fuel-switch, transport, or external-factor parameters."
        ),
        payload=payload,
        model=model,
        max_tokens_env="OPTIMIZATION_STRATEGY_EVIDENCE_MAX_TOKENS",
        max_tokens_default="1000",
    )
    payload["search_context"] = strategy_search_context
    if planning_context is not None:
        # Keep detailed candidate records on disk, but bound the prompt and
        # place actionable feedback after evidence so it is not buried.
        for row in payload["database_presearch_context"]:
            for key in ("candidates", "accepted_candidates", "rejected_candidates"):
                if isinstance(row.get(key), list):
                    row[key] = row[key][:10]
        payload["hitl_feedback_context"] = payload.pop("hitl_feedback_context")
        trace = os.environ.get("OPTIMIZATION_PLANNER_TRACE_PATH")
        if trace:
            write_json(Path(trace).parent / "actual_parameterizer_payload.json", payload)
    strategy_json_search = _live_json_search_enabled("OPTIMIZATION_STRATEGY_JSON_ENABLE_SEARCH")
    data = _call_llm_json_traced(
        label=label_prefix,
        system_prompt="You are an LCA strategy parameterizer. Return strict JSON only.",
        payload=payload,
        model=model,
        enable_search=strategy_json_search,
        require_web_sources=strategy_json_search,
        timeout=int(os.environ.get("LLM_TIMEOUT_SECONDS", "240")),
        max_tokens=int(os.environ.get("OPTIMIZATION_STRATEGY_JSON_MAX_TOKENS", "8000" if planning_context is not None else "4000")),
    )
    data, synthesis_audit = _synthesize_scenario_json_if_needed(
        data,
        payload=payload,
        model=model,
        expected="materializer",
        reason="source_enabled_strategy_parameterizer_response_missing_scenario_schema",
    )

    if planning_context is not None and os.environ.get("OPTIMIZATION_PLANNER_TRACE_PATH"):
        write_json(Path(os.environ["OPTIMIZATION_PLANNER_TRACE_PATH"]).parent / "raw_parameterizer_response.json", data)
    raw_rows = _scenario_rows_from_llm_data(data)
    retries, row_errors = _scenarios_from_llm_rows(raw_rows, generated_by="llm_strategy_parameterizer",
        allow_coupled_energy=coupled_requested)
    for retry in retries:
        _normalize_targeted_parameter_sources(retry)
    audit = {
        "requested": True,
        "status": "ok" if retries else "no_valid_scenarios",
        "strategy_count": len(targets),
        "strategy_ids": [str(t.get("scenario_id") or "") for t in targets],
        "raw_scenario_count": len(raw_rows),
        "returned_scenario_count": len(retries),
        "returned_scenario_ids": [s.scenario_id for s in retries],
        "database_presearch_summary": _presearch_summary(presearch_rows),
        "response_keys": sorted(str(k) for k in data.keys())[:30],
        "json_repair_applied": bool(data.get("_json_repair_applied")),
        "policy": "every_incomplete_strategy_is_retried_after_database_presearch; llm_not_computable_is_not_final_system_computability",
    }
    if planning_context is not None:
        audit["hitl_completion_ledger"] = data.get("completion_ledger") or []
        audit["hitl_exploratory_replanning"] = True
    if synthesis_audit.get("requested"):
        audit["json_synthesis_recovery"] = synthesis_audit
    if row_errors:
        audit["scenario_row_errors"] = row_errors[:20]
    if data.get("status") == "llm_json_error":
        audit["status"] = "json_error"
        audit["raw"] = str(data.get("raw") or "")[:2000]
        audit["repair_raw"] = str(data.get("repair_raw") or "")[:2000]
    return retries, audit


def _parameterize_incomplete_strategies(
    *,
    case_model: dict[str, Any],
    opportunity_space: list[dict[str, Any]],
    scenarios: list[OptimizationScenario],
    model: str | None,
    llm_enabled: bool = True,
    project: str | None,
    database: str | None,
) -> tuple[list[OptimizationScenario], dict[str, Any]]:
    """Run the second LLM pass at scenario granularity.

    The planner is allowed to be uncertain, but its computability label is not
    final. Any selected strategy that lacks a complete source-backed parameter
    package is retried with database pre-search context. This avoids the old
    family-level skip where one computable sibling hid other strategies in the
    same opportunity family.
    """
    targets = _strategies_needing_parameterization(case_model, opportunity_space, scenarios)
    if not targets:
        return scenarios, {"requested": False, "reason": "all_strategies_have_complete_parameter_or_are_true_data_gaps"}

    presearch_rows = [
        _database_presearch_for_requirement(target.get("parameter_requirements") or {}, project=project, database=database)
        for target in targets
    ]
    if not llm_enabled:
        return scenarios, {
            "requested": True,
            "status": "skipped_llm_disabled",
            "strategy_count": len(targets),
            "strategy_ids": [str(t.get("scenario_id") or "") for t in targets],
            "database_presearch_summary": _presearch_summary(presearch_rows),
            "policy": "strategy_level_parameterization_requires_llm_enabled; system_contract_audit_still_runs",
        }

    try:
        retries, audit = _run_strategy_parameterization_batch(
            case_model=case_model,
            targets=targets,
            presearch_rows=presearch_rows,
            model=model,
            label_prefix="strategy.parameterization",
        )
    except Exception as exc:
        if not _is_transient_llm_transport_error(exc) or not _env_bool("OPTIMIZATION_STRATEGY_BATCH_RETRY_ON_TRANSPORT_ERROR", True):
            return scenarios, {
                "requested": True,
                "status": "error",
                "strategy_count": len(targets),
                "strategy_ids": [str(t.get("scenario_id") or "") for t in targets],
                "database_presearch_summary": _presearch_summary(presearch_rows),
                "error": f"{type(exc).__name__}: {exc}",
            }

        fallback_batch_size = max(1, int(os.environ.get("OPTIMIZATION_STRATEGY_FALLBACK_BATCH_SIZE", "1")))
        batch_audits = []
        batch_errors = []
        collected: list[OptimizationScenario] = []
        for start in range(0, len(targets), fallback_batch_size):
            batch_targets = targets[start : start + fallback_batch_size]
            batch_presearch = presearch_rows[start : start + fallback_batch_size]
            batch_index = (start // fallback_batch_size) + 1
            try:
                batch_retries, batch_audit = _run_strategy_parameterization_batch(
                    case_model=case_model,
                    targets=batch_targets,
                    presearch_rows=batch_presearch,
                    model=model,
                    label_prefix=f"strategy.parameterization.batch_{batch_index}",
                )
                batch_audit["batch_index"] = batch_index
                collected.extend(batch_retries)
                batch_audits.append(batch_audit)
            except Exception as batch_exc:
                batch_errors.append({
                    "batch_index": batch_index,
                    "strategy_ids": [str(t.get("scenario_id") or "") for t in batch_targets],
                    "error": f"{type(batch_exc).__name__}: {batch_exc}",
                })
                batch_audits.append({
                    "requested": True,
                    "status": "error",
                    "batch_index": batch_index,
                    "strategy_ids": [str(t.get("scenario_id") or "") for t in batch_targets],
                    "error": f"{type(batch_exc).__name__}: {batch_exc}",
                })

        if not collected:
            return scenarios, {
                "requested": True,
                "status": "error",
                "strategy_count": len(targets),
                "strategy_ids": [str(t.get("scenario_id") or "") for t in targets],
                "database_presearch_summary": _presearch_summary(presearch_rows),
                "error": f"{type(exc).__name__}: {exc}",
                "transport_retry_recovery": {
                    "requested": True,
                    "status": "error",
                    "mode": "batch_fallback_after_transport_error",
                    "fallback_batch_size": fallback_batch_size,
                    "batches": batch_audits,
                },
            }

        merged = _merge_parameter_retry_scenarios(scenarios, collected)
        return merged, {
            "requested": True,
            "status": "partial_ok" if batch_errors else "ok",
            "strategy_count": len(targets),
            "strategy_ids": [str(t.get("scenario_id") or "") for t in targets],
            "returned_scenario_count": len(collected),
            "returned_scenario_ids": [s.scenario_id for s in collected],
            "database_presearch_summary": _presearch_summary(presearch_rows),
            "transport_retry_recovery": {
                "requested": True,
                "status": "partial_ok" if batch_errors else "ok",
                "mode": "batch_fallback_after_transport_error",
                "trigger_error": f"{type(exc).__name__}: {exc}",
                "fallback_batch_size": fallback_batch_size,
                "batches": batch_audits,
                "batch_errors": batch_errors,
            },
            "policy": "transport-failed bulk strategy parameterization is retried in smaller batches to preserve source-backed scenario coverage",
        }

    merged = _merge_parameter_retry_scenarios(scenarios, retries)
    return merged, audit


def _strategies_needing_parameterization(
    case_model: dict[str, Any],
    opportunity_space: list[dict[str, Any]],
    scenarios: list[OptimizationScenario],
) -> list[dict[str, Any]]:
    opportunities_by_id = {
        str(o.get("opportunity_family_id") or ""): o
        for o in opportunity_space
        if isinstance(o, dict)
    }
    out: list[dict[str, Any]] = []
    for scenario in scenarios:
        if scenario.generated_by.startswith("deterministic") and scenario.calculation_mode != "not_computable":
            continue
        if scenario.generated_by in {"llm_strategy_parameterizer", "llm_opportunity_parameter_retry"}:
            continue
        if not _strategy_requires_parameterizer_retry(scenario):
            continue
        review = _review_from_strategy(case_model, scenario, opportunities_by_id)
        requirements = _parameter_requirements_for_strategy(case_model=case_model, scenario=scenario, review=review)
        out.append({
            "scenario_id": scenario.scenario_id,
            "name": scenario.name,
            "description": scenario.description,
            "generated_by": scenario.generated_by,
            "initial_calculation_mode": scenario.calculation_mode,
            "initial_not_computable_reason": scenario.not_computable_reason,
            "intervention_level": scenario.intervention_level,
            "target_scope": scenario.target_scope,
            "target_product": scenario.target_product,
            "target_material": scenario.target_material,
            "opportunity_family_id": scenario.opportunity_family_id or scenario.scenario_family_id,
            "affected_record_ids": scenario.affected_record_ids,
            "mechanism": scenario.mechanism,
            "assumptions": scenario.assumptions,
            "database_search_terms": scenario.database_search_terms,
            "selection_rationale": scenario.selection_rationale,
            "hotspot_basis": scenario.hotspot_basis,
            "technical_feasibility_rationale": scenario.technical_feasibility_rationale,
            "parameter_basis": scenario.parameter_basis,
            "evidence_packets": scenario.evidence_packets,
            "evidence_gaps": scenario.evidence_gaps,
            "source_requirements": scenario.source_requirements,
            "methodology_claims": scenario.methodology_claims,
            "expected_boundary_change": scenario.expected_boundary_change,
            "allocation_assumption": scenario.allocation_assumption,
            "functional_equivalence_claim": scenario.functional_equivalence_claim,
            "retry_reason": _strategy_retry_reason(scenario),
            "parameter_requirements": requirements,
        })
    return out


def _strategy_requires_parameterizer_retry(scenario: OptimizationScenario) -> bool:
    mode = str(scenario.calculation_mode or "")
    if mode == "database_replacement":
        return False
    if mode == "not_computable":
        return _scenario_has_any_parameter_or_source_signal(scenario)
    if mode in {"amount_scaling", "ratio_replacement", "fuel_switch", "transport_switch", "external_factor"}:
        return not _scenario_has_complete_parameter_package(scenario)
    return False


def _scenario_has_any_parameter_or_source_signal(scenario: OptimizationScenario) -> bool:
    if scenario.assumptions:
        return True
    if scenario.database_search_terms:
        return True
    if scenario.evidence_packets:
        return True
    if scenario.evidence_gaps or scenario.source_requirements:
        return True
    text = _scenario_full_text(scenario)
    return _has_any(text, [
        "replace",
        "replacement",
        "recycled",
        "bio-based",
        "bio based",
        "switch",
        "transport",
        "fuel",
        "efficiency",
        "reduction",
        "substitute",
        "intensity",
        "gwp",
        "kg co2",
        "co2-eq",
    ])


def _strategy_retry_reason(scenario: OptimizationScenario) -> str:
    if scenario.calculation_mode == "not_computable":
        if scenario.assumptions:
            return "llm_declared_not_computable_but_parameter_assumptions_exist"
        return "llm_declared_not_computable_before_system_database_and_parameter_audit"
    if not _scenario_has_numeric_assumption(scenario):
        return "parameterized_mode_missing_numeric_parameter"
    if not _scenario_has_parameter_source_claim(scenario):
        return "parameterized_mode_missing_source_claim"
    return "parameter_package_incomplete"


def _review_from_strategy(
    case_model: dict[str, Any],
    scenario: OptimizationScenario,
    opportunities_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    fid = str(scenario.opportunity_family_id or scenario.scenario_family_id or "").strip()
    opportunity = opportunities_by_id.get(fid, {})
    return {
        "opportunity_family_id": fid,
        "status": scenario.opportunity_review_status or "selected",
        "rationale": scenario.opportunity_review_rationale or scenario.selection_rationale or scenario.description,
        "related_scenario_ids": [scenario.scenario_id],
        "evidence_or_data_needed": list(dict.fromkeys([
            *[str(x) for x in scenario.evidence_gaps or []],
            *[str(x) for x in scenario.source_requirements or []],
        ])),
        "opportunity_space_record": opportunity,
    }


def _parameter_requirements_for_strategy(
    *,
    case_model: dict[str, Any],
    scenario: OptimizationScenario,
    review: dict[str, Any],
) -> dict[str, Any]:
    row = _parameter_requirements_for_review(case_model=case_model, review=review)
    linked_ids = scenario.affected_record_ids or row.get("linked_record_ids") or []
    records_by_id = {str(r.get("record_id") or ""): r for r in case_model.get("records") or [] if isinstance(r, dict)}
    linked_records = [
        {
            "record_id": rid,
            "flow_name": records_by_id.get(rid, {}).get("flow_name"),
            "flow_class": records_by_id.get(rid, {}).get("flow_class"),
            "amount": records_by_id.get(rid, {}).get("amount"),
            "unit": records_by_id.get(rid, {}).get("unit"),
            "provider_name": records_by_id.get(rid, {}).get("provider_name"),
            "reference_product": records_by_id.get(rid, {}).get("reference_product"),
            "impact_share": records_by_id.get(rid, {}).get("impact_share"),
        }
        for rid in linked_ids
        if rid in records_by_id
    ]
    candidate_modes = _candidate_modes_for_strategy(scenario, row.get("candidate_calculation_modes") or [])
    mode_requirements = [_requirements_for_calculation_mode(mode, target_scope=str(scenario.target_scope or row.get("target_scope") or "foreground_exchange")) for mode in candidate_modes]
    row.update({
        "target_id": scenario.scenario_id,
        "scenario_id": scenario.scenario_id,
        "candidate_calculation_modes": candidate_modes,
        "target_scope": scenario.target_scope or row.get("target_scope"),
        "target_product": scenario.target_product or row.get("target_product"),
        "target_material": scenario.target_material or row.get("target_material"),
        "linked_record_ids": linked_ids,
        "linked_records": linked_records or row.get("linked_records") or [],
        "review_requested_scenario_ids": [scenario.scenario_id],
        "database_search_terms": scenario.database_search_terms,
        "required_parameter_roles": _merge_requirement_lists(mode_requirements, "required_parameter_roles"),
        "required_source_roles": _merge_requirement_lists(mode_requirements, "required_source_roles"),
        "required_methodology_claims": _merge_requirement_lists(mode_requirements, "required_methodology_claims"),
        "mode_specific_requirements": mode_requirements,
        "existing_assumption_names": [str(a.get("name") or "") for a in scenario.assumptions if isinstance(a, dict)],
        "output_rule": (
            "Return the same scenario_id. Do not use calculation_mode='not_computable' when the scenario has enough source-claimed parameters "
            "for one of the candidate modes; system computability will be decided downstream."
        ),
    })
    return row


def _candidate_modes_for_strategy(scenario: OptimizationScenario, fallback: list[str]) -> list[str]:
    mode = str(scenario.calculation_mode or "")
    if mode != "not_computable":
        return [mode]
    text = _scenario_full_text(scenario)
    target_scope = str(scenario.target_scope or "")
    out: list[str] = []
    if target_scope == "transport_service" or _has_any(text, ["transport", "freight", "lorry", "rail", "ship", "tkm", "mode shift"]):
        out.extend(["transport_switch", "amount_scaling", "external_factor"])
    if target_scope == "energy_system" or _has_any(text, ["fuel", "natural gas", "biomethane", "biogas", "hydrogen", "heat", "steam", "coal"]):
        out.extend(["fuel_switch", "external_factor"])
    if target_scope in {"product_composition", "production_route"} or _has_any(text, ["recycled", "secondary", "bio-based", "bio based", "route", "feedstock", "chemical recycling", "substitute"]):
        out.extend(["ratio_replacement", "database_replacement", "external_factor"])
    if _has_any(text, ["efficiency", "yield", "dosage", "consumption", "reduction", "lightweight"]):
        out.extend(["amount_scaling", "external_factor"])
    out.extend(str(x) for x in fallback or [])
    out.append("external_factor")
    return list(dict.fromkeys([x for x in out if x in {"amount_scaling", "database_replacement", "ratio_replacement", "fuel_switch", "transport_switch", "external_factor"}]))


def _dedupe_candidate_scenarios(scenarios: list[OptimizationScenario]) -> list[OptimizationScenario]:
    out: list[OptimizationScenario] = []
    seen: set[str] = set()
    for scenario in scenarios:
        if scenario.scenario_id in seen:
            continue
        seen.add(scenario.scenario_id)
        out.append(scenario)
    return out


def _scenario_has_complete_parameter_package(scenario: OptimizationScenario) -> bool:
    mode = str(scenario.calculation_mode or "")
    if mode == "not_computable":
        inferred = _infer_parameterized_mode_from_scenario_dict(scenario.to_dict())
        if inferred == "not_computable":
            return False
        data = scenario.to_dict()
        data["calculation_mode"] = inferred
        scenario = OptimizationScenario(**data)
        mode = inferred
    if mode == "database_replacement":
        return bool(scenario.database_search_terms or scenario.affected_record_ids)
    if mode not in {"amount_scaling", "ratio_replacement", "fuel_switch", "transport_switch", "external_factor"}:
        return False
    if not (_scenario_has_numeric_assumption(scenario) and _scenario_has_parameter_source_claim(scenario)):
        return False
    if mode in {"ratio_replacement", "fuel_switch", "transport_switch"}:
        names = {
            str(a.get("name") or "").lower()
            for a in scenario.assumptions
            if isinstance(a, dict)
        }
        has_ratio = any(
            name == "replacement_ratio"
            or name in {"energy_replacement_share", "mode_shift_share"}
            or name.endswith("replacement_ratio")
            or name.endswith("replacement_share")
            or name.endswith("shift_share")
            for name in names
        )
        has_factor = any(
            name in {
                "relative_impact_reduction_percent",
                "impact_reduction_percent",
                "substitute_reduction_percent",
                "replacement_reduction_percent",
                "relative_ghg_reduction_percent",
                "ghg_reduction_percent",
                "substitute_intensity_ratio",
                "relative_intensity_ratio",
                "replacement_intensity_ratio",
                "substitute_unit_impact_ratio",
                "relative_unit_impact_ratio",
            }
            or name.endswith("impact_reduction_percent")
            or name.endswith("intensity_reduction_percent")
            or name.endswith("intensity_ratio")
            or name.endswith("unit_impact_ratio")
            or _is_absolute_substitute_intensity_name(name)
            for name in names
        )
        return has_ratio and has_factor
    return True


def _scenario_has_numeric_assumption(scenario: OptimizationScenario) -> bool:
    for assumption in scenario.assumptions:
        if not isinstance(assumption, dict):
            continue
        if _coerce_numeric_list(assumption.get("values")):
            return True
        if _coerce_numeric_list([assumption.get("parameter_value")]):
            return True
        parameter_set = assumption.get("parameter_set") if isinstance(assumption.get("parameter_set"), dict) else {}
        for value in parameter_set.values():
            if isinstance(value, dict):
                value = value.get("value") if value.get("value") is not None else value.get("parameter_value")
            if _coerce_numeric_list([value]):
                return True
    return False


def _scenario_has_parameter_source_claim(scenario: OptimizationScenario) -> bool:
    for assumption in scenario.assumptions:
        if not isinstance(assumption, dict):
            continue
        if str(
            assumption.get("source_claim")
            or assumption.get("citation_or_url")
            or assumption.get("source")
            or ""
        ).strip():
            return True
        parameter_set = assumption.get("parameter_set") if isinstance(assumption.get("parameter_set"), dict) else {}
        for value in parameter_set.values():
            if isinstance(value, dict) and str(value.get("source_claim") or "").strip():
                return True
    return False


def _coerce_numeric_list(values: Any) -> list[float]:
    if not isinstance(values, list):
        values = [values]
    out: list[float] = []
    for value in values:
        try:
            out.append(float(value))
        except Exception:
            pass
    return out


def _candidate_modes_from_review(review: dict[str, Any], opportunity: dict[str, Any]) -> list[str]:
    text = _review_full_text(review, opportunity)
    if "transport" in text or "freight" in text or "logistics" in text:
        return ["transport_switch", "amount_scaling"]
    if any(x in text for x in ["fuel", "heat", "steam", "natural gas", "biomethane", "hydrogen", "lhv", "hhv"]):
        return ["fuel_switch", "external_factor"]
    if any(x in text for x in ["recycled", "secondary", "content", "composition", "scrap"]):
        return ["ratio_replacement", "external_factor"]
    if any(x in text for x in ["route", "technology", "bio-based", "bio based", "process pathway"]):
        return ["database_replacement", "ratio_replacement", "external_factor"]
    if any(x in text for x in ["electricity", "renewable", "grid", "power"]):
        return ["database_replacement"]
    return ["amount_scaling", "external_factor"]


def _requirements_for_calculation_mode(mode: str, *, target_scope: str) -> dict[str, Any]:
    base = {
        "calculation_mode": mode,
        "target_scope": target_scope,
        "required_common_fields": [
            "affected_record_ids from foreground_records or linked_record_ids",
            "selection_rationale tied to hotspot contribution",
            "hotspot_basis identifying records/stages/shares",
            "technical_feasibility_rationale",
            "parameter_basis",
            "evidence_packets with evidence type and source claim",
            "methodology_claims",
            "functional_equivalence_claim",
        ],
        "required_source_roles": [
            "source_basis explaining source type",
            "source_claim with DOI, URL, report/standard/EPD/supplier title, or explicit expert-assumption claim",
            "source_verification='not_performed'",
            "human_review_required=true",
            "uncertainty_note",
        ],
    }
    if mode == "amount_scaling":
        return {
            **base,
            "schema_parameter_names": ["reduction_percent"],
            "required_parameter_roles": [
                "foreground exchange reduction percent or consumption reduction percent",
                "conservative/central/ambitious reduction values, if supported",
            ],
            "required_methodology_claims": [
                "functional unit is preserved",
                "same product/service output after input intensity reduction",
                "amount reduction is a foreground process change rather than an upstream supplier claim",
            ],
        }
    if mode == "ratio_replacement":
        return {
            **base,
            "schema_parameter_names": ["replacement_ratio", "relative_impact_reduction_percent", "substitute_intensity_ratio"],
            "required_parameter_roles": [
                "replacement or recycled/secondary content ratio",
                "substitute-vs-baseline impact reduction percent or substitute intensity ratio unless a direct database substitute is expected",
                "conservative/central/ambitious values, if supported",
            ],
            "required_methodology_claims": [
                "functional equivalence and quality constraints",
                "allocation/cut-off/substitution/avoided-burden treatment",
                "system boundary change type",
            ],
        }
    if mode == "fuel_switch":
        return {
            **base,
            "schema_parameter_names": ["energy_replacement_share", "replacement_ratio", "relative_impact_reduction_percent", "substitute_intensity_ratio"],
            "required_parameter_roles": [
                "energy-equivalent fuel or heat-service replacement share",
                "heating-value or service-equivalence basis when applicable",
                "substitute-vs-baseline impact reduction percent or substitute intensity ratio unless a direct database substitute is expected",
                "conservative/central/ambitious values, if supported",
            ],
            "required_methodology_claims": [
                "energy or heat-service equivalence",
                "biogenic carbon, leakage, and allocation treatment where applicable",
                "same functional unit after fuel switch",
            ],
        }
    if mode == "transport_switch":
        return {
            **base,
            "schema_parameter_names": ["mode_shift_share", "replacement_ratio", "relative_impact_reduction_percent", "substitute_intensity_ratio", "reduction_percent"],
            "required_parameter_roles": [
                "transport service share shifted, distance reduction, or tkm reduction",
                "mode split, distance, load factor, or tkm basis",
                "substitute-vs-baseline impact reduction percent or substitute intensity ratio unless a direct database substitute is expected",
                "conservative/central/ambitious values, if supported",
            ],
            "required_methodology_claims": [
                "same delivered material service",
                "transport distance, mode, load factor, or tkm basis is stated",
                "no double counting with sourcing/material substitution",
            ],
        }
    if mode == "external_factor":
        return {
            **base,
            "schema_parameter_names": ["external_reduction_percent", "replacement_ratio", "relative_impact_reduction_percent", "substitute_intensity_ratio"],
            "required_parameter_roles": [
                "source-claimed direct reduction factor, or replacement share paired with relative impact reduction/intensity ratio",
                "scope to which the external factor applies",
                "conservative/central/ambitious values, if supported",
            ],
            "required_methodology_claims": [
                "external factor boundary is compatible or clearly qualified",
                "functional unit remains comparable",
                "allocation and system expansion implications are stated",
            ],
        }
    if mode == "database_replacement":
        return {
            **base,
            "schema_parameter_names": ["replacement_ratio"],
            "required_parameter_roles": [
                "database search terms for a mechanism-based substitute",
                "replacement ratio only if less than full substitution is claimed",
            ],
            "required_source_roles": [
                "database candidate or search term evidence",
                "non-geographic technical mechanism for the replacement",
            ],
            "required_methodology_claims": [
                "functional equivalence or compatible reference product",
                "not a pure same-product geography/provider swap",
            ],
        }
    return {
        **base,
        "schema_parameter_names": [],
        "required_parameter_roles": ["explain why this opportunity cannot currently be parameterized"],
        "required_methodology_claims": ["state missing data, boundary, mapping, or source requirement"],
    }


def _merge_requirement_lists(rows: list[dict[str, Any]], key: str) -> list[str]:
    merged: list[str] = []
    for row in rows:
        merged.extend(str(x) for x in row.get(key) or [] if x)
    return list(dict.fromkeys(merged))


def _targeted_parameterization_output_schema() -> dict[str, Any]:
    return {
        "scenarios": [
            {
                "scenario_id": "snake_case_id, preferably copied from related_scenario_ids when provided",
                "name": "short scenario name",
                "description": "technical scenario description",
                "intervention_level": "process|material|energy|transport|circularity|system",
                "target_scope": "foreground_exchange|intermediate_material|product_composition|production_route|energy_system|transport_service|external_literature_factor|system",
                "target_product": "case product or product family",
                "target_material": "target material, fuel, transport service, route, or process input",
                "opportunity_family_id": "copied from reviews_to_parameterize",
                "affected_record_ids": ["row id from foreground_records"],
                "mechanism": "physical mechanism",
                "calculation_mode": "amount_scaling|database_replacement|ratio_replacement|fuel_switch|transport_switch|external_factor|not_computable",
                "evidence_level": "database_exact|database_proxy|literature_parameter|assumption_only",
                "result_layer": "strict|scenario|exploratory",
                "boundary_risk": "low|medium|high",
                "assumptions": [
                    {
                        "name": "one of the schema_parameter_names required for the chosen calculation_mode",
                        "values": ["conservative numeric value", "central numeric value", "ambitious numeric value"],
                        "parameter_value": "central numeric value",
                        "unit": "percent|fraction|other explicit unit",
                        "parameter_set": {
                            "conservative": {"parameter_name": "same as name", "value": "numeric", "unit": "percent|fraction", "source_basis": "source type", "source_claim": "DOI/URL/report/standard/EPD/supplier/expert claim"},
                            "central": {"parameter_name": "same as name", "value": "numeric", "unit": "percent|fraction", "source_basis": "source type", "source_claim": "DOI/URL/report/standard/EPD/supplier/expert claim"},
                            "ambitious": {"parameter_name": "same as name", "value": "numeric", "unit": "percent|fraction", "source_basis": "source type", "source_claim": "DOI/URL/report/standard/EPD/supplier/expert claim"}
                        },
                        "source_basis": "named source, industry practice, supplier data, literature/report, standard/EPD, or explicit expert assumption",
                        "source_claim": "specific DOI/URL/report/standard/EPD/supplier source or explicit expert-assumption claim",
                        "source_verification": "not_performed",
                        "human_review_required": True,
                        "uncertainty_note": "why the range is uncertain"
                    }
                ],
                "database_search_terms": ["candidate terms if database mapping is relevant"],
                "scenario_family_id": "shared family id",
                "pathway_id": "technical pathway id",
                "methodology_claims": {
                    "functional_unit_consistency": "pass|qualified|fail",
                    "system_boundary_consistency": "pass|qualified|fail",
                    "allocation_consistency": "not_applicable|pass|qualified|fail",
                    "functional_equivalence": "exact|qualified|weak|fail"
                },
                "expected_boundary_change": "none|foreground_substitution|foreground_and_recycling_boundary|route_change|system_expansion_or_credit",
                "allocation_assumption": "cut-off|substitution|avoided burden|allocation rule|not applicable|requires review",
                "functional_equivalence_claim": "claim that optimized system still provides same functional unit",
                "selection_rationale": "why selected for this case and hotspots",
                "hotspot_basis": "specific hotspot record/share/stage basis",
                "technical_feasibility_rationale": "technical feasibility or data-gap rationale",
                "parameter_basis": "why parameter package is complete or why it remains missing",
                "evidence_packets": [
                    {
                        "evidence_type": "baseline_hotspot|database_candidate|engineering_mechanism|mass_energy_logic|industry_practice|literature_or_report|standard_or_epd|supplier_data|expert_assumption|data_gap",
                        "source": "baseline_case_model|database_search_term|named report/article/standard/EPD/supplier source|expert_assumption",
                        "status": "available|proxy|assumption|missing|requires_verification",
                        "summary": "short auditable evidence statement",
                        "citation_or_url": "URL/DOI/source claim where available"
                    }
                ],
                "evidence_gaps": ["missing parameter/database/boundary evidence"],
                "source_requirements": ["what must be sourced before headline use"],
                "not_computable_reason": "required when calculation_mode is not_computable"
            }
        ]
    }


def _normalize_targeted_parameter_sources(scenario: OptimizationScenario) -> None:
    source_claims: list[str] = []
    for assumption in scenario.assumptions:
        if not isinstance(assumption, dict):
            continue
        claim = str(
            assumption.get("source_claim")
            or assumption.get("citation_or_url")
            or assumption.get("source")
            or ""
        ).strip()
        basis = str(assumption.get("source_basis") or assumption.get("source_type") or "").strip()
        if claim or basis:
            assumption["source_verification"] = "not_performed"
            assumption["human_review_required"] = True
        if claim:
            source_claims.append(claim)
        parameter_set = assumption.get("parameter_set") if isinstance(assumption.get("parameter_set"), dict) else {}
        for payload in parameter_set.values():
            if isinstance(payload, dict):
                nested_claim = str(payload.get("source_claim") or claim or "").strip()
                if nested_claim:
                    payload["source_verification"] = "not_performed"
                    payload["human_review_required"] = True
                    source_claims.append(nested_claim)
    if source_claims and not scenario.evidence_packets:
        claim = "; ".join(dict.fromkeys(source_claims))
        scenario.evidence_packets = [{
            "evidence_type": "literature_or_report",
            "source": claim,
            "status": "requires_verification",
            "summary": "Source claim supplied by targeted LLM parameterization; truth verification was not performed.",
            "citation_or_url": claim,
        }]


def _merge_parameter_retry_scenarios(
    existing: list[OptimizationScenario],
    retries: list[OptimizationScenario],
) -> list[OptimizationScenario]:
    out = list(existing)
    by_id = {scenario.scenario_id: idx for idx, scenario in enumerate(out)}
    for retry in retries:
        idx = by_id.get(retry.scenario_id)
        if idx is None:
            by_id[retry.scenario_id] = len(out)
            out.append(retry)
            continue
        current = out[idx]
        if _should_replace_with_parameter_retry(current, retry):
            out[idx] = retry
    return _dedupe_scenarios(out)


def _should_replace_with_parameter_retry(current: OptimizationScenario, retry: OptimizationScenario) -> bool:
    if retry.generated_by not in {"llm_opportunity_parameter_retry", "llm_strategy_parameterizer"}:
        return False
    if current.calculation_mode == "not_computable" and retry.calculation_mode != "not_computable":
        return True
    if current.calculation_mode == "not_computable" and retry.calculation_mode == "not_computable":
        if _scenario_has_complete_parameter_package(_with_system_mode_for_parameter_check(retry)):
            return True
    if not _scenario_has_complete_parameter_package(current) and _scenario_has_complete_parameter_package(retry):
        return True
    if current.generated_by == "opportunity_review_placeholder" and retry.generated_by in {"llm_opportunity_parameter_retry", "llm_strategy_parameterizer"}:
        return True
    return False


def _with_system_mode_for_parameter_check(scenario: OptimizationScenario) -> OptimizationScenario:
    if scenario.calculation_mode != "not_computable":
        return scenario
    data = scenario.to_dict()
    mode = _infer_parameterized_mode_from_scenario_dict(data)
    if mode == "not_computable":
        return scenario
    data["calculation_mode"] = mode
    return OptimizationScenario(**data)


def _uncovered_materialization_reviews(
    reviews: list[dict[str, Any]],
    scenarios: list[OptimizationScenario],
) -> list[dict[str, Any]]:
    valid_ids = {s.scenario_id for s in scenarios}
    by_family: dict[str, list[str]] = {}
    for scenario in scenarios:
        family = str(scenario.opportunity_family_id or scenario.scenario_family_id or "")
        if family:
            by_family.setdefault(family, []).append(scenario.scenario_id)

    out: list[dict[str, Any]] = []
    for review in reviews:
        if not isinstance(review, dict):
            continue
        status = _enum(
            review.get("status"),
            {"selected", "rejected", "data_gap", "merged", "added_by_llm"},
            "data_gap",
        )
        if status == "rejected":
            continue
        fid = str(review.get("opportunity_family_id") or "").strip()
        related = [str(x) for x in review.get("related_scenario_ids") or [] if x]
        missing_related = [str(x) for x in review.get("missing_related_scenario_ids") or [] if x]
        if any(sid in valid_ids for sid in related + missing_related):
            continue
        if fid and by_family.get(fid):
            continue
        out.append(review)
    return out


def _parameterized_scenario_from_review(
    *,
    case_model: dict[str, Any],
    review: dict[str, Any],
    existing_ids: set[str],
) -> OptimizationScenario | None:
    opportunity = review.get("opportunity_space_record") if isinstance(review.get("opportunity_space_record"), dict) else {}
    fid = str(review.get("opportunity_family_id") or opportunity.get("opportunity_family_id") or "").strip()
    status = _enum(
        review.get("status"),
        {"selected", "rejected", "data_gap", "merged", "added_by_llm"},
        "data_gap",
    )
    text = _review_full_text(review, opportunity)
    source_claim = _source_claim_from_review_text(text)
    if not source_claim:
        return None

    if _has_any(text, ["ccs", "carbon capture", "capture and storage", "amine scrubbing", "pre-combustion capture", "post-combustion"]):
        values = _extract_source_supported_percent_values(
            text,
            keywords=["capture", "ccs", "scrubbing", "abatement", "storage"],
            exclude_keywords=["impact share", "baseline impact", "accounts for", "contributes"],
        )
        if not values:
            return None
        affected = _direct_emission_record_ids(case_model)
        if not affected:
            return None
        sid = _review_scenario_id(review, fid, "ccs_system_parameterized_opportunity", existing_ids)
        return _scenario(
            sid,
            "Carbon capture and storage scenario",
            "Apply source-claimed carbon-capture reduction factors to compatible foreground CO2 emission records.",
            "process",
            affected,
            "source-claimed CO2 capture or abatement applied to foreground direct emissions",
            "external_factor",
            "literature_parameter",
            "scenario",
            "high",
            [_parameter_assumption(
                "external_reduction_percent",
                values,
                "percent",
                source_basis="LLM review cites CCS literature, reports, or industry sources",
                source_claim=source_claim,
                uncertainty_note="Fallback scenario recovered from LLM opportunity review because strict scenario materialization failed; capture energy penalty and storage boundary require human review.",
            )],
            ["carbon capture storage methanol", "post-combustion amine scrubbing CO2 capture"],
            generated_by="llm_review_parameter_fallback",
            selection_rationale=str(review.get("rationale") or ""),
            hotspot_basis=_fallback_hotspot_basis(case_model, affected),
            technical_feasibility_rationale=str(review.get("rationale") or ""),
            parameter_basis="Parameter values were parsed from explicit percentage ranges in the LLM opportunity review; no default percentage was added.",
            evidence_packets=_fallback_evidence_packets(review, source_claim, "literature_or_report"),
            evidence_gaps=[str(x) for x in review.get("evidence_or_data_needed") or []],
            source_requirements=[str(x) for x in review.get("evidence_or_data_needed") or []],
            scenario_family_id=fid or "process:direct_emission",
            pathway_id=f"{_sid(fid or sid)}_ccs",
            methodology_claims={
                "functional_unit_consistency": "qualified",
                "system_boundary_consistency": "qualified",
                "allocation_consistency": "not_applicable",
                "functional_equivalence": "qualified",
            },
            expected_boundary_change="foreground_substitution",
            allocation_assumption="not applicable",
            functional_equivalence_claim="The same methanol functional unit is assumed; additional CCS energy and storage burdens require review.",
            target_scope="external_literature_factor",
            target_product=str(case_model.get("product_name") or ""),
            target_material="foreground CO2 emissions",
            opportunity_family_id=fid,
            opportunity_review_status=status,
            opportunity_review_rationale=str(review.get("rationale") or ""),
        )

    if _has_any(text, ["co2-to-methanol", "co2 to methanol", "green h2", "green hydrogen", "bio-methanol", "biomethanol", "recycled carbon", "circular methanol"]):
        values = _extract_source_supported_percent_values(
            text,
            keywords=["reduce", "reduction", "gwp", "impact", "lower", "substitution", "substitute"],
            exclude_keywords=["impact share", "baseline impact", "accounts for", "contributes", "capture rate", "capture efficiency"],
        )
        if not values:
            return None
        affected = _route_level_record_ids(case_model, text, opportunity=opportunity)
        if not affected:
            return None
        sid = _review_scenario_id(review, fid, "route_level_external_factor", existing_ids)
        return _scenario(
            sid,
            "Route-level methanol decarbonization scenario",
            "Apply a source-claimed route-level GWP reduction factor to the affected foreground fuel/feedstock and emission scope.",
            "material",
            affected,
            "route-level external factor for recycled-carbon, CO2-derived, bio-based, or green-hydrogen methanol pathway",
            "external_factor",
            "literature_parameter",
            "scenario",
            "high",
            [_parameter_assumption(
                "external_reduction_percent",
                values,
                "percent",
                source_basis="LLM review cites route-level LCA reduction claim",
                source_claim=source_claim,
                uncertainty_note="Fallback scenario recovered from LLM opportunity review; route-level boundary, allocation, energy inputs, and functional equivalence require human review.",
            )],
            [],
            generated_by="llm_review_parameter_fallback",
            selection_rationale=str(review.get("rationale") or ""),
            hotspot_basis=_fallback_hotspot_basis(case_model, affected),
            technical_feasibility_rationale=str(review.get("rationale") or ""),
            parameter_basis="Route-level GWP reduction values were parsed from explicit LLM review text; no default percentage was added.",
            evidence_packets=_fallback_evidence_packets(review, source_claim, "literature_or_report"),
            evidence_gaps=[str(x) for x in review.get("evidence_or_data_needed") or []],
            source_requirements=[str(x) for x in review.get("evidence_or_data_needed") or []],
            scenario_family_id=fid or "production_route:methanol",
            pathway_id=f"{_sid(fid or sid)}_route_factor",
            methodology_claims={
                "functional_unit_consistency": "qualified",
                "system_boundary_consistency": "qualified",
                "allocation_consistency": "qualified",
                "functional_equivalence": "qualified",
            },
            expected_boundary_change="route_change",
            allocation_assumption="requires route-level allocation and carbon-source accounting review",
            functional_equivalence_claim="The same methanol functional unit is assumed, but product route and carbon source change require review.",
            target_scope="external_literature_factor",
            target_product=str(case_model.get("product_name") or ""),
            target_material=str(opportunity.get("target_material") or "methanol route"),
            opportunity_family_id=fid,
            opportunity_review_status=status,
            opportunity_review_rationale=str(review.get("rationale") or ""),
        )

    if _has_any(text, ["efficiency", "yield", "dosage", "heat integration", "catalyst", "pre-reforming", "consumption by"]):
        values = _extract_source_supported_percent_values(
            text,
            keywords=["reduce", "reduction", "improvement", "efficiency", "yield", "dosage", "consumption", "savings"],
            exclude_keywords=_non_reduction_percent_exclusions(),
        )
        if not values:
            return None
        sid = _review_scenario_id(review, fid, "process_efficiency_parameterized_opportunity", existing_ids)
        affected = _process_efficiency_record_ids(
            case_model,
            text,
            opportunity=opportunity,
            scenario_hint=_blob(
                sid,
                review.get("related_scenario_ids"),
                review.get("target_material"),
            ),
        )
        if not affected:
            return None
        return _scenario(
            sid,
            "Process efficiency or yield scenario",
            "Reduce source-claimed foreground input consumption or associated emissions while preserving the functional unit.",
            "process",
            affected,
            "foreground amount reduction through process efficiency, yield improvement, dosage reduction, or heat integration",
            "amount_scaling",
            "literature_parameter",
            "scenario",
            "medium",
            [_parameter_assumption(
                "reduction_percent",
                values,
                "percent",
                source_basis="LLM review cites industry benchmark, BAT, report, or literature parameter",
                source_claim=source_claim,
                uncertainty_note="Fallback scenario recovered from LLM opportunity review because strict scenario materialization failed; site-specific engineering feasibility requires review.",
            )],
            [],
            generated_by="llm_review_parameter_fallback",
            selection_rationale=str(review.get("rationale") or ""),
            hotspot_basis=_fallback_hotspot_basis(case_model, affected),
            technical_feasibility_rationale=str(review.get("rationale") or ""),
            parameter_basis="Parameter values were parsed from explicit percentage ranges in the LLM opportunity review; no default percentage was added.",
            evidence_packets=_fallback_evidence_packets(review, source_claim, "literature_or_report"),
            evidence_gaps=[str(x) for x in review.get("evidence_or_data_needed") or []],
            source_requirements=[str(x) for x in review.get("evidence_or_data_needed") or []],
            scenario_family_id=fid or "process:efficiency_or_yield",
            pathway_id=f"{_sid(fid or sid)}_efficiency",
            methodology_claims={
                "functional_unit_consistency": "qualified",
                "system_boundary_consistency": "qualified",
                "allocation_consistency": "not_applicable",
                "functional_equivalence": "qualified",
            },
            expected_boundary_change="foreground_substitution",
            allocation_assumption="not applicable",
            functional_equivalence_claim="The same functional unit is assumed because only foreground input intensity changes.",
            target_scope="foreground_exchange",
            target_product=str(case_model.get("product_name") or ""),
            target_material=str(opportunity.get("target_material") or "process inputs"),
            opportunity_family_id=fid,
            opportunity_review_status=status,
            opportunity_review_rationale=str(review.get("rationale") or ""),
        )

    return None


def _review_scenario_id(review: dict[str, Any], fid: str, default: str, existing_ids: set[str]) -> str:
    related = (
        [str(x) for x in review.get("missing_related_scenario_ids") or [] if x]
        + [str(x) for x in review.get("related_scenario_ids") or [] if x]
    )
    base = _sid(related[0] if related else f"{fid}_{default}")
    if base and base not in existing_ids:
        return base
    root = base or _sid(default)
    idx = 2
    while f"{root}_{idx}" in existing_ids:
        idx += 1
    return f"{root}_{idx}"


def _parameter_assumption(
    name: str,
    values: list[float],
    *,
    source_basis: str,
    source_claim: str,
    uncertainty_note: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": name,
        "values": values,
        "unit": "percent",
        "parameter_value": values[len(values) // 2],
        "source_basis": source_basis,
        "source_claim": source_claim,
        "source_verification": "not_performed",
        "human_review_required": True,
        "uncertainty_note": uncertainty_note,
    }
    if len(values) >= 3:
        payload["parameter_set"] = {
            "conservative": values[0],
            "central": values[1],
            "ambitious": values[2],
        }
    return payload


def _review_full_text(review: dict[str, Any], opportunity: dict[str, Any]) -> str:
    return _blob(
        review.get("opportunity_family_id"),
        review.get("status"),
        review.get("rationale"),
        " ".join(str(x) for x in review.get("evidence_or_data_needed") or []),
        opportunity.get("name"),
        opportunity.get("description"),
        opportunity.get("target_scope"),
        opportunity.get("target_material"),
        " ".join(str(x) for x in opportunity.get("evidence_or_data_needed") or []),
    )


def _extract_source_supported_percent_values(
    text: str,
    *,
    keywords: list[str],
    exclude_keywords: list[str] | None = None,
) -> list[float]:
    exclude_keywords = exclude_keywords or []
    candidates: list[tuple[int, float, float]] = []
    range_pattern = re.compile(
        r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*(?:-|–|—|to)\s*(\d+(?:\.\d+)?)\s*%",
        re.IGNORECASE,
    )
    for match in range_pattern.finditer(text):
        lo = float(match.group(1))
        hi = float(match.group(2))
        if lo > hi:
            lo, hi = hi, lo
        if not (0 <= lo <= 100 and 0 <= hi <= 100) or hi == 0:
            continue
        window = text[max(0, match.start() - 120): match.end() + 120]
        if any(term in window for term in exclude_keywords):
            continue
        if _percent_window_is_performance_level_not_reduction(window, keywords=keywords, percent_text=match.group(0)):
            continue
        if _percent_is_route_or_impact_factor(window) and not any(term in keywords for term in ["impact", "gwp", "substitution", "substitute"]):
            continue
        score = sum(1 for term in keywords if term in window)
        if score <= 0:
            continue
        candidates.append((score, lo, hi))
    if candidates:
        candidates.sort(key=lambda row: (row[0], row[2] - row[1]), reverse=True)
        _, lo, hi = candidates[0]
        central = (lo + hi) / 2.0
        return [lo, central, hi]

    plus_pattern = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*%\s*(?:\+|or more|and above)", re.IGNORECASE)
    plus_candidates: list[tuple[int, float]] = []
    for match in plus_pattern.finditer(text):
        value = float(match.group(1))
        if not (0 <= value <= 100):
            continue
        window = text[max(0, match.start() - 120): match.end() + 120]
        if any(term in window for term in exclude_keywords):
            continue
        if _percent_window_is_performance_level_not_reduction(window, keywords=keywords, percent_text=match.group(0)):
            continue
        score = sum(1 for term in keywords if term in window)
        if score <= 0:
            continue
        plus_candidates.append((score, value))
    if plus_candidates:
        plus_candidates.sort(key=lambda row: row[0], reverse=True)
        return [plus_candidates[0][1]]
    return []


def _percent_window_is_performance_level_not_reduction(
    window: str,
    *,
    keywords: list[str],
    percent_text: str = "",
) -> bool:
    text = str(window or "").lower()
    if any(term in keywords for term in ["impact", "gwp", "substitution", "substitute", "capture", "abatement"]):
        return False
    local = text
    if percent_text:
        needle = str(percent_text or "").lower()
        idx = text.find(needle)
        if idx >= 0:
            local = text[max(0, idx - 70): idx + len(needle) + 70]
    percent_fragment = re.escape(str(percent_text or "").lower())
    if percent_fragment:
        if re.search(percent_fragment + r"\s*(?:yield|efficiency|conversion|purity|grade)(?!\s+improv)", local):
            return True
        if re.search(r"(?:yield|efficiency|conversion|purity|grade)\s+(?:level|range|is|are|was|reaches|reached|can reach|already|currently|typical|typically|modern|reported|at|of|around|about|approximately)\s*(?:of\s*)?" + percent_fragment, local):
            return True
    values = _numbers_from_percent_fragment(percent_text)
    if values and max(values) >= 80 and any(term in local for term in ["yield", "efficiency", "conversion", "purity", "grade"]):
        if not _percent_local_has_explicit_reduction_claim(local):
            return True
    performance_terms = [
        "conversion efficiency",
        "conversion rate",
        "polymerization conversion",
        "polymerisation conversion",
        "yield reaches",
        "yield is",
        "efficiency reaches",
        "efficiency is",
        "purity",
        "grade",
    ]
    if any(term in text for term in performance_terms):
        return True
    if re.search(r"(?:efficiency|yield|conversion)\s+(?:in|of|at|around|about|approximately|typically|can reach|reaches|is)\s*\d", text):
        return True
    return False


def _numbers_from_percent_fragment(percent_text: str) -> list[float]:
    out: list[float] = []
    for raw in re.findall(r"\d+(?:\.\d+)?", str(percent_text or "")):
        try:
            out.append(float(raw))
        except Exception:
            pass
    return out


def _percent_local_has_explicit_reduction_claim(local: str) -> bool:
    text = str(local or "").lower()
    return bool(
        re.search(r"(?:reduc(?:e|ed|tion|ing)|decreas(?:e|ed|ing)|savings?|saved|cut|lower(?:ed)?|less|avoid(?:ed)?|abat(?:e|ement))[^.;:]{0,60}\d+(?:\.\d+)?\s*%", text)
        or re.search(r"\d+(?:\.\d+)?\s*%[^.;:]{0,40}(?:reduc(?:e|ed|tion|ing)|decreas(?:e|ed|ing)|savings?|saved|cut|lower(?:ed)?|less|avoid(?:ed)?|abat(?:e|ement))", text)
    )


def _non_reduction_percent_exclusions() -> list[str]:
    return [
        "impact share",
        "baseline impact",
        "accounts for",
        "contributes",
        "composition",
        "content",
        "purity",
        "by weight",
        "wt%",
        "wt %",
        "mass fraction",
        "contains",
        "comprises",
        "constitutes",
        "polymer grade",
        "polymerization conversion",
        "product specification",
    ]


def _source_claim_from_review_text(text: str) -> str:
    claims: list[str] = []
    for match in re.finditer(r"https?://[^\s,;)\]]+", text):
        claims.append(match.group(0).rstrip("."))
    for match in re.finditer(r"\b10\.\d{4,9}/[-._;()/:a-z0-9]+\b", text, re.IGNORECASE):
        claims.append(f"doi:{match.group(0).rstrip('.')}")

    acronym_claims = re.findall(r"\b[A-Z][A-Z0-9&/-]{2,}\b", text)
    for claim in acronym_claims:
        if claim not in {"CO2", "GJ", "LHV", "HHV", "SMR", "BAT"}:
            claims.append(claim)
    for pattern in [
        r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\s+Institute\b",
        r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\s+Agency\b",
        r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\s+Association\b",
        r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\s+Council\b",
    ]:
        for match in re.finditer(pattern, text):
            claims.append(match.group(0))

    if not claims:
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            lower = sentence.lower()
            if any(term in lower for term in ["doi", "report", "literature", "benchmark", "standard", "documented", "industry source"]):
                if _sentence_is_data_gap_not_source_claim(lower):
                    continue
                clean = sentence.strip()
                if clean:
                    claims.append(f"LLM source claim: {clean[:400]}")
                    break
    return "; ".join(dict.fromkeys(claims))


def _sentence_is_data_gap_not_source_claim(lower_sentence: str) -> bool:
    text = str(lower_sentence or "").lower()
    negative_markers = [
        "data gap",
        "data_gap",
        "cannot",
        "can't",
        "not available",
        "not found",
        "missing",
        "requires",
        "required",
        "require ",
        "needed",
        "need ",
        "without",
        "cannot be assumed",
        "cannot be generalized",
        "cannot be generalised",
    ]
    positive_source_markers = [
        "documents",
        "documented",
        "reports ",
        "reported ",
        "provides",
        "states",
        "gives",
        "measured",
        "published",
    ]
    return any(marker in text for marker in negative_markers) and not any(marker in text for marker in positive_source_markers)


def _direct_emission_record_ids(case_model: dict[str, Any]) -> list[str]:
    records = [r for r in case_model.get("records") or [] if isinstance(r, dict) and _is_hotspot(case_model, r)]
    biosphere: list[str] = []
    flow_class_direct: list[str] = []
    for record in records:
        text = _record_text(record)
        exchange_type = str(record.get("exchange_type") or "").lower()
        flow_class = str(record.get("flow_class") or "").lower()
        if exchange_type == "biosphere" and _has_any(text, ["carbon dioxide", "co2", "methane", "emission"]):
            biosphere.append(str(record.get("record_id")))
        elif flow_class == "direct_emission" and _has_any(text, ["carbon dioxide", "co2", "methane", "emission"]):
            flow_class_direct.append(str(record.get("record_id")))
    out = biosphere or flow_class_direct
    return [rid for rid in out if rid]


def _process_efficiency_record_ids(
    case_model: dict[str, Any],
    text: str,
    *,
    opportunity: dict[str, Any],
    scenario_hint: str = "",
) -> list[str]:
    linked = [str(x) for x in opportunity.get("linked_record_ids") or [] if x]
    records = [
        r for r in case_model.get("records") or []
        if isinstance(r, dict)
        and _is_hotspot(case_model, r)
        and (not linked or str(r.get("record_id")) in linked)
    ]
    hinted = _process_efficiency_records_matching_hint(records, scenario_hint)
    if hinted:
        return hinted
    allow_credit = _has_any(_blob(text, scenario_hint), ["credit", "avoided", "co-product", "coproduct", "export"])
    selected: list[str] = []
    if _has_any(text, ["natural gas", "fuel", "heat", "steam", "reformer", "boiler"]):
        for record in records:
            if _process_efficiency_skip_record(record, allow_credit=allow_credit):
                continue
            family = _record_family(record)
            record_text = _record_text(record)
            if family == "fuel" and not _has_any(record_text, ["water", "cooling water"]):
                selected.append(str(record.get("record_id")))
            elif str(record.get("exchange_type") or "").lower() == "biosphere" and _has_any(record_text, ["carbon dioxide", "co2"]):
                selected.append(str(record.get("record_id")))
    elif _has_any(text, ["dosage", "chemical", "additive", "material", "yield", "input"]):
        for record in records:
            if _process_efficiency_skip_record(record, allow_credit=allow_credit):
                continue
            if _record_family(record) == "material":
                selected.append(str(record.get("record_id")))
    if not selected:
        for record in records:
            if _process_efficiency_skip_record(record, allow_credit=allow_credit):
                continue
            if _record_family(record) in {"material", "fuel"}:
                selected.append(str(record.get("record_id")))
    return [rid for rid in dict.fromkeys(selected) if rid]


def _process_efficiency_records_matching_hint(records: list[dict[str, Any]], scenario_hint: str) -> list[str]:
    hint = _blob(scenario_hint)
    if not hint:
        return []
    allow_credit = _has_any(hint, ["credit", "avoided", "co-product", "coproduct", "export"])
    phrases = [
        ("forest_residue", ["forest", "residue"]),
        ("forest residue", ["forest", "residue"]),
        ("wood_chip", ["wood", "chip"]),
        ("wood chip", ["wood", "chip"]),
        ("diethanolamine", ["diethanolamine"]),
        ("dea", ["diethanolamine", "ethanolamine"]),
        ("steam", ["steam"]),
        ("natural_gas", ["natural gas"]),
        ("natural gas", ["natural gas"]),
    ]
    selected: list[str] = []
    for record in records:
        if _process_efficiency_skip_record(record, allow_credit=allow_credit):
            continue
        record_text = _record_text(record)
        if any(marker in hint and all(term in record_text for term in terms) for marker, terms in phrases):
            selected.append(str(record.get("record_id")))
            continue
        hint_terms = _process_efficiency_hint_terms(hint)
        if hint_terms and any(term in record_text for term in hint_terms):
            selected.append(str(record.get("record_id")))
    return [rid for rid in dict.fromkeys(selected) if rid]


def _process_efficiency_hint_terms(hint: str) -> list[str]:
    generic = {
        "process",
        "efficiency",
        "yield",
        "optimization",
        "optimisation",
        "scenario",
        "opportunity",
        "parameterized",
        "parameterised",
        "amount",
        "scaling",
        "input",
        "reduction",
        "material",
    }
    out = []
    for term in re.split(r"[^a-z0-9]+", hint):
        if len(term) < 4 or term in generic:
            continue
        out.append(term)
    return out


def _process_efficiency_skip_record(record: dict[str, Any], *, allow_credit: bool) -> bool:
    if _record_is_water_service(record):
        return True
    if allow_credit:
        return False
    text = _record_text(record)
    rid = str(record.get("record_id") or "").lower()
    if "source_credit" in rid or _has_any(text, ["credit", "avoided", "exported", "displacement credit"]):
        return True
    try:
        if float(record.get("amount")) < 0:
            return True
    except Exception:
        pass
    try:
        if float(record.get("impact")) < 0:
            return True
    except Exception:
        pass
    return False


def _fallback_hotspot_basis(case_model: dict[str, Any], affected_record_ids: list[str]) -> str:
    records = {str(r.get("record_id") or ""): r for r in case_model.get("records") or [] if isinstance(r, dict)}
    parts = []
    for rid in affected_record_ids:
        record = records.get(rid)
        if not record:
            continue
        parts.append(f"{rid} {record.get('flow_name')} impact_share={record.get('impact_share')}")
    return "; ".join(parts)


def _fallback_evidence_packets(review: dict[str, Any], source_claim: str, evidence_type: str) -> list[dict[str, Any]]:
    packets = [
        {
            "evidence_type": evidence_type,
            "source": source_claim,
            "status": "requires_verification",
            "summary": "Source claim copied from LLM opportunity review; truth verification was not performed.",
            "citation_or_url": source_claim,
        }
    ]
    rationale = str(review.get("rationale") or "")
    if rationale:
        packets.append({
            "evidence_type": "engineering_mechanism",
            "source": "llm_opportunity_review",
            "status": "requires_verification",
            "summary": rationale,
            "citation_or_url": "",
        })
    return packets


def _reviews_needing_scenario_materialization(
    opportunity_reviews: list[dict[str, Any]],
    *,
    opportunity_space: list[dict[str, Any]],
    existing_scenarios: list[OptimizationScenario],
) -> list[dict[str, Any]]:
    if not opportunity_reviews:
        return []
    valid_ids = {s.scenario_id for s in existing_scenarios}
    scenarios_by_family: dict[str, list[str]] = {}
    for scenario in existing_scenarios:
        family = scenario.opportunity_family_id or scenario.scenario_family_id
        if family:
            scenarios_by_family.setdefault(str(family), []).append(scenario.scenario_id)
    opportunities_by_id = {
        str(o.get("opportunity_family_id") or ""): o
        for o in opportunity_space
        if isinstance(o, dict)
    }
    missing: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in opportunity_reviews:
        if not isinstance(row, dict):
            continue
        fid = str(row.get("opportunity_family_id") or "").strip()
        status = _enum(
            row.get("status"),
            {"selected", "rejected", "data_gap", "merged", "added_by_llm"},
            "data_gap",
        )
        if status == "rejected":
            continue
        related_raw = [str(x) for x in row.get("related_scenario_ids") or []]
        related = [sid for sid in related_raw if sid in valid_ids]
        family_related = scenarios_by_family.get(fid, []) if fid else []
        missing_related = [sid for sid in related_raw if sid and sid not in valid_ids]
        if related and not missing_related:
            continue
        if family_related and not related_raw:
            continue
        key = fid or "|".join(related_raw) or str(len(missing))
        if key in seen:
            continue
        seen.add(key)
        opportunity = opportunities_by_id.get(fid, {})
        missing.append({
            "opportunity_family_id": fid,
            "status": status,
            "rationale": str(row.get("rationale") or ""),
            "related_scenario_ids": related_raw,
            "existing_related_scenario_ids": related or family_related,
            "missing_related_scenario_ids": missing_related,
            "evidence_or_data_needed": [str(x) for x in row.get("evidence_or_data_needed") or []],
            "opportunity_space_record": opportunity,
        })
    return missing


def _reconcile_materialized_scenarios_with_reviews(
    scenarios: list[OptimizationScenario],
    *,
    missing_reviews: list[dict[str, Any]],
    case_model: dict[str, Any],
) -> list[OptimizationScenario]:
    if not scenarios or not missing_reviews:
        return scenarios
    unresolved = [r for r in missing_reviews if isinstance(r, dict)]
    out: list[OptimizationScenario] = []
    for scenario in scenarios:
        review = _best_review_for_materialized_scenario(scenario, unresolved)
        if review:
            _fill_scenario_from_review(scenario, review, case_model=case_model)
        out.append(scenario)
    return out


def _best_review_for_materialized_scenario(
    scenario: OptimizationScenario,
    reviews: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not reviews:
        return None
    if scenario.opportunity_family_id:
        for review in reviews:
            if scenario.opportunity_family_id == str(review.get("opportunity_family_id") or ""):
                return review
    sid = scenario.scenario_id
    for review in reviews:
        raw_ids = [str(x) for x in review.get("related_scenario_ids") or []]
        missing_ids = [str(x) for x in review.get("missing_related_scenario_ids") or []]
        if sid in raw_ids or sid in missing_ids:
            return review
    scenario_text = _blob(
        scenario.scenario_id,
        scenario.name,
        scenario.description,
        scenario.mechanism,
        scenario.target_material,
    )
    scored: list[tuple[int, dict[str, Any]]] = []
    for review in reviews:
        score = _review_match_score(scenario_text, review)
        if score > 0:
            scored.append((score, review))
    if scored:
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[0][1]
    return reviews[0] if len(reviews) == 1 else None


def _review_match_score(scenario_text: str, review: dict[str, Any]) -> int:
    fid = str(review.get("opportunity_family_id") or "").lower()
    opportunity = review.get("opportunity_space_record") if isinstance(review.get("opportunity_space_record"), dict) else {}
    target_scope = str(opportunity.get("target_scope") or "").lower()
    target_material = str(opportunity.get("target_material") or "").lower()
    name = str(opportunity.get("name") or "").lower()
    score = 0
    families = [
        ("electricity", ["electricity", "grid", "power", "renewable"]),
        ("fuel", ["fuel", "coal", "natural gas", "gas", "biomass", "biogas", "boiler", "steam", "heat"]),
        ("transport", ["transport", "freight", "rail", "road", "ship", "lorry", "distance", "logistics"]),
        ("efficiency_or_yield", ["efficiency", "yield", "dosage", "retention", "chemical", "energy", "steam", "water", "sludge"]),
        ("direct_emission", ["emission", "capture", "abatement", "methane", "co2", "so2", "nox"]),
        ("product_composition", ["recycled", "content", "composition", "secondary", "scrap", "fiber", "fibre", "pulp"]),
        ("production_route", ["route", "production", "process", "pulp", "tc f", "tcf", "enzyme", "membrane", "bio"]),
    ]
    haystack = _blob(fid, target_scope, target_material, name)
    for label, terms in families:
        if label in haystack and any(term in scenario_text for term in terms):
            score += 5
    for token in re.split(r"[^a-z0-9]+", _blob(fid, target_material, name)):
        if len(token) >= 4 and token in scenario_text:
            score += 1
    return score


def _fill_scenario_from_review(
    scenario: OptimizationScenario,
    review: dict[str, Any],
    *,
    case_model: dict[str, Any],
) -> None:
    opportunity = review.get("opportunity_space_record") if isinstance(review.get("opportunity_space_record"), dict) else {}
    fid = str(review.get("opportunity_family_id") or opportunity.get("opportunity_family_id") or "")
    if fid and not scenario.opportunity_family_id:
        scenario.opportunity_family_id = fid
    if fid and not scenario.scenario_family_id:
        scenario.scenario_family_id = fid
    if not scenario.opportunity_review_status:
        scenario.opportunity_review_status = str(review.get("status") or "")
    if not scenario.opportunity_review_rationale:
        scenario.opportunity_review_rationale = str(review.get("rationale") or "")
    if not scenario.selection_rationale:
        scenario.selection_rationale = str(review.get("rationale") or "")
    if not scenario.evidence_gaps:
        scenario.evidence_gaps = [str(x) for x in review.get("evidence_or_data_needed") or []]
    if not scenario.source_requirements:
        scenario.source_requirements = [str(x) for x in review.get("evidence_or_data_needed") or []]
    if opportunity:
        if not scenario.target_scope or scenario.target_scope == "foreground_exchange":
            scenario.target_scope = str(opportunity.get("target_scope") or scenario.target_scope or "foreground_exchange")
        if not scenario.target_product:
            scenario.target_product = str(opportunity.get("target_product") or "")
        if not scenario.target_material:
            scenario.target_material = str(opportunity.get("target_material") or "")
        if (not scenario.intervention_level or scenario.intervention_level == "system") and opportunity.get("intervention_level"):
            scenario.intervention_level = _enum(
                opportunity.get("intervention_level"),
                {"process", "material", "energy", "transport", "circularity", "system"},
                scenario.intervention_level or "system",
            )
    if not scenario.affected_record_ids:
        scenario.affected_record_ids = _derive_materialized_affected_records(
            scenario,
            opportunity=opportunity,
            case_model=case_model,
        )
    if scenario.calculation_mode == "not_computable" and not scenario.mechanism:
        scenario.mechanism = _mechanism_from_review_or_scenario(scenario, review, opportunity)


def _derive_materialized_affected_records(
    scenario: OptimizationScenario,
    *,
    opportunity: dict[str, Any],
    case_model: dict[str, Any],
) -> list[str]:
    linked = [str(x) for x in opportunity.get("linked_record_ids") or [] if x]
    records_by_id = {str(r.get("record_id") or ""): r for r in case_model.get("records") or [] if isinstance(r, dict)}
    text = _blob(
        scenario.scenario_id,
        scenario.name,
        scenario.description,
        scenario.mechanism,
        scenario.target_scope,
        scenario.target_material,
        scenario.opportunity_family_id,
    )
    scope = str(scenario.target_scope or opportunity.get("target_scope") or "").lower()
    if linked:
        if scope in {"product_composition", "production_route"}:
            scoped = [
                rid for rid in linked
                if rid in records_by_id
                and _materialized_record_matches_scope(records_by_id[rid], text, scope)
            ]
            if scoped:
                return scoped
        if scope == "energy_system":
            if _has_any(text, ["electricity", "grid", "power", "renewable"]):
                return [rid for rid in linked if rid in records_by_id and _record_family(records_by_id[rid]) == "electricity"]
            fuels = [rid for rid in linked if rid in records_by_id and _record_family(records_by_id[rid]) == "fuel"]
            if fuels:
                return fuels
        if scope == "transport_service":
            return [rid for rid in linked if rid in records_by_id and _record_family(records_by_id[rid]) == "transport"]
        if scope == "foreground_exchange":
            scoped = [rid for rid in linked if rid in records_by_id and _materialized_record_matches_scope(records_by_id[rid], text, scope)]
            return scoped or linked
        return linked
    candidates = list(records_by_id.values())
    selected = [
        str(r.get("record_id"))
        for r in candidates
        if _materialized_record_matches_scope(r, text, scope)
    ]
    return selected


def _materialized_record_matches_scope(record: dict[str, Any], scenario_text: str, scope: str) -> bool:
    family = _record_family(record)
    text = _record_text(record)
    if scope == "transport_service" or _has_any(scenario_text, ["transport", "freight", "rail", "lorry", "tkm", "logistics"]):
        return family == "transport"
    if scope == "energy_system":
        if _has_any(scenario_text, ["electricity", "grid", "power", "renewable"]):
            return family == "electricity"
        return family == "fuel"
    if _has_any(scenario_text, ["fuel", "coal", "natural gas", "biogas", "biomass", "boiler", "steam", "heat"]):
        return family == "fuel"
    if _has_any(scenario_text, ["retention", "homopolymer", "chemical", "dosage", "additive"]):
        return family == "material" and _has_any(text, ["retention aid", "chemicals, paper production", "chemical", "additive"])
    if _has_any(scenario_text, ["pulp", "fiber", "fibre", "ctmp", "kraft", "deink", "yield", "broke"]):
        return family == "material" and _has_any(text, ["pulp", "fiber", "fibre", "deink", "kraft", "thermomechanical"])
    if _has_any(scenario_text, ["sludge", "water treatment", "wastewater"]):
        return _has_any(text, ["water treatment", "sludge", "chemical oxygen demand", "bod", "cod"])
    if _has_any(scenario_text, ["material", "recycled", "secondary", "scrap", "production route", "route"]):
        return family == "material"
    return family == "material"


def _mechanism_from_review_or_scenario(
    scenario: OptimizationScenario,
    review: dict[str, Any],
    opportunity: dict[str, Any],
) -> str:
    text = _blob(scenario.description, review.get("rationale"), opportunity.get("description"))
    if _has_any(text, ["dosage", "retention", "chemical"]):
        return "foreground chemical dosage or retention-aid consumption reduction"
    if _has_any(text, ["yield", "fiber", "fibre", "broke", "pulp"]):
        return "foreground fibre or pulp input reduction through yield improvement"
    if _has_any(text, ["steam", "heat", "boiler", "fuel"]):
        return "foreground fuel or heat service reduction or switch"
    if _has_any(text, ["transport", "freight", "rail", "distance"]):
        return "foreground transport service mode or distance optimization"
    if _has_any(text, ["electricity", "energy"]):
        return "foreground electricity demand reduction or low-carbon supply"
    return "technical opportunity retained for exploratory review because calculation binding is incomplete"


def _scenarios_from_llm_rows(
    raw_rows: list[dict[str, Any]],
    *,
    generated_by: str,
    allow_coupled_energy: bool = False,
) -> tuple[list[OptimizationScenario], list[dict[str, Any]]]:
    scenarios: list[OptimizationScenario] = []
    errors: list[dict[str, Any]] = []
    for index, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            continue
        try:
            row = _normalize_llm_scenario_row(row)
            scenarios.append(_scenario(
                _sid(row.get("scenario_id") or row.get("name") or "llm_scenario"),
                str(row.get("name") or row.get("scenario_id") or "LLM scenario"),
                str(row.get("description") or ""),
                _enum(row.get("intervention_level"), {"process", "material", "energy", "transport", "circularity", "system"}, "system"),
                [str(x) for x in row.get("affected_record_ids") or []],
                str(row.get("mechanism") or ""),
                _enum(row.get("calculation_mode"), {"amount_scaling", "database_replacement", "ratio_replacement", "fuel_switch", "transport_switch", "external_factor", "not_computable"} | ({'coupled_energy_balance'} if allow_coupled_energy else set()), "not_computable"),
                _enum(row.get("evidence_level"), {"database_exact", "database_proxy", "literature_parameter", "assumption_only"}, "assumption_only"),
                _enum(row.get("result_layer"), {"strict", "scenario", "exploratory"}, "exploratory"),
                _enum(row.get("boundary_risk"), {"low", "medium", "high"}, "high"),
                row.get("assumptions") if isinstance(row.get("assumptions"), list) else [],
                [str(x) for x in row.get("database_search_terms") or []],
                generated_by=generated_by,
                selection_rationale=str(row.get("selection_rationale") or ""),
                hotspot_basis=str(row.get("hotspot_basis") or ""),
                technical_feasibility_rationale=str(row.get("technical_feasibility_rationale") or ""),
                parameter_basis=str(row.get("parameter_basis") or ""),
                evidence_packets=row.get("evidence_packets") if isinstance(row.get("evidence_packets"), list) else [],
                evidence_gaps=[str(x) for x in row.get("evidence_gaps") or []],
                source_requirements=[str(x) for x in row.get("source_requirements") or []],
                scenario_family_id=str(row.get("scenario_family_id") or ""),
                pathway_id=str(row.get("pathway_id") or ""),
                parameter_set=row.get("parameter_set") if isinstance(row.get("parameter_set"), dict) else {},
                methodology_claims=row.get("methodology_claims") if isinstance(row.get("methodology_claims"), dict) else {},
                expected_boundary_change=str(row.get("expected_boundary_change") or ""),
                allocation_assumption=str(row.get("allocation_assumption") or ""),
                functional_equivalence_claim=str(row.get("functional_equivalence_claim") or ""),
                target_scope=_enum(
                    row.get("target_scope"),
                    {"foreground_exchange", "intermediate_material", "product_composition", "production_route", "energy_system", "transport_service", "external_literature_factor", "system"},
                    _infer_target_scope(row),
                ),
                target_product=str(row.get("target_product") or ""),
                target_material=str(row.get("target_material") or ""),
                opportunity_family_id=str(row.get("opportunity_family_id") or row.get("scenario_family_id") or ""),
                opportunity_review_status=str(row.get("opportunity_review_status") or ""),
                opportunity_review_rationale=str(row.get("opportunity_review_rationale") or ""),
                not_computable_reason=str(row.get("not_computable_reason") or ""),
            ))
        except Exception as exc:
            errors.append({
                "index": index,
                "scenario_id": str(row.get("scenario_id") or row.get("name") or ""),
                "error": f"{type(exc).__name__}: {exc}",
            })
    return scenarios, errors


def _normalize_llm_scenario_row(row: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(row)
    mode = str(normalized.get("calculation_mode") or "").lower()
    if mode == "not_computable":
        inferred = _infer_parameterized_mode_from_scenario_dict(normalized)
        if inferred != "not_computable":
            normalized["calculation_mode"] = inferred
            normalized["parameter_basis"] = _append_note(
                normalized.get("parameter_basis"),
                "LLM declared not_computable, but the row contains a source-claimed parameter package; final computability is deferred to system contract and mapping audit.",
            )
            normalized["evidence_gaps"] = [
                *[str(x) for x in normalized.get("evidence_gaps") or []],
                "initial_llm_not_computable_claim_retained_for_audit",
            ]
            mode = inferred
    if mode == "fuel_switch" and _is_low_carbon_electricity_supply_row(normalized):
        normalized["calculation_mode"] = "database_replacement"
        normalized["target_scope"] = "energy_system"
        normalized["mechanism"] = _append_note(
            normalized.get("mechanism"),
            "normalized as low-carbon electricity provider replacement",
        )
        terms = [str(x) for x in normalized.get("database_search_terms") or [] if str(x).strip()]
        for term in ["renewable electricity", "low-carbon electricity", "wind electricity", "hydro electricity", "photovoltaic electricity"]:
            if term not in {t.lower() for t in terms}:
                terms.append(term)
        normalized["database_search_terms"] = terms
    return normalized


def _infer_parameterized_mode_from_scenario_dict(row: dict[str, Any]) -> str:
    assumptions = row.get("assumptions") if isinstance(row.get("assumptions"), list) else []
    names = {
        str(item.get("name") or "").lower()
        for item in assumptions
        if isinstance(item, dict)
    }
    if not names:
        return "not_computable"
    has_replacement = any(
        name == "replacement_ratio"
        or name.endswith("replacement_ratio")
        or name.endswith("replacement_share")
        or name in {"energy_replacement_share", "mode_shift_share", "transport_shift_share", "fuel_replacement_share", "fuel_switch_share"}
        for name in names
    )
    has_relative = any(
        name in {
            "relative_impact_reduction_percent",
            "impact_reduction_percent",
            "substitute_reduction_percent",
            "replacement_reduction_percent",
            "relative_ghg_reduction_percent",
            "ghg_reduction_percent",
            "substitute_intensity_ratio",
            "relative_intensity_ratio",
            "replacement_intensity_ratio",
            "substitute_unit_impact_ratio",
            "relative_unit_impact_ratio",
        }
        or name.endswith("impact_reduction_percent")
        or name.endswith("intensity_reduction_percent")
        or name.endswith("intensity_ratio")
        or name.endswith("unit_impact_ratio")
        for name in names
    )
    has_absolute_intensity = any(_is_absolute_substitute_intensity_name(name) for name in names)
    has_external_reduction = any(
        name == "external_reduction_percent"
        or name.endswith("external_reduction_percent")
        or name in {
            "capture_efficiency_percent",
            "direct_capture_efficiency_percent",
            "abatement_efficiency_percent",
            "capture_rate_percent",
        }
        for name in names
    )
    has_amount_reduction = any(
        name == "reduction_percent"
        or name.endswith("reduction_percent")
        or name in {"consumption_reduction_percent", "emission_reduction_percent"}
        for name in names
    )
    text = _blob(
        row.get("scenario_id"),
        row.get("name"),
        row.get("description"),
        row.get("mechanism"),
        row.get("target_scope"),
        row.get("target_material"),
        row.get("intervention_level"),
    )
    if has_replacement and (has_relative or has_absolute_intensity):
        if _has_any(text, ["transport", "freight", "lorry", "rail", "ship", "tkm", "mode shift"]):
            return "transport_switch"
        if _has_any(text, ["fuel", "natural gas", "biomethane", "biogas", "hydrogen", "heat", "steam", "coal"]):
            return "fuel_switch"
        return "ratio_replacement"
    if has_external_reduction:
        return "external_factor"
    if has_amount_reduction:
        if _has_any(text, ["capture", "abatement", "direct emission", "process emission"]):
            return "external_factor"
        return "amount_scaling"
    return "not_computable"


def _is_absolute_substitute_intensity_name(name: str) -> bool:
    text = str(name or "").lower()
    return (
        "substitute" in text
        or "replacement" in text
        or "alternative" in text
    ) and any(
        token in text
        for token in [
            "gwp",
            "carbon_intensity",
            "emission_factor",
            "impact_factor",
            "unit_impact",
            "intensity_kg_co2",
            "kg_co2e",
            "kg_co2_eq",
            "kgco2",
        ]
    )


def _is_low_carbon_electricity_supply_row(row: dict[str, Any]) -> bool:
    target_text = _blob(
        row.get("target_material"),
        row.get("target_scope"),
        row.get("opportunity_family_id"),
        row.get("scenario_family_id"),
    )
    target_material = str(row.get("target_material") or "").strip().lower()
    if target_material and not any(x in target_material for x in ["electricity", "grid", "power"]):
        return False
    if not any(x in target_text for x in ["electricity", "grid", "power", "energy:electricity"]):
        return False
    text = _blob(
        row.get("scenario_id"),
        row.get("name"),
        row.get("description"),
        row.get("mechanism"),
        row.get("target_scope"),
        row.get("target_material"),
        row.get("opportunity_family_id"),
        " ".join(str(x) for x in row.get("database_search_terms") or []),
    )
    if not any(x in text for x in ["electricity", "grid", "power"]):
        return False
    if any(x in text for x in ["electric boiler", "electrification", "power-to-heat", "power to heat"]):
        return False
    return any(
        x in text
        for x in [
            "low-carbon electricity",
            "low carbon electricity",
            "renewable electricity",
            "green electricity",
            "wind electricity",
            "solar electricity",
            "photovoltaic electricity",
            "hydro electricity",
            "grid decarbon",
        ]
    )


def _append_note(value: Any, note: str) -> str:
    text = str(value or "").strip()
    if not text:
        return note
    if note in text:
        return text
    return f"{text}; {note}"


def _synthesize_scenario_json_if_needed(
    data: dict[str, Any],
    *,
    payload: dict[str, Any],
    model: str | None,
    expected: str,
    reason: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_rows = _scenario_rows_from_llm_data(data)
    reviews = _opportunity_reviews_from_llm_data(data)
    if raw_rows or reviews:
        return data, {"requested": False, "reason": "scenario_schema_present"}

    response_text = _recover_provider_response_text(data)
    if not response_text:
        return data, {"requested": False, "reason": "no_provider_response_text_to_synthesize"}

    compact_payload = _compact_llm_retry_payload(payload, list_limit=12)
    synthesis_payload = {
        "task": (
            "The previous source-enabled LLM/search response did not return the required strict JSON schema. "
            "Using the compact planning payload and captured response/search notes, synthesize one valid JSON object "
            "with opportunity_reviews and scenarios. Preserve the technical ideas, source claims, parameters, and data gaps. "
            "If a strategy lacks source-supported parameters or boundary logic, keep it visible as calculation_mode='not_computable', "
            "result_layer='exploratory', with evidence_gaps and source_requirements. Do not invent default percentages. "
            "Do not add explanatory prose outside the JSON object."
        ),
        "expected_schema": "planner_opportunity_reviews_and_scenarios" if expected == "planner" else "materialized_scenarios",
        "compact_payload": compact_payload,
        "captured_response_or_notes": response_text[: int(os.environ.get("OPTIMIZATION_SCHEMA_SYNTHESIS_RESPONSE_CHARS", "6000"))],
        "captured_response_keys": sorted(str(k) for k in data.keys())[:40],
        "source_mode": data.get("_source_mode") or data.get("source_mode") or (data.get("_search_info") or {}).get("source_mode"),
    }
    try:
        repaired = _call_llm_json_traced(
            label=f"schema_synthesis.{expected}",
            system_prompt="You repair source-enabled LCA optimization output into strict schema JSON. Return JSON only.",
            payload=synthesis_payload,
            model=model,
            enable_search=False,
            require_web_sources=False,
            timeout=int(os.environ.get("LLM_TIMEOUT_SECONDS", "240")),
            max_tokens=int(os.environ.get("OPTIMIZATION_SCHEMA_SYNTHESIS_MAX_TOKENS", "2200")),
        )
    except Exception as exc:
        return data, {
            "requested": True,
            "status": "error",
            "reason": reason,
            "error": f"{type(exc).__name__}: {exc}",
            "original_response_keys": sorted(str(k) for k in data.keys())[:40],
        }

    if _scenario_rows_from_llm_data(repaired) or _opportunity_reviews_from_llm_data(repaired):
        repaired["_json_synthesis_recovery_applied"] = True
        repaired["_json_synthesis_recovery_reason"] = reason
        repaired["_json_synthesis_original_response_keys"] = sorted(str(k) for k in data.keys())[:40]
        if data.get("_search_info") and not repaired.get("_search_info"):
            repaired["_search_info"] = data.get("_search_info")
        if data.get("_source_mode") and not repaired.get("_source_mode"):
            repaired["_source_mode"] = data.get("_source_mode")
        return repaired, {
            "requested": True,
            "status": "ok",
            "reason": reason,
            "scenario_count": len(_scenario_rows_from_llm_data(repaired)),
            "opportunity_review_count": len(_opportunity_reviews_from_llm_data(repaired)),
            "original_response_keys": sorted(str(k) for k in data.keys())[:40],
            "repaired_response_keys": sorted(str(k) for k in repaired.keys())[:40],
        }

    return data, {
        "requested": True,
        "status": "no_schema_recovered",
        "reason": reason,
        "original_response_keys": sorted(str(k) for k in data.keys())[:40],
        "repaired_response_keys": sorted(str(k) for k in repaired.keys())[:40],
        "repaired_preview": _recover_provider_response_text(repaired)[:1000],
    }


def _recover_provider_response_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        parts: list[str] = []
        for key in ["content", "text", "raw", "repair_raw"]:
            item = value.get(key)
            if isinstance(item, str) and item.strip():
                parts.append(item)
        choices = value.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
                content = message.get("content") if isinstance(message, dict) else None
                if isinstance(content, str) and content.strip():
                    parts.append(content)
                elif isinstance(content, list):
                    parts.append(_recover_provider_response_text(content))
        for key in ["tool_calls", "search_info", "_search_info"]:
            item = value.get(key)
            if item:
                try:
                    parts.append(json.dumps(item, ensure_ascii=False)[:8000])
                except Exception:
                    parts.append(str(item)[:8000])
        if parts:
            return "\n\n".join(x for x in parts if x)
        try:
            return json.dumps(value, ensure_ascii=False)[:30000]
        except Exception:
            return str(value)[:30000]
    if isinstance(value, list):
        return "\n\n".join(_recover_provider_response_text(item) for item in value if item)
    return str(value)


def _llm_search_context(payload: dict[str, Any], *, model: str | None) -> dict[str, Any]:
    if os.environ.get("OPTIMIZATION_DISABLE_LLM_SEARCH_CONTEXT", "0") == "1":
        _append_planner_trace({"event": "llm_search_context_disabled", "label": "search_context"})
        return {
            "status": "disabled",
            "content": "",
            "search_info": {},
            "source_mode": "",
            "usage": {},
        }
    search_payload = {
        "task": (
            "Use web/search evidence to collect concise source-backed notes for LCA optimization scenario planning. "
            "Do not return final scenario JSON. Focus on parameter ranges, source claims, DOI/URL/report names, "
            "and evidence gaps for material substitution, fuel switch, transport switch, process efficiency, circularity, and external-factor scenarios."
        ),
        "case": payload.get("case"),
        "opportunity_space": payload.get("opportunity_space"),
        "hotspots": payload.get("hotspots"),
        "required_parameter_note": (
            "For replacement scenarios, replacement share alone is not enough; collect any substitute-vs-baseline "
            "relative impact reduction, substitute intensity ratio, or explicit external reduction factor if available."
        ),
    }
    request_text = json.dumps(search_payload, ensure_ascii=False)
    timeout_seconds = int(os.environ.get("OPTIMIZATION_SEARCH_CONTEXT_TIMEOUT", os.environ.get("LLM_TIMEOUT_SECONDS", "120")))
    started = time.time()
    _append_planner_trace(
        {
            "event": "llm_call_start",
            "label": "search_context",
            "model": model,
            "enable_search": True,
            "require_web_sources": True,
            "timeout_seconds": timeout_seconds,
            "request_chars": len(request_text),
            "max_tokens": int(os.environ.get("OPTIMIZATION_SEARCH_CONTEXT_MAX_TOKENS", "1200")),
            "search_max_uses": int(os.environ.get("OPTIMIZATION_SEARCH_CONTEXT_MAX_USES", "2")),
        }
    )
    try:
        raw = call_openai_compatible_chat(
            messages=[
                {"role": "system", "content": "You are an LCA evidence search assistant. Return concise evidence notes with source claims."},
                {"role": "user", "content": request_text},
            ],
            model=model,
            enable_search=True,
            require_web_sources=True,
            return_search_info=True,
            timeout=timeout_seconds,
            max_tokens=int(os.environ.get("OPTIMIZATION_SEARCH_CONTEXT_MAX_TOKENS", "1200")),
            search_options={"max_uses": int(os.environ.get("OPTIMIZATION_SEARCH_CONTEXT_MAX_USES", "2"))},
        )
    except Exception as exc:
        _append_planner_trace(
            {
                "event": "llm_call_error",
                "label": "search_context",
                "elapsed_seconds": round(time.time() - started, 3),
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
            }
        )
        return {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "content": "",
            "search_info": {},
            "source_mode": "",
            "usage": {},
        }
    if isinstance(raw, dict):
        info = raw.get("search_info") or {}
        content = str(raw.get("content") or "")
        _append_planner_trace(
            {
                "event": "llm_call_ok",
                "label": "search_context",
                "elapsed_seconds": round(time.time() - started, 3),
                "source_mode": raw.get("source_mode") or info.get("source_mode") or "",
                "search_result_count": len(info.get("search_results") or []),
                "server_tool_use_count": len(info.get("server_tool_uses") or []),
                "usage": raw.get("usage") or {},
            }
        )
        return {
            "status": "ok",
            "content": content[: int(os.environ.get("OPTIMIZATION_EVIDENCE_CONTEXT_CONTENT_CHARS", "6000"))],
            "search_info": _compact_search_info(info),
            "source_mode": raw.get("source_mode") or (raw.get("search_info") or {}).get("source_mode") or "",
            "usage": raw.get("usage") or {},
        }
    _append_planner_trace(
        {
            "event": "llm_call_ok",
            "label": "search_context",
            "elapsed_seconds": round(time.time() - started, 3),
            "source_mode": "",
            "search_result_count": 0,
            "server_tool_use_count": 0,
        }
    )
    return {
        "status": "ok",
        "content": str(raw or "")[: int(os.environ.get("OPTIMIZATION_EVIDENCE_CONTEXT_CONTENT_CHARS", "6000"))],
        "search_info": {},
        "source_mode": "",
        "usage": {},
    }


def _scenario_rows_from_llm_data(data: dict[str, Any]) -> list[dict[str, Any]]:
    if _looks_like_llm_scenario_row(data):
        return [data]
    candidates = [
        data.get("scenarios"),
        data.get("optimization_scenarios"),
        data.get("scenario_list"),
        data.get("data"),
    ]
    for candidate in candidates:
        if isinstance(candidate, list):
            return [row for row in candidate if isinstance(row, dict)]
        if isinstance(candidate, dict):
            if _looks_like_llm_scenario_row(candidate):
                return [candidate]
            nested = _scenario_rows_from_llm_data(candidate)
            if nested:
                return nested
    collected: list[dict[str, Any]] = []
    for value in data.values():
        if isinstance(value, dict):
            if _looks_like_llm_scenario_row(value):
                collected.append(value)
                continue
            collected.extend(_scenario_rows_from_llm_data(value))
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    if _looks_like_llm_scenario_row(item):
                        collected.append(item)
                    else:
                        collected.extend(_scenario_rows_from_llm_data(item))
    if collected:
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in collected:
            key = str(row.get("scenario_id") or row.get("name") or id(row))
            if key in seen:
                continue
            seen.add(key)
            out.append(row)
        return out
    return []


def _looks_like_llm_scenario_row(row: Any) -> bool:
    if not isinstance(row, dict):
        return False
    keys = {str(k) for k in row.keys()}
    if not ({"scenario_id", "name"} & keys):
        return False
    scenario_markers = {
        "calculation_mode",
        "mechanism",
        "affected_record_ids",
        "assumptions",
        "database_search_terms",
        "intervention_level",
        "target_scope",
        "opportunity_family_id",
    }
    if not (keys & scenario_markers):
        return False
    review_only_markers = {"related_scenario_ids", "evidence_or_data_needed", "status", "rationale"}
    if "calculation_mode" not in keys and review_only_markers <= keys:
        return False
    return True


def _opportunity_reviews_from_llm_data(data: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = [
        data.get("opportunity_reviews"),
        data.get("opportunity_review"),
        data.get("opportunities"),
        data.get("opportunity_audit"),
    ]
    for candidate in candidates:
        if isinstance(candidate, list):
            return [_normalize_opportunity_review(row) for row in candidate if isinstance(row, dict)]
        if isinstance(candidate, dict):
            nested = _opportunity_reviews_from_llm_data(candidate)
            if nested:
                return nested
    for value in data.values():
        if isinstance(value, dict):
            nested = _opportunity_reviews_from_llm_data(value)
            if nested:
                return nested
    return []


def _normalize_opportunity_review(row: dict[str, Any]) -> dict[str, Any]:
    status = _enum(
        row.get("status") or row.get("opportunity_status"),
        {"selected", "rejected", "data_gap", "merged", "added_by_llm"},
        "data_gap",
    )
    related = row.get("related_scenario_ids")
    return {
        "opportunity_family_id": str(row.get("opportunity_family_id") or row.get("family_id") or "").strip(),
        "status": status,
        "rationale": str(row.get("rationale") or row.get("review_rationale") or "").strip(),
        "related_scenario_ids": [str(x) for x in related] if isinstance(related, list) else [],
        "evidence_or_data_needed": [str(x) for x in row.get("evidence_or_data_needed") or row.get("data_needed") or []],
    }


def _normalize_opportunity_reviews_against_scenarios(
    reviews: list[dict[str, Any]],
    scenarios: list[OptimizationScenario],
    opportunity_space: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    valid_ids = {s.scenario_id for s in scenarios}
    known_families = {str(o.get("opportunity_family_id") or "") for o in opportunity_space if isinstance(o, dict)}
    scenarios_by_family: dict[str, list[str]] = {}
    for scenario in scenarios:
        family = scenario.opportunity_family_id or scenario.scenario_family_id
        if family:
            scenarios_by_family.setdefault(str(family), []).append(scenario.scenario_id)

    normalized = []
    seen: set[str] = set()
    for row in reviews:
        if not isinstance(row, dict):
            continue
        fid = str(row.get("opportunity_family_id") or "").strip()
        key = fid or f"review_{len(normalized)}"
        if key in seen:
            continue
        seen.add(key)
        related_raw = [str(x) for x in row.get("related_scenario_ids") or []]
        related = [sid for sid in related_raw if sid in valid_ids]
        if not related and fid:
            related = list(scenarios_by_family.get(fid, []))
        missing = [sid for sid in related_raw if sid not in valid_ids]
        status = _enum(
            row.get("status"),
            {"selected", "rejected", "data_gap", "merged", "added_by_llm"},
            "data_gap",
        )
        evidence_needed = [str(x) for x in row.get("evidence_or_data_needed") or []]
        rationale = str(row.get("rationale") or "").strip()
        if missing:
            evidence_needed.append(
                "Planner referenced scenario ids that were not returned as executable scenario objects: "
                + ", ".join(missing)
            )
        if status in {"selected", "merged", "added_by_llm"} and not related:
            status = "data_gap"
            rationale = (
                rationale
                + " "
                + "Planner marked this opportunity as selected, but no returned scenario object implements it; retained as a data gap."
            ).strip()
        elif status == "data_gap" and related:
            rationale = (
                rationale
                + " "
                + "The opportunity is retained as an explicit theoretical or data-gap scenario rather than being dropped."
            ).strip()
        normalized.append({
            "opportunity_family_id": fid,
            "status": status,
            "rationale": rationale,
            "related_scenario_ids": related,
            "evidence_or_data_needed": list(dict.fromkeys(evidence_needed)),
        })

    reviewed_families = {str(row.get("opportunity_family_id") or "") for row in normalized}
    for fid in sorted(known_families - reviewed_families):
        related = list(scenarios_by_family.get(fid, []))
        normalized.append({
            "opportunity_family_id": fid,
            "status": "selected" if related else "data_gap",
            "rationale": (
                "Scenarios reference this opportunity family, but the LLM did not provide a separate review row."
                if related
                else "Opportunity family was provided to the LLM but no review row or scenario was returned."
            ),
            "related_scenario_ids": related,
            "evidence_or_data_needed": [],
        })
    return normalized


def _ensure_reviewed_opportunities_have_scenarios(
    *,
    case_model: dict[str, Any],
    opportunity_space: list[dict[str, Any]],
    opportunity_reviews: list[dict[str, Any]],
    scenarios: list[OptimizationScenario],
) -> tuple[list[OptimizationScenario], dict[str, Any]]:
    if not opportunity_reviews:
        return scenarios, {
            "created_placeholder_count": 0,
            "reason": "no_opportunity_reviews",
        }
    opportunities_by_id = {
        str(o.get("opportunity_family_id") or ""): o
        for o in opportunity_space
        if isinstance(o, dict)
    }
    valid_ids = {s.scenario_id for s in scenarios}
    scenarios_by_family: dict[str, list[OptimizationScenario]] = {}
    for scenario in scenarios:
        family = str(scenario.opportunity_family_id or scenario.scenario_family_id or "")
        if family:
            scenarios_by_family.setdefault(family, []).append(scenario)

    out = list(scenarios)
    created: list[dict[str, Any]] = []
    for row in opportunity_reviews:
        if not isinstance(row, dict):
            continue
        status = _enum(
            row.get("status"),
            {"selected", "rejected", "data_gap", "merged", "added_by_llm"},
            "data_gap",
        )
        if status == "rejected":
            continue
        fid = str(row.get("opportunity_family_id") or "").strip()
        related_raw = [str(x) for x in row.get("related_scenario_ids") or [] if x]
        related_existing = [sid for sid in related_raw if sid in valid_ids]
        family_existing = scenarios_by_family.get(fid, []) if fid else []
        if related_existing or family_existing:
            continue
        opportunity = opportunities_by_id.get(fid, {})
        placeholder = _placeholder_scenario_for_opportunity_review(
            case_model=case_model,
            opportunity=opportunity,
            review=row,
            status=status,
        )
        if placeholder.scenario_id in valid_ids:
            continue
        out.append(placeholder)
        valid_ids.add(placeholder.scenario_id)
        if placeholder.opportunity_family_id:
            scenarios_by_family.setdefault(placeholder.opportunity_family_id, []).append(placeholder)
        created.append({
            "opportunity_family_id": fid,
            "scenario_id": placeholder.scenario_id,
            "status": status,
            "reason": placeholder.not_computable_reason,
        })
    if not created:
        return scenarios, {
            "created_placeholder_count": 0,
            "reason": "all_non_rejected_reviews_already_have_scenarios",
        }
    return out, {
        "created_placeholder_count": len(created),
        "created_placeholders": created,
        "policy": "every_non_rejected_opportunity_review_is_retained_as_computable_or_theoretical_scenario",
    }


def _placeholder_scenario_for_opportunity_review(
    *,
    case_model: dict[str, Any],
    opportunity: dict[str, Any],
    review: dict[str, Any],
    status: str,
) -> OptimizationScenario:
    fid = str(review.get("opportunity_family_id") or opportunity.get("opportunity_family_id") or "").strip()
    base_id = _sid(fid or str(opportunity.get("name") or "reviewed_opportunity"))
    scenario_id = f"{base_id}_theoretical_opportunity"
    name = str(opportunity.get("name") or fid or "Reviewed theoretical optimization opportunity")
    rationale = str(review.get("rationale") or "").strip()
    data_needed = [str(x) for x in review.get("evidence_or_data_needed") or opportunity.get("evidence_or_data_needed") or [] if x]
    target_scope = str(opportunity.get("target_scope") or _scope_from_opportunity_family_id(fid))
    intervention_level = _enum(
        opportunity.get("intervention_level") or _level_from_opportunity_family_id(fid),
        {"process", "material", "energy", "transport", "circularity", "system"},
        "system",
    )
    target_material = str(opportunity.get("target_material") or _material_from_opportunity_family_id(fid))
    affected_record_ids = _validated_placeholder_affected_records(
        target_scope=target_scope,
        fid=fid,
        opportunity=opportunity,
        case_model=case_model,
    )
    if not affected_record_ids:
        affected_record_ids = _derive_placeholder_affected_records(
            target_scope=target_scope,
            fid=fid,
            case_model=case_model,
        )
    description = (
        str(opportunity.get("description") or "")
        or "The LLM opportunity review identified this technically plausible optimization direction, "
        "but the run did not produce a complete calculable scenario object."
    )
    evidence_packets = [{
        "evidence_type": "data_gap",
        "source": "llm_opportunity_review",
        "status": "missing",
        "summary": "Opportunity retained as a theoretical or data-gap strategy because it was reviewed but not materialized as a complete calculable scenario.",
        "citation_or_url": "",
    }]
    if rationale:
        evidence_packets.append({
            "evidence_type": "engineering_mechanism",
            "source": "llm_opportunity_review",
            "status": "requires_verification",
            "summary": rationale,
            "citation_or_url": "",
        })
    source_requirements = data_needed or [
        "source-supported parameter values",
        "calculation binding to baseline foreground records",
        "boundary and functional-equivalence rationale",
    ]
    return _scenario(
        scenario_id,
        name,
        description,
        intervention_level,
        affected_record_ids,
        _mechanism_from_placeholder_opportunity(fid, opportunity, review),
        "not_computable",
        "assumption_only",
        "exploratory",
        "high",
        [],
        [str(x) for x in opportunity.get("database_search_terms") or []],
        generated_by="opportunity_review_placeholder",
        selection_rationale=rationale or "Opportunity retained because it was not rejected by the LLM opportunity review.",
        hotspot_basis=_placeholder_hotspot_basis(opportunity),
        technical_feasibility_rationale=rationale,
        parameter_basis="No complete source-supported parameter package was materialized in this run.",
        evidence_packets=evidence_packets,
        evidence_gaps=source_requirements,
        source_requirements=source_requirements,
        scenario_family_id=fid,
        pathway_id=f"{base_id}_data_gap",
        parameter_set={},
        methodology_claims={
            "functional_unit_consistency": "qualified",
            "system_boundary_consistency": "qualified",
            "allocation_consistency": "qualified",
            "functional_equivalence": "qualified",
        },
        expected_boundary_change=_boundary_change_from_scope(target_scope),
        allocation_assumption="requires review",
        functional_equivalence_claim="Requires human review before quantification.",
        target_scope=target_scope,
        target_product=str(opportunity.get("target_product") or case_model.get("product_name") or ""),
        target_material=target_material,
        opportunity_family_id=fid,
        opportunity_review_status=status,
        opportunity_review_rationale=rationale,
        not_computable_reason="reviewed_opportunity_not_materialized_as_calculable_scenario",
    )


def _scope_from_opportunity_family_id(fid: str) -> str:
    if "transport" in fid:
        return "transport_service"
    if "energy" in fid:
        return "energy_system"
    if "product_composition" in fid:
        return "product_composition"
    if "production_route" in fid:
        return "production_route"
    return "foreground_exchange"


def _level_from_opportunity_family_id(fid: str) -> str:
    if "transport" in fid:
        return "transport"
    if "energy" in fid:
        return "energy"
    if "product_composition" in fid:
        return "circularity"
    if "production_route" in fid:
        return "material"
    if "process" in fid:
        return "process"
    return "system"


def _material_from_opportunity_family_id(fid: str) -> str:
    parts = fid.split(":", 1)
    return parts[1] if len(parts) == 2 else fid


def _derive_placeholder_affected_records(*, target_scope: str, fid: str, case_model: dict[str, Any]) -> list[str]:
    records = [r for r in case_model.get("records") or [] if isinstance(r, dict) and _is_hotspot(case_model, r)]
    if target_scope == "transport_service" or "transport" in fid:
        return [str(r.get("record_id")) for r in records if _record_family(r) == "transport" and r.get("record_id")]
    if target_scope == "energy_system" or "energy" in fid:
        specific = _specific_placeholder_record_matches(records, fid)
        if specific:
            return specific
        if "fuel" in fid:
            return [str(r.get("record_id")) for r in records if _record_family(r) == "fuel" and r.get("record_id")]
        return [str(r.get("record_id")) for r in records if _record_family(r) in {"electricity", "fuel"} and r.get("record_id")]
    if "water" in fid:
        return [str(r.get("record_id")) for r in records if _record_family(r) == "water" and r.get("record_id")]
    if "direct_emission" in fid:
        return [str(r.get("record_id")) for r in records if _record_family(r) == "direct_emission" and r.get("record_id")]
    return [str(r.get("record_id")) for r in records if _record_family(r) == "material" and r.get("record_id")]


def _specific_placeholder_record_matches(records: list[dict[str, Any]], fid: str) -> list[str]:
    fid_text = _blob(fid)
    fuel_terms = {
        "natural_gas": ["natural gas"],
        "hard_coal": ["hard coal", "anthracite", "coal briquette"],
        "coal": ["hard coal", "coal", "anthracite", "coke breeze"],
        "coke": ["coke", "coke breeze"],
        "anthracite": ["anthracite"],
        "diesel": ["diesel"],
        "fuel_oil": ["fuel oil", "heavy fuel oil"],
        "biomass": ["biomass", "wood", "charcoal"],
        "electricity": ["electricity"],
    }
    matches: list[str] = []
    for key, terms in fuel_terms.items():
        if key not in fid_text and not any(term in fid_text for term in terms):
            continue
        for record in records:
            rid = str(record.get("record_id") or "")
            if not rid:
                continue
            text = _record_text(record)
            if key == "electricity":
                if _record_family(record) == "electricity":
                    matches.append(rid)
            elif _record_family(record) == "fuel" and any(term in text for term in terms):
                matches.append(rid)
        if matches:
            return list(dict.fromkeys(matches))
    return []


def _validated_placeholder_affected_records(
    *,
    target_scope: str,
    fid: str,
    opportunity: dict[str, Any],
    case_model: dict[str, Any],
) -> list[str]:
    linked = [str(x) for x in opportunity.get("linked_record_ids") or [] if x]
    if not linked:
        return []
    records_by_id = {
        str(r.get("record_id") or ""): r
        for r in case_model.get("records") or []
        if isinstance(r, dict)
    }
    matched = [
        rid for rid in linked
        if rid in records_by_id
        and _placeholder_record_matches_family(
            records_by_id[rid],
            target_scope=target_scope,
            fid=fid,
            opportunity=opportunity,
        )
    ]
    if matched:
        return matched
    return _derive_placeholder_affected_records(
        target_scope=target_scope,
        fid=fid,
        case_model=case_model,
    )


def _placeholder_record_matches_family(
    record: dict[str, Any],
    *,
    target_scope: str,
    fid: str,
    opportunity: dict[str, Any],
) -> bool:
    family = _record_family(record)
    text = _blob(fid, target_scope, opportunity.get("name"), opportunity.get("description"), opportunity.get("target_material"))
    if target_scope == "transport_service" or "transport" in fid:
        return family == "transport"
    if "direct_emission" in fid or _has_any(text, ["direct emission", "direct_emission", "co2", "carbon dioxide"]):
        return family == "direct_emission"
    if target_scope == "energy_system" or "energy" in fid:
        if "electricity" in fid or _has_any(text, ["electricity", "grid", "power", "renewable"]):
            return family == "electricity"
        if "fuel" in fid or _has_any(text, ["fuel", "coke", "coal", "gas", "boiler", "steam", "heat"]):
            return family == "fuel"
        return family in {"electricity", "fuel"}
    if "water" in fid or _has_any(text, ["tap water", "cooling water", "water"]):
        return _record_is_water_service(record)
    if "fuel" in fid or _has_any(text, ["fuel", "coke", "coal", "natural gas", "biogas", "biomass", "boiler", "steam", "heat"]):
        return family == "fuel"
    return _materialized_record_matches_scope(record, text, target_scope)


def _mechanism_from_placeholder_opportunity(fid: str, opportunity: dict[str, Any], review: dict[str, Any]) -> str:
    text = _blob(fid, opportunity.get("name"), opportunity.get("description"), review.get("rationale"))
    if "transport" in text:
        return "theoretical transport mode, distance, or logistics optimization retained for data-gap review"
    if "fuel" in text or "heat" in text or "boiler" in text:
        return "theoretical fuel or heat-service switch retained for parameter and mapping review"
    if "electricity" in text:
        return "theoretical electricity supply or demand intervention retained for review"
    if "emission" in text or "abatement" in text or "capture" in text:
        return "theoretical direct-emission abatement retained for parameter and boundary review"
    if "recycled" in text or "composition" in text or "secondary" in text:
        return "theoretical product-composition or circularity intervention retained for boundary and parameter review"
    if "route" in text or "production" in text or "bio" in text:
        return "theoretical alternative production route retained for mapping, parameter, and boundary review"
    return "theoretical optimization opportunity retained because it was reviewed but not calculably materialized"


def _placeholder_hotspot_basis(opportunity: dict[str, Any]) -> str:
    linked = opportunity.get("linked_records") if isinstance(opportunity.get("linked_records"), list) else []
    if not linked:
        return ""
    parts = []
    for row in linked[:5]:
        if isinstance(row, dict):
            parts.append(
                f"{row.get('record_id')} {row.get('flow_name')} impact_share={row.get('impact_share')}"
            )
    return "; ".join(parts)


def _boundary_change_from_scope(scope: str) -> str:
    if scope == "product_composition":
        return "foreground_and_recycling_boundary"
    if scope == "production_route":
        return "route_change"
    if scope in {"energy_system", "transport_service", "foreground_exchange"}:
        return "foreground_substitution"
    return "system_expansion_or_credit"


def _scenario(
    scenario_id: str,
    name: str,
    description: str,
    intervention_level,
    affected_record_ids: list[str],
    mechanism: str,
    calculation_mode,
    evidence_level,
    result_layer,
    boundary_risk,
    assumptions: list[dict[str, Any]],
    database_search_terms: list[str],
    *,
    generated_by: str = "deterministic_scenario_planner",
    selection_rationale: str = "",
    hotspot_basis: str = "",
    technical_feasibility_rationale: str = "",
    parameter_basis: str = "",
    evidence_packets: list[dict[str, Any]] | None = None,
    evidence_gaps: list[str] | None = None,
    source_requirements: list[str] | None = None,
    scenario_family_id: str = "",
    pathway_id: str = "",
    parameter_set: dict[str, Any] | None = None,
    methodology_claims: dict[str, Any] | None = None,
    expected_boundary_change: str = "",
    allocation_assumption: str = "",
    functional_equivalence_claim: str = "",
    target_scope: str = "foreground_exchange",
    target_product: str = "",
    target_material: str = "",
    opportunity_family_id: str = "",
    opportunity_review_status: str = "",
    opportunity_review_rationale: str = "",
    not_computable_reason: str = "",
) -> OptimizationScenario:
    return OptimizationScenario(
        scenario_id=_sid(scenario_id),
        name=name,
        description=description,
        intervention_level=intervention_level,
        affected_record_ids=[x for x in affected_record_ids if x],
        mechanism=mechanism,
        calculation_mode=calculation_mode,
        evidence_level=evidence_level,
        result_layer=result_layer,
        boundary_risk=boundary_risk,
        assumptions=assumptions,
        database_search_terms=[x for x in database_search_terms if x],
        generated_by=generated_by,
        selection_rationale=selection_rationale,
        hotspot_basis=hotspot_basis,
        technical_feasibility_rationale=technical_feasibility_rationale,
        parameter_basis=parameter_basis,
        evidence_packets=[x for x in (evidence_packets or []) if isinstance(x, dict)],
        evidence_gaps=[x for x in (evidence_gaps or []) if x],
        source_requirements=[x for x in (source_requirements or []) if x],
        scenario_family_id=scenario_family_id,
        pathway_id=pathway_id,
        parameter_set=parameter_set or {},
        methodology_claims=methodology_claims or {},
        expected_boundary_change=expected_boundary_change,
        allocation_assumption=allocation_assumption,
        functional_equivalence_claim=functional_equivalence_claim,
        target_scope=target_scope,
        target_product=target_product,
        target_material=target_material,
        opportunity_family_id=opportunity_family_id,
        opportunity_review_status=opportunity_review_status,
        opportunity_review_rationale=opportunity_review_rationale,
        not_computable_reason=not_computable_reason,
    )


def _dedupe_scenarios(scenarios: list[OptimizationScenario]) -> list[OptimizationScenario]:
    out: list[OptimizationScenario] = []
    seen: set[str] = set()
    mechanism_seen: set[tuple[Any, ...]] = set()
    covered_by_family: dict[tuple[Any, ...], set[str]] = {}
    for s in scenarios:
        if _is_empty_unbound_scenario(s):
            continue
        key = s.scenario_id
        if key in seen:
            continue
        family_key = _scenario_mechanism_family_key(s)
        affected_set = {str(x) for x in s.affected_record_ids if x}
        if family_key and affected_set:
            covered = covered_by_family.setdefault(family_key, set())
            if affected_set.issubset(covered):
                continue
            if covered.intersection(affected_set) and s.generated_by == "llm_scenario_planner":
                continue
        mechanism_key = _scenario_mechanism_key(s)
        if mechanism_key and mechanism_key in mechanism_seen:
            continue
        seen.add(key)
        if family_key and affected_set:
            covered_by_family.setdefault(family_key, set()).update(affected_set)
        if mechanism_key:
            mechanism_seen.add(mechanism_key)
        out.append(s)
    return out


def _is_empty_unbound_scenario(scenario: OptimizationScenario) -> bool:
    if scenario.affected_record_ids or scenario.assumptions or scenario.database_search_terms:
        return False
    if scenario.calculation_mode != "not_computable":
        return False
    text = _blob(
        scenario.scenario_id,
        scenario.name,
        scenario.description,
        scenario.selection_rationale,
        scenario.hotspot_basis,
        scenario.technical_feasibility_rationale,
        scenario.parameter_basis,
    )
    if scenario.generated_by != "llm_opportunity_materializer":
        return False
    generic_id = _sid(str(scenario.scenario_id or scenario.name or "")) in {"llm_scenario", "scenario", "optimization_scenario"}
    has_no_rationale = not any([
        scenario.selection_rationale,
        scenario.hotspot_basis,
        scenario.technical_feasibility_rationale,
        scenario.parameter_basis,
        scenario.evidence_gaps,
        scenario.source_requirements,
    ])
    return generic_id and has_no_rationale


def _scenario_mechanism_family_key(scenario: OptimizationScenario) -> tuple[Any, ...] | None:
    if scenario.calculation_mode == "database_replacement" and scenario.target_scope == "energy_system":
        text = _blob(
            scenario.scenario_id,
            scenario.name,
            scenario.description,
            scenario.mechanism,
            scenario.target_material,
            scenario.opportunity_family_id,
            " ".join(scenario.database_search_terms),
        )
        if "electricity" in text and any(x in text for x in ["low-carbon", "low carbon", "renewable", "wind", "solar", "hydro"]):
            return ("database_replacement", "energy_system", "low_carbon_electricity")
    return None


def _scenario_mechanism_key(scenario: OptimizationScenario) -> tuple[Any, ...] | None:
    if scenario.calculation_mode == "database_replacement" and scenario.target_scope == "energy_system":
        text = _blob(
            scenario.scenario_id,
            scenario.name,
            scenario.description,
            scenario.mechanism,
            scenario.target_material,
            scenario.opportunity_family_id,
            " ".join(scenario.database_search_terms),
        )
        if "electricity" in text and any(x in text for x in ["low-carbon", "low carbon", "renewable", "wind", "solar", "hydro"]):
            return (
                "database_replacement",
                "energy_system",
                "low_carbon_electricity",
                tuple(sorted(scenario.affected_record_ids)),
            )
    return None


def _product_family_scaffold_key(scenario: OptimizationScenario) -> str:
    text = _blob(
        scenario.scenario_id,
        scenario.name,
        scenario.description,
        scenario.mechanism,
        scenario.target_scope,
        scenario.target_material,
        scenario.opportunity_family_id,
        scenario.scenario_family_id,
        scenario.parameter_basis,
        scenario.functional_equivalence_claim,
    )
    assumption_names = _scenario_assumption_names(scenario)
    has_replacement_share = _assumption_names_have_any(
        assumption_names,
        [
            "replacement_ratio",
            "energy_replacement_share",
            "fuel_replacement_share",
            "fuel_switch_share",
            "mode_shift_share",
            "transport_shift_share",
        ],
    )
    has_relative_factor = _assumption_names_have_any(
        assumption_names,
        [
            "relative_impact_reduction_percent",
            "impact_reduction_percent",
            "substitute_reduction_percent",
            "replacement_reduction_percent",
            "relative_ghg_reduction_percent",
            "ghg_reduction_percent",
            "substitute_intensity_ratio",
            "relative_intensity_ratio",
            "replacement_intensity_ratio",
        ],
    )
    has_direct_external_factor = _assumption_names_have_any(
        assumption_names,
        [
            "external_reduction_percent",
            "reduction_percent",
            "capture_efficiency_percent",
            "abatement_efficiency_percent",
            "capture_rate_percent",
        ],
    )
    if _has_any(text, ["rdf", "refuse derived fuel", "thermal substitution", "alternative fuel", "kiln fuel"]):
        if has_replacement_share and has_relative_factor:
            return "cement:alternative_fuel_tsr:share_factor"
        if has_direct_external_factor:
            return "cement:alternative_fuel_tsr:direct_factor"
        return "cement:alternative_fuel_tsr"
    if _has_any(text, ["clinker", "supplementary cementitious", "scm", "slag", "fly ash", "calcined clay"]):
        if scenario.calculation_mode == "external_factor":
            return "cement:clinker_scm:product_factor"
        if scenario.calculation_mode == "ratio_replacement":
            return "cement:clinker_scm:row_replacement"
        return "cement:clinker_scm"
    if _has_any(text, ["inorganic chemical", "chlor-alkali", "chlor alkali", "chemical decarbonization", "caustic", "hydrogen peroxide"]):
        return "paper:chemical_decarbonization"
    if _has_any(text, ["recycled fibre", "recycled fiber", "deinked", "deinking", "paperboard", "paper fibre", "paper fiber"]):
        return "paper:recycled_fibre_content"
    if _has_any(text, ["closed-loop", "closed loop", "controlled-stream", "controlled stream"]):
        return "polyolefin:closed_loop_recycled_content"
    if _has_any(text, ["bio-based pp", "bio based pp", "bio-polypropylene", "renewable polypropylene", "renewable feedstock"]):
        return "polyolefin:bio_based_route"
    if _has_any(text, ["post-consumer", "postconsumer", "mechanical recycled", "mechanical recycling", "pcr", "recycled content", "recycled-content"]):
        return "polyolefin:postconsumer_recycled_content"
    return ""


def _scenario_assumption_names(scenario: OptimizationScenario) -> set[str]:
    names: set[str] = set()
    for assumption in scenario.assumptions or []:
        if not isinstance(assumption, dict):
            continue
        name = str(assumption.get("name") or "").strip().lower()
        if name:
            names.add(name)
    return names


def _assumption_names_have_any(names: set[str], needles: list[str]) -> bool:
    lowered = {str(name).strip().lower() for name in names if str(name).strip()}
    return any(needle in lowered for needle in needles)


def _infer_opportunity_reviews(
    opportunity_space: list[dict[str, Any]],
    scenarios: list[OptimizationScenario],
) -> list[dict[str, Any]]:
    by_family: dict[str, list[str]] = {}
    for scenario in scenarios:
        family = scenario.opportunity_family_id or scenario.scenario_family_id
        if family:
            by_family.setdefault(family, []).append(scenario.scenario_id)
    reviews = []
    for opportunity in opportunity_space:
        fid = str(opportunity.get("opportunity_family_id") or "")
        related = by_family.get(fid, [])
        reviews.append({
            "opportunity_family_id": fid,
            "status": "selected" if related else "data_gap",
            "rationale": (
                "At least one scenario references this opportunity family."
                if related
                else "No LLM opportunity review was returned; retained as an explicit data gap for audit."
            ),
            "related_scenario_ids": related,
            "evidence_or_data_needed": opportunity.get("evidence_or_data_needed") or [],
        })
    return reviews


def _build_opportunity_space(case_model: dict[str, Any]) -> list[dict[str, Any]]:
    records = [r for r in case_model.get("records") or [] if isinstance(r, dict)]
    hotspots = [r for r in records if _is_hotspot(case_model, r)]
    product_text = _blob(case_model.get("product_name"), case_model.get("functional_unit"), case_model.get("system_boundary"))
    opportunities: list[dict[str, Any]] = []

    product_family = _product_family(product_text)
    material_hotspots = [r for r in hotspots if _record_family(r) == "material"]
    if material_hotspots and product_family not in {"unknown", "energy"}:
        product_material_hotspots = _records_matching_explicit_material(material_hotspots, product_family)
        product_scope_hotspots = product_material_hotspots or material_hotspots
        opportunities.append(_opportunity(
            f"product_composition:{product_family}",
            "Product-level composition / circularity",
            "product_composition",
            "circularity",
            (
                "Evaluate recycled content, secondary material, bio-based feedstock, or product-level material substitution "
                "without forcing the intervention onto a single precursor row."
            ),
            product_scope_hotspots,
            case_model,
            target_product=str(case_model.get("product_name") or ""),
            target_material=product_family,
            calculation_modes=["ratio_replacement", "external_factor"],
            evidence_or_data_needed=[
                "replacement ratio or recycled/secondary content range",
                "substitute-vs-baseline impact factor or mapped database substitute",
                "allocation/cut-off/substitution boundary claim",
                "functional equivalence and quality constraints",
            ],
        ))
        opportunities.append(_opportunity(
            f"production_route:{product_family}",
            "Alternative production or feedstock route",
            "production_route",
            "material",
            (
                "Evaluate alternative production routes for the product or dominant material system, such as bio-based, "
                "chemical recycling, lower-carbon precursor route, or process-route substitution."
            ),
            product_scope_hotspots,
            case_model,
            target_product=str(case_model.get("product_name") or ""),
            target_material=product_family,
            calculation_modes=["ratio_replacement", "database_replacement", "external_factor"],
            evidence_or_data_needed=[
                "route-specific substitute intensity or direct database candidate",
                "replacement share across conservative/central/ambitious bounds",
                "system-boundary and allocation treatment",
            ],
        ))
        opportunities.append(_opportunity(
            f"provider_upstream_decarbonization:{product_family}",
            "Dominant provider upstream decarbonization",
            "production_route",
            "material",
            (
                "Evaluate decarbonization inside dominant mapped provider/background processes rather than only foreground "
                "exchanges. Examples include upstream electricity-mix changes, fuel or heat switching, biomass/low-carbon "
                "reductants, electrode changes, process efficiency, supplier-specific low-carbon routes, or externally sourced "
                "provider intensity reduction factors."
            ),
            product_scope_hotspots,
            case_model,
            target_product=str(case_model.get("product_name") or ""),
            target_material=product_family,
            calculation_modes=["external_factor", "ratio_replacement", "database_replacement"],
            evidence_or_data_needed=[
                "provider-specific mechanism and affected upstream process step",
                "source-supported provider intensity reduction factor or compatible low-carbon provider dataset",
                "functional equivalence of the foreground material supplied to the same functional unit",
                "boundary statement that the intervention modifies the background/provider process, not the product FU",
            ],
        ))

    for family, label, target_scope, level, modes, needed in [
        ("electricity", "Low-carbon electricity supply", "energy_system", "energy", ["database_replacement"], ["compatible-voltage low-carbon electricity dataset"]),
        ("fuel", "Fuel or heat carrier switch", "energy_system", "energy", ["fuel_switch", "external_factor"], ["energy-equivalent replacement share", "substitute-vs-baseline impact factor or database candidate", "LHV/HHV or heat-service basis"]),
        ("transport", "Transport service mode or distance optimization", "transport_service", "transport", ["transport_switch", "amount_scaling"], ["mode split, distance, or tkm basis", "compatible transport dataset or source-claimed factor"]),
        ("direct_emission", "Direct emission abatement", "foreground_exchange", "process", ["amount_scaling", "external_factor"], ["abatement efficiency or reduction percent", "same functional unit and emission-control boundary claim"]),
    ]:
        group = [r for r in hotspots if _record_family(r) == family]
        if not group:
            continue
        opportunities.append(_opportunity(
            f"{level}:{family}",
            label,
            target_scope,
            level,
            _opportunity_description_for_family(family),
            group,
            case_model,
            target_product=str(case_model.get("product_name") or ""),
            target_material=family,
            calculation_modes=modes,
            evidence_or_data_needed=needed,
        ))

    process_records = [r for r in hotspots if _record_family(r) in {"material", "fuel", "direct_emission"}]
    if process_records:
        opportunities.append(_opportunity(
            "process:efficiency_or_yield",
            "Process efficiency, yield, or dosage optimization",
            "foreground_exchange",
            "process",
            (
                "Evaluate foreground amount reductions only when the baseline exchange amount per functional unit changes "
                "without changing the delivered functional unit."
            ),
            process_records,
            case_model,
            target_product=str(case_model.get("product_name") or ""),
            target_material="process inputs",
            calculation_modes=["amount_scaling", "external_factor"],
            evidence_or_data_needed=[
                "source-supported reduction percent for the foreground exchange",
                "functional-unit preservation rationale",
                "reason the change is not merely an unobservable upstream supplier change",
            ],
        ))

    return opportunities


def _records_matching_explicit_material(records: list[dict[str, Any]], target_material: str) -> list[dict[str, Any]]:
    return [
        record
        for record in records
        if _record_text_matches_target_material(_record_text(record), target_material)
    ]


def _record_text_matches_target_material(record_text: str, target_material: str) -> bool:
    target = _blob(target_material)
    text = _blob(record_text)
    if target == "cement":
        return _has_any(text, ["cement", "clinker", "binder"])
    if target == "steel":
        return _has_any(text, ["steel", "iron", "scrap"])
    if target == "aluminium":
        return _has_any(text, ["aluminium", "aluminum", "bauxite", "alumina"])
    if target == "paper_or_pulp":
        return _has_any(text, ["paper", "pulp", "fibre", "fiber", "paperboard", "board"])
    if target == "pet":
        return _has_any(text, ["pet", "polyethylene terephthalate", "terephthalic", "ethylene glycol", "isophthalic"])
    if target == "hdpe":
        return _has_any(text, ["hdpe", "polyethylene", "ethylene"])
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", target) if len(tok) >= 4]
    return bool(tokens) and all(tok in text for tok in tokens)


def _opportunity(
    family_id: str,
    name: str,
    target_scope: str,
    intervention_level: str,
    description: str,
    records: list[dict[str, Any]],
    case_model: dict[str, Any],
    *,
    target_product: str,
    target_material: str,
    calculation_modes: list[str],
    evidence_or_data_needed: list[str],
) -> dict[str, Any]:
    linked = [
        {
            "record_id": r.get("record_id"),
            "flow_name": r.get("flow_name"),
            "flow_class": r.get("flow_class"),
            "provider_name": r.get("provider_name"),
            "reference_product": r.get("reference_product"),
            "unit": r.get("unit"),
            "impact_share": r.get("impact_share"),
        }
        for r in records[:8]
    ]
    return {
        "opportunity_family_id": family_id,
        "name": name,
        "target_scope": target_scope,
        "intervention_level": intervention_level,
        "description": description,
        "target_product": target_product,
        "target_material": target_material,
        "allowed_calculation_modes": calculation_modes,
        "linked_record_ids": [str(r.get("record_id") or "") for r in records if r.get("record_id")],
        "linked_impact_share": sum(float(r.get("impact_share") or 0) for r in records),
        "linked_records": linked,
        "baseline_total_impact": case_model.get("baseline_total_impact"),
        "evidence_or_data_needed": evidence_or_data_needed,
    }


def _record_context(case_model: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for record in case_model.get("records") or []:
        if not isinstance(record, dict):
            continue
        rows.append({
            "record_id": record.get("record_id"),
            "flow_name": record.get("flow_name"),
            "flow_class": record.get("flow_class"),
            "amount": record.get("amount"),
            "unit": record.get("unit"),
            "converted_amount": record.get("converted_amount"),
            "provider_name": record.get("provider_name"),
            "reference_product": record.get("reference_product"),
            "provider_location": record.get("provider_location"),
            "impact_share": record.get("impact_share"),
            "is_selected_hotspot": _is_hotspot(case_model, record),
        })
    return rows[:40]


def _product_family(text: str) -> str:
    if any(x in text for x in ["polypropylene", " pp resin", " pp ", "rpp"]):
        return "polypropylene"
    if any(x in text for x in ["polyolefin", "polyolefin resin"]):
        return "polyolefin"
    if any(x in text for x in ["polyethylene terephthalate", "pet resin", " pet "]):
        return "pet"
    if any(x in text for x in ["high-density polyethylene", "high density polyethylene", "hdpe", "polyethylene resin"]):
        return "hdpe"
    if any(x in text for x in ["paper", "board", "pulp", "fiber", "fibre"]):
        return "paper_or_pulp"
    if any(x in text for x in ["aluminium", "aluminum", "bauxite", "alumina"]):
        return "aluminium"
    if any(x in text for x in ["steel", "iron"]):
        return "steel"
    if any(x in text for x in ["cement", "concrete", "clinker"]):
        return "cement"
    if any(x in text for x in ["ethanol", "methanol", "ammonia", "hydrogen", "biodiesel", "fuel"]):
        return "energy_or_chemical_product"
    if any(x in text for x in ["resin", "polymer", "plastic", "granulate"]):
        return "polymer"
    return "unknown"


def _record_family(record: dict[str, Any]) -> str:
    flow_class = str(record.get("flow_class") or "").lower()
    text = _record_text(record)
    if flow_class == "electricity" or "electricity" in text:
        return "electricity"
    if flow_class == "fuel_or_heat" or is_fuel_inventory_exchange(text, record_unit(record)):
        return "fuel"
    if flow_class == "transport" or is_transport_service_exchange(text, record_unit(record)):
        return "transport"
    if _record_is_water_service(record):
        return "water"
    if flow_class == "direct_emission" or str(record.get("exchange_type") or "").lower() == "biosphere":
        return "direct_emission"
    return "material"


def _opportunity_description_for_family(family: str) -> str:
    if family == "electricity":
        return "Replace or procure the electricity service from a lower-carbon generation mix while preserving voltage/service compatibility."
    if family == "fuel":
        return "Switch foreground fuel or heat service to lower-carbon carriers on an energy-equivalent basis."
    if family == "transport":
        return "Change freight mode split, distance, sourcing logistics, or transport technology while preserving delivered material service."
    if family == "direct_emission":
        return "Apply direct emission abatement, capture, leak prevention, or process-control reductions to foreground biosphere emissions."
    return "General opportunity family."


def _infer_target_scope(row: dict[str, Any]) -> str:
    text = _blob(
        row.get("scenario_id"),
        row.get("name"),
        row.get("description"),
        row.get("mechanism"),
        row.get("intervention_level"),
        row.get("calculation_mode"),
    )
    if any(x in text for x in ["product-level", "product level", "composition", "recycled content", "circularity", "closed-loop", "closed loop"]):
        return "product_composition"
    if any(x in text for x in ["route", "technology", "membrane", "production pathway", "process route", "bio-based", "bio based"]):
        return "production_route"
    if any(x in text for x in ["electricity", "grid", "fuel", "heat", "natural gas", "biomethane", "hydrogen"]):
        return "energy_system"
    if any(x in text for x in ["transport", "freight", "tkm", "mode shift", "distance"]):
        return "transport_service"
    if str(row.get("calculation_mode") or "") == "external_factor":
        return "external_literature_factor"
    return "foreground_exchange"


def _is_hotspot(case_model: dict[str, Any], record: dict[str, Any]) -> bool:
    selected = set(case_model.get("selected_hotspot_record_ids") or [])
    return not selected or str(record.get("record_id") or "") in selected


def _has_naoh_route(text: str) -> bool:
    return "sodium hydroxide" in text or "caustic soda" in text


def _has_direct_naoh_route_candidate(record: dict[str, Any]) -> bool:
    raw = record.get("raw") if isinstance(record.get("raw"), dict) else {}
    source_text = _blob(
        record.get("flow_name"),
        raw.get("flow_name"),
        raw.get("raw_flow_name"),
        raw.get("canonical_flow_name"),
    )
    return _has_naoh_route(source_text)


def _product_family_deterministic_scenarios(
    case_model: dict[str, Any],
    records: list[dict[str, Any]],
    product_text: str,
) -> list[OptimizationScenario]:
    family = _product_family(product_text)
    if family == "aluminium":
        return _aluminium_deterministic_scenarios(case_model, records)
    if family == "cement":
        return _cement_deterministic_scenarios(case_model, records)
    if family == "paper_or_pulp":
        return _paper_or_pulp_deterministic_scenarios(case_model, records)
    if family in {"polypropylene", "polyolefin", "polymer"}:
        return _polyolefin_deterministic_scenarios(case_model, records, family)
    return []


def _parameter_assumption(
    name: str,
    values: list[float],
    unit: str,
    source_basis: str,
    source_claim: str,
    *,
    uncertainty_note: str = "",
) -> dict[str, Any]:
    clean_values = [float(v) for v in values]
    parameter_set = {
        bound: {
            "parameter_name": name,
            "value": value,
            "unit": unit,
            "source_basis": source_basis,
            "source_claim": source_claim,
            "source_verification": "not_performed",
            "human_review_required": True,
        }
        for bound, value in zip(["conservative", "central", "ambitious"], clean_values)
    }
    return {
        "name": name,
        "values": clean_values,
        "parameter_value": clean_values[1] if len(clean_values) > 1 else clean_values[0],
        "unit": unit,
        "parameter_set": parameter_set,
        "source_basis": source_basis,
        "source_claim": source_claim,
        "source_verification": "not_performed",
        "human_review_required": True,
        "uncertainty_note": uncertainty_note,
    }


def _records_hotspot_basis(records: list[dict[str, Any]]) -> str:
    if not records:
        return ""
    parts = []
    for record in records[:6]:
        rid = str(record.get("record_id") or "")
        flow = str(record.get("flow_name") or "")
        try:
            share = float(record.get("impact_share") or 0.0)
            parts.append(f"{rid} {flow} ({share:.2%} of baseline impact)")
        except Exception:
            parts.append(f"{rid} {flow}")
    return "; ".join(parts)


def _cement_product_material_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    for record in records:
        text = _record_text(record)
        if _record_is_material_or_chemical_like_for_planner(record) and _has_any(text, [
            "cement",
            "clinker",
            "gypsum",
            "limestone",
            "slag",
            "fly ash",
            "calcined clay",
            "binder",
        ]):
            selected.append(record)
    return selected


def _cement_kiln_fuel_emission_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    for record in records:
        text = _record_text(record)
        if _has_any(text, ["carbon dioxide", "co2"]) and _has_any(text, ["fuel", "kiln", "combustion"]):
            selected.append(record)
    if selected:
        return selected
    return [
        record
        for record in records
        if _record_family(record) == "fuel" and _has_any(_record_text(record), ["coal", "coke", "rdf", "fuel", "kiln"])
    ]


def _polyolefin_body_material_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    for record in records:
        text = _record_text(record)
        if _record_is_material_or_chemical_like_for_planner(record) and _has_any(text, [
            "polypropylene",
            "propylene",
            "polyolefin",
            "polyethylene",
            "ethylene",
            "resin",
            "polymer",
        ]):
            selected.append(record)
    if selected:
        return selected
    material_records = [record for record in records if _record_family(record) == "material"]
    material_records.sort(key=lambda r: float(r.get("impact_share") or 0.0), reverse=True)
    return material_records[:1]


def _paper_pulp_material_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    for record in records:
        text = _record_text(record)
        if not _record_is_material_or_chemical_like_for_planner(record):
            continue
        if _has_any(text, [
            "chemical",
            "inorganic",
            "sodium hydroxide",
            "hydrogen peroxide",
            "calcium carbonate",
            "silicate",
            "caustic",
            "additive",
            "starch",
            "retention aid",
            "water treatment",
            "wastewater treatment",
        ]):
            continue
        if _has_any(text, [
            "paper",
            "paperboard",
            "pulp",
            "fibre",
            "fiber",
            "deink",
            "kraft",
            "bctmp",
            "recycled",
        ]):
            selected.append(record)
    return selected


def _paper_chemical_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    for record in records:
        text = _record_text(record)
        if _record_is_material_or_chemical_like_for_planner(record) and _has_any(text, [
            "chemical",
            "inorganic",
            "sodium hydroxide",
            "hydrogen peroxide",
            "calcium carbonate",
            "silicate",
            "caustic",
            "additive",
            "starch",
            "retention aid",
        ]):
            selected.append(record)
    return selected


def _record_is_material_or_chemical_like_for_planner(record: dict[str, Any]) -> bool:
    family = _record_family(record)
    if family in {"electricity", "fuel", "transport", "direct_emission", "water"}:
        return False
    return True


def _paper_or_pulp_deterministic_scenarios(
    case_model: dict[str, Any],
    records: list[dict[str, Any]],
) -> list[OptimizationScenario]:
    scenarios: list[OptimizationScenario] = []
    pulp_records = _paper_pulp_material_records(records)
    chemical_records = _paper_chemical_records(records)
    product_name = str(case_model.get("product_name") or "")

    if pulp_records:
        scenarios.append(_scenario(
            "paper_recycled_fibre_content_increase",
            "Incremental recycled fibre content increase",
            (
                "Increase recycled or deinked fibre content within the same paper or board product, "
                "displacing a bounded share of virgin fibre burden while preserving product quality."
            ),
            "circularity",
            [str(r.get("record_id") or "") for r in pulp_records],
            "product-level recycled-fibre substitution using replacement share and recycled-vs-virgin impact reduction factor",
            "external_factor",
            "literature_parameter",
            "scenario",
            "medium",
            [
                _parameter_assumption(
                    "replacement_ratio",
                    [0.02, 0.05, 0.07],
                    "fraction",
                    "NCASI and CEPI paper recycling reports, paperboard recycled-content LCA literature, and sector EPD summaries.",
                    (
                        "For already high-recycled paperboard grades, additional recycled-fibre content is normally "
                        "incremental and quality-limited; NCASI/CEPI-style reports document recycled-fibre use and "
                        "LCA sensitivity to allocation and fibre quality."
                    ),
                    uncertainty_note="The feasible increment depends on baseline recycled content, strength targets, yield losses, and deinking quality.",
                ),
                _parameter_assumption(
                    "relative_impact_reduction_percent",
                    [45.0, 55.0, 65.0],
                    "percent",
                    "CEPI recycling reports, NCASI technical bulletin/report evidence, and recycled-vs-virgin pulp LCA literature.",
                    (
                        "Recycled or deinked fibre is commonly reported with lower cradle-to-gate GWP than virgin pulp "
                        "under cut-off accounting, but the magnitude varies with collection, deinking yield, and energy mix."
                    ),
                    uncertainty_note="Allocation method and yield loss can materially change the relative impact reduction.",
                ),
            ],
            [
                "recycled fibre content paperboard LCA GWP reduction",
                "deinked pulp compared with virgin pulp greenhouse gas paperboard",
                "NCASI CEPI recycled paper fibre life cycle assessment report",
            ],
            generated_by="deterministic_product_family_scaffold",
            selection_rationale="Product-family paper scaffold retained because recycled-fibre content is a standard circularity lever for paper and board products.",
            hotspot_basis=_records_hotspot_basis(pulp_records),
            technical_feasibility_rationale="Additional recycled fibre can preserve product function only when strength, brightness, contamination, and machine runnability constraints are satisfied.",
            parameter_basis="Uses source-backed recycled-content increments and recycled-vs-virgin fibre reduction factors; allocation and quality constraints require review.",
            scenario_family_id="paper:recycled_fibre_content",
            pathway_id="paper_recycled_fibre_content",
            target_scope="product_composition",
            target_product=product_name,
            target_material="paper fibre blend",
            opportunity_family_id="product_composition:paper_or_pulp",
            methodology_claims={
                "functional_unit_consistency": "qualified",
                "system_boundary_consistency": "qualified",
                "allocation_consistency": "qualified",
                "functional_equivalence": "qualified",
            },
            expected_boundary_change="product-level fibre furnish change within the same paper or board functional unit",
            allocation_assumption="Cut-off recycled-content accounting unless the reviewed source specifies another allocation approach",
            functional_equivalence_claim="Additional recycled or deinked fibre replaces a fraction of virgin fibre while meeting the same paper or board performance specification.",
        ))

    if chemical_records:
        scenarios.append(_scenario(
            "paper_inorganic_chemical_decarbonization",
            "Decarbonized inorganic chemicals supply",
            (
                "Reduce upstream GWP of inorganic chemicals used in paper production through supplier decarbonization, "
                "such as low-carbon chlor-alkali electricity, peroxide process improvements, or low-carbon mineral fillers."
            ),
            "material",
            [str(r.get("record_id") or "") for r in chemical_records],
            "supplier-side external reduction factor for paper-production inorganic chemical inputs",
            "external_factor",
            "literature_parameter",
            "scenario",
            "low",
            [
                _parameter_assumption(
                    "external_reduction_percent",
                    [20.0, 40.0, 65.0],
                    "percent",
                    "IEA chemical-sector decarbonization reports, CEFIC low-carbon roadmap, and chlor-alkali renewable-electricity LCA literature.",
                    (
                        "Low-carbon electricity and process-efficiency measures in chlor-alkali and other inorganic "
                        "chemical supply chains can materially reduce supplier cradle-to-gate GWP; CEFIC/IEA roadmaps "
                        "report large sectoral decarbonization potential."
                    ),
                    uncertainty_note="The exact reduction depends on the chemical mix hidden inside aggregated market datasets.",
                ),
            ],
            [
                "low carbon inorganic chemicals paper production GWP reduction",
                "chlor-alkali renewable electricity sodium hydroxide LCA reduction",
                "CEFIC low carbon roadmap inorganic chemicals decarbonization",
            ],
            generated_by="deterministic_product_family_scaffold",
            selection_rationale="Product-family paper scaffold retained because inorganic chemicals can be a major supplier-side hotspot in recycled paperboard cases.",
            hotspot_basis=_records_hotspot_basis(chemical_records),
            technical_feasibility_rationale="Supplier decarbonization preserves the same chemical service when the chemical product specification and dosage remain unchanged.",
            parameter_basis="Uses source-backed supplier decarbonization bounds; the hidden chemical mix and supplier geography require review.",
            scenario_family_id="paper:chemical_decarbonization",
            pathway_id="paper_chemical_decarbonization",
            target_scope="production_route",
            target_product=product_name,
            target_material="inorganic chemicals supply",
            opportunity_family_id="provider_upstream_decarbonization:paper_or_pulp",
            methodology_claims={
                "functional_unit_consistency": "pass",
                "system_boundary_consistency": "qualified",
                "allocation_consistency": "not_applicable",
                "functional_equivalence": "exact",
            },
            expected_boundary_change="supplier-route decarbonization for the same chemical inputs and paper product functional unit",
            allocation_assumption="No avoided burden or co-product credit is added by the scenario; supplier factor must include upstream burdens.",
            functional_equivalence_claim="The same chemical input service and paper product functional unit are preserved; only supplier cradle-to-gate intensity changes.",
        ))

    return scenarios


def _cement_deterministic_scenarios(
    case_model: dict[str, Any],
    records: list[dict[str, Any]],
) -> list[OptimizationScenario]:
    scenarios: list[OptimizationScenario] = []
    cement_material_records = _cement_product_material_records(records)
    kiln_fuel_emission_records = _cement_kiln_fuel_emission_records(records)

    if cement_material_records:
        scenarios.append(_scenario(
            "cement_clinker_substitution_scm",
            "Clinker substitution with supplementary cementitious materials",
            (
                "Reduce product clinker ratio by substituting supplementary cementitious materials such as slag, "
                "fly ash, limestone, or calcined clay while preserving cement functional performance."
            ),
            "circularity",
            [str(r.get("record_id") or "") for r in cement_material_records],
            "product-level clinker ratio reduction with low-burden SCM replacement",
            "external_factor",
            "literature_parameter",
            "scenario",
            "medium",
            [
                _parameter_assumption(
                    "external_reduction_percent",
                    [7.1, 14.3, 21.4],
                    "percent",
                    "IEA Cement Technology Roadmap, GCCA GNR clinker-ratio data, and Scrivener et al. cement/SCM literature.",
                    (
                        "Global clinker ratio reduction from about 0.70 toward 0.65/0.60/0.55 can reduce cement "
                        "GWP by roughly 7/14/21% when SCMs provide the same binder function with much lower GWP."
                    ),
                ),
                _parameter_assumption(
                    "substitute_intensity_ratio",
                    [0.05, 0.05, 0.05],
                    "fraction",
                    "ecoinvent 3.9.1 clinker/SCM background ranges and Scrivener et al. (2018) low-clinker cement review.",
                    "SCM burdens are typically a small fraction of clinker burdens under cut-off style accounting, with transport and allocation requiring review.",
                ),
            ],
            [
                "clinker substitution supplementary cementitious material GWP reduction cement",
                "cement clinker ratio SCM slag fly ash calcined clay LCA reduction",
                "IEA cement technology roadmap clinker ratio supplementary cementitious materials",
            ],
            generated_by="deterministic_product_family_scaffold",
            selection_rationale="Product-family cement scaffold retained because clinker/SCM substitution is a standard route-level decarbonization option for cement products.",
            hotspot_basis=_records_hotspot_basis(cement_material_records),
            technical_feasibility_rationale="SCM substitution can preserve binder function when cement standards, strength class, and SCM availability are satisfied.",
            parameter_basis="Uses source-backed clinker-ratio reduction bounds and an SCM-to-clinker intensity ratio; expert review should confirm regional SCM availability and cement standard compliance.",
            scenario_family_id="cement:clinker_scm",
            target_scope="product_composition",
            target_product=str(case_model.get("product_name") or ""),
            target_material="clinker and supplementary cementitious materials",
            opportunity_family_id="product_composition:cement",
            methodology_claims={
                "functional_unit_consistency": "qualified",
                "system_boundary_consistency": "qualified",
                "allocation_consistency": "qualified",
                "functional_equivalence": "qualified",
            },
            expected_boundary_change="product-level binder composition change within the same cement functional unit",
            allocation_assumption="ecoinvent cut-off style accounting unless a selected SCM source specifies another allocation rule",
            functional_equivalence_claim="The cement product must meet the same strength/performance class; SCM displaces clinker as a functionally equivalent binder fraction.",
        ))

    if kiln_fuel_emission_records:
        scenarios.append(_scenario(
            "cement_alternative_fuel_tsr_rdf",
            "Higher RDF thermal substitution rate in cement kiln fuel",
            (
                "Increase the kiln thermal substitution rate using refuse-derived fuel or biomass-rich alternative fuels, "
                "reducing fossil fuel-related kiln CO2 while preserving delivered kiln heat."
            ),
            "energy",
            [str(r.get("record_id") or "") for r in kiln_fuel_emission_records],
            "external factor on kiln fuel CO2 records from higher RDF/alternative-fuel TSR",
            "external_factor",
            "literature_parameter",
            "scenario",
            "medium",
            [
                _parameter_assumption(
                    "replacement_ratio",
                    [0.30, 0.40, 0.50],
                    "fraction",
                    "Chatziaras et al. (2016) review of waste-derived fuels in cement kilns and cement-industry TSR reports.",
                    "Modern precalciner cement kilns can co-process substantial RDF/alternative-fuel shares, subject to fuel quality and clinker quality constraints.",
                ),
                _parameter_assumption(
                    "relative_impact_reduction_percent",
                    [15.0, 25.0, 35.0],
                    "percent",
                    "Güereca et al. solid recovered fuel co-processing LCA and cement-kiln alternative fuel LCA literature.",
                    "RDF/solid-recovered-fuel substitution can reduce fossil fuel-related GWP depending on biogenic fraction, avoided-waste assumptions, and fuel preparation burdens.",
                ),
            ],
            [
                "cement kiln RDF thermal substitution rate GWP reduction LCA",
                "refuse derived fuel cement kiln co-processing greenhouse gas reduction",
                "alternative fuel thermal substitution rate cement clinker LCA",
            ],
            generated_by="deterministic_product_family_scaffold",
            selection_rationale="Product-family cement scaffold retained because alternative fuel TSR is a standard kiln-fuel decarbonization route.",
            hotspot_basis=_records_hotspot_basis(kiln_fuel_emission_records),
            technical_feasibility_rationale="RDF/alternative fuel substitution preserves kiln heat service when calorific value, chlorine, moisture, and clinker quality constraints are managed.",
            parameter_basis="Uses source-backed TSR bounds and fossil fuel-related relative GWP reduction bounds; should be reviewed for local RDF composition and allocation.",
            scenario_family_id="cement:alternative_fuel_tsr",
            target_scope="energy_system",
            target_product=str(case_model.get("product_name") or ""),
            target_material="kiln fuel CO2",
            opportunity_family_id="energy:fuel",
            methodology_claims={
                "functional_unit_consistency": "qualified",
                "system_boundary_consistency": "qualified",
                "allocation_consistency": "qualified",
                "functional_equivalence": "qualified",
            },
            expected_boundary_change="kiln fuel mix change for the same cement output; direct kiln fuel CO2 records are the affected baseline records",
            allocation_assumption="No avoided-waste credit is assumed unless separately specified; RDF preparation burdens should remain inside the substitute factor.",
            functional_equivalence_claim="RDF or alternative fuel replaces a fraction of kiln thermal energy while preserving the same clinker/cement output.",
        ))

    return scenarios


def _polyolefin_deterministic_scenarios(
    case_model: dict[str, Any],
    records: list[dict[str, Any]],
    family: str,
) -> list[OptimizationScenario]:
    scenarios: list[OptimizationScenario] = []
    polymer_records = _polyolefin_body_material_records(records)
    product_name = str(case_model.get("product_name") or "")
    material_name = "polypropylene" if family == "polypropylene" else "polyolefin resin"

    if polymer_records:
        scenarios.append(_scenario(
            "polyolefin_postconsumer_recycled_content",
            "Post-consumer recycled polyolefin content",
            "Substitute a source-supported share of virgin polyolefin resin burden with post-consumer recycled resin while preserving product function.",
            "circularity",
            [str(r.get("record_id") or "") for r in polymer_records],
            "product-level recycled-content substitution using replacement share and recycled-vs-virgin impact reduction factor",
            "external_factor",
            "literature_parameter",
            "scenario",
            "low",
            [
                _parameter_assumption(
                    "replacement_ratio",
                    [0.10, 0.20, 0.30],
                    "fraction",
                    "Ellen MacArthur Foundation circular plastics reports, PlasticsEurope recycling summaries, and recycled polyolefin market/EPD literature.",
                    "Commercial PCR content claims for non-food polyolefin products commonly fall in the 10-30% range, with quality constraints requiring review.",
                ),
                _parameter_assumption(
                    "relative_impact_reduction_percent",
                    [60.0, 68.0, 75.0],
                    "percent",
                    "Franklin Associates recycled PP/HDPE LCA studies and plastic recycling LCA literature.",
                    "Mechanical recycled polyolefin resin is commonly reported to have substantially lower cradle-to-gate GWP than virgin resin under cut-off accounting.",
                ),
            ],
            [
                "postconsumer recycled polypropylene content LCA GWP reduction",
                "recycled polyolefin resin compared with virgin resin greenhouse gas reduction",
                "Franklin Associates recycled PP life cycle impact postconsumer recycled content",
            ],
            generated_by="deterministic_product_family_scaffold",
            selection_rationale="Product-family polyolefin scaffold retained because recycled-content substitution is a standard circularity strategy for resin products.",
            hotspot_basis=_records_hotspot_basis(polymer_records),
            technical_feasibility_rationale="PCR resin can displace a bounded share of virgin resin when melt-flow, contamination, odor, additive, and application-quality constraints are satisfied.",
            parameter_basis="Uses source-backed recycled-content shares and recycled-vs-virgin GWP reduction factors; allocation and quality constraints require review.",
            scenario_family_id="polyolefin:recycled_content",
            target_scope="product_composition",
            target_product=product_name,
            target_material=material_name,
            opportunity_family_id=f"product_composition:{family}",
            methodology_claims={
                "functional_unit_consistency": "qualified",
                "system_boundary_consistency": "qualified",
                "allocation_consistency": "qualified",
                "functional_equivalence": "qualified",
            },
            expected_boundary_change="product-level recycled-content change within the same resin functional unit",
            allocation_assumption="Cut-off recycled-content accounting unless the reviewed source specifies substitution or allocation credits",
            functional_equivalence_claim="Recycled resin replaces a fraction of virgin resin in the same application while meeting equivalent material performance requirements.",
        ))

        scenarios.append(_scenario(
            "polyolefin_closed_loop_recycled_content",
            "Closed-loop recycled polyolefin content",
            "Evaluate higher-quality closed-loop or controlled-stream recycled polyolefin content with a larger replacement share than mixed PCR.",
            "circularity",
            [str(r.get("record_id") or "") for r in polymer_records],
            "product-level closed-loop recycled-content substitution using replacement share and recycled-vs-virgin impact reduction factor",
            "external_factor",
            "literature_parameter",
            "scenario",
            "medium",
            [
                _parameter_assumption(
                    "replacement_ratio",
                    [0.30, 0.40, 0.50],
                    "fraction",
                    "McKinsey plastics recycling system studies, PlasticsEurope circular economy reports, and controlled-stream mechanical/chemical recycling literature.",
                    "Closed-loop or controlled-stream recycling can support higher recycled-content shares than mixed PCR when quality control and supply are available.",
                ),
                _parameter_assumption(
                    "relative_impact_reduction_percent",
                    [65.0, 75.0, 85.0],
                    "percent",
                    "Uekert et al. and NIST/industry plastic recycling LCA datasets for mechanical and complementary recycling pathways.",
                    "Low-carbon closed-loop recycling can substantially reduce resin GWP, with results sensitive to electricity mix, sorting losses, and hydrogen or solvent inputs.",
                ),
            ],
            [
                "closed-loop recycled polypropylene content GWP reduction LCA",
                "controlled stream recycled polyolefin resin circularity greenhouse gas reduction",
                "polypropylene mechanical chemical recycling LCA reduction factor",
            ],
            generated_by="deterministic_product_family_scaffold",
            selection_rationale="Product-family polyolefin scaffold retained because closed-loop recycled content is a distinct higher-ambition circularity route.",
            hotspot_basis=_records_hotspot_basis(polymer_records),
            technical_feasibility_rationale="Closed-loop streams can preserve resin performance at higher recycled-content shares when feedstock quality and additives are controlled.",
            parameter_basis="Uses source-backed high-quality recycled-content shares and recycled-vs-virgin GWP reduction factors; quality and allocation require review.",
            scenario_family_id="polyolefin:closed_loop_recycled_content",
            target_scope="product_composition",
            target_product=product_name,
            target_material=material_name,
            opportunity_family_id=f"product_composition:{family}",
            methodology_claims={
                "functional_unit_consistency": "qualified",
                "system_boundary_consistency": "qualified",
                "allocation_consistency": "qualified",
                "functional_equivalence": "qualified",
            },
            expected_boundary_change="product-level closed-loop recycled-content change within the same resin functional unit",
            allocation_assumption="Cut-off recycled-content accounting unless the reviewed source specifies substitution or allocation credits",
            functional_equivalence_claim="Closed-loop recycled resin replaces a fraction of virgin resin in the same application while meeting equivalent material performance requirements.",
        ))

    scenarios.append(_scenario(
        "polyolefin_bio_based_production_route",
        "Bio-based polyolefin production route",
        "Evaluate a drop-in bio-based or renewable-feedstock polyolefin production route using a source-backed relative GWP reduction factor.",
        "material",
        [],
        "route-level substitution of fossil resin production with drop-in bio-based or renewable-feedstock resin",
        "external_factor",
        "literature_parameter",
        "scenario",
        "medium",
        [
            _parameter_assumption(
                "relative_impact_reduction_percent",
                [50.0, 70.0, 85.0],
                "percent",
                "Braskem I'm green EPDs, Neste renewable polymers studies, and peer-reviewed bio-polyolefin LCA literature.",
                "Drop-in bio-based or renewable-feedstock polyolefins can report substantially lower cradle-to-gate GWP than fossil routes, depending on feedstock, allocation, land-use change, and energy mix.",
            ),
        ],
        [
            "bio-based polypropylene EPD GWP reduction compared with fossil polypropylene",
            "renewable feedstock polypropylene LCA cradle-to-gate greenhouse gas reduction",
            "drop-in bio-based polyolefin production route LCA",
        ],
        generated_by="deterministic_product_family_scaffold",
        selection_rationale="Product-family polyolefin scaffold retained because drop-in bio-based resin is a route-level decarbonization option that may not map to a single foreground row.",
        hotspot_basis=_records_hotspot_basis(polymer_records) if polymer_records else "Product-level route factor; no single compatible foreground row is required.",
        technical_feasibility_rationale="Bio-based/renewable-feedstock resin is treated as a drop-in route only when product specifications and performance are equivalent.",
        parameter_basis="Uses source-backed relative route GWP reduction bounds; land-use change, allocation, and feedstock certification require review.",
        scenario_family_id="polyolefin:bio_based_route",
        target_scope="production_route",
        target_product=product_name,
        target_material=material_name,
        opportunity_family_id=f"production_route:{family}",
        methodology_claims={
            "functional_unit_consistency": "qualified",
            "system_boundary_consistency": "qualified",
            "allocation_consistency": "qualified",
            "functional_equivalence": "qualified",
        },
        expected_boundary_change="route-level supplier/feedstock change for the same resin functional unit",
        allocation_assumption="Biogenic carbon, land-use change, and co-product allocation must follow the cited route source; no extra credits are assumed by default",
        functional_equivalence_claim="Bio-based or renewable-feedstock polyolefin is a drop-in resin route for the same product specification and functional unit.",
    ))

    return scenarios


def _aluminium_deterministic_scenarios(
    case_model: dict[str, Any],
    records: list[dict[str, Any]],
) -> list[OptimizationScenario]:
    scenarios: list[OptimizationScenario] = []
    material_records = _aluminium_body_material_records(records)
    pfc_records = _aluminium_pfc_records(records)
    inert_rows = _aluminium_inert_anode_scope_records(records)

    if pfc_records:
        scenarios.append(_scenario(
            "pfc_emission_abatement",
            "PFC emission abatement",
            "Reduce CF4/C2F6 anode-effect emissions through anode-effect monitoring, control, and operational abatement.",
            "process",
            [str(r.get("record_id") or "") for r in pfc_records],
            "PFC direct emission reduction for aluminium smelting anode effects",
            "not_computable",
            "assumption_only",
            "exploratory",
            "low",
            [],
            [
                "aluminium PFC emission abatement anode effect reduction percent",
                "primary aluminium CF4 C2F6 abatement efficiency",
                "aluminium smelter anode effect control PFC emissions reduction",
            ],
            target_scope="foreground_exchange",
            target_material="PFC emissions",
            opportunity_family_id="process:pfc_abatement_aluminium",
            selection_rationale="Generic aluminium deterministic candidate because CF4/C2F6 rows are explicit direct-emission records.",
            source_requirements=[
                "source-supported PFC abatement or anode-effect control reduction percent",
                "claim that the reduction applies to explicit CF4/C2F6 foreground emission rows",
                "functional-unit and production-output equivalence after operational control",
            ],
            not_computable_reason="Missing source-supported PFC abatement reduction parameter.",
        ))

    if inert_rows:
        scenarios.append(_scenario(
            "inert_anode_smelting",
            "Inert anode aluminum smelting",
            "Evaluate inert anode smelting as an ambitious aluminium production-route scenario that reduces carbon anode consumption and associated PFC/direct carbon emissions.",
            "process",
            [str(r.get("record_id") or "") for r in inert_rows],
            "inert anode route reduces carbon anode and anode-effect related burdens",
            "not_computable",
            "assumption_only",
            "exploratory",
            "high",
            [],
            [
                "inert anode aluminium smelting GHG reduction percent",
                "primary aluminium inert anode LCA greenhouse gas reduction",
                "inert anode smelting carbon anode consumption reduction",
            ],
            target_scope="production_route",
            target_material="primary aluminium smelting",
            opportunity_family_id="production_route:aluminium_inert_anode",
            selection_rationale="Generic aluminium deterministic candidate for primary aluminium cases with carbon/anode/PFC-related records.",
            source_requirements=[
                "source-supported inert-anode reduction factor or substitute route intensity",
                "scope of affected carbon anode, coke, PFC, and smelting-related records",
                "boundary and product-quality equivalence for primary aluminium smelting route",
            ],
            not_computable_reason="Missing source-supported inert-anode route parameter and boundary claim.",
        ))

    if material_records:
        scenarios.append(_scenario(
            "product_composition_aluminium_recycled_content",
            "Recycled content aluminium",
            "Evaluate partial substitution of primary aluminium material burden with recycled-content aluminium while preserving product function.",
            "circularity",
            [str(r.get("record_id") or "") for r in material_records],
            "product-level recycled-content substitution for aluminium material burden",
            "not_computable",
            "assumption_only",
            "exploratory",
            "medium",
            [],
            ["aluminium scrap, new", "aluminium, cast alloy, recycled", "secondary aluminium"],
            target_scope="product_composition",
            target_material="aluminium",
            opportunity_family_id="product_composition:aluminium",
            selection_rationale="Generic aluminium circularity candidate bound to aluminium body/material precursor rows when present.",
            source_requirements=[
                "source-supported recycled-content substitution ratio",
                "source-supported secondary-vs-primary aluminium impact reduction or substitute intensity ratio",
                "allocation, cut-off, and quality equivalence basis for recycled aluminium content",
            ],
            not_computable_reason="Missing source-supported recycled-content ratio and substitute impact factor.",
        ))

    return scenarios


def _aluminium_body_material_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for record in records:
        text = _record_text(record)
        rid = str(record.get("record_id") or "")
        if not rid:
            continue
        if any(term in text for term in ("bauxite", "alumina", "aluminium", "aluminum", "lime", "sodium hydroxide", "bitumen", "fluoride", "cryolite")):
            if float(record.get("impact_share") or 0) > 0:
                out.append(record)
    return out


def _aluminium_pfc_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for record in records:
        text = _record_text(record)
        if any(term in text for term in ("tetrafluoromethane", "cf4", "hexafluoroethane", "c2f6", "pfc")):
            out.append(record)
    return out


def _aluminium_inert_anode_scope_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for record in records:
        text = _record_text(record)
        if any(term in text for term in ("coke", "carbon anode", "anode", "tetrafluoromethane", "cf4", "hexafluoroethane", "c2f6", "fluoride", "cryolite")):
            out.append(record)
        elif any(term in text for term in ("bauxite", "alumina", "sodium hydroxide", "bitumen")) and float(record.get("impact_share") or 0) > 0:
            out.append(record)
    return out


def _is_heat_or_steam_record(record: dict[str, Any]) -> bool:
    text = _record_text(record)
    return any(term in text for term in ("steam", " heat", "thermal energy", "district heat", "industrial heat"))


def _fuel_switch_search_terms(record: dict[str, Any]) -> list[str]:
    text = _record_text(record)
    if "coal" in text or "coke" in text:
        return ["biomass fuel", "charcoal", "alternative fuel", "low-carbon solid fuel"]
    if "natural gas" in text or "methane" in text:
        return ["biomethane", "biogas", "renewable natural gas", "hydrogen fuel"]
    if any(term in text for term in ("diesel", "fuel oil", "gasoline", "petrol")):
        return ["renewable diesel", "biodiesel", "hydrotreated vegetable oil", "low-carbon liquid fuel"]
    return ["low-carbon fuel", "alternative fuel", "renewable fuel"]


def _material_recycling_terms(record: dict[str, Any]) -> list[str]:
    text = _record_text(record)
    if _record_family(record) != "material" or _record_is_water_service(record):
        return []
    if any(term in text for term in ["waste", "treatment", "landfill", "incineration", "emission", "sludge"]):
        return []
    material_terms = [
        ("aluminium", ["aluminium, cast alloy, recycled", "aluminium scrap, new", "secondary aluminium"]),
        ("aluminum", ["aluminium, cast alloy, recycled", "aluminium scrap, new", "secondary aluminium"]),
        ("steel", ["steel, low-alloyed, electric arc furnace route", "steel scrap", "secondary steel"]),
        ("iron", ["steel, low-alloyed, electric arc furnace route", "steel scrap", "secondary steel"]),
        ("silicon", ["silicon, metallurgical grade", "silicon production, metallurgical grade, low-carbon electricity"]),
        ("ferrosilicon", ["ferrosilicon production, low-carbon electricity", "ferrosilicon"]),
        ("cement", ["cement, alternative constituents", "limestone calcined clay cement", "cement, blended"]),
        ("clinker", ["clinker substitution", "limestone calcined clay cement", "blast furnace slag cement"]),
        ("concrete", ["concrete, with cement substitutes", "concrete, recycled aggregate", "low clinker concrete"]),
        ("paper", ["paper, recycled", "waste paper, sorted", "recycled paper"]),
        ("pulp", ["market for pulp, recycled", "waste paper, sorted", "recycled pulp"]),
        ("pet", ["polyethylene terephthalate, granulate, recycled", "recycled PET"]),
        ("polyethylene terephthalate", ["polyethylene terephthalate, granulate, recycled", "recycled PET"]),
        ("polyethylene", ["polyethylene, high density, granulate, recycled", "recycled polyethylene"]),
        ("hdpe", ["polyethylene, high density, granulate, recycled", "recycled HDPE"]),
        ("plastic", ["plastic granulate, recycled", "recycled plastic"]),
        ("resin", ["resin, recycled", "recycled polymer"]),
        ("methanol", ["methanol, from biomass", "methanol, from biogas", "renewable methanol"]),
        ("ethanol", ["ethanol, from lignocellulosic feedstock", "bioethanol"]),
        ("biodiesel", ["biodiesel, from used cooking oil", "biodiesel, from waste oil"]),
        ("ammonia", ["ammonia, liquid, from hydrogen", "green ammonia"]),
        ("hydrogen", ["hydrogen, gaseous, electrolysis", "hydrogen, gaseous, renewable electricity"]),
    ]
    for needle, terms in material_terms:
        if needle in text:
            return terms
    flow = str(record.get("flow_name") or "").strip()
    if not flow:
        return []
    return [
        f"recycled {flow}",
        f"secondary {flow}",
        f"low-carbon {flow}",
    ]


def _generic_material_family(record: dict[str, Any]) -> str:
    text = _record_text(record)
    for name, needles in {
        "aluminium": ["aluminium", "aluminum", "bauxite", "alumina"],
        "steel": ["steel", "iron", "ferrosilicon"],
        "cement": ["cement", "clinker", "concrete"],
        "paper_or_pulp": ["paper", "pulp", "fiber", "fibre"],
        "polymer": ["polyethylene", "pet", "plastic", "resin", "polymer"],
        "energy_or_chemical_product": ["methanol", "ethanol", "ammonia", "hydrogen", "biodiesel"],
    }.items():
        if any(needle in text for needle in needles):
            return name
    return _sid(record.get("flow_name") or "material")


def _foreground_efficiency_candidate(record: dict[str, Any]) -> bool:
    if not _is_hotspot({"selected_hotspot_record_ids": []}, record):
        return False
    if _record_is_water_service(record):
        return False
    family = _record_family(record)
    if family in {"electricity", "fuel", "transport", "direct_emission"}:
        return False
    text = _record_text(record)
    if any(term in text for term in ["waste treatment", "landfill", "incineration", "avoided", "credit"]):
        return False
    return family == "material"


def _foreground_efficiency_search_terms(record: dict[str, Any], case_model: dict[str, Any]) -> list[str]:
    flow = str(record.get("flow_name") or "foreground input").strip()
    product = str(case_model.get("product_name") or "").strip()
    terms = [
        f"{flow} consumption reduction {product}".strip(),
        f"{flow} input efficiency LCA reduction percent".strip(),
        f"{product} process efficiency {flow} reduction percent".strip(),
    ]
    return list(dict.fromkeys([term for term in terms if term]))


def _record_hotspot_basis(record: dict[str, Any]) -> str:
    rid = str(record.get("record_id") or "")
    share = record.get("impact_share")
    try:
        pct = float(share) * 100.0
        return f"{rid} contributes {pct:.2f}% of baseline impact."
    except Exception:
        return f"{rid} is in the selected baseline hotspot set."


def _blob(*values: Any) -> str:
    return " ".join(str(v or "").lower() for v in values)


def _has_any(text: str, needles: list[str]) -> bool:
    return any(needle in text for needle in needles)


def _record_text(record: dict[str, Any], *values: Any) -> str:
    fields = [
        "flow_name",
        "flow_type",
        "flow_class",
        "stage",
        "amount",
        "unit",
        "provider_name",
        "reference_product",
        "provider_location",
        "provider_unit",
        "exchange_type",
    ]
    return _blob(*(record.get(k) for k in fields), *values)


def _record_is_water_service(record: dict[str, Any]) -> bool:
    flow_class = str(record.get("flow_class") or "").lower()
    if flow_class in {"water_input", "water"}:
        return True
    flow = str(record.get("flow_name") or "").lower()
    provider = str(record.get("provider_name") or "").lower()
    ref = str(record.get("reference_product") or "").lower()
    if any(x in flow for x in ["cooling water", "demineralized water", "demineralised water", "process water", "tap water"]):
        return True
    if provider in {"market for tap water", "market for water, decarbonised"}:
        return True
    if ref in {"tap water", "water, decarbonised", "water"}:
        return True
    return False


def _sid(text: Any) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", str(text or "").strip().lower()).strip("_")
    return s or "scenario"


def _enum(value: Any, allowed: set[str], default: str):
    text = str(value or "").strip().lower()
    return text if text in allowed else default

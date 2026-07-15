from __future__ import annotations

from pathlib import Path
from typing import Any

from .schema import SourceMethodProfile
from .utils import first_present, load_yaml, nested_get, norm
from src.pipeline.source_lcia_method import resolve_source_gwp_method


def normalize_target_metric(value: Any) -> tuple[str, tuple[str, str, str] | None]:
    metric_norm = norm(value)
    if "direct" in metric_norm and "ghg" in metric_norm:
        return "direct_ghg_gwp100", None
    if "direct" in metric_norm and "co2" in metric_norm:
        return "direct_co2", None
    return "gwp100", ("IPCC 2021", "climate change", "global warming potential (GWP100)")


def build_source_method_profile(
    *,
    config_path: str | Path | None = None,
    cli_functional_unit: str = "",
    cli_system_boundary: str = "",
    cli_target_metric: str = "",
    cli_target_location: str = "",
    cli_location_fallback: list[str] | None = None,
    project: str | None = None,
) -> SourceMethodProfile:
    cfg = load_yaml(config_path)
    validation = cfg.get("validation") if isinstance(cfg.get("validation"), dict) else {}
    benchmark = cfg.get("benchmark") if isinstance(cfg.get("benchmark"), dict) else {}
    runtime = cfg.get("runtime") if isinstance(cfg.get("runtime"), dict) else {}
    benchmark_case = cfg.get("benchmark_case") if isinstance(cfg.get("benchmark_case"), dict) else {}
    geography = cfg.get("geography") if isinstance(cfg.get("geography"), dict) else {}
    source_profile = (
        cfg.get("source_alignment_profile")
        if isinstance(cfg.get("source_alignment_profile"), dict)
        else cfg.get("source_alignment")
        if isinstance(cfg.get("source_alignment"), dict)
        else {}
    )

    fu = str(
        first_present(
            cli_functional_unit,
            cfg.get("functional_unit"),
            benchmark.get("functional_unit"),
            runtime.get("functional_unit"),
            nested_get(source_profile, ["functional_unit"], ["goal_scope", "functional_unit"]),
            "",
        )
        or ""
    )
    boundary = str(
        first_present(
            cli_system_boundary,
            cfg.get("system_boundary"),
            benchmark.get("system_boundary"),
            runtime.get("system_boundary"),
            nested_get(source_profile, ["system_boundary"], ["goal_scope", "system_boundary"]),
            "",
        )
        or ""
    )

    target_metric = str(
        first_present(
            cli_target_metric,
            validation.get("comparison_output_field"),
            validation.get("model_result_basis"),
            nested_get(source_profile, ["lcia", "target_metric"], ["source_lcia_method", "target_metric"]),
            "gwp100",
        )
        or "gwp100"
    )
    target_metric, impact_method = normalize_target_metric(target_metric)
    lcia_method_selection: dict[str, Any] = {}
    if target_metric == "gwp100":
        lcia_method_selection = resolve_source_gwp_method(config_path=config_path, project=project)
        selected_method = lcia_method_selection.get("selected_method")
        if isinstance(selected_method, list) and len(selected_method) >= 3:
            impact_method = tuple(str(x) for x in selected_method[:3])

    ref_obj = validation.get("source_reference_value") if isinstance(validation.get("source_reference_value"), dict) else {}
    source_value = first_present(ref_obj.get("value"), validation.get("reference_value"), benchmark.get("reference_value"))
    try:
        source_value_float = float(source_value) if source_value not in (None, "") else None
    except Exception:
        source_value_float = None

    # Formal benchmark baseline must not consume row-level answer keys from the
    # source-alignment YAML. Role interpretation, provider selection, and
    # fallback-factor use have to be produced by the model/runtime from the LCI
    # rows and case-level boundary context, not by record-id rules.
    disabled_row_level_rules = {
        "zero_burden_rules": _collect_rules(cfg, "zero_burden"),
        "credit_rules": _collect_rules(cfg, "credit"),
        "external_factor_rules": _collect_rules(cfg, "external_factor"),
        "row_role_rules": _collect_rules(cfg, "row_role"),
    }
    zero_burden_rules: list[dict[str, Any]] = []
    credit_rules: list[dict[str, Any]] = []
    external_factor_rules: list[dict[str, Any]] = []
    component_recipe_rules = _collect_rules(cfg, "component_recipe")
    transport_distance_rules = _collect_rules(cfg, "transport_distance")
    row_role_rules: list[dict[str, Any]] = []
    target_location = str(
        first_present(
            cli_target_location,
            runtime.get("target_location"),
            geography.get("target_location"),
            benchmark_case.get("target_location"),
            nested_get(source_profile, ["geography", "target_location"], ["regional_background", "electricity", "required_location"]),
            "",
        )
        or ""
    )
    location_fallback = list(cli_location_fallback or [])
    if not location_fallback:
        raw_fallback = first_present(
            runtime.get("location_fallbacks"),
            geography.get("location_fallbacks"),
            nested_get(source_profile, ["regional_background", "electricity", "location_fallbacks_if_unavailable"]),
            [],
        )
        if isinstance(raw_fallback, list):
            location_fallback = [str(x) for x in raw_fallback if str(x).strip()]
        elif isinstance(raw_fallback, str):
            location_fallback = [x.strip() for x in raw_fallback.split(",") if x.strip()]

    uncertainty: list[str] = []
    if not fu:
        uncertainty.append("Functional unit was not supplied by CLI or source-alignment config.")
    if not boundary:
        uncertainty.append("System boundary was not supplied by CLI or source-alignment config.")

    return SourceMethodProfile(
        source="source_alignment_config" if cfg else "lci_inferred",
        functional_unit=fu,
        system_boundary=boundary,
        target_metric=target_metric,
        target_location=target_location,
        location_fallback=location_fallback,
        impact_method=impact_method,
        source_reference_value=source_value_float,
        source_reference_unit=str(first_present(ref_obj.get("unit"), validation.get("reference_unit"), "")),
        allocation=_first_dict_from_containers(
            [cfg, source_profile, benchmark, validation, runtime],
            "allocation",
            "allocation_rules",
            "source_allocation",
        ),
        regional_background=_collect_regional_background(cfg, source_profile),
        zero_burden_rules=zero_burden_rules,
        credit_rules=credit_rules,
        external_factor_rules=external_factor_rules,
        component_recipe_rules=component_recipe_rules,
        transport_distance_rules=transport_distance_rules,
        row_role_rules=row_role_rules,
        constraints={
            "config_path": str(config_path or ""),
            "validation": validation,
            "source_alignment_profile": source_profile,
            "source_lcia_method_selection": lcia_method_selection,
            "disabled_row_level_source_rules": {
                key: len(value)
                for key, value in disabled_row_level_rules.items()
                if value
            },
        },
        uncertainty=uncertainty,
    )


def _first_dict(obj: dict[str, Any], *keys: str) -> dict[str, Any]:
    for key in keys:
        val = obj.get(key)
        if isinstance(val, dict):
            return val
    return {}


def _first_dict_from_containers(containers: list[dict[str, Any]], *keys: str) -> dict[str, Any]:
    for container in containers:
        if not isinstance(container, dict):
            continue
        found = _first_dict(container, *keys)
        if found:
            return found
    return {}


def _collect_rules(cfg: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    keys = {
        "zero_burden": (
            "zero_burden_rules",
            "zero_burden_input_rules",
            "source_zero_burden_rules",
            "source_zero_burden_input_rules",
            "cutoff_rules",
            "cutoff_zero_burden_input_rules",
        ),
        "credit": ("credit_rules", "source_credit_rules", "avoided_product_rules", "coproduct_credit_rules"),
        "external_factor": ("external_factor_rules", "source_external_factor_rules"),
        "component_recipe": (
            "source_component_recipe_rules",
            "component_recipe_rules",
            "source_alignment_component_recipe_rules",
            "source_component_recipes",
        ),
        "transport_distance": (
            "source_transport_distance_rules",
            "transport_distance_rules",
            "source_alignment_transport_distance_rules",
            "transport_distance_to_tkm_rules",
        ),
        "row_role": (
            "source_row_role_rules",
            "row_role_rules",
            "source_alignment_row_role_rules",
            "row_interpretation_rules",
        ),
    }[kind]
    out: list[dict[str, Any]] = []
    containers = [cfg]
    for name in ("source_alignment_profile", "source_alignment", "benchmark", "validation"):
        val = cfg.get(name)
        if isinstance(val, dict):
            containers.append(val)
            nested_allocation = val.get("allocation")
            if isinstance(nested_allocation, dict):
                containers.append(nested_allocation)
    top_allocation = cfg.get("allocation")
    if isinstance(top_allocation, dict):
        containers.append(top_allocation)
    for container in containers:
        for key in keys:
            val = container.get(key)
            if isinstance(val, list):
                out.extend([x for x in val if isinstance(x, dict)])
            elif isinstance(val, dict):
                out.append(val)
    return out


def _collect_regional_background(cfg: dict[str, Any], source_profile: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for container in (cfg, source_profile):
        val = container.get("regional_background") if isinstance(container, dict) else None
        if isinstance(val, dict):
            out.update(val)
    return out

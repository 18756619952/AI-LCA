from __future__ import annotations

"""Resolve source-aligned LCIA methods for benchmark comparisons.

The project keeps the background database fixed, but benchmark comparison should
use the source paper's headline GWP/CO2e characterization method whenever the
method is available in the active Brightway project. This module is deliberately
case-agnostic: it reads explicit YAML fields first, then falls back to cautious
text inference from source-method fields.
"""

from pathlib import Path
from typing import Any
import json
import re

try:
    import bw2data as bd
except Exception:  # pragma: no cover
    bd = None

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None


DEFAULT_GWP_METHOD = ("IPCC 2021", "climate change", "global warming potential (GWP100)")


def _read_config(path: str | Path | None) -> dict[str, Any]:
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


def _get_nested(data: dict[str, Any], path: list[str]) -> Any:
    cur: Any = data
    for key in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _as_method_tuple(value: Any) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, tuple):
        items = [str(x).strip() for x in value if str(x).strip()]
        return tuple(items) if items else None
    if isinstance(value, list):
        items = [str(x).strip() for x in value if str(x).strip()]
        return tuple(items) if items else None
    if isinstance(value, dict):
        for key in ["brightway_method", "bw2_method", "method", "method_tuple", "impact_method"]:
            method = _as_method_tuple(value.get(key))
            if method:
                return method
        family = str(value.get("family") or value.get("method_family") or "").strip()
        category = str(value.get("category") or value.get("impact_category") or "").strip()
        indicator = str(value.get("indicator") or value.get("indicator_name") or "").strip()
        if family and category and indicator:
            return (family, category, indicator)
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.startswith("[") or text.startswith("("):
            try:
                parsed = json.loads(text.replace("(", "[").replace(")", "]").replace("'", '"'))
                return _as_method_tuple(parsed)
            except Exception:
                pass
        parts = [p.strip() for p in re.split(r"\s*(?:/|\||>)\s*", text) if p.strip()]
        if len(parts) >= 3:
            return tuple(parts[:3])
    return None


def _source_lcia_block(config: dict[str, Any]) -> dict[str, Any]:
    for path in [
        ["source_lcia_method"],
        ["source_gwp_method"],
        ["validation", "source_lcia_method"],
        ["validation", "source_gwp_method"],
        ["source_alignment_profile", "lcia"],
        ["source_alignment_profile", "source_lcia_method"],
    ]:
        value = _get_nested(config, path)
        if isinstance(value, dict) and value:
            return value
    return {}


def _source_text(config: dict[str, Any]) -> str:
    parts: list[str] = []
    block = _source_lcia_block(config)
    for key in [
        "source_gwp_method",
        "headline_gwp_method",
        "software_database_lcia",
        "target_impact",
    ]:
        if block.get(key):
            parts.append(str(block.get(key)))

    source_reference = config.get("source_reference") if isinstance(config.get("source_reference"), dict) else {}
    validation = config.get("validation") if isinstance(config.get("validation"), dict) else {}
    source_alignment_profile = (
        config.get("source_alignment_profile")
        if isinstance(config.get("source_alignment_profile"), dict)
        else {}
    )
    validation_target = (
        source_alignment_profile.get("source_validation_target")
        if isinstance(source_alignment_profile.get("source_validation_target"), dict)
        else {}
    )
    runtime_review = (
        source_alignment_profile.get("source_runtime_alignment_review")
        if isinstance(source_alignment_profile.get("source_runtime_alignment_review"), dict)
        else {}
    )
    for value in [
        source_reference.get("source_method_or_metric"),
        source_reference.get("source_notes"),
        source_reference.get("reported_source_result"),
        validation.get("comparison_output_field"),
        validation.get("source_reference_value"),
        validation_target.get("target_impact"),
        validation_target.get("known_mismatch_sources"),
        runtime_review.get("software_database_lcia"),
    ]:
        if value:
            parts.append(str(value))
    return "\n".join(parts)


def _infer_headline_gwp_method(config: dict[str, Any]) -> tuple[tuple[str, ...] | None, str]:
    validation = config.get("validation") if isinstance(config.get("validation"), dict) else {}
    explicit_model_method = _as_method_tuple(validation.get("model_impact_method"))
    if explicit_model_method:
        return explicit_model_method, "explicit_yaml_field:validation.model_impact_method"
    model_method_text = str(validation.get("model_impact_method") or "").lower()
    comparison_field = str(validation.get("comparison_output_field") or "").lower()
    if "ipcc 2021" in model_method_text and "gwp100" in model_method_text:
        return DEFAULT_GWP_METHOD, "explicit_yaml_field:validation.model_impact_method"
    if "ipcc 2013" in model_method_text and "gwp100" in model_method_text:
        return ("IPCC 2013", "climate change", "global warming potential (GWP100)"), "explicit_yaml_field:validation.model_impact_method"
    if comparison_field == "total_gwp100" and "ipcc" in model_method_text:
        return DEFAULT_GWP_METHOD, "explicit_yaml_field:validation.model_impact_method"

    block = _source_lcia_block(config)
    for key in [
        "source_gwp_method",
        "headline_gwp_method",
        "brightway_gwp_method",
        "brightway_method",
        "bw2_method",
    ]:
        method = _as_method_tuple(block.get(key))
        if method:
            return method, f"explicit_yaml_field:{key}"

    text = _source_text(config)
    low = text.lower()

    # Some reports use TRACI/CML/USEtox for non-GWP categories but a separate
    # IPCC/GHG Protocol method for headline GWP. Check the GWP-specific method
    # cues before broader method-family mentions.
    if "ipcc 2013" in low or "ipcc (2013)" in low or "ipcc2013" in low:
        return ("IPCC 2013", "climate change", "global warming potential (GWP100)"), "inferred_from_source_text:ipcc_2013_gwp100"
    if "ipcc 2007" in low or "ipcc (2007)" in low:
        return ("IPCC 2013", "climate change", "global warming potential (GWP100)"), "closest_available_for_source_text:ipcc_2007_gwp100"
    if (
        "ipcc ar6" in low
        or "ipcc 2021" in low
        or "ipcc 2023" in low
        or "ghg protocol/ipcc" in low
        or "ghg protocol" in low
    ):
        return DEFAULT_GWP_METHOD, "inferred_from_source_text:modern_ipcc_or_ghg_protocol_gwp100"
    if "cml 2001" in low or "cml-style" in low or re.search(r"\bcml\b", low):
        return ("CML v4.8 2016", "climate change", "global warming potential (GWP100)"), "inferred_from_source_text:cml_gwp100"
    if "traci" in low:
        return ("TRACI v2.1", "climate change", "global warming potential (GWP100)"), "inferred_from_source_text:traci_gwp100"
    if "recipe" in low:
        if "individualist" in low or "midpoint (i)" in low:
            return (
                "ReCiPe 2016 v1.03, midpoint (I)",
                "climate change",
                "global warming potential (GWP1000)",
            ), "inferred_from_source_text:recipe_midpoint_i_climate"
        return (
            "ReCiPe 2016 v1.03, midpoint (H)",
            "climate change",
            "global warming potential (GWP1000)",
        ), "inferred_from_source_text:recipe_midpoint_h_climate"
    return None, "no_source_gwp_method_identified"


def _method_available(method: tuple[str, ...], methods: list[Any]) -> tuple[Any | None, str]:
    for candidate in methods:
        if tuple(candidate) == tuple(method):
            return candidate, "exact"
    target = " ".join(str(x).lower() for x in method)
    for candidate in methods:
        candidate_text = " ".join(str(x).lower() for x in candidate)
        if target == candidate_text:
            return candidate, "text_exact"
    return None, "not_found"


def resolve_source_gwp_method(
    *,
    config_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
    project: str | None = None,
    default_method: tuple[str, ...] = DEFAULT_GWP_METHOD,
) -> dict[str, Any]:
    cfg = config if isinstance(config, dict) else _read_config(config_path)
    source_method, source = _infer_headline_gwp_method(cfg)
    requested = source_method or default_method

    available_method = None
    availability = "not_checked"
    if bd is not None:
        try:
            if project:
                bd.projects.set_current(project)
            available_method, availability = _method_available(tuple(requested), list(bd.methods))
        except Exception as exc:  # pragma: no cover
            availability = f"availability_check_failed:{exc}"

    selected = tuple(available_method) if available_method is not None else tuple(default_method)
    status = "source_aligned" if source_method and available_method is not None else "default_method"
    if source_method and available_method is None:
        status = "source_method_unavailable_fallback_default"
    elif not source_method:
        status = "source_method_not_identified_fallback_default"

    return {
        "schema_version": "source_lcia_method_resolution_v1",
        "status": status,
        "selection_source": source,
        "config_path": str(config_path or ""),
        "requested_source_method": list(source_method) if source_method else None,
        "selected_method": list(selected),
        "default_method": list(default_method),
        "availability": availability,
        "background_database_policy": "background_database_unchanged",
        "comparison_indicator": "headline_gwp_or_co2e",
    }


__all__ = ["DEFAULT_GWP_METHOD", "resolve_source_gwp_method"]

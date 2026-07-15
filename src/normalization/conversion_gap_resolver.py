from __future__ import annotations
# N67_PROVIDER_DIRECTION_INFERENCE_AND_UNIT_ALIAS_V1
# N64_EXCHANGE_DOMAIN_GATED_CONVERSION_RESOLVER_V1

"""Functional-unit and conversion-gap resolver for the LLM-LCA pipeline.

This module is intentionally structure-driven. It does not contain single-flow
patches. It separates four concepts that were previously mixed late in the BW2
backend:

1. Functional-unit decision and feasibility.
2. Foreground conversion-chain closure.
3. Provider reference-unit alignment.
4. Assumption/imputation labelling and result-class downgrade.

LLM integration is represented by a stable resolver contract. In offline mode the
resolver uses configured conversion profiles and deterministic dimensional
checks. When an LLM candidate is later plugged in, it must emit the same schema
and still pass the same rule-layer validation before it can be used.
"""

import argparse
import json
import math
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from src.llm.openai_compatible_client import call_openai_compatible_chat, detect_openai_compatible_config
from src.normalization.unit_bridge_registry import find_unit_bridge, load_unit_bridge_profiles
from src.core.unit_registry import (  # N59A_UNIT_REGISTRY_BACKED_CONVERSION_RESOLVER_V1
    canonical_unit,
    compact_unit as core_compact_unit,
    deterministic_unit_factor,
    unit_dimension,
    validate_same_dimension_parameter,
)


MASS_UNITS = {"kg", "g", "mg", "t", "tonne", "ton", "kilogram", "gram", "milligram"}
ENERGY_UNITS = {"mj", "kj", "gj", "kwh", "megajoule", "kilojoule", "gigajoule", "kilowatt hour", "kilowatt-hour"}
VOLUME_UNITS = {"m3", "cubic meter", "cubic metre", "l", "liter", "litre"}
TRANSPORT_UNITS = {"tkm", "t*km", "ton kilometer", "ton kilometre", "ton-kilometer", "ton-kilometre", "tonne kilometer", "tonne kilometre", "tonne-kilometer", "tonne-kilometre", "ton-km", "tonne-km", "t km", "t-km"}  # N54B_TRANSPORT_UNIT_ALIASES_V1
AREA_TIME_TOKENS = (
    "m^-2", "m-2", "m2", "m²", "ha", "hectare", "acre",
    "d^-1", "day^-1", "per day", "yr^-1", "year^-1", "a^-1",
)
PRODUCTIVITY_PATTERNS = (
    r"\b(?:g|kg|t|tonne|mj|kwh)\s*m\s*\^?\s*-?2\s*d\s*\^?\s*-?1\b",
    r"\b(?:g|kg|t|tonne|mj|kwh)\s*m-2\s*d-1\b",
    r"\b(?:g|kg|t|tonne|mj|kwh)\s*/\s*(?:m2|m\^2|ha|hectare)\s*/\s*(?:d|day|yr|year|a)\b",
    r"\b(?:g|kg|t|tonne|mj|kwh)\s+(?:ha|hectare)\s*\^?\s*-?1\s*(?:yr|year|a)\s*\^?\s*-?1\b",
)


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _compact_unit(value: Any) -> str:
    # N59A_UNIT_REGISTRY_BACKED_CONVERSION_RESOLVER_V1
    return core_compact_unit(value)


def _unit_alias(unit: Any) -> str:
    # N59A_UNIT_REGISTRY_BACKED_CONVERSION_RESOLVER_V1
    return canonical_unit(unit)


def _dimension(unit: Any) -> str:
    # N59A_UNIT_REGISTRY_BACKED_CONVERSION_RESOLVER_V1
    # Keep the legacy productivity/context veto before normal unit algebra.
    if is_productivity_or_context_unit(unit):
        return "productivity_or_context"
    return unit_dimension(unit)


def is_productivity_or_context_unit(unit: Any) -> bool:
    raw = _norm(unit)
    compact = _compact_unit(unit)
    if not raw:
        return False
    if any(re.search(p, raw, flags=re.IGNORECASE) for p in PRODUCTIVITY_PATTERNS):
        return True
    has_area = any(tok in compact for tok in ["m^-2", "m-2", "/m2", "/m^2", "ha^-1", "/ha", "hectare"])
    has_time = any(tok in compact for tok in ["d^-1", "day^-1", "/d", "/day", "yr^-1", "year^-1", "/yr", "/year", "a^-1"])
    return bool(has_area and has_time)


def _safe_float(value: Any) -> float | None:
    try:
        text = str(value).strip().replace(",", "")
        if not text:
            return None
        out = float(text)
        return out if math.isfinite(out) else None
    except Exception:
        return None


def _load_json(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _load_source_alignment_config(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        try:
            data = json.loads(text)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _source_alignment_unit_bridge_profiles(path: str | Path | None) -> list[dict[str, Any]]:
    config = _load_source_alignment_config(path)
    if not config:
        return []
    groups: list[Any] = []
    for key in ("unit_bridge_profiles", "unit_bridge_contracts", "provider_unit_bridge_profiles"):
        groups.append(config.get(key))
    for section_key in ("source_alignment_profile", "source_alignment", "runtime_config", "validation"):
        section = config.get(section_key)
        if isinstance(section, dict):
            for key in ("unit_bridge_profiles", "unit_bridge_contracts", "provider_unit_bridge_profiles"):
                groups.append(section.get(key))

    profiles: list[dict[str, Any]] = []
    for group in groups:
        if not isinstance(group, list):
            continue
        for item in group:
            if not isinstance(item, dict):
                continue
            factor = _safe_float(item.get("factor"))
            if factor is None or factor <= 0:
                continue
            from_unit = str(item.get("from_unit") or item.get("source_unit") or "").strip()
            to_unit = str(item.get("to_unit") or item.get("provider_unit") or item.get("target_unit") or "").strip()
            patterns = item.get("flow_patterns") or item.get("flow_name_patterns") or item.get("flow_terms") or []
            if isinstance(patterns, str):
                patterns = [patterns]
            if not from_unit or not to_unit or not isinstance(patterns, list) or not patterns:
                continue
            profile = dict(item)
            profile["from_unit"] = from_unit
            profile["to_unit"] = to_unit
            profile["factor"] = factor
            profile["flow_patterns"] = [str(x) for x in patterns if str(x or "").strip()]
            profile.setdefault("profile_id", f"source_alignment_unit_bridge_{len(profiles) + 1}")
            profile.setdefault("source", f"source_alignment_config:{path}")
            profile.setdefault("requires_review", True)
            profile["profile_scope"] = "source_alignment_config"
            profiles.append(profile)
    return profiles


def _dump_json(path: str | Path, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _records_from_bundle(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    return list(((bundle.get("structured_lci") or {}).get("records") or []))


def _records_container(data: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    for key in ("requests", "records", "mapping_records", "items"):
        if isinstance(data.get(key), list):
            return data[key], key
    if isinstance(data.get("mapping"), dict):
        for key in ("requests", "records"):
            if isinstance(data["mapping"].get(key), list):
                return data["mapping"][key], f"mapping.{key}"
    return [], ""


def _set_records_container(data: dict[str, Any], key: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    if not key:
        data["requests"] = records
    elif key.startswith("mapping."):
        _, sub = key.split(".", 1)
        data.setdefault("mapping", {})[sub] = records
    else:
        data[key] = records
    return data


def _get_nested(record: dict[str, Any], *paths: str) -> Any:
    for path in paths:
        cur: Any = record
        ok = True
        for part in path.split("."):
            if not isinstance(cur, dict) or part not in cur:
                ok = False
                break
            cur = cur[part]
        if ok and cur not in (None, "", [], {}):
            return cur
    return None


def _metadata(record: dict[str, Any]) -> dict[str, Any]:
    meta = record.get("metadata")
    if isinstance(meta, dict):
        return meta
    if isinstance(meta, str) and meta.strip():
        try:
            parsed = json.loads(meta)
            if isinstance(parsed, dict):
                record["metadata"] = parsed
                return parsed
        except Exception:
            pass
    record["metadata"] = {}
    return record["metadata"]


def _record_id(record: dict[str, Any]) -> str:
    return str(_get_nested(record, "record_id", "id", "context_pack.record_id", "input_record.record_id") or "")


def _record_name(record: dict[str, Any]) -> str:
    return str(_get_nested(record, "flow_name", "name", "context_pack.flow_name", "input_record.flow_name", "original_record.flow_name") or "")


def _record_unit(record: dict[str, Any]) -> str:
    return str(_get_nested(record, "unit", "units", "context_pack.unit", "input_record.unit", "original_record.unit") or "")


def _record_direction(record: dict[str, Any]) -> str:
    return _norm(_get_nested(record, "direction", "context_pack.direction", "input_record.direction", "original_record.direction"))


def _record_flow_type(record: dict[str, Any]) -> str:
    return _norm(_get_nested(record, "flow_type", "context_pack.flow_type", "input_record.flow_type", "original_record.flow_type"))


def _semantic_fu_decision(semantic_plan: dict[str, Any]) -> dict[str, Any]:
    """Return the functional-unit decision recorded by the semantic/CLI layer.

    The conversion resolver is called with the *resolved* FU so downstream
    scripts have a concrete target. That must not be misread as a user-supplied
    FU. The original source is stored in semantic_plan.metadata or
    semantic_plan.product_context by the optional-FU resolver.
    """
    for path in (
        ("metadata", "functional_unit_decision"),
        ("product_context", "functional_unit_decision"),
    ):
        cur: Any = semantic_plan
        ok = True
        for part in path:
            if not isinstance(cur, dict) or not isinstance(cur.get(part), dict):
                ok = False
                break
            cur = cur.get(part)
        if ok and isinstance(cur, dict):
            return cur
    return {}


def _functional_unit_decision(*, product_name: str, user_functional_unit: str | None, semantic_plan: dict[str, Any], normalization_report: dict[str, Any]) -> dict[str, Any]:
    semantic_decision = _semantic_fu_decision(semantic_plan)
    product_context = semantic_plan.get("product_context") if isinstance(semantic_plan.get("product_context"), dict) else {}
    norm_guidance = semantic_plan.get("normalization_guidance") if isinstance(semantic_plan.get("normalization_guidance"), dict) else {}

    fu = str(
        user_functional_unit
        or semantic_decision.get("resolved_functional_unit")
        or product_context.get("functional_unit")
        or norm_guidance.get("target_functional_unit")
        or semantic_plan.get("functional_unit")
        or ""
    ).strip()

    source = (
        semantic_decision.get("functional_unit_source")
        or product_context.get("functional_unit_source")
        or ("user_specified" if semantic_decision.get("requested_functional_unit") else "llm_recommended_or_semantic_plan")
    )
    requested_fu = semantic_decision.get("requested_functional_unit")

    product_family = product_context.get("product_family") or semantic_plan.get("product_family") or normalization_report.get("product_family") or "unknown"
    fu_type = product_context.get("functional_unit_type") or semantic_plan.get("functional_unit_type") or _dimension((fu.split(" ", 2)[1] if len(fu.split()) > 1 else ""))
    recommended = (
        semantic_decision.get("resolved_functional_unit")
        if source != "user_specified" else None
    ) or product_context.get("preferred_functional_unit") or semantic_plan.get("preferred_functional_unit") or semantic_plan.get("recommended_functional_unit")

    conversion_edges = normalization_report.get("conversion_edges") or []
    failed_records = int(normalization_report.get("failed_records") or 0)
    feasibility = "complete_observed_or_not_required" if failed_records == 0 else "requires_conversion_gap_resolution"
    required_relations = []
    for edge in conversion_edges:
        if not isinstance(edge, dict):
            continue
        required_relations.append({
            "from": edge.get("from_node") or edge.get("from_node_key"),
            "to": edge.get("to_node") or edge.get("to_node_key"),
            "record_id": edge.get("record_id"),
            "relation_type": edge.get("kind"),
            "status": "observed_in_lci_or_derived_from_lci",
        })

    return {
        "functional_unit_source": source,
        "requested_functional_unit": requested_fu,
        "functional_unit": fu,
        "product_name": product_name,
        "product_family": product_family,
        "functional_unit_type": fu_type,
        "semantic_fit": semantic_decision.get("semantic_fit") or ("valid_or_user_declared" if fu else "missing"),
        "goal_fit": semantic_decision.get("goal_fit") or ("requires_user_review" if not fu else "plausible_for_declared_lca_goal"),
        "normalization_feasibility": feasibility,
        "recommended_functional_unit_from_semantic_plan": recommended,
        "recommendation_reason": semantic_decision.get("recommendation_reason") or product_context.get("functional_unit_recommendation_reason") or semantic_plan.get("functional_unit_reason") or semantic_plan.get("reason") or "not_available",
        "confidence": semantic_decision.get("confidence") or product_context.get("functional_unit_confidence") or semantic_plan.get("functional_unit_confidence") or semantic_plan.get("confidence") or "not_reported",
        "alternative_functional_units": semantic_decision.get("alternative_functional_units") or product_context.get("alternative_functional_units") or semantic_plan.get("alternative_functional_units") or [],
        "required_conversion_relations": semantic_decision.get("required_conversion_relations") or required_relations,
    }


def _provider_unit_from_record(record: dict[str, Any]) -> str:
    """Extract the selected provider reference unit from mapping records.

    Different pipeline stages store provider evidence in different places:
    top-level ``canonical_provider`` from lifecycle governance, mirrored
    top-level ``reference_unit``, metadata mirrors, selected candidates, or
    lifecycle_governance rows. This function deliberately avoids using the
    source LCI ``unit`` as a provider unit.
    """
    meta = _metadata(record)

    def _first(*values: Any) -> str:
        for value in values:
            if value not in (None, "", [], {}):
                return str(value)
        return ""

    top_cp = record.get("canonical_provider") if isinstance(record.get("canonical_provider"), dict) else {}
    meta_cp = meta.get("canonical_provider") if isinstance(meta.get("canonical_provider"), dict) else {}
    gov = record.get("lifecycle_governance") if isinstance(record.get("lifecycle_governance"), dict) else {}
    meta_gov = meta.get("lifecycle_governance") if isinstance(meta.get("lifecycle_governance"), dict) else {}

    unit = _first(
        top_cp.get("unit"),
        top_cp.get("reference_unit"),
        meta_cp.get("unit"),
        meta_cp.get("reference_unit"),
        record.get("reference_unit"),
        record.get("provider_unit"),
        record.get("canonical_provider_unit"),
        meta.get("reference_unit"),
        meta.get("provider_unit"),
        meta.get("canonical_provider_unit"),
        gov.get("canonical_provider_unit"),
        gov.get("provider_unit"),
        meta_gov.get("canonical_provider_unit"),
        meta_gov.get("provider_unit"),
    )
    if unit:
        return unit

    for container in (record, meta):
        selected = ((container.get("resolution_result") or {}).get("selected_candidate") or {}) if isinstance(container.get("resolution_result"), dict) else {}
        unit = _first(selected.get("reference_unit"), selected.get("unit"), selected.get("provider_unit"))
        if unit:
            return unit

    mapped_id = str(record.get("mapped_candidate_id") or meta.get("mapped_candidate_id") or record.get("provider_id") or meta.get("provider_id") or "")
    for container in (record, meta):
        for key in ("resolution_candidates", "candidates", "legacy_candidates", "candidate_list"):
            candidates = container.get(key) or []
            for cand in candidates if isinstance(candidates, list) else []:
                if not isinstance(cand, dict):
                    continue
                cid = str(cand.get("candidate_id") or cand.get("provider_id") or cand.get("id") or "")
                if mapped_id and cid != mapped_id:
                    continue
                unit = _first(cand.get("reference_unit"), cand.get("unit"), cand.get("provider_unit"))
                if unit:
                    return unit
    return ""


def _accepted_mapping(record: dict[str, Any]) -> bool:
    meta = _metadata(record)
    gov = record.get("lifecycle_governance") if isinstance(record.get("lifecycle_governance"), dict) else {}
    meta_gov = meta.get("lifecycle_governance") if isinstance(meta.get("lifecycle_governance"), dict) else {}

    if str(meta.get("bw2_inclusion_status") or record.get("bw2_inclusion_status") or "").lower() in {"included", "included_biosphere_candidate"}:
        return True
    if gov.get("can_enter_bw2") is True or meta_gov.get("can_enter_bw2") is True:
        return True
    if gov.get("requires_calculation") is True or meta_gov.get("requires_calculation") is True:
        return True

    decision = _norm(meta.get("resolution_decision") or record.get("resolution_decision") or record.get("decision"))
    review_state = _norm(meta.get("review_state") or record.get("review_state"))
    cp = record.get("canonical_provider") if isinstance(record.get("canonical_provider"), dict) else {}
    mapped = str(
        meta.get("mapped_candidate_id")
        or record.get("mapped_candidate_id")
        or record.get("provider_id")
        or cp.get("candidate_id")
        or ""
    ).strip()
    has_provider_unit = bool(_provider_unit_from_record(record))
    return bool(
        (decision == "accept" and (mapped or has_provider_unit))
        and (not review_state or review_state in {"direct_accept", "proxy_review_accept", "manual_review_conservative_accept", "bw2_ready", "calculation_ready"})
    )


def _structural_gap_for_record(record: dict[str, Any]) -> dict[str, Any] | None:
    unit = _record_unit(record)
    direction = _record_direction(record)
    flow_type = _record_flow_type(record)
    name = _record_name(record)
    rid = _record_id(record)
    if direction == "output":
        return {
            "gap_id": f"structural_output_{rid}",
            "record_id": rid,
            "flow": name,
            "from_unit": unit,
            "to_unit": None,
            "relation_type": "foreground_output_or_product_relation",
            "validation": {"role_check": "not_technosphere_input"},
            "action": "exclude_from_bw2_technosphere",
            "assumption_required": False,
            "result_grade_effect": "none_structural_exclusion",
            "status": "resolved_by_structural_exclusion",
        }
    if is_productivity_or_context_unit(unit):
        missing = ["area", "duration"]
        return {
            "gap_id": f"productivity_context_parameter_{rid}",
            "record_id": rid,
            "flow": name,
            "from_unit": unit,
            "to_unit": None,
            "relation_type": "productivity_or_context_parameter",
            "validation": {"dimension_check": "not_exchange_amount", "missing_parameters_if_used_as_amount": missing},
            "action": "exclude_from_bw2_technosphere_unless_explicitly_converted_by_foreground_graph",
            "assumption_required": False,
            "result_grade_effect": "none_structural_exclusion",
            "status": "resolved_by_structural_exclusion",
        }
    if direction == "input" and "emission" in flow_type:
        return {
            "gap_id": f"input_not_biosphere_{rid}",
            "record_id": rid,
            "flow": name,
            "from_unit": unit,
            "to_unit": None,
            "relation_type": "role_consistency_warning",
            "validation": {"direction_check": "input_records_cannot_be_direct_biosphere_emissions_by_name_only"},
            "action": "treat_as_technosphere_or_require_mapping_review",
            "assumption_required": False,
            "result_grade_effect": "none_or_attention_only",
            "status": "role_warning",
        }
    return None




def _record_context_for_llm(record: dict[str, Any]) -> dict[str, Any]:
    meta = _metadata(record)
    context = {
        "record_id": _record_id(record),
        "flow": _record_name(record),
        "direction": _record_direction(record),
        "flow_type": _record_flow_type(record),
        "source_unit": _record_unit(record),
        "amount": _get_nested(record, "amount", "value", "normalized_amount", "context_pack.amount", "input_record.amount"),
        "provider_reference_unit": _provider_unit_from_record(record),
    }
    provider = record.get("canonical_provider") if isinstance(record.get("canonical_provider"), dict) else {}
    if provider:
        context["provider"] = {
            "name": provider.get("name"),
            "unit": provider.get("unit") or provider.get("reference_unit"),
            "location": provider.get("location"),
            "database": provider.get("database"),
        }
    for key in ("semantic_class", "risk_level", "mapping_quality", "review_state"):
        if meta.get(key) not in (None, ""):
            context[key] = meta.get(key)
    return context


def _expected_parameter_contract(src_dim: str, dst_dim: str) -> dict[str, Any]:
    if {src_dim, dst_dim} == {"mass", "energy"}:
        return {
            "relation_type": "energy_content_conversion_lhv_or_hhv",
            "accepted_units": ["MJ/kg", "kg/MJ"],
            "examples": [
                {"name": "lower_heating_value", "value": 43.0, "unit": "MJ/kg", "operation": "kg_to_MJ_multiply_by_MJ_per_kg"}
            ],
        }
    if {src_dim, dst_dim} == {"volume", "energy"}:
        return {
            "relation_type": "energy_content_conversion_lhv_or_hhv",
            "accepted_units": ["MJ/m3", "m3/MJ", "MJ/L", "L/MJ"],
            "examples": [
                {"name": "volumetric_lower_heating_value", "value": 40600.0, "unit": "MJ/m3", "operation": "m3_to_MJ_multiply_by_MJ_per_m3"},
                {"name": "volumetric_lower_heating_value", "value": 40.6, "unit": "MJ/L", "operation": "m3_to_MJ_multiply_by_MJ_per_L_and_L_per_m3"},
            ],
        }
    if {src_dim, dst_dim} == {"mass", "volume"}:
        return {
            "relation_type": "material_property_conversion_density",
            "accepted_units": ["kg/m3", "m3/kg", "kg/L", "L/kg"],
            "examples": [
                {"name": "density", "value": 0.84, "unit": "kg/L", "operation": "kg_to_L_divide_by_kg_per_L"}
            ],
        }
    if src_dim == "mass" and dst_dim == "count_or_unknown":
        return {
            "relation_type": "count_mass_conversion",
            "accepted_units": ["kg/unit", "g/unit", "unit/kg"],
            "examples": [
                {"name": "mass_per_unit", "value": 0.05, "unit": "kg/unit", "operation": "kg_to_unit_divide_by_kg_per_unit"}
            ],
        }
    if src_dim == "count_or_unknown" and dst_dim == "mass":
        return {
            "relation_type": "count_mass_conversion",
            "accepted_units": ["kg/unit", "g/unit", "unit/kg"],
            "examples": [
                {"name": "mass_per_unit", "value": 0.05, "unit": "kg/unit", "operation": "unit_to_kg_multiply_by_kg_per_unit"}
            ],
        }
    return {
        "relation_type": "provider_reference_unit_alignment",
        "accepted_units": [],
        "examples": [],
    }


def _llm_prompt_for_conversion_gap(gap: dict[str, Any], record: dict[str, Any]) -> list[dict[str, str]]:
    src_dim = str((gap.get("validation") or {}).get("source_dimension") or "")
    dst_dim = str((gap.get("validation") or {}).get("provider_dimension") or "")
    contract = _expected_parameter_contract(src_dim, dst_dim)
    payload = {
        "task": "propose_conversion_parameter_for_lca_provider_unit_alignment",
        "rules": [
            "Return JSON only.",
            "Do not claim the value is verified. Treat it as an explicit LLM-imputed assumption unless a configured/source-verified value is supplied by the user.",
            "The candidate must convert the source LCI unit into the selected provider reference unit.",
            "Use conservative, common engineering/LCA defaults when no source value is available.",
            "If no defensible candidate can be proposed, set usable=false and explain why.",
        ],
        "required_output_schema": {
            "usable": "boolean",
            "parameter_name": "string",
            "value": "number or null",
            "unit": "string",
            "operation": "string",
            "description": "string",
            "confidence": "low|medium|high",
            "reason": "string",
        },
        "gap": gap,
        "record_context": _record_context_for_llm(record),
        "expected_contract": contract,
    }
    return [
        {
            "role": "system",
            "content": (
                "You are a life-cycle assessment conversion-parameter resolver. "
                "You propose explicit assumption candidates for unit alignment. "
                "You must not invent a source citation. Return compact JSON only."
            ),
        },
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
    ]


def _flow_is_liquid_fuel_like(flow_name: Any) -> bool:
    flow = _norm(flow_name)
    primary_identity = re.split(r"\s*,\s*", flow, maxsplit=1)[0]
    if any(token in primary_identity for token in ("natural gas", "biogas", "biomethane", "propane", "lpg", "liquefied petroleum gas")):
        return False
    return any(
        token in primary_identity
        for token in (
            "oil",
            "diesel",
            "gasoline",
            "petrol",
            "kerosene",
            "jet fuel",
            "fuel oil",
            "residual fuel",
            "heavy fuel",
        )
    )


def _energy_per_mass_candidate_factor(
    *,
    value: float,
    unit_compact: str,
    src: str,
    dst: str,
    src_dim: str,
    dst_dim: str,
) -> tuple[float, str] | None:
    energy_per_mass_units = {
        "mj/kg": ("mj", "kg"),
        "megajoule/kg": ("mj", "kg"),
        "megajoules/kg": ("mj", "kg"),
        "mj/kilogram": ("mj", "kg"),
        "megajoule/kilogram": ("mj", "kg"),
    }
    mass_per_energy_units = {
        "kg/mj": ("kg", "mj"),
        "kilogram/mj": ("kg", "mj"),
        "kg/megajoule": ("kg", "mj"),
        "kilogram/megajoule": ("kg", "mj"),
    }

    if unit_compact in energy_per_mass_units:
        energy_unit, mass_unit = energy_per_mass_units[unit_compact]
        if src_dim == "mass" and dst_dim == "energy":
            src_to_param_mass = _basic_unit_factor(src, mass_unit)
            param_energy_to_dst = _basic_unit_factor(energy_unit, dst)
            if src_to_param_mass is None or param_energy_to_dst is None:
                return None
            return (
                value * src_to_param_mass * param_energy_to_dst,
                f"multiply_mass_by_energy_content_{energy_unit}_per_{mass_unit}",
            )
        if src_dim == "energy" and dst_dim == "mass":
            src_energy_to_param = _basic_unit_factor(src, energy_unit)
            param_mass_to_dst = _basic_unit_factor(mass_unit, dst)
            if src_energy_to_param is None or param_mass_to_dst is None:
                return None
            return (
                (src_energy_to_param / value) * param_mass_to_dst,
                f"divide_energy_by_energy_content_{energy_unit}_per_{mass_unit}",
            )

    if unit_compact in mass_per_energy_units:
        mass_unit, energy_unit = mass_per_energy_units[unit_compact]
        if src_dim == "mass" and dst_dim == "energy":
            src_to_param_mass = _basic_unit_factor(src, mass_unit)
            param_energy_to_dst = _basic_unit_factor(energy_unit, dst)
            if src_to_param_mass is None or param_energy_to_dst is None:
                return None
            return (
                (src_to_param_mass / value) * param_energy_to_dst,
                f"divide_mass_by_mass_content_{mass_unit}_per_{energy_unit}",
            )
        if src_dim == "energy" and dst_dim == "mass":
            src_energy_to_param = _basic_unit_factor(src, energy_unit)
            param_mass_to_dst = _basic_unit_factor(mass_unit, dst)
            if src_energy_to_param is None or param_mass_to_dst is None:
                return None
            return (
                src_energy_to_param * value * param_mass_to_dst,
                f"multiply_energy_by_mass_content_{mass_unit}_per_{energy_unit}",
            )

    return None


def _energy_per_volume_candidate_factor(
    *,
    value: float,
    unit_compact: str,
    src: str,
    dst: str,
    src_dim: str,
    dst_dim: str,
    flow_name: Any,
) -> tuple[float, str] | None:
    energy_per_volume_units = {
        "mj/m3": ("mj", "m3"),
        "megajoule/m3": ("mj", "m3"),
        "megajoules/m3": ("mj", "m3"),
        "mj/cubicmeter": ("mj", "m3"),
        "mj/cubicmetre": ("mj", "m3"),
        "megajoule/cubicmeter": ("mj", "m3"),
        "megajoule/cubicmetre": ("mj", "m3"),
        "mj/l": ("mj", "l"),
        "mj/liter": ("mj", "l"),
        "mj/litre": ("mj", "l"),
        "megajoule/l": ("mj", "l"),
        "megajoule/liter": ("mj", "l"),
        "megajoule/litre": ("mj", "l"),
    }
    volume_per_energy_units = {
        "m3/mj": ("m3", "mj"),
        "cubicmeter/mj": ("m3", "mj"),
        "cubicmetre/mj": ("m3", "mj"),
        "m3/megajoule": ("m3", "mj"),
        "l/mj": ("l", "mj"),
        "liter/mj": ("l", "mj"),
        "litre/mj": ("l", "mj"),
        "l/megajoule": ("l", "mj"),
    }

    if unit_compact in energy_per_volume_units:
        energy_unit, volume_unit = energy_per_volume_units[unit_compact]
        if volume_unit == "m3" and _flow_is_liquid_fuel_like(flow_name) and value < 1000.0:
            return None
        if src_dim == "volume" and dst_dim == "energy":
            src_to_param_volume = _basic_unit_factor(src, volume_unit)
            param_energy_to_dst = _basic_unit_factor(energy_unit, dst)
            if src_to_param_volume is None or param_energy_to_dst is None:
                return None
            return (
                value * src_to_param_volume * param_energy_to_dst,
                f"multiply_volume_by_energy_content_{energy_unit}_per_{volume_unit}",
            )
        if src_dim == "energy" and dst_dim == "volume":
            src_energy_to_param = _basic_unit_factor(src, energy_unit)
            param_volume_to_dst = _basic_unit_factor(volume_unit, dst)
            if src_energy_to_param is None or param_volume_to_dst is None:
                return None
            return (
                (src_energy_to_param / value) * param_volume_to_dst,
                f"divide_energy_by_energy_content_{energy_unit}_per_{volume_unit}",
            )

    if unit_compact in volume_per_energy_units:
        volume_unit, energy_unit = volume_per_energy_units[unit_compact]
        if src_dim == "volume" and dst_dim == "energy":
            src_to_param_volume = _basic_unit_factor(src, volume_unit)
            param_energy_to_dst = _basic_unit_factor(energy_unit, dst)
            if src_to_param_volume is None or param_energy_to_dst is None:
                return None
            return (
                (src_to_param_volume / value) * param_energy_to_dst,
                f"divide_volume_by_volume_content_{volume_unit}_per_{energy_unit}",
            )
        if src_dim == "energy" and dst_dim == "volume":
            src_energy_to_param = _basic_unit_factor(src, energy_unit)
            param_volume_to_dst = _basic_unit_factor(volume_unit, dst)
            if src_energy_to_param is None or param_volume_to_dst is None:
                return None
            return (
                src_energy_to_param * value * param_volume_to_dst,
                f"multiply_energy_by_volume_content_{volume_unit}_per_{energy_unit}",
            )

    return None


def _unit_factor_or_none(src: str, dst: str) -> float | None:
    """Return a deterministic unit factor, keeping density algebra readable."""
    factor = _basic_unit_factor(src, dst)
    if factor is None:
        return None
    return float(factor)


def _validate_llm_candidate_for_gap(candidate: dict[str, Any], gap: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(candidate, dict) or candidate.get("usable") is False:
        return None
    value = _safe_float(candidate.get("value"))
    if value is None or value <= 0:
        return None

    src = _unit_alias(gap.get("from_unit"))
    dst = _unit_alias(gap.get("to_unit"))
    src_dim = str((gap.get("validation") or {}).get("source_dimension") or _dimension(src))
    dst_dim = str((gap.get("validation") or {}).get("provider_dimension") or _dimension(dst))
    unit = _norm(candidate.get("unit"))
    unit_compact = unit.replace(" ", "")
    relation_type = _infer_bridge_relation_type(src_dim, dst_dim)
    factor: float | None = None
    operation = str(candidate.get("operation") or "").strip()

    # N59A_UNIT_REGISTRY_BACKED_CONVERSION_RESOLVER_V1
    # Same-dimension parameter validation, e.g. hectare/ha or unit/p.
    # These should normally be resolved before LLM via deterministic_unit_factor,
    # but this prevents correct LLM candidates from being rejected if they appear.
    same_dim = validate_same_dimension_parameter(
        value=value,
        parameter_unit=candidate.get("unit"),
        from_unit=gap.get("from_unit"),
        to_unit=gap.get("to_unit"),
    )
    if same_dim:
        relation_type = same_dim.get("relation_type") or relation_type
        factor = float(same_dim["factor"])
        operation = operation or str(same_dim.get("operation") or "multiply_by_same_dimension_unit_factor")

    # Mass <-> energy: e.g. diesel kg -> MJ using MJ/kg LHV.
    if factor is None and {src_dim, dst_dim} == {"mass", "energy"}:
        relation_type = "energy_content_conversion_lhv_or_hhv"
        converted = _energy_per_mass_candidate_factor(
            value=value,
            unit_compact=unit_compact,
            src=src,
            dst=dst,
            src_dim=src_dim,
            dst_dim=dst_dim,
        )
        if converted:
            factor, inferred_operation = converted
            operation = operation or inferred_operation

    # Volume <-> energy: e.g. residual fuel oil m3 -> MJ using volumetric LHV.
    elif factor is None and {src_dim, dst_dim} == {"volume", "energy"}:
        relation_type = "energy_content_conversion_lhv_or_hhv"
        converted = _energy_per_volume_candidate_factor(
            value=value,
            unit_compact=unit_compact,
            src=src,
            dst=dst,
            src_dim=src_dim,
            dst_dim=dst_dim,
            flow_name=gap.get("flow"),
        )
        if converted:
            factor, inferred_operation = converted
            operation = operation or inferred_operation

    # Mass <-> volume: density or inverse density.
    elif factor is None and {src_dim, dst_dim} == {"mass", "volume"}:
        relation_type = "material_property_conversion_density"
        if unit_compact in {"kg/m3", "kg/cubicmeter", "kg/cubicmetre"}:
            if src_dim == "mass" and dst_dim == "volume":
                src_to_kg = _unit_factor_or_none(src, "kg")
                m3_to_dst = _unit_factor_or_none("m3", dst)
                if src_to_kg is not None and m3_to_dst is not None:
                    factor = (src_to_kg / value) * m3_to_dst
                operation = operation or "divide_mass_by_density_kg_per_m3"
            elif src_dim == "volume" and dst_dim == "mass":
                src_to_m3 = _unit_factor_or_none(src, "m3")
                kg_to_dst = _unit_factor_or_none("kg", dst)
                if src_to_m3 is not None and kg_to_dst is not None:
                    factor = src_to_m3 * value * kg_to_dst
                operation = operation or "multiply_volume_by_density_kg_per_m3"
        elif unit_compact in {"m3/kg", "cubicmeter/kg", "cubicmetre/kg"}:
            if src_dim == "mass" and dst_dim == "volume":
                src_to_kg = _unit_factor_or_none(src, "kg")
                m3_to_dst = _unit_factor_or_none("m3", dst)
                if src_to_kg is not None and m3_to_dst is not None:
                    factor = src_to_kg * value * m3_to_dst
                operation = operation or "multiply_mass_by_m3_per_kg"
            elif src_dim == "volume" and dst_dim == "mass":
                src_to_m3 = _unit_factor_or_none(src, "m3")
                kg_to_dst = _unit_factor_or_none("kg", dst)
                if src_to_m3 is not None and kg_to_dst is not None:
                    factor = (src_to_m3 / value) * kg_to_dst
                operation = operation or "divide_volume_by_m3_per_kg"
        elif unit_compact in {"kg/l", "kg/liter", "kg/litre"}:
            if src_dim == "mass" and dst_dim == "volume":
                src_to_kg = _unit_factor_or_none(src, "kg")
                l_to_dst = _unit_factor_or_none("l", dst)
                if src_to_kg is not None and l_to_dst is not None:
                    factor = (src_to_kg / value) * l_to_dst
                operation = operation or "divide_mass_by_density_kg_per_L"
            elif src_dim == "volume" and dst_dim == "mass":
                src_to_l = _unit_factor_or_none(src, "l")
                kg_to_dst = _unit_factor_or_none("kg", dst)
                if src_to_l is not None and kg_to_dst is not None:
                    factor = src_to_l * value * kg_to_dst
                operation = operation or "multiply_volume_by_density_kg_per_L"
        elif unit_compact in {"l/kg", "liter/kg", "litre/kg"}:
            if src_dim == "mass" and dst_dim == "volume":
                src_to_kg = _unit_factor_or_none(src, "kg")
                l_to_dst = _unit_factor_or_none("l", dst)
                if src_to_kg is not None and l_to_dst is not None:
                    factor = src_to_kg * value * l_to_dst
                operation = operation or "multiply_mass_by_L_per_kg"
            elif src_dim == "volume" and dst_dim == "mass":
                src_to_l = _unit_factor_or_none(src, "l")
                kg_to_dst = _unit_factor_or_none("kg", dst)
                if src_to_l is not None and kg_to_dst is not None:
                    factor = (src_to_l / value) * kg_to_dst
                operation = operation or "divide_volume_by_L_per_kg"

    # Mass <-> count: e.g. planting material kg -> unit using mass per unit.
    elif factor is None and (src_dim, dst_dim) in {("mass", "count_or_unknown"), ("count_or_unknown", "mass")}:
        relation_type = "count_mass_conversion"
        if unit_compact in {"kg/unit", "kg/item", "kg/piece", "kg/plug"}:
            if src_dim == "mass" and dst_dim == "count_or_unknown":
                factor = 1.0 / value
                operation = operation or "divide_mass_by_kg_per_unit"
            else:
                factor = value
                operation = operation or "multiply_units_by_kg_per_unit"
        elif unit_compact in {"g/unit", "g/item", "g/piece", "g/plug"}:
            kg_per_unit = value / 1000.0
            if src_dim == "mass" and dst_dim == "count_or_unknown":
                factor = 1.0 / kg_per_unit
                operation = operation or "divide_mass_by_g_per_unit"
            else:
                factor = kg_per_unit
                operation = operation or "multiply_units_by_g_per_unit"
        elif unit_compact in {"unit/kg", "item/kg", "piece/kg", "plug/kg"}:
            if src_dim == "mass" and dst_dim == "count_or_unknown":
                factor = value
                operation = operation or "multiply_mass_by_units_per_kg"
            else:
                factor = 1.0 / value
                operation = operation or "divide_units_by_units_per_kg"

    if factor is None or not math.isfinite(factor) or factor <= 0:
        return None

    return {
        "profile_id": f"llm_imputed_{str(gap.get('record_id') or 'record')}_{relation_type}",
        "factor": factor,
        "operation": "multiply_amount_by_factor",
        "parameter_name": candidate.get("parameter_name") or candidate.get("name") or "llm_imputed_conversion_parameter",
        "parameter_value": value,
        "parameter_unit": candidate.get("unit"),
        "description": candidate.get("description") or candidate.get("reason") or "LLM-imputed conversion parameter; not source-verified.",
        "source": "llm_imputed_candidate",
        "confidence": candidate.get("confidence") or "low",
        "reason": candidate.get("reason") or "LLM proposed a candidate parameter for unresolved provider-unit alignment.",
        "relation_type": relation_type,
        "llm_operation": operation,
    }


def _resolve_missing_gap_with_llm(gap: dict[str, Any], record: dict[str, Any]) -> dict[str, Any] | None:
    if gap.get("status") != "unresolved_conversion_gap":
        return None
    if gap.get("action") != "request_llm_conversion_gap_candidate_then_validate_before_use":
        return None

    config = detect_openai_compatible_config()
    messages = _llm_prompt_for_conversion_gap(gap, record)
    response = call_openai_compatible_chat(
        messages=messages,
        config=config,
        response_format_json=True,
        required_json_keys=["usable", "parameter_name", "value", "unit", "operation", "description", "confidence", "reason"],
    )
    if not response.get("ok"):
        gap2 = deepcopy(gap)
        gap2["llm_resolution_attempt"] = {
            "attempted": True,
            "ok": False,
            "error": response.get("error"),
            "config": response.get("config"),
        }
        return gap2

    candidate = response.get("json") or {}
    validated = _validate_llm_candidate_for_gap(candidate, gap)
    if not validated:
        gap2 = deepcopy(gap)
        gap2["llm_resolution_attempt"] = {
            "attempted": True,
            "ok": False,
            "error": "llm_candidate_failed_rule_validation",
            "candidate": candidate,
            "config": response.get("config"),
        }
        return gap2

    gap2 = deepcopy(gap)
    gap2["relation_type"] = validated.get("relation_type") or gap.get("relation_type")
    gap2["candidate_parameter"] = {
        "profile_id": validated.get("profile_id"),
        "factor": validated.get("factor"),
        "operation": validated.get("operation"),
        "parameter_name": validated.get("parameter_name"),
        "parameter_value": validated.get("parameter_value"),
        "parameter_unit": validated.get("parameter_unit"),
        "description": validated.get("description"),
        "source": "llm_imputed_candidate",
        "confidence": validated.get("confidence"),
        "reason": validated.get("reason"),
        "llm_operation": validated.get("llm_operation"),
    }
    gap2["validation"] = {
        **(gap.get("validation") if isinstance(gap.get("validation"), dict) else {}),
        "dimension_check": "pass_via_llm_candidate_rule_validation",
        "direction_check": "pass",
        "rule_validation": "accepted_positive_parameter_and_compatible_relation_type",
    }
    gap2["action"] = "use_as_explicit_llm_imputed_assumption"
    gap2["assumption_required"] = True
    gap2["result_grade_effect"] = "diagnostic_lca_with_assumption"
    gap2["status"] = "resolved_llm_imputed_assumption"
    gap2["requires_user_review_later"] = True
    gap2["llm_resolution_attempt"] = {
        "attempted": True,
        "ok": True,
        "raw_candidate": candidate,
        "config": response.get("config"),
    }
    return gap2

# N64_EXCHANGE_DOMAIN_GATED_CONVERSION_RESOLVER_V1

def _calculation_policy_from_record(record: dict[str, Any]) -> dict[str, Any]:
    cp = record.get("calculation_policy")
    if isinstance(cp, dict):
        return cp
    meta = _metadata(record)
    cp = meta.get("calculation_policy")
    if isinstance(cp, dict):
        return cp
    return {}


def _semantic_contract_from_record(record: dict[str, Any]) -> dict[str, Any]:
    sc = record.get("semantic_contract")
    if isinstance(sc, dict):
        return sc
    meta = _metadata(record)
    sc = meta.get("semantic_contract")
    if isinstance(sc, dict):
        return sc
    return {}


def _conversion_alignment_domain(record: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Classify whether provider-unit alignment is applicable.

    Provider-unit alignment is only meaningful for technosphere provider
    exchanges. It must not be applied to biosphere exchanges, structural records,
    foreground connectors, or records excluded from calculation, even if stale
    selected_candidate/provider_unit metadata is present.
    """
    meta = _metadata(record)
    cp = _calculation_policy_from_record(record)
    sc = _semantic_contract_from_record(record)

    rid = _record_id(record)
    flow_type = _norm(_record_flow_type(record))
    direction = _record_direction(record)
    review_state = _norm(record.get("review_state") or meta.get("review_state"))
    decision = _norm(meta.get("resolution_decision") or record.get("resolution_decision") or record.get("decision"))

    route = _norm(cp.get("calculation_route"))
    mapping_quality = _norm(cp.get("mapping_quality"))
    policy_source = _norm(cp.get("policy_source"))
    semantic_class = _norm(
        record.get("semantic_class")
        or meta.get("semantic_class")
        or sc.get("semantic_class")
        or sc.get("provider_family")
        or ""
    )
    semantic_category = _norm(
        record.get("semantic_category")
        or meta.get("semantic_category")
        or sc.get("semantic_category")
        or ""
    )

    include_calc = cp.get("include_in_calculation")
    include_mapping = cp.get("include_in_mapping")

    evidence = {
        "record_id": rid,
        "flow_type": flow_type,
        "direction": direction,
        "decision": decision,
        "review_state": review_state,
        "calculation_route": route,
        "mapping_quality": mapping_quality,
        "policy_source": policy_source,
        "semantic_class": semantic_class,
        "semantic_category": semantic_category,
        "include_in_calculation": include_calc,
        "include_in_mapping": include_mapping,
        "provider_unit": _provider_unit_from_record(record),
    }

    joined = " ".join(
        str(x or "")
        for x in [
            route,
            mapping_quality,
            policy_source,
            review_state,
            semantic_class,
            semantic_category,
            flow_type,
        ]
    )

    # Explicit non-technosphere domains.
    if "biosphere" in joined or review_state == "biosphere_exchange_candidate":
        return "biosphere_exchange", evidence

    if flow_type in {"land_use", "emission", "elementary_flow", "environmental_emission", "biosphere"}:
        # Land-use/emission flows are not technosphere provider exchanges unless
        # an upstream layer explicitly routes them through brightway2 technosphere,
        # which this pipeline should not do for biosphere mapping records.
        if route != "brightway2":
            return "biosphere_or_elementary_exchange", evidence

    if any(tok in joined for tok in [
        "structural",
        "foreground_connector",
        "normalization_relation",
        "foreground_internal",
        "product_output",
        "coproduct_output",
        "non_external_exchange",
        "excluded_non_external",
    ]):
        return "structural_or_foreground_internal", evidence

    if include_calc is False:
        return "not_calculation_record", evidence

    # N67_PROVIDER_DIRECTION_INFERENCE_AND_UNIT_ALIAS_V1
    # Some bw2ready mapping artifacts have blank direction even for accepted
    # Brightway2 provider exchanges. Do not classify those as not_input_exchange
    # before checking provider evidence.
    mapped_id = str(
        meta.get("mapped_candidate_id")
        or record.get("mapped_candidate_id")
        or record.get("provider_id")
        or ""
    ).strip()
    provider_unit = _provider_unit_from_record(record)
    provider_routed = (
        route in {"brightway2", "technosphere_provider_exchange", "ecoinvent_provider"}
        or mapping_quality in {"direct", "synonym", "functional_proxy", "proxy", "provider_proxy", "infrastructure_unit_direct_or_functional_proxy"}
        or (decision == "accept" and (mapped_id or provider_unit))
    )

    if direction not in {"", "input"}:
        return "not_input_exchange", evidence

    if direction == "" and provider_routed:
        evidence["direction_inferred_as"] = "input"
        evidence["direction_inference_reason"] = "accepted_provider_exchange_with_missing_direction"

    if direction == "" and not provider_routed:
        return "not_input_exchange", evidence

    # Source-alignment generated credit is a technosphere exchange only when it
    # has been accepted and routed to a provider.
    rid_norm = _norm(rid)
    if rid_norm.startswith("source_credit_"):
        if route == "brightway2" or decision == "accept":
            return "technosphere_provider_exchange", evidence
        return "source_credit_non_calculation_artifact", evidence

    # Positive allow-list for provider-unit alignment.
    if route in {"brightway2", "technosphere_provider_exchange", "ecoinvent_provider"}:
        return "technosphere_provider_exchange", evidence

    if mapping_quality in {"direct", "synonym", "functional_proxy", "proxy", "provider_proxy"} and "biosphere" not in joined:
        return "technosphere_provider_exchange", evidence

    # Last-resort compatibility with older records: accepted direct/proxy
    # technosphere records that have a provider id and no biosphere/structural
    # evidence can still be aligned.
    if decision == "accept" and mapped_id and "biosphere" not in joined:
        return "technosphere_provider_exchange", evidence

    return "non_technosphere_or_unknown_exchange", evidence


def _domain_skip_gap(record: dict[str, Any], domain: str, evidence: dict[str, Any]) -> dict[str, Any] | None:
    src_raw = _record_unit(record)
    dst_raw = _provider_unit_from_record(record)

    # If there is no stale provider unit, there is no provider-unit gap to audit.
    if not dst_raw:
        return None

    return {
        "gap_id": f"provider_unit_alignment_skipped_{domain}_{_record_id(record)}",
        "record_id": _record_id(record),
        "flow": _record_name(record),
        "from_unit": src_raw,
        "to_unit": dst_raw,
        "relation_type": "provider_unit_alignment_not_applicable_to_exchange_domain",
        "validation": {
            "dimension_check": "not_applicable",
            "exchange_domain": domain,
            "domain_evidence": evidence,
            "reason": "Provider reference-unit alignment applies only to accepted technosphere provider exchanges.",
        },
        "action": "skip_provider_unit_alignment_for_non_technosphere_exchange",
        "assumption_required": False,
        "result_grade_effect": "none",
        "status": "resolved_by_exchange_domain_gate",
    }


def _provider_gap_for_record(record: dict[str, Any], profiles: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not _accepted_mapping(record):
        return None
    direction = _record_direction(record)

    # N67_PROVIDER_DIRECTION_INFERENCE_AND_UNIT_ALIAS_V1
    # Domain classification may infer input for accepted provider exchanges
    # whose direction was lost during mapping export.
    domain, domain_evidence = _conversion_alignment_domain(record)
    if domain != "technosphere_provider_exchange":
        return _domain_skip_gap(record, domain, domain_evidence)

    src_raw = _record_unit(record)
    dst_raw = _provider_unit_from_record(record)
    src = _unit_alias(src_raw)
    dst = _unit_alias(dst_raw)
    if not src or not dst or src == dst:
        return None
    name = _record_name(record)
    rid = _record_id(record)
    src_dim = _dimension(src)
    dst_dim = _dimension(dst)
    if src_dim == "productivity_or_context" or dst_dim == "productivity_or_context":
        return {
            "gap_id": f"invalid_provider_unit_alignment_{rid}",
            "record_id": rid,
            "flow": name,
            "from_unit": src_raw,
            "to_unit": dst_raw,
            "relation_type": "invalid_productivity_to_exchange_amount",
            "validation": {"dimension_check": "fail", "reason": "productivity/context unit cannot be aligned to provider reference unit without area/time process parameters"},
            "action": "block_bw2_exchange_and_escalate",
            "assumption_required": False,
            "result_grade_effect": "not_lca_ready_if_required",
            "status": "blocked_invalid_conversion",
        }
    basic = _basic_unit_factor(src, dst)
    if basic is not None:
        return {
            "gap_id": f"basic_unit_alignment_{rid}",
            "record_id": rid,
            "flow": name,
            "from_unit": src_raw,
            "to_unit": dst_raw,
            "relation_type": "physical_unit_conversion",
            "candidate_parameter": {"factor": basic, "operation": "multiply_amount_by_factor"},
            "validation": {"dimension_check": "pass", "direction_check": "pass"},
            "action": "use_deterministic_conversion",
            "assumption_required": False,
            "result_grade_effect": "none",
            "status": "resolved_deterministic",
        }
    bridge = find_unit_bridge(flow_name=name, from_unit=src, to_unit=dst, profiles=profiles)
    if bridge:
        return {
            "gap_id": f"configured_provider_unit_alignment_{rid}",
            "record_id": rid,
            "flow": name,
            "from_unit": src_raw,
            "to_unit": dst_raw,
            "relation_type": _infer_bridge_relation_type(src_dim, dst_dim),
            "candidate_parameter": {
                "profile_id": bridge.get("profile_id"),
                "factor": bridge.get("factor"),
                "operation": "multiply_amount_by_factor",
                "description": bridge.get("description"),
                "source": bridge.get("source", "configured_default_profile"),
            },
            "validation": {"dimension_check": "pass_via_configured_profile", "direction_check": "pass", "invertible": True},
            "action": "use_as_explicit_assumption" if bridge.get("requires_review") else "use_configured_conversion",
            "assumption_required": bool(bridge.get("requires_review")),
            "result_grade_effect": "screening_with_assumption" if bridge.get("requires_review") else "none",
            "status": "resolved_configured_assumption" if bridge.get("requires_review") else "resolved_configured",
        }
    return {
        "gap_id": f"missing_provider_unit_alignment_{rid}",
        "record_id": rid,
        "flow": name,
        "from_unit": src_raw,
        "to_unit": dst_raw,
        "relation_type": _infer_bridge_relation_type(src_dim, dst_dim),
        "validation": {"dimension_check": "unknown_or_requires_property", "source_dimension": src_dim, "provider_dimension": dst_dim},
        "action": "request_llm_conversion_gap_candidate_then_validate_before_use",
        "assumption_required": True,
        "result_grade_effect": "not_lca_ready_until_resolved",
        "status": "unresolved_conversion_gap",
    }


def _basic_unit_factor(src: str, dst: str) -> float | None:
    # N59A_UNIT_REGISTRY_BACKED_CONVERSION_RESOLVER_V1
    return deterministic_unit_factor(src, dst)


def _infer_bridge_relation_type(src_dim: str, dst_dim: str) -> str:
    if src_dim == dst_dim:
        return "physical_unit_conversion"
    if {src_dim, dst_dim} == {"mass", "volume"}:
        return "material_property_conversion_density"
    if {src_dim, dst_dim} == {"mass", "energy"} or {src_dim, dst_dim} == {"volume", "energy"}:
        return "energy_content_conversion_lhv_or_hhv"
    return "provider_reference_unit_alignment"


def _classify_result(gaps: list[dict[str, Any]], unresolved_required_count: int = 0) -> tuple[str, bool]:
    unresolved = [g for g in gaps if g.get("status") in {"unresolved_conversion_gap", "blocked_invalid_conversion"} and g.get("result_grade_effect") != "none_structural_exclusion"]
    assumptions = [g for g in gaps if g.get("assumption_required")]
    if unresolved_required_count > 0 or unresolved:
        return "not_lca_ready", False
    if assumptions:
        return "screening_lca_with_assumption", True
    return "verified_lca", True



def _foreground_assumption_gaps_from_normalization(normalization_report: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn reviewed foreground conversion edges into explicit assumptions.

    These are not provider-unit mismatches. They are foreground normalization
    assumptions such as seeding kg jet fuel from an energy FU through a default
    LHV when the LCI reports final-product yield by mass. Recording them here
    keeps the downgrade evidence in the conversion-gap file instead of hiding it
    in the normalization report.
    """
    gaps: list[dict[str, Any]] = []
    for edge in normalization_report.get("conversion_edges") or []:
        if not isinstance(edge, dict):
            continue
        if edge.get("kind") not in {"target_product_unit_bridge_assumption"}:
            continue
        rid = str(edge.get("record_id") or "")
        gaps.append(
            {
                "gap_id": f"foreground_unit_bridge_assumption_{rid or len(gaps) + 1}",
                "record_id": rid,
                "flow": edge.get("flow_name"),
                "from_unit": (edge.get("from_node") or "").split(" ", 1)[0] if edge.get("from_node") else None,
                "to_unit": (edge.get("to_node") or "").split(" ", 1)[0] if edge.get("to_node") else None,
                "relation_type": "foreground_energy_content_conversion_lhv_or_hhv",
                "candidate_parameter": {
                    "profile_id": edge.get("profile_id"),
                    "factor": edge.get("factor"),
                    "operation": "multiply_functional_unit_amount_by_factor_to_seed_product_basis",
                    "description": edge.get("description"),
                    "source": edge.get("source", "configured_unit_bridge_profile"),
                },
                "validation": {"dimension_check": "pass_via_configured_profile", "direction_check": "pass"},
                "action": "use_as_explicit_foreground_normalization_assumption",
                "assumption_required": bool(edge.get("assumption_required", True)),
                "result_grade_effect": edge.get("result_grade_effect") or "screening_with_assumption",
                "status": "resolved_configured_assumption",
            }
        )
    return gaps


def resolve_conversion_gaps(
    *,
    bundle: dict[str, Any],
    semantic_plan: dict[str, Any] | None = None,
    normalization_report: dict[str, Any] | None = None,
    mapping: dict[str, Any] | None = None,
    functional_unit: str | None = None,
    product_name: str | None = None,
    source_alignment_config: str | Path | None = None,
) -> dict[str, Any]:
    semantic_plan = semantic_plan or {}
    normalization_report = normalization_report or {}
    records = _records_from_bundle(bundle)
    product_name = product_name or ((bundle.get("structured_lci") or {}).get("product_name")) or semantic_plan.get("product_name") or ""
    functional_unit = functional_unit or ((bundle.get("structured_lci") or {}).get("functional_unit")) or semantic_plan.get("functional_unit")
    source_profiles = _source_alignment_unit_bridge_profiles(source_alignment_config)
    profiles = source_profiles + load_unit_bridge_profiles()

    record_by_id = {_record_id(r): r for r in records if isinstance(r, dict)}
    gaps: list[dict[str, Any]] = []

    for record in records:
        if not isinstance(record, dict):
            continue
        gap = _structural_gap_for_record(record)
        if gap:
            gaps.append(gap)

    gaps.extend(_foreground_assumption_gaps_from_normalization(normalization_report))

    mapping_records, _ = _records_container(mapping or {})
    for mrec in mapping_records:
        if not isinstance(mrec, dict):
            continue
        rid = _record_id(mrec)
        base = deepcopy(record_by_id.get(rid, {}))
        # Merge mapping metadata into original record view for provider-unit alignment.
        if base:
            meta = _metadata(base)
            meta.update(_metadata(mrec))
            for k, v in mrec.items():
                if k not in base:
                    base[k] = v
        else:
            base = deepcopy(mrec)
        gap = _provider_gap_for_record(base, profiles)
        if gap:
            if gap.get("status") == "unresolved_conversion_gap":
                gap = _resolve_missing_gap_with_llm(gap, base) or gap
            gaps.append(gap)

    unresolved_required = sum(1 for g in gaps if g.get("status") == "unresolved_conversion_gap")
    result_class, can_final = _classify_result(gaps, unresolved_required)
    assumptions = [g for g in gaps if g.get("assumption_required") and str(g.get("status", "")).startswith("resolved")]
    return {
        "schema_version": "conversion_gap_resolution_v1",
        "resolver_backend": "structure_driven_rule_validated_profiles_llm_auto_imputation",
        "functional_unit_decision": _functional_unit_decision(
            product_name=str(product_name or ""),
            user_functional_unit=functional_unit,
            semantic_plan=semantic_plan,
            normalization_report=normalization_report,
        ),
        "records_total": len(records),
        "gaps_total": len(gaps),
        "assumption_count": len(assumptions),
        "unresolved_conversion_gap_count": unresolved_required,
        "result_class_effect": result_class,
        "can_be_used_as_final_lca": can_final,
        "assumptions": assumptions,
        "gaps": gaps,
        "unit_bridge_profile_sources": {
            "configured_profile_count": len(load_unit_bridge_profiles()),
            "source_alignment_profile_count": len(source_profiles),
            "source_alignment_config": str(source_alignment_config or ""),
        },
        "policy": {
            "llm_candidate_rule": "Unresolved provider-unit gaps are automatically sent to the LLM for candidate parameters; rule layer must validate unit dimension, conversion direction, positive value, and relation type before use.",
            "structural_rule": "Output, product, co-product, foreground connector, productivity/context, and conversion-relation records cannot enter BW2 technosphere merely because a provider exists.",
            "downgrade_rule": "Any configured or LLM-supplied property/yield/provider-unit alignment marked requires_review downgrades the result to screening_lca_with_assumption or worse.",
        },
    }


def annotate_mapping_with_conversion_resolution(mapping: dict[str, Any], resolution: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(mapping)
    records, key = _records_container(out)
    by_id: dict[str, list[dict[str, Any]]] = {}
    for gap in resolution.get("gaps") or []:
        rid = str(gap.get("record_id") or "")
        if rid:
            by_id.setdefault(rid, []).append(gap)
    new_records = []
    for rec in records:
        rec2 = deepcopy(rec)
        rid = _record_id(rec2)
        meta = _metadata(rec2)
        gaps = by_id.get(rid, [])
        if gaps:
            meta["conversion_gap_resolution"] = {"gaps": gaps}
            if any(g.get("assumption_required") for g in gaps):
                meta["conversion_assumption_required"] = True
                meta["result_grade_effect"] = "screening_with_assumption"
                meta["risk_level"] = meta.get("risk_level") or "medium"
        new_records.append(rec2)
    out = _set_records_container(out, key, new_records)
    out.setdefault("metadata", {})["conversion_gap_resolution"] = {
        "schema_version": resolution.get("schema_version"),
        "result_class_effect": resolution.get("result_class_effect"),
        "assumption_count": resolution.get("assumption_count"),
        "unresolved_conversion_gap_count": resolution.get("unresolved_conversion_gap_count"),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--semantic-plan", default=None)
    ap.add_argument("--normalization-report", default=None)
    ap.add_argument("--mapping", default=None, help="Optional mapping/governed/BW2-ready mapping with provider-unit metadata.")
    ap.add_argument("--output", required=True)
    ap.add_argument("--output-mapping", default=None, help="Optional annotated mapping output.")
    ap.add_argument("--functional-unit", default=None)
    ap.add_argument("--product-name", default=None)
    ap.add_argument("--source-alignment-config", default=None)
    ap.add_argument("--fail-on-unresolved", action="store_true")
    args = ap.parse_args()

    bundle = _load_json(args.bundle)
    semantic_plan = _load_json(args.semantic_plan)
    normalization_report = _load_json(args.normalization_report)
    mapping = _load_json(args.mapping)

    resolution = resolve_conversion_gaps(
        bundle=bundle,
        semantic_plan=semantic_plan,
        normalization_report=normalization_report,
        mapping=mapping,
        functional_unit=args.functional_unit,
        product_name=args.product_name,
        source_alignment_config=args.source_alignment_config,
    )
    _dump_json(args.output, resolution)

    if args.output_mapping:
        annotated = annotate_mapping_with_conversion_resolution(mapping, resolution)
        _dump_json(args.output_mapping, annotated)

    print("Conversion gap resolution complete")
    print(f"  output: {args.output}")
    if args.output_mapping:
        print(f"  output_mapping: {args.output_mapping}")
    print(f"  gaps_total: {resolution.get('gaps_total')}")
    print(f"  assumption_count: {resolution.get('assumption_count')}")
    print(f"  unresolved_conversion_gap_count: {resolution.get('unresolved_conversion_gap_count')}")
    print(f"  result_class_effect: {resolution.get('result_class_effect')}")
    if args.fail_on_unresolved and int(resolution.get("unresolved_conversion_gap_count") or 0) > 0:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import json
import re
from typing import Any

from src.mapping.category_policies import high_risk_mapping_category

from src.llm.openai_compatible_client import (
    call_openai_compatible_chat,
    detect_openai_compatible_config,
    redact_config,
)


def _norm_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())


def _lower(value: Any) -> str:
    return _norm_text(value).lower()


def _json_dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def _records_preview(records: list[dict[str, Any]], limit: int = 80) -> list[dict[str, Any]]:
    preview = []
    for r in records[:limit]:
        preview.append(
            {
                "record_id": r.get("record_id"),
                "stage": r.get("stage"),
                "flow_name": r.get("flow_name"),
                "flow_type": r.get("flow_type"),
                "direction": r.get("direction"),
                "amount": r.get("amount"),
                "unit": r.get("unit"),
                "process_name": r.get("process_name"),
                "source_basis": r.get("source_basis"),
                "notes": r.get("notes"),
            }
        )
    return preview


def _infer_functional_unit_type(functional_unit: str) -> str:
    fu = _lower(functional_unit)
    if any(x in fu for x in ["mj", "kwh", "joule", "btu"]):
        return "energy"
    if any(x in fu for x in ["kg", "ton", "tonne", "g "]):
        return "mass"
    if any(x in fu for x in ["m2", "m^2", "square meter"]):
        return "area"
    if any(x in fu for x in ["tkm", "ton kilometer", "ton-km", "passenger-km", "pkm"]):
        return "transport_service"
    if any(x in fu for x in ["unit", "piece", "item"]):
        return "product_count"
    return "unknown"


def _infer_product_family(product_name: str, functional_unit: str, records: list[dict[str, Any]]) -> str:
    product_text = _lower(product_name + " " + functional_unit)
    output_text = _lower(
        " ".join(
            str(r.get("flow_name", ""))
            for r in records
            if _lower(r.get("flow_type")) in {"product", "product_output", "reference_product", "coproduct_output"}
            or _lower(r.get("direction")) == "output"
        )
    )
    text = _lower(product_text + " " + output_text)

    fuel_terms = [
        "fuel",
        "aviation fuel",
        "jet",
        "diesel",
        "gasoline",
        "alcohol fuel",
        "synthetic fuel",
        "drop-in fuel",
        "naphtha",
        "biofuel",
        "energy carrier",
    ]
    material_terms = [
        "polymer",
        "plastic",
        "resin",
        "polyethylene",
        "polypropylene",
        "polystyrene",
        "pet ",
        "hdpe",
        "ldpe",
        "steel",
        "aluminum",
        "aluminium",
        "cement",
        "concrete",
        "glass",
        "paper",
        "board",
        "pulp",
    ]
    if any(t in text for t in material_terms):
        return "material"

    if any(t in text for t in fuel_terms):
        return "fuel_or_energy_carrier"

    if any(t in text for t in ["electricity", "power", "heat", "steam"]):
        return "energy_supply"

    if any(t in text for t in ["chemical", "acid", "alkali", "hydroxide", "carbonate", "oxide", "solvent", "ammonia", "fertilizer"]):
        return "chemical"

    if any(t in text for t in ["crop", "grain", "cereal", "oilseed", "agricultural feedstock", "biomass"]):
        return "agricultural_product"

    if any(t in text for t in ["transport", "freight", "passenger", "shipping"]):
        return "transport_service"

    return "generic_product"


def _detect_inventory_basis_type(records: list[dict[str, Any]]) -> str:
    units = [_lower(r.get("unit", "")) for r in records]
    ratio_units = [u for u in units if "/" in u]

    if not ratio_units:
        return "already_normalized_or_absolute_inventory"

    denominators = set()
    for unit in ratio_units:
        denominators.add(unit.split("/", 1)[1].strip())

    if len(denominators) > 1:
        return "mixed_basis_original_lci"

    return "single_basis_original_lci"


def _detect_basis_units(records: list[dict[str, Any]]) -> list[str]:
    seen = []
    for r in records:
        unit = _norm_text(r.get("unit", ""))
        if unit and unit not in seen:
            seen.append(unit)
    return seen


def _classify_records(records: list[dict[str, Any]]) -> dict[str, list[str]]:
    guidance = {
        "input_records": [],
        "product_output_records": [],
        "co_product_records": [],
        "direct_emission_records": [],
        "waste_records": [],
        "transport_records": [],
    }

    for r in records:
        rid = str(r.get("record_id") or "")
        flow_name = _lower(r.get("flow_name", ""))
        flow_type = _lower(r.get("flow_type", ""))
        direction = _lower(r.get("direction", ""))
        unit = _lower(r.get("unit", ""))

        if not rid:
            continue

        if direction == "emission" or flow_type == "emission" or "emission" in flow_name:
            guidance["direct_emission_records"].append(rid)
        elif direction == "output" and (
            "co_product" in flow_type
            or "co-product" in flow_name
            or "co product" in flow_name
        ):
            guidance["co_product_records"].append(rid)
        elif direction == "output" or "product" in flow_type:
            guidance["product_output_records"].append(rid)
        elif "waste" in flow_type or "waste" in flow_name:
            guidance["waste_records"].append(rid)
        else:
            guidance["input_records"].append(rid)

        if any(t in flow_name + " " + flow_type + " " + unit for t in ["transport", "freight", "mile", "ton kilometer", "tkm"]):
            guidance["transport_records"].append(rid)

    return guidance


def _allocation_stage_from_row_text(record: dict[str, Any]) -> dict[str, Any] | None:
    rid = str(record.get("record_id") or "")
    if not rid:
        return None
    text = _lower(" | ".join(str(record.get(k, "")) for k in ["flow_name", "process_name", "stage", "notes", "source_basis"]))
    direction = _lower(record.get("direction", ""))
    flow_type = _lower(record.get("flow_type", ""))
    name = _lower(record.get("flow_name", ""))

    if direction == "output" or "product" in flow_type or "co-product" in name or "co product" in name:
        return None

    checks = [
        ("alcohol_upgrading", ["alcohol upgrading", "upgrading", "hydrogen for alcohol", "natural gas for alcohol", "electricity for alcohol"], "row text indicates alcohol upgrading"),
        ("fermentation_to_ethanol", ["ethanol production", "fermentation", "per mj ethanol", "/mj ethanol", "mj ethanol", "yeast", "amylase", "gluco", "urea", "sodium hydroxide", "sulfuric acid"], "row text indicates ethanol/fermentation stage"),
        ("corn_transportation", ["freight transportation, corn", "corn transportation", "transport distance", "ton kilometer", "tkm"], "row text indicates corn transport"),
        ("corn_farming", ["corn cultivation", "for corn cultivation", "fertilizer", "herbicide", "pesticide", "atrazine", "field emission", "field emissions", "kg corn grain", "calcium carbonate", "dinitrogen monoxide"], "row text indicates corn farming/cultivation"),
    ]
    for stage, terms, reason in checks:
        if any(t in text for t in terms):
            return {
                "record_id": rid,
                "allocation_stage": stage,
                "confidence": "medium",
                "assignment_source": "heuristic_row_text",
                "evidence": reason,
            }
    return None


def _infer_row_stage_assignments(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    assignments = []
    seen = set()
    for r in records:
        item = _allocation_stage_from_row_text(r)
        if item and item["record_id"] not in seen:
            assignments.append(item)
            seen.add(item["record_id"])
    return assignments


def _recommend_allocation(
    *,
    product_family: str,
    functional_unit_type: str,
    records: list[dict[str, Any]],
    system_boundary_guidance: dict[str, list[str]],
) -> dict[str, Any]:
    coproduct_ids = set(system_boundary_guidance.get("co_product_records", []))
    coproduct_rows = [r for r in records if str(r.get("record_id")) in coproduct_ids]

    if not coproduct_rows:
        return {
            "recommended_method": "none_declared",
            "confidence": "high",
            "requires_user_confirmation": False,
            "reason": "No co-product output records were detected.",
        }

    coproduct_units = [_lower(r.get("unit", "")) for r in coproduct_rows]
    coproduct_stages = {_lower(r.get("stage", "")) for r in coproduct_rows if r.get("stage")}

    energy_units = sum(1 for u in coproduct_units if "mj" in u or "kwh" in u)

    if product_family == "fuel_or_energy_carrier" and functional_unit_type == "energy":
        if len(coproduct_stages) > 1 or len(coproduct_rows) >= 2:
            return {
                "recommended_method": "stage_energy",
                "confidence": "high",
                "requires_user_confirmation": True,
                "reason": (
                    "Target product is an energy carrier and co-products are mainly expressed "
                    "in energy units; stage-level allocation is preferred when co-products occur "
                    "in multiple stages."
                ),
            }

        return {
            "recommended_method": "energy",
            "confidence": "high",
            "requires_user_confirmation": True,
            "reason": "Target product and co-products are energy carriers or expressed in energy units.",
        }

    if functional_unit_type == "mass":
        return {
            "recommended_method": "mass",
            "confidence": "medium",
            "requires_user_confirmation": True,
            "reason": "Functional unit is mass-based; mass allocation is a reasonable default if co-products are materially comparable.",
        }

    if energy_units >= max(1, len(coproduct_rows) // 2):
        return {
            "recommended_method": "energy",
            "confidence": "medium",
            "requires_user_confirmation": True,
            "reason": "Most detected co-product quantities are energy-based.",
        }

    return {
        "recommended_method": "manual_review",
        "confidence": "medium",
        "requires_user_confirmation": True,
        "reason": "Co-products were detected, but product family and units do not support a confident automatic allocation method.",
    }


def _recommended_domain_profile(product_family: str) -> str:
    if product_family == "fuel_or_energy_carrier":
        return "fuel_bioprocess"
    if product_family == "chemical":
        return "chemical_market_priority"
    if product_family == "material":
        return "material_mass_based"
    if product_family == "agricultural_product":
        return "agricultural_product"
    if product_family == "transport_service":
        return "transport_service"
    return "generic"


def _infer_product_name(records: list[dict[str, Any]]) -> str:
    for r in records:
        direction = _lower(r.get("direction", ""))
        flow_type = _lower(r.get("flow_type", ""))
        if direction == "output" and "product" in flow_type and "co" not in flow_type:
            return _norm_text(r.get("flow_name"))
    return "unknown product"


def _functional_unit_recommendation(records: list[dict[str, Any]], product_name: str) -> dict[str, Any]:
    text = _lower(product_name + " " + " ".join(str(r.get("flow_name", "")) for r in records))

    if any(t in text for t in ["jet", "fuel", "diesel", "gasoline", "saf", "biofuel", "hydrogen"]):
        return {
            "functional_unit": f"1 MJ {product_name}",
            "functional_unit_type": "energy",
            "confidence": "high",
            "reason": "The target product is a fuel or energy carrier; an energy-based functional unit is generally appropriate for fuel LCA comparisons.",
            "alternatives": [
                {"functional_unit": f"1 kg {product_name}", "reason": "Mass-based inventory reporting; requires energy-content conversion for fuel-service comparison."},
                {"functional_unit": f"1 L {product_name}", "reason": "Volumetric fuel reporting; requires density and energy-content conversion."},
            ],
            "required_conversion_relations": [
                "foreground product or intermediate outputs must be convertible to MJ target fuel",
                "mass- or volume-based fuel records require LHV and/or density if not already in the LCI",
            ],
        }

    for r in records:
        direction = _lower(r.get("direction", ""))
        flow_type = _lower(r.get("flow_type", ""))
        unit = _norm_text(r.get("unit", ""))
        if direction == "output" and "product" in flow_type and "/" in unit:
            numerator_unit = unit.split("/", 1)[0].strip()
            fu = f"1 {numerator_unit} {product_name}"
            return {
                "functional_unit": fu,
                "functional_unit_type": _infer_functional_unit_type(fu),
                "confidence": "medium",
                "reason": "The original LCI contains a product output relation with this numerator unit.",
                "alternatives": [{"functional_unit": f"1 kg {product_name}", "reason": "Generic mass-based product comparison if a mass conversion path is available."}],
                "required_conversion_relations": ["LCI records must be convertible to the selected product output basis."],
            }

    fu = f"1 unit {product_name}"
    return {
        "functional_unit": fu,
        "functional_unit_type": "product_count",
        "confidence": "low",
        "reason": "No clear product output unit was detected; a generic product-count functional unit is used as a fallback.",
        "alternatives": [{"functional_unit": f"1 kg {product_name}", "reason": "Use if the product is materially comparable and mass data are available."}],
        "required_conversion_relations": ["A product output or reference-flow conversion relation is needed for normalization."],
    }


def _infer_functional_unit(records: list[dict[str, Any]], product_name: str) -> str:
    return str(_functional_unit_recommendation(records, product_name).get("functional_unit") or f"1 unit {product_name}")


def _infer_system_boundary(records: list[dict[str, Any]]) -> str:
    stages = " ".join(_lower(r.get("stage", "")) for r in records)
    if any(t in stages for t in ["use", "combustion", "end of life", "eol"]):
        return "cradle-to-grave"
    if any(t in stages for t in ["farming", "transport", "fermentation", "upgrading", "production"]):
        return "cradle-to-gate"
    return "unknown"


def _heuristic_semantic_plan(
    *,
    records: list[dict[str, Any]],
    product_name: str | None,
    functional_unit: str | None,
    system_boundary: str | None,
    input_kind: str = "csv",
) -> dict[str, Any]:
    product_name = product_name or _infer_product_name(records)
    user_functional_unit_provided = bool(_norm_text(functional_unit))
    fu_recommendation = _functional_unit_recommendation(records, product_name)
    if user_functional_unit_provided:
        functional_unit = _norm_text(functional_unit)
        functional_unit_source = "user_specified"
        functional_unit_reason = "Functional unit supplied by the user; planner only evaluates semantic fit and conversion feasibility."
        functional_unit_confidence = "user_supplied"
        alternative_functional_units = fu_recommendation.get("alternatives", [])
        required_conversion_relations = fu_recommendation.get("required_conversion_relations", [])
    else:
        functional_unit = str(fu_recommendation.get("functional_unit") or _infer_functional_unit(records, product_name))
        functional_unit_source = "heuristic_recommended"
        functional_unit_reason = str(fu_recommendation.get("reason") or "Functional unit inferred from product semantics and LCI structure.")
        functional_unit_confidence = str(fu_recommendation.get("confidence") or "medium")
        alternative_functional_units = fu_recommendation.get("alternatives", [])
        required_conversion_relations = fu_recommendation.get("required_conversion_relations", [])
    system_boundary = system_boundary or _infer_system_boundary(records)

    functional_unit_type = _infer_functional_unit_type(functional_unit)
    product_family = _infer_product_family(product_name, functional_unit, records)
    inventory_basis_type = _detect_inventory_basis_type(records)
    basis_units = _detect_basis_units(records)
    system_boundary_guidance = _classify_records(records)

    requires_normalization = inventory_basis_type in {
        "mixed_basis_original_lci",
        "single_basis_original_lci",
    }

    allocation_guidance = _recommend_allocation(
        product_family=product_family,
        functional_unit_type=functional_unit_type,
        records=records,
        system_boundary_guidance=system_boundary_guidance,
    )
    row_stage_assignments = _infer_row_stage_assignments(records)
    if allocation_guidance.get("recommended_method") == "stage_energy":
        allocation_guidance["row_stage_assignments_required"] = True
        allocation_guidance["row_stage_assignment_count"] = len(row_stage_assignments)

    high_risk = []
    high_risk_categories: dict[str, str] = {}
    for r in records:
        name = _lower(r.get("flow_name", ""))
        rid = r.get("record_id")
        category = high_risk_mapping_category(name)
        if category:
            high_risk.append(rid)
            high_risk_categories[str(rid)] = category

    return {
        "schema_version": "lci_semantic_plan_v2",
        "planner_backend": "heuristic_semantic_planner",
        "llm_requested": False,
        "llm_used": False,
        "llm_failure_reason": None,
        "input_kind": input_kind,
        "product_context": {
            "product_name": product_name,
            "product_family": product_family,
            "target_product_name": product_name,
            "functional_unit": functional_unit,
            "functional_unit_source": functional_unit_source,
            "functional_unit_type": functional_unit_type,
            "functional_unit_confidence": functional_unit_confidence,
            "functional_unit_recommendation_reason": functional_unit_reason,
            "alternative_functional_units": alternative_functional_units,
            "required_conversion_relations": required_conversion_relations,
            "functional_unit_semantic_fit": "requires_llm_review" if user_functional_unit_provided else "recommended_from_product_semantics",
            "functional_unit_goal_fit": "requires_goal_review" if user_functional_unit_provided else "recommended_default",
            "system_boundary": system_boundary,
            "system_boundary_confidence": "high" if system_boundary else "low",
        },
        "inventory_context": {
            "inventory_basis_type": inventory_basis_type,
            "requires_normalization": requires_normalization,
            "normalization_strategy": "conversion_graph" if requires_normalization else "none_or_passthrough",
            "basis_units_detected": basis_units,
        },
        "normalization_guidance": {
            "target_functional_unit": functional_unit,
            "target_node_hint": functional_unit,
            "strategy": "conversion_graph" if requires_normalization else "none_or_passthrough",
            "records_requiring_conversion_graph": [
                r.get("record_id")
                for r in records
                if "/" in _lower(r.get("unit", ""))
            ],
            "required_conversion_relations": required_conversion_relations,
            "missing_conversion_relations": [],
            "notes": [
                "Use ratio-unit denominator nodes and product-output relations to build a conversion graph.",
                "LLM may refine this plan, but numerical normalization must be executed by code.",
            ],
        },
        "system_boundary_guidance": system_boundary_guidance,
        "allocation_guidance": allocation_guidance,
        "row_stage_assignments": row_stage_assignments,
        "mapping_guidance": {
            "preferred_domain_profile": _recommended_domain_profile(product_family),
            "high_risk_records": high_risk,
            "high_risk_record_categories": high_risk_categories,
            "notes": [
                "Use product family and functional unit type to guide mapping, but do not bypass reviewer hard gate."
            ],
        },
        "cutoff_guidance": {
            "never_silent_cutoff_categories": [
                "electricity",
                "fuel",
                "fertilizer",
                "chemicals",
                "transport",
                "direct_emissions",
            ],
            "notes": [
                "Unresolved or high-impact records should be escalated or audited, not silently cut off."
            ],
        },
        "stop_conditions": {
            "must_stop_if_missing": [
                "target functional unit",
                "conversion path for non-normalized input records",
            ],
            "warnings": [],
        },
        "metadata": {
            "llm_used": False,
            "llm_requested": False,
            "llm_provider": None,
            "llm_failure_reason": None,
            "user_functional_unit_provided": user_functional_unit_provided,
            "functional_unit_source": functional_unit_source,
        },
    }


def _build_llm_prompt(
    *,
    heuristic_plan: dict[str, Any],
    records: list[dict[str, Any]],
) -> list[dict[str, str]]:
    system = (
        "You are an expert LCA inventory ingestion planner. "
        "Produce a structured semantic plan for downstream LCA normalization, allocation, "
        "system-boundary governance, mapping, and review. "
        "Do not calculate final LCIA. Do not invent missing numeric values. "
        "Return valid JSON only."
    )

    user = {
        "task": "Refine the heuristic semantic plan for a life-cycle inventory table.",
        "requirements": [
            "Identify product family and functional unit type.",
            "If the user supplied a functional unit, keep it authoritative and evaluate semantic fit, LCA-goal fit, conversion-path feasibility, and missing conversion parameters.",
            "If the user did not supply a functional unit, recommend a preferred functional unit and record recommendation reason, confidence, alternative functional units, and required conversion relations.",
            "Identify inventory basis type and whether conversion-graph normalization is required.",
            "Classify input, product output, co-product output, direct emission, waste, and transport records.",
            "Provide normalization guidance, including target functional unit and records needing conversion graph.",
            "Recommend co-product handling method, but require user confirmation if allocation changes inputs.",
            "If stage_energy allocation is recommended, provide row_stage_assignments: one object per allocatable input/emission row with record_id, allocation_stage, confidence, and evidence.",
            "List missing conversion relations or stop conditions if any.",
            "Return valid JSON only.",
        ],
        "heuristic_plan": heuristic_plan,
        "records_preview": _records_preview(records, limit=80),
        "allowed_top_level_keys": [
            "schema_version",
            "planner_backend",
            "product_context",
            "inventory_context",
            "normalization_guidance",
            "system_boundary_guidance",
            "allocation_guidance",
        "mapping_guidance",
            "cutoff_guidance",
            "stop_conditions",
            "metadata",
        ],
    }

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": _json_dumps(user)},
    ]


def _merge_llm_plan(
    heuristic: dict[str, Any],
    llm_plan: dict[str, Any],
    llm_result: dict[str, Any],
) -> dict[str, Any]:
    merged = json.loads(json.dumps(heuristic, ensure_ascii=False))

    for key in [
        "product_context",
        "inventory_context",
        "normalization_guidance",
        "system_boundary_guidance",
        "allocation_guidance",
        "mapping_guidance",
        "cutoff_guidance",
        "stop_conditions",
    ]:
        if isinstance(llm_plan.get(key), dict):
            merged[key] = llm_plan[key]
    if isinstance(llm_plan.get("row_stage_assignments"), list):
        merged["row_stage_assignments"] = llm_plan["row_stage_assignments"]

    config = llm_result.get("config") or {}

    merged["schema_version"] = llm_plan.get("schema_version") or "lci_semantic_plan_v2"
    merged["planner_backend"] = "llm_guided_semantic_planner_with_shared_openai_compatible_client"
    merged["llm_requested"] = True
    merged["llm_used"] = True
    merged["llm_failure_reason"] = None

    merged["metadata"] = merged.get("metadata") if isinstance(merged.get("metadata"), dict) else {}
    merged["metadata"].update(
        {
            "llm_requested": True,
            "llm_used": True,
            "llm_provider": config.get("provider"),
            "llm_model": config.get("model"),
            "llm_base_url": config.get("base_url"),
            "llm_elapsed_seconds": llm_result.get("elapsed_seconds"),
            "llm_failure_reason": None,
            "llm_client": "src.llm.openai_compatible_client",
        }
    )

    for key in [
        "product_context",
        "inventory_context",
        "normalization_guidance",
        "system_boundary_guidance",
        "allocation_guidance",
        "mapping_guidance",
        "cutoff_guidance",
        "stop_conditions",
        "metadata",
    ]:
        if key not in merged or not isinstance(merged[key], dict):
            merged[key] = heuristic.get(key, {})
    if not isinstance(merged.get("row_stage_assignments"), list):
        merged["row_stage_assignments"] = heuristic.get("row_stage_assignments", [])

    heuristic_meta = heuristic.get("metadata") if isinstance(heuristic.get("metadata"), dict) else {}
    user_fu = bool(heuristic_meta.get("user_functional_unit_provided"))
    pc = merged.get("product_context") if isinstance(merged.get("product_context"), dict) else {}
    ng = merged.get("normalization_guidance") if isinstance(merged.get("normalization_guidance"), dict) else {}
    heuristic_pc = heuristic.get("product_context") if isinstance(heuristic.get("product_context"), dict) else {}
    resolved_fu = _norm_text(pc.get("functional_unit") or ng.get("target_functional_unit") or heuristic_pc.get("functional_unit"))
    if resolved_fu:
        pc["functional_unit"] = resolved_fu
        ng["target_functional_unit"] = resolved_fu
        ng["target_node_hint"] = resolved_fu
    pc.setdefault("functional_unit_source", "user_specified" if user_fu else "llm_recommended")
    if not user_fu and pc.get("functional_unit_source") == "heuristic_recommended":
        pc["functional_unit_source"] = "llm_recommended"
    pc.setdefault("alternative_functional_units", heuristic_pc.get("alternative_functional_units", []))
    pc.setdefault("required_conversion_relations", ng.get("required_conversion_relations") or heuristic_pc.get("required_conversion_relations", []))
    pc.setdefault("functional_unit_confidence", heuristic_pc.get("functional_unit_confidence"))
    pc.setdefault("functional_unit_recommendation_reason", heuristic_pc.get("functional_unit_recommendation_reason"))
    heuristic_family = _norm_text(heuristic_pc.get("product_family"))
    llm_family = _norm_text(pc.get("product_family"))
    guarded_families = {
        "material",
        "chemical",
        "fuel_or_energy_carrier",
        "energy_supply",
        "agricultural_product",
        "transport_service",
    }
    if heuristic_family in guarded_families and llm_family and llm_family != heuristic_family:
        pc["product_family"] = heuristic_family
        pc["product_family_source"] = "heuristic_product_identity_guard"
        mapping_guidance = merged.get("mapping_guidance") if isinstance(merged.get("mapping_guidance"), dict) else {}
        mapping_guidance["preferred_domain_profile"] = _recommended_domain_profile(heuristic_family)
        mapping_guidance.setdefault("notes", [])
        if isinstance(mapping_guidance["notes"], list):
            mapping_guidance["notes"].append(
                "Product family was guarded from LLM override because product name/functional unit/output identity were more specific than inventory input terms."
            )
        merged["mapping_guidance"] = mapping_guidance
    merged["product_context"] = pc
    merged["normalization_guidance"] = ng
    merged["metadata"]["user_functional_unit_provided"] = user_fu
    merged["metadata"]["functional_unit_source"] = pc.get("functional_unit_source")

    return merged


def build_semantic_plan(
    records: list[dict[str, Any]],
    product_name: str | None = None,
    functional_unit: str | None = None,
    system_boundary: str | None = None,
    input_kind: str = "csv",
    use_llm: bool = False,
    **_: Any,
) -> dict[str, Any]:
    heuristic = _heuristic_semantic_plan(
        records=records,
        product_name=product_name,
        functional_unit=functional_unit,
        system_boundary=system_boundary,
        input_kind=input_kind,
    )

    heuristic["llm_requested"] = bool(use_llm)
    heuristic["metadata"]["llm_requested"] = bool(use_llm)
    heuristic["metadata"]["llm_client"] = "src.llm.openai_compatible_client"

    if not use_llm:
        heuristic["metadata"]["llm_failure_reason"] = "LLM not requested."
        return heuristic

    config = detect_openai_compatible_config()
    heuristic["metadata"]["llm_config_detected"] = redact_config(config)

    if not config.usable:
        reason = f"LLM config incomplete: missing {config.missing}"
        heuristic["planner_backend"] = "heuristic_semantic_planner_llm_config_missing"
        heuristic["llm_failure_reason"] = reason
        heuristic["metadata"]["llm_failure_reason"] = reason
        heuristic["metadata"]["llm_used"] = False
        return heuristic

    messages = _build_llm_prompt(heuristic_plan=heuristic, records=records)

    result = call_openai_compatible_chat(
        messages=messages,
        config=config,
        response_format_json=False,
    )

    if not result.get("ok"):
        reason = result.get("error") or "Unknown LLM call failure."
        heuristic["planner_backend"] = "heuristic_semantic_planner_llm_call_failed"
        heuristic["llm_failure_reason"] = reason
        heuristic["metadata"]["llm_failure_reason"] = reason
        heuristic["metadata"]["llm_used"] = False
        heuristic["metadata"]["llm_config_detected"] = result.get("config")
        return heuristic

    llm_json = result.get("json")
    if not isinstance(llm_json, dict):
        reason = "LLM response did not contain a valid JSON object."
        heuristic["planner_backend"] = "heuristic_semantic_planner_llm_json_parse_failed"
        heuristic["llm_failure_reason"] = reason
        heuristic["metadata"]["llm_failure_reason"] = reason
        heuristic["metadata"]["llm_used"] = False
        heuristic["metadata"]["llm_config_detected"] = result.get("config")
        heuristic["metadata"]["llm_raw_content_preview"] = (result.get("content") or "")[:1000]
        return heuristic

    return _merge_llm_plan(heuristic, llm_json, result)


# Compatibility aliases for different interpret_raw_lci.py versions.
def build_lci_semantic_plan(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return build_semantic_plan(*args, **kwargs)


def create_semantic_plan(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return build_semantic_plan(*args, **kwargs)


def plan_lci_semantics(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return build_semantic_plan(*args, **kwargs)


class LCISemanticPlanner:
    def __init__(
        self,
        *,
        use_llm: bool = False,
        product_name: str | None = None,
        functional_unit: str | None = None,
        system_boundary: str | None = None,
        input_kind: str = "csv",
    ) -> None:
        self.use_llm = use_llm
        self.product_name = product_name
        self.functional_unit = functional_unit
        self.system_boundary = system_boundary
        self.input_kind = input_kind

    def plan(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        return build_semantic_plan(
            records=records,
            product_name=self.product_name,
            functional_unit=self.functional_unit,
            system_boundary=self.system_boundary,
            input_kind=self.input_kind,
            use_llm=self.use_llm,
        )

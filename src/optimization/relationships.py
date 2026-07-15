from __future__ import annotations

from pathlib import Path
from typing import Any

from .io import verbose_report_outputs_enabled, write_csv, write_json


def build_strategy_relationships(
    *,
    scenario_doc: dict[str, Any],
    compliance_doc: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    compliance_by_sid = {
        r.get("scenario_id"): r for r in compliance_doc.get("rows") or [] if isinstance(r, dict)
    }
    scenarios = [s for s in scenario_doc.get("scenarios") or [] if isinstance(s, dict)]
    rows = []
    for scenario in scenarios:
        sid = scenario.get("scenario_id")
        relationship = _relationship_type(scenario, compliance_by_sid.get(sid, {}))
        rows.append({
            "scenario_id": sid,
            "name": scenario.get("name"),
            "scenario_family_id": _family_id(scenario),
            "pathway_id": _pathway_id(scenario, relationship),
            "route_cluster_id": _route_cluster_id(scenario),
            "relationship_type": relationship,
            "target_scope": scenario.get("target_scope") or compliance_by_sid.get(sid, {}).get("target_scope"),
            "target_product": scenario.get("target_product") or compliance_by_sid.get(sid, {}).get("target_product"),
            "target_material": scenario.get("target_material") or compliance_by_sid.get(sid, {}).get("target_material"),
            "opportunity_family_id": scenario.get("opportunity_family_id") or compliance_by_sid.get(sid, {}).get("opportunity_family_id"),
            "affected_record_ids": scenario.get("affected_record_ids") or [],
            "headline_eligibility": compliance_by_sid.get(sid, {}).get("headline_eligibility"),
            "rationale": _relationship_rationale(scenario, relationship),
        })
    edges = _pairwise_edges(rows)
    doc = {
        "schema_version": "baseline_driven_strategy_relationships_v1",
        "case_id": scenario_doc.get("case_id"),
        "rows": rows,
        "edges": edges,
    }
    report_dir = output_dir / "07_report"
    write_json(output_dir / "06_relationships" / "strategy_relationships.json", doc)
    if verbose_report_outputs_enabled():
        write_json(report_dir / "strategy_relationships.json", doc)
        write_csv(report_dir / "strategy_relationships.csv", rows)
        write_csv(report_dir / "strategy_relationship_edges.csv", edges)
    return doc


def _relationship_type(scenario: dict[str, Any], compliance: dict[str, Any]) -> str:
    target_scope = str(scenario.get("target_scope") or compliance.get("target_scope") or "")
    text = _scenario_text(scenario)
    mode = scenario.get("calculation_mode")
    hinted = str(compliance.get("relationship_hint") or "").strip()

    # Hard LCA/pathway rules take precedence over planner or compliance hints.
    # These interventions change the material composition or production route
    # represented by a baseline foreground exchange, so they must be treated as
    # competing pathway branches instead of additive row-level measures.
    if target_scope == "product_composition":
        return "mutually_exclusive"
    if target_scope == "production_route" and mode in {"database_replacement", "ratio_replacement"}:
        return "mutually_exclusive"
    if target_scope == "production_route" and mode == "external_factor":
        return "sequential"
    if mode == "database_replacement" and (hinted == "sensitivity" or _is_geography_sensitivity_text(text)):
        return "sensitivity"
    if _is_material_route_relationship_scenario(scenario, target_scope, text):
        return "mutually_exclusive"

    if _is_foreground_intensity_scaling_scenario(scenario, target_scope, text):
        return "sequential"
    if mode == "external_factor" and _is_emission_capture_or_abatement(text):
        return "sequential"
    if hinted:
        return hinted
    if mode == "amount_scaling":
        return "nested"
    if mode == "external_factor":
        return "nested"
    if mode in {"fuel_switch", "transport_switch"}:
        return "sequential" if "hydrogen" in text else "additive"
    return "additive"


def _family_id(scenario: dict[str, Any]) -> str:
    opportunity = str(scenario.get("opportunity_family_id") or "").strip()
    if opportunity:
        return opportunity
    explicit = str(scenario.get("scenario_family_id") or "").strip()
    if explicit:
        return explicit
    text = _scenario_text(scenario)
    mode = str(scenario.get("calculation_mode") or "")
    if "electricity" in text:
        return "energy_electricity"
    if _is_material_route_scenario(scenario):
        return "material_route_system"
    if any(x in text for x in ["ethylene", "hdpe", "pet", "pulp", "aluminium", "aluminum", "sodium hydroxide"]):
        return "material_or_route"
    if any(x in text for x in ["fuel", "natural gas", "hydrogen", "biomethane", "coal"]):
        return "fuel_heat"
    if "transport" in text or "freight" in text:
        return "transport"
    if mode in {"amount_scaling", "external_factor"}:
        return "process_efficiency"
    return "process_efficiency"


def _route_cluster_id(scenario: dict[str, Any]) -> str:
    explicit = str(
        scenario.get("route_cluster_id")
        or scenario.get("material_route_cluster_id")
        or ""
    ).strip()
    if explicit:
        return explicit
    target_scope = str(scenario.get("target_scope") or "")
    if target_scope in {"product_composition", "production_route"}:
        product = str(scenario.get("target_material") or scenario.get("target_product") or scenario.get("opportunity_family_id") or "").strip()
        return f"{target_scope}:{_slug(product)}" if product else target_scope
    if _is_material_route_scenario(scenario):
        product = str(scenario.get("target_material") or scenario.get("target_product") or "").strip()
        if product:
            return f"material_route:{_slug(product)}"
        return "material_route_system"
    return ""


def _is_material_route_scenario(scenario: dict[str, Any]) -> bool:
    mode = str(scenario.get("calculation_mode") or "")
    text = _scenario_text(scenario)
    if mode not in {"ratio_replacement", "database_replacement"}:
        return False
    if any(term in text for term in ["electricity", "grid", "renewable power", "low-carbon power"]):
        return False
    if any(term in text for term in ["natural gas", "biomethane", "biogas", "fuel switch", "boiler fuel"]):
        return False
    material_terms = [
        "material",
        "feedstock",
        "route",
        "recycled",
        "recycling",
        "bio-based",
        "bio based",
        "chemical recycling",
        "secondary",
        "scrap",
        "pta",
        "ethylene glycol",
        "ethylene",
        "hdpe",
        "pet",
        "pulp",
        "aluminium",
        "aluminum",
        "sodium hydroxide",
        "naoh",
    ]
    return any(term in text for term in material_terms)


def _is_material_route_relationship_scenario(scenario: dict[str, Any], target_scope: str, text: str) -> bool:
    if target_scope in {"transport_service", "energy_system"}:
        return False
    intervention = str(scenario.get("intervention_level") or "").lower()
    mode = str(scenario.get("calculation_mode") or "")
    if target_scope == "foreground_exchange" and mode in {"amount_scaling", "external_factor"}:
        return False
    if intervention == "transport" or mode == "transport_switch":
        return False
    if intervention == "energy" or mode == "fuel_switch":
        return False
    if _is_material_route_scenario(scenario):
        return True
    material_route_terms = [
        "material route",
        "production route",
        "feedstock route",
        "recycled",
        "recycling",
        "bio-based",
        "bio based",
        "scrap",
        "secondary",
        "chemical recycling",
        "oxidative coupling",
    ]
    return any(term in text for term in material_route_terms)


def _is_foreground_intensity_scaling_scenario(scenario: dict[str, Any], target_scope: str, text: str) -> bool:
    mode = str(scenario.get("calculation_mode") or "")
    if target_scope != "foreground_exchange" or mode not in {"amount_scaling", "external_factor"}:
        return False
    intensity_terms = [
        "yield",
        "efficiency",
        "input intensity",
        "amount reduction",
        "amount scaling",
        "process losses",
        "loss reduction",
        "dosage",
        "heat integration",
        "energy demand",
        "fuel demand",
    ]
    return any(term in text for term in intensity_terms)


def _pathway_id(scenario: dict[str, Any], relationship: str) -> str:
    explicit = str(scenario.get("pathway_id") or "").strip()
    if explicit:
        return explicit
    family = _family_id(scenario)
    if relationship == "mutually_exclusive":
        return f"{family}:{scenario.get('scenario_id')}"
    return family


def _pairwise_edges(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    edges = []
    for i, left in enumerate(rows):
        left_records = set(left.get("affected_record_ids") or [])
        for right in rows[i + 1:]:
            right_records = set(right.get("affected_record_ids") or [])
            overlap = sorted(left_records & right_records)
            if not overlap:
                continue
            relation = "overlap"
            if left.get("target_scope") == "product_composition" or right.get("target_scope") == "product_composition":
                relation = "mutually_exclusive"
            elif left.get("target_scope") == "production_route" and right.get("target_scope") == "production_route":
                relation = "sequential"
            elif left.get("relationship_type") == "mutually_exclusive" or right.get("relationship_type") == "mutually_exclusive":
                relation = "mutually_exclusive"
            elif left.get("relationship_type") == "nested" or right.get("relationship_type") == "nested":
                relation = "nested"
            elif left.get("relationship_type") == "sequential" or right.get("relationship_type") == "sequential":
                relation = "sequential"
            edges.append({
                "left_scenario_id": left.get("scenario_id"),
                "right_scenario_id": right.get("scenario_id"),
                "relationship_type": relation,
                "overlap_record_ids": overlap,
            })
    return edges


def _relationship_rationale(scenario: dict[str, Any], relationship: str) -> str:
    if relationship == "mutually_exclusive":
        return "Scenario represents an alternative material or production pathway and should be treated as a branch."
    if relationship == "nested":
        return "Scenario changes intensity or parameter level and should not be double-counted with stronger variants."
    if relationship == "sequential":
        return "Scenario can interact with upstream pathway changes and should be applied in pathway order."
    if relationship == "sensitivity":
        return "Scenario is treated as sensitivity/review rather than a headline optimization."
    return "Scenario can be combined with non-overlapping or compatible interventions."


def _scenario_text(scenario: dict[str, Any]) -> str:
    return " ".join(
        str(scenario.get(k) or "").lower()
        for k in ["scenario_id", "name", "description", "mechanism", "technical_feasibility_rationale"]
    )


def _is_geography_sensitivity_text(text: str) -> bool:
    if "geograph" not in text and "regional" not in text:
        return False
    if any(term in text for term in ["non-geography", "non geography", "not geography", "not a geography"]):
        return False
    return any(
        term in text
        for term in [
            "same product",
            "different region",
            "regional provider",
            "provider geography",
            "geography-only",
            "geography only",
        ]
    )


def _is_emission_capture_or_abatement(text: str) -> bool:
    return any(
        term in text
        for term in [
            "capture",
            "ccs",
            "carbon capture",
            "co2 capture",
            "direct emission",
            "emission abatement",
            "abatement",
            "flue gas",
            "methane leak",
            "leak reduction",
        ]
    )


def _slug(text: Any) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_") or "system"

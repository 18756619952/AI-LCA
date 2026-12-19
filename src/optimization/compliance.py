from __future__ import annotations

from pathlib import Path
from typing import Any

from .io import verbose_report_outputs_enabled, write_csv, write_json


def build_methodology_compliance(
    *,
    case_model: dict[str, Any],
    scenario_doc: dict[str, Any],
    contracts_doc: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    contracts_by_sid = {
        c.get("scenario_id"): c for c in contracts_doc.get("contracts") or [] if isinstance(c, dict)
    }
    rows = []
    for scenario in scenario_doc.get("scenarios") or []:
        if not isinstance(scenario, dict):
            continue
        contract = contracts_by_sid.get(scenario.get("scenario_id"), {})
        row = _audit_scenario(case_model, scenario, contract)
        rows.append(row)
    doc = {
        "schema_version": "baseline_driven_methodology_compliance_v1",
        "case_id": case_model.get("case_id"),
        "rows": rows,
    }
    report_dir = output_dir / "07_report"
    write_json(output_dir / "04_methodology" / "methodology_compliance.json", doc)
    if verbose_report_outputs_enabled():
        write_json(report_dir / "methodology_compliance.json", doc)
        write_csv(report_dir / "methodology_compliance.csv", rows)
    return doc


def _audit_scenario(case_model: dict[str, Any], scenario: dict[str, Any], contract: dict[str, Any]) -> dict[str, Any]:
    mode = str(scenario.get("calculation_mode") or "")
    target_scope = str(scenario.get("target_scope") or contract.get("target_scope") or "foreground_exchange")
    text = _blob(
        scenario.get("scenario_id"),
        scenario.get("name"),
        scenario.get("description"),
        scenario.get("mechanism"),
        scenario.get("target_scope"),
        scenario.get("target_product"),
        scenario.get("target_material"),
        scenario.get("technical_feasibility_rationale"),
        scenario.get("parameter_basis"),
        scenario.get("evidence_gaps"),
        scenario.get("source_requirements"),
    )
    assumptions = [a for a in scenario.get("assumptions") or [] if isinstance(a, dict)]
    claims = scenario.get("methodology_claims") if isinstance(scenario.get("methodology_claims"), dict) else {}
    missing_parameter = contract.get("not_computable_reason") == "not_computable_missing_parameter"
    pure_geo = "geography" in str(contract.get("not_computable_reason") or "")
    evidence_level = str(scenario.get("evidence_level") or contract.get("evidence_level") or "")
    boundary_risk = str(scenario.get("boundary_risk") or contract.get("boundary_risk") or "")
    generated_by = str(scenario.get("generated_by") or "")
    parameter_source_claim = str(contract.get("parameter_source_claim") or "").strip()
    parameter_source_type = str(contract.get("parameter_source_type") or "").strip()
    has_parameter_source = bool(parameter_source_claim and parameter_source_type not in {"", "missing"})
    has_functional_equivalence_claim = bool(str(scenario.get("functional_equivalence_claim") or "").strip())
    has_methodology_claims = bool(claims)

    fu = "pass"
    boundary = "pass"
    allocation = "not_applicable"
    equivalence = "exact"
    boundary_change = "none"
    relationship_hint = "additive"
    headline = "central_interval"
    reasons: list[str] = []

    if mode == 'coupled_energy_balance':
        equivalence = 'qualified'
        boundary = 'qualified'
        headline = 'exploratory_only'
        reasons.append('Coupled gas-down/electricity-up heat balance retains the functional unit; stage allocation, useful heat, COP and supply temperature require explicit applicability review. No scientific approval is created by execution.')

    if pure_geo:
        headline = "exploratory_only"
        relationship_hint = "sensitivity"
        equivalence = "weak"
        reasons.append("Pure geography/provider change is treated as sensitivity, not optimization.")

    if mode in {"amount_scaling", "external_factor"}:
        equivalence = "qualified"
        headline = "central_interval" if not missing_parameter else "exploratory_only"
        reasons.append("Foreground amount or external factor changes require parameter and functional-unit review.")

    if mode in {"ratio_replacement", "fuel_switch", "transport_switch"}:
        equivalence = "qualified"
        headline = "central_interval" if not missing_parameter else "exploratory_only"
        reasons.append("Parameterized substitution requires source-claimed parameter support.")

    if target_scope in {"product_composition", "production_route"}:
        boundary = "qualified"
        equivalence = "qualified"
        relationship_hint = "mutually_exclusive"
        if headline == "conservative_bound":
            headline = "central_interval"
        reasons.append("Product- or route-level scenarios are evaluated as pathway branches rather than row-level provider swaps.")

    if mode == "database_replacement" and evidence_level == "database_exact" and boundary_risk == "low":
        headline = "conservative_bound"
        parameter_source_type = str(contract.get("parameter_source_type") or "").lower()
        if contract.get("human_review_required") or "assumption_only" in parameter_source_type:
            headline = "central_interval"
            reasons.append(
                "Exact database replacement is not conservative when the replacement parameter/source claim is assumption-only or requires human review."
            )
        dominant_energy_gate = _dominant_low_carbon_electricity_gate(case_model, scenario, contract, text)
        if dominant_energy_gate["dominant"]:
            headline = "central_interval"
            boundary_change = "energy_supply_transformation"
            reasons.append(dominant_energy_gate["reason"])

    if evidence_level == "assumption_only":
        headline = "ambitious_interval" if not missing_parameter else "exploratory_only"
        reasons.append("Assumption-only evidence is limited to the ambitious bound when parameters are explicit and methodology does not fail.")

    if mode in {"amount_scaling", "ratio_replacement", "fuel_switch", "transport_switch", "external_factor"}:
        if not has_parameter_source:
            headline = "exploratory_only"
            reasons.append("Parameterized scenarios need explicit parameter source claims before headline use.")
        if evidence_level == "database_proxy":
            headline = "ambitious_interval" if headline != "exploratory_only" else headline
            reasons.append("Database proxy parameterization is limited to the ambitious bound unless supported by literature or a named source claim.")
        if evidence_level == "assumption_only":
            headline = "ambitious_interval" if headline != "exploratory_only" else headline
        if mode == "external_factor" and headline == "conservative_bound":
            headline = "central_interval"
        if mode == "external_factor":
            reasons.append(
                "External factors require source-backed parameters and functional-unit review before headline use."
            )

    if mode == "amount_scaling":
        amount_gate = _amount_scaling_headline_gate(
            text=text,
            target_scope=target_scope,
            evidence_level=evidence_level,
            boundary_risk=boundary_risk,
            missing_parameter=missing_parameter,
            has_parameter_source=has_parameter_source,
            has_functional_equivalence_claim=has_functional_equivalence_claim,
            has_methodology_claims=has_methodology_claims,
        )
        fu = _most_conservative_status(fu, amount_gate["functional_unit_consistency"])
        boundary = _most_conservative_status(boundary, amount_gate["system_boundary_consistency"])
        equivalence = _most_conservative_status(equivalence, amount_gate["functional_equivalence"])
        headline = _more_restrictive_headline(headline, amount_gate["headline_eligibility"])
        reasons.extend(amount_gate["reasons"])

    if mode == "database_replacement" and evidence_level != "database_exact":
        if generated_by == "llm_scenario_planner":
            headline = "ambitious_interval" if headline != "exploratory_only" else headline
            reasons.append("LLM-proposed provider replacement without exact database evidence is treated as ambitious/sensitivity, not central.")

    recycled_content = _is_recycled_content_scenario(mode, text)
    allocation_text = _blob(text, scenario.get("allocation_assumption"))
    if recycled_content:
        boundary = "qualified"
        allocation = "qualified" if _has_any(allocation_text, ["cut-off", "cutoff", "substitution", "avoided burden", "allocation", "credit"]) else "fail"
        boundary_change = "foreground_and_recycling_boundary"
        equivalence = "qualified"
        relationship_hint = "mutually_exclusive"
        # Derive failure eligibility only after all methodology fields are final.
        # Otherwise a later legitimate field resolution leaves a stale exclusion.
        headline = _recycled_headline(evidence_level, allocation="qualified", missing_parameter=False)
        if _strong_recycled_or_transformational_claim(scenario, assumptions, text):
            headline = "ambitious_interval" if headline != "exploratory_only" else headline
            reasons.append("Full or near-full recycled/secondary substitution is treated as an ambitious branch unless externally verified and case-specific.")
        reasons.append("Recycled-content scenarios must declare allocation/cut-off/substitution boundary logic.")

    if target_scope == "product_composition" and mode == "ratio_replacement":
        if not scenario.get("functional_equivalence_claim"):
            equivalence = "weak"
            reasons.append("Product-composition replacement needs an explicit functional-equivalence or quality-constraint claim.")
        if not scenario.get("allocation_assumption") and allocation == "not_applicable":
            allocation = "qualified"
            reasons.append("Product-composition replacement should document allocation/cut-off/substitution treatment.")

    if any(x in text for x in ["bio-based", "bio based", "bioethylene", "bio-ethylene", "sugarcane", "ethanol"]):
        boundary = "qualified"
        equivalence = "qualified"
        relationship_hint = "mutually_exclusive"
        if headline == "conservative_bound":
            headline = "central_interval"
        reasons.append("Bio-based route changes feedstock pathway and needs boundary and land-use review.")

    if any(x in text for x in ["hydrogen", "biomethane", "biogas", "fuel", "heat carrier"]):
        equivalence = "qualified"
        relationship_hint = "sequential" if "hydrogen" in text else relationship_hint
        if mode == "fuel_switch" and not _has_any(text, ["energy", "lhv", "lower heating", "heat value", "mj", "g j", "g/j"]):
            fu = "qualified"
            reasons.append("Fuel switch should state energy equivalence or heating-value basis.")

    if any(x in text for x in ["transport", "freight", "lorry", "rail", "ship", "tkm", "tonne"]):
        relationship_hint = "additive"
        if mode == "transport_switch" and not _has_any(text, ["tkm", "tonne-kilomet", "distance", "mode split", "share"]):
            fu = "qualified"
            reasons.append("Transport switch should state tkm, distance, or mode-split basis.")

    if boundary_risk == "high":
        headline = "ambitious_interval" if headline != "exploratory_only" else headline
        reasons.append("High boundary risk excludes the scenario from conservative results.")

    if missing_parameter:
        headline = "exploratory_only"
        reasons.append("Required parameter is missing; scenario is not computable.")

    if contract.get("computability_status") == "not_computable" and not missing_parameter:
        headline = "exploratory_only"
        reasons.append(contract.get("not_computable_reason") or "Contract is not computable.")

    parameter_sources = _parameter_sources(assumptions)
    fu = _claim_override(claims, "functional_unit_consistency", fu)
    boundary = _claim_override(claims, "system_boundary_consistency", boundary)
    allocation = _claim_override(claims, "allocation_consistency", allocation)
    equivalence = _claim_override(claims, "functional_equivalence", equivalence)
    if scenario.get("expected_boundary_change"):
        boundary_change = str(scenario.get("expected_boundary_change"))
    if scenario.get("functional_equivalence_claim") and equivalence == "weak":
        equivalence = "qualified"
    if recycled_content and allocation != "fail" and not _has_any(allocation_text, ["cut-off", "cutoff", "substitution", "avoided burden", "allocation", "credit"]):
        allocation = "fail"
        reasons.append("A recycling allocation claim requires a declared allocation treatment.")
    if recycled_content and allocation == "not_applicable":
        # A planner claim cannot erase recycling allocation requirements.
        allocation = "qualified" if _has_any(allocation_text, ["cut-off", "cutoff", "substitution", "avoided burden", "allocation", "credit"]) else "fail"
        reasons.append("Recycling allocation is applicable; the declared treatment is reviewed instead of accepting a not_applicable claim.")
    if headline == "conservative_bound" and not _conservative_methodology_pass(
        fu=fu,
        boundary=boundary,
        allocation=allocation,
        equivalence=equivalence,
    ):
        headline = "central_interval"
        reasons.append("Conservative eligibility requires strict pass/exact methodology consistency; qualified route or boundary changes are reported in the central interval.")
    if fu == "fail" or boundary == "fail" or allocation == "fail" or equivalence == "fail":
        headline = "exploratory_only"
        reasons.append("Methodology compliance failed for at least one required LCA condition.")
    return {
        "scenario_id": scenario.get("scenario_id"),
        "name": scenario.get("name"),
        "calculation_mode": mode,
        "target_scope": target_scope,
        "target_product": scenario.get("target_product") or contract.get("target_product") or "",
        "target_material": scenario.get("target_material") or contract.get("target_material") or "",
        "opportunity_family_id": scenario.get("opportunity_family_id") or contract.get("opportunity_family_id") or "",
        "functional_unit_consistency": fu,
        "system_boundary_consistency": boundary,
        "allocation_consistency": allocation,
        "functional_equivalence": equivalence,
        "boundary_change_type": boundary_change,
        "relationship_hint": relationship_hint,
        "headline_eligibility": headline,
        "parameter_source_type": contract.get("parameter_source_type") or parameter_sources.get("type"),
        "parameter_source_claim": contract.get("parameter_source_claim") or parameter_sources.get("claim"),
        "parameter_verification_status": contract.get("parameter_verification_status") or "not_performed",
        "human_review_required": bool(contract.get("human_review_required") or headline != "conservative_bound"),
        "uncertainty_note": contract.get("uncertainty_note") or "",
        "allocation_assumption": scenario.get("allocation_assumption") or "",
        "functional_equivalence_claim": scenario.get("functional_equivalence_claim") or "",
        "review_notes": " ".join(reasons),
        "methodology_state_version": "final_fields_before_failure_eligibility_v2",
    }


def _parameter_sources(assumptions: list[dict[str, Any]]) -> dict[str, str]:
    source_types = []
    source_claims = []
    for assumption in assumptions:
        if assumption.get("source_basis") or assumption.get("source_type"):
            source_types.append(str(assumption.get("source_basis") or assumption.get("source_type")))
        claim = assumption.get("source_claim") or assumption.get("citation_or_url") or assumption.get("source")
        if claim:
            source_claims.append(str(claim))
    return {"type": "; ".join(source_types), "claim": "; ".join(source_claims)}


def _conservative_methodology_pass(
    *,
    fu: str,
    boundary: str,
    allocation: str,
    equivalence: str,
) -> bool:
    return (
        fu == "pass"
        and boundary == "pass"
        and allocation in {"pass", "not_applicable"}
        and equivalence in {"pass", "exact"}
    )


def _amount_scaling_headline_gate(
    *,
    text: str,
    target_scope: str,
    evidence_level: str,
    boundary_risk: str,
    missing_parameter: bool,
    has_parameter_source: bool,
    has_functional_equivalence_claim: bool,
    has_methodology_claims: bool,
) -> dict[str, Any]:
    reasons: list[str] = []
    if missing_parameter or not has_parameter_source:
        return {
            "headline_eligibility": "exploratory_only",
            "functional_unit_consistency": "qualified",
            "system_boundary_consistency": "qualified",
            "functional_equivalence": "qualified",
            "reasons": ["Amount-scaling scenarios without a complete source-claimed parameter package are exploratory only."],
        }

    high_fu_risk = _is_functional_unit_sensitive_amount_scaling(text, target_scope)
    has_strong_methodology = has_functional_equivalence_claim and has_methodology_claims
    has_foreground_intensity_basis = _has_any(text, [
        "foreground",
        "specific energy consumption",
        "specific consumption",
        "input intensity",
        "input amount",
        "input amounts",
        "dosage",
        "per functional unit",
        "per fu",
        "per tonne of product",
        "per ton of product",
        "per unit",
    ])

    headline = "central_interval"
    fu = "qualified"
    boundary = "qualified"
    equivalence = "qualified"

    if evidence_level == "assumption_only" or boundary_risk == "high":
        headline = "ambitious_interval"

    if high_fu_risk:
        headline = "ambitious_interval" if has_strong_methodology else "exploratory_only"
        fu = "qualified" if has_functional_equivalence_claim else "fail"
        boundary = "qualified"
        equivalence = "qualified" if has_functional_equivalence_claim else "weak"
        reasons.append(
            "Amount-scaling affects lightweighting, transport distance, sourcing, yield, or product quality; headline use requires explicit functional equivalence and boundary claims."
        )
    elif not has_foreground_intensity_basis:
        headline = _more_restrictive_headline(headline, "ambitious_interval")
        reasons.append(
            "Amount-scaling is computable, but lacks a strong foreground input-intensity basis; it is limited to the ambitious bound."
        )

    if evidence_level == "literature_parameter" and boundary_risk == "low" and has_strong_methodology and not high_fu_risk:
        headline = _more_permissive_headline(headline, "central_interval")

    return {
        "headline_eligibility": headline,
        "functional_unit_consistency": fu,
        "system_boundary_consistency": boundary,
        "functional_equivalence": equivalence,
        "reasons": reasons,
    }


def _is_functional_unit_sensitive_amount_scaling(text: str, target_scope: str) -> bool:
    if target_scope == "transport_service":
        return True
    return _has_any(text, [
        "lightweight",
        "light-weight",
        "basis weight",
        "grammage",
        "thickness reduction",
        "material downgauging",
        "down-gauging",
        "downgauge",
        "distance reduction",
        "reduce freight distance",
        "route optimization",
        "route optimisation",
        "regional sourcing",
        "local sourcing",
        "nearby supplier",
        "supplier switch",
        "yield improvement",
        "scrap rate",
        "loss rate",
        "reject rate",
        "quality specification",
        "product quality",
        "performance preserved",
    ])


def _more_restrictive_headline(current: str, proposed: str) -> str:
    order = {
        "conservative_bound": 0,
        "central_interval": 1,
        "ambitious_interval": 2,
        "exploratory_only": 3,
    }
    return current if order.get(current, 3) >= order.get(proposed, 3) else proposed


def _more_permissive_headline(current: str, proposed: str) -> str:
    order = {
        "conservative_bound": 0,
        "central_interval": 1,
        "ambitious_interval": 2,
        "exploratory_only": 3,
    }
    return current if order.get(current, 3) <= order.get(proposed, 3) else proposed


def _most_conservative_status(current: str, proposed: str) -> str:
    order = {
        "exact": 0,
        "pass": 0,
        "not_applicable": 0,
        "qualified": 1,
        "weak": 2,
        "fail": 3,
    }
    return current if order.get(current, 1) >= order.get(proposed, 1) else proposed


def _blob(*values: Any) -> str:
    return " ".join(str(v or "").lower() for v in values)


def _has_any(text: str, needles: list[str]) -> bool:
    return any(needle in text for needle in needles)


def _dominant_low_carbon_electricity_gate(
    case_model: dict[str, Any],
    scenario: dict[str, Any],
    contract: dict[str, Any],
    text: str,
) -> dict[str, Any]:
    if str(contract.get("calculation_mode") or scenario.get("calculation_mode") or "") != "database_replacement":
        return {"dominant": False, "reason": ""}
    if not _has_any(text, ["electricity", "grid", "power"]):
        return {"dominant": False, "reason": ""}
    if not _has_any(text, ["low-carbon", "low carbon", "renewable", "green electricity", "wind", "solar", "hydro"]):
        return {"dominant": False, "reason": ""}
    replacement_ratio = _contract_replacement_ratio(contract)
    if replacement_ratio < 0.95:
        return {"dominant": False, "reason": ""}
    share = _affected_impact_share(case_model, contract)
    threshold = _dominant_electricity_conservative_threshold()
    if share < threshold:
        return {"dominant": False, "reason": ""}
    return {
        "dominant": True,
        "reason": (
            "Full low-carbon electricity procurement affects a dominant share of the baseline impact "
            f"({share:.1%}); it is reported as a central energy-supply transformation rather than a conservative bound."
        ),
    }


def _contract_replacement_ratio(contract: dict[str, Any]) -> float:
    params = contract.get("parameters") if isinstance(contract.get("parameters"), dict) else {}
    ratios = params.get("replacement_ratios") or []
    try:
        if ratios:
            value = float(ratios[0])
        else:
            value = float(params.get("replacement_ratio") if params.get("replacement_ratio") is not None else 1.0)
        return value / 100.0 if value > 1 else value
    except Exception:
        return 1.0


def _affected_impact_share(case_model: dict[str, Any], contract: dict[str, Any]) -> float:
    baseline = float(case_model.get("baseline_total_impact") or 0)
    if baseline <= 0:
        return 0.0
    record_ids = {str(x) for x in contract.get("affected_record_ids") or [] if str(x)}
    impact = 0.0
    for record in case_model.get("records") or []:
        if not isinstance(record, dict) or str(record.get("record_id") or "") not in record_ids:
            continue
        try:
            impact += float(record.get("impact") or 0)
        except Exception:
            continue
    return max(0.0, impact / baseline)


def _dominant_electricity_conservative_threshold() -> float:
    import os

    try:
        value = float(os.environ.get("OPTIMIZATION_CONSERVATIVE_ELECTRICITY_SHARE_MAX", "0.8"))
    except Exception:
        value = 0.8
    return min(1.0, max(0.0, value))


def _recycled_headline(evidence_level: str, *, allocation: str, missing_parameter: bool) -> str:
    if allocation == "fail" or missing_parameter:
        return "exploratory_only"
    if evidence_level == "assumption_only":
        return "ambitious_interval"
    return "central_interval"


def _strong_recycled_or_transformational_claim(
    scenario: dict[str, Any],
    assumptions: list[dict[str, Any]],
    text: str,
) -> bool:
    if str(scenario.get("boundary_risk") or "") == "high":
        return True
    if _has_any(text, ["100%", "100 percent", "full replacement", "full substitution", "fully recycled"]):
        return True
    for assumption in assumptions:
        if not isinstance(assumption, dict):
            continue
        name = str(assumption.get("name") or "").lower()
        if name not in {"replacement_ratio", "recycled_content_share"} and not name.endswith("replacement_ratio"):
            continue
        values = assumption.get("values")
        if not isinstance(values, list):
            values = [assumption.get("parameter_value")]
        for value in values:
            try:
                numeric = float(value)
            except Exception:
                continue
            unit = str(assumption.get("unit") or "").lower()
            share = numeric / 100.0 if "percent" in unit or numeric > 1 else numeric
            if share >= 0.95:
                return True
    return False


def _is_recycled_content_scenario(mode: str, text: str) -> bool:
    if mode == "ratio_replacement":
        return _has_any(text, ["recycled", "recycling", "closed-loop", "closed loop", "secondary", "scrap", "circulose"])
    return _has_any(text, [
        "recycled content",
        "increase recycled fibre content",
        "increase recycled fiber content",
        "closed-loop recycling",
        "closed loop recycling",
        "secondary material substitution",
        "scrap substitution",
    ])


def _claim_override(claims: dict[str, Any], key: str, fallback: str) -> str:
    value = str(claims.get(key) or "").strip().lower()
    allowed = {
        "functional_unit_consistency": {"pass", "qualified", "fail"},
        "system_boundary_consistency": {"pass", "qualified", "fail"},
        "allocation_consistency": {"not_applicable", "pass", "qualified", "fail"},
        "functional_equivalence": {"exact", "qualified", "weak", "fail"},
    }.get(key, set())
    return value if value in allowed else fallback

from __future__ import annotations

from pathlib import Path
from typing import Any

from .io import verbose_report_outputs_enabled, write_csv, write_json


def build_evidence_rationale(
    *,
    case_model: dict[str, Any],
    scenario_doc: dict[str, Any],
    contracts_doc: dict[str, Any],
    mapping_doc: dict[str, Any],
    results_doc: dict[str, Any],
    portfolio_doc: dict[str, Any],
    compliance_doc: dict[str, Any] | None = None,
    relationships_doc: dict[str, Any] | None = None,
    interval_doc: dict[str, Any] | None = None,
    output_dir: Path,
) -> dict[str, Any]:
    contracts_by_sid = {c.get("scenario_id"): c for c in contracts_doc.get("contracts") or [] if isinstance(c, dict)}
    mappings_by_cid = {m.get("contract_id"): m for m in mapping_doc.get("mappings") or [] if isinstance(m, dict)}
    results_by_sid = {r.get("scenario_id"): r for r in results_doc.get("results") or [] if isinstance(r, dict)}
    scenarios = [
        s for s in scenario_doc.get("scenarios") or []
        if isinstance(s, dict)
        and not _is_invalid_materialization_shell(
            scenario=s,
            contract=contracts_by_sid.get(s.get("scenario_id"), {}),
            result=results_by_sid.get(s.get("scenario_id"), {}),
        )
    ]
    records_by_id = {r.get("record_id"): r for r in case_model.get("records") or [] if isinstance(r, dict)}
    compliance_by_sid = {
        r.get("scenario_id"): r for r in (compliance_doc or {}).get("rows", []) if isinstance(r, dict)
    }
    relationship_by_sid = {
        r.get("scenario_id"): r for r in (relationships_doc or {}).get("rows", []) if isinstance(r, dict)
    }
    opportunity_reviews_by_family, opportunity_reviews_by_sid = _opportunity_review_indexes(scenario_doc)
    interval_membership = _interval_membership(interval_doc or {})
    portfolio_membership, portfolio_reasons = _portfolio_index(portfolio_doc)

    rows = []
    hotspot_evidence = []
    mechanism_evidence = []
    mapping_evidence = []
    calculation_evidence = []
    parameter_evidence = []
    source_claims = []
    for scenario in scenarios:
        sid = str(scenario.get("scenario_id") or "")
        contract = contracts_by_sid.get(sid, {})
        mapping = mappings_by_cid.get(contract.get("contract_id"), {})
        result = results_by_sid.get(sid, {})
        compliance = compliance_by_sid.get(sid, {})
        relationship = relationship_by_sid.get(sid, {})
        opportunity_review = _linked_opportunity_review(
            scenario=scenario,
            relationship=relationship,
            opportunity_reviews_by_family=opportunity_reviews_by_family,
            opportunity_reviews_by_sid=opportunity_reviews_by_sid,
        )
        affected_records = [
            records_by_id.get(rid, {})
            for rid in scenario.get("affected_record_ids") or []
            if records_by_id.get(rid)
        ]
        packets = _evidence_packets(
            case_model=case_model,
            scenario=scenario,
            contract=contract,
            mapping=mapping,
            result=result,
            affected_records=affected_records,
        )
        evidence_status = _evidence_status(scenario, packets)
        portfolio_ids = portfolio_membership.get(sid, [])
        rationale_bundle = _rationale_bundle(
            case_model=case_model,
            scenario=scenario,
            affected_records=affected_records,
            contract=contract,
            result=result,
            mapping=mapping,
            compliance=compliance,
            intervals=interval_membership.get(sid, []),
            opportunity_review=opportunity_review,
        )
        row = {
            "scenario_id": sid,
            "name": scenario.get("name"),
            "generated_by": scenario.get("generated_by"),
            "materialization_source": scenario.get("generated_by"),
            "affected_record_ids": scenario.get("affected_record_ids") or [],
            "affected_flows": [_record_summary(r) for r in affected_records],
            "opportunity_selection_rationale": rationale_bundle["opportunity_selection_rationale"],
            "opportunity_rationale_source": rationale_bundle["opportunity_rationale_source"],
            "scenario_selection_rationale": rationale_bundle["scenario_selection_rationale"],
            "scenario_rationale_source": rationale_bundle["scenario_rationale_source"],
            "calculation_or_exclusion_rationale": rationale_bundle["calculation_or_exclusion_rationale"],
            "selection_rationale": rationale_bundle["scenario_selection_rationale"],
            "selection_rationale_source": rationale_bundle["scenario_rationale_source"],
            "llm_selection_rationale": rationale_bundle["llm_selection_rationale"],
            "row_binding_rationale": rationale_bundle["row_binding_rationale"],
            "calculation_inclusion_rationale": rationale_bundle["calculation_inclusion_rationale"],
            "downgrade_or_exclusion_rationale": rationale_bundle["downgrade_or_exclusion_rationale"],
            "hotspot_basis": scenario.get("hotspot_basis") or _hotspot_basis(affected_records),
            "technical_mechanism_rationale": (
                scenario.get("technical_feasibility_rationale")
                or _technical_mechanism_rationale(scenario, contract)
            ),
            "calculation_rationale": _calculation_rationale(scenario, contract, result),
            "parameter_basis": scenario.get("parameter_basis") or _parameter_basis(scenario, result),
            "candidate_acceptance_rationale": _candidate_acceptance_rationale(mapping, result),
            "portfolio_inclusion_reason": _portfolio_inclusion_reason(
                scenario=scenario,
                result=result,
                portfolio_ids=portfolio_ids,
                portfolio_reasons=portfolio_reasons,
            ),
            "boundary_and_proxy_risk": _boundary_and_proxy_risk(scenario, mapping, result),
            "evidence_status": evidence_status,
            "evidence_level": scenario.get("evidence_level"),
            "result_layer": scenario.get("result_layer"),
            "boundary_risk": scenario.get("boundary_risk"),
            "calculation_mode": scenario.get("calculation_mode"),
            "system_calculation_mode": contract.get("calculation_mode"),
            "llm_declared_calculation_mode": contract.get("llm_declared_calculation_mode") or scenario.get("calculation_mode"),
            "system_normalization_notes": contract.get("system_normalization_notes") or [],
            "calculation_status": result.get("calculation_status") or "not_computed",
            "impact_reduction_percent": result.get("impact_reduction_percent"),
            "portfolio_membership": portfolio_ids,
            "interval_membership": interval_membership.get(sid, []),
            "headline_eligibility": compliance.get("headline_eligibility"),
            "relationship_type": relationship.get("relationship_type"),
            "evidence_packets": packets,
            "llm_evidence_packets": scenario.get("evidence_packets") or [],
            "evidence_gaps": scenario.get("evidence_gaps") or [],
            "source_requirements": scenario.get("source_requirements") or [],
            "review_flags": _review_flags(scenario, mapping, result, packets, portfolio_ids),
        }
        rows.append(row)
        split = _split_register_rows(
            case_model=case_model,
            scenario=scenario,
            contract=contract,
            mapping=mapping,
            result=result,
            compliance=compliance,
            relationship=relationship,
            affected_records=affected_records,
            packets=packets,
        )
        hotspot_evidence.extend(split["hotspot_evidence"])
        mechanism_evidence.extend(split["mechanism_evidence"])
        mapping_evidence.extend(split["mapping_evidence"])
        calculation_evidence.extend(split["calculation_evidence"])
        parameter_evidence.extend(split["parameter_evidence"])
        source_claims.extend(split["source_claims"])

    parameter_interval_register = _parameter_interval_register(contracts_doc, scenario_doc, compliance_doc or {})
    strategy_resolution_audit = _strategy_resolution_rows(
        scenario_doc=scenario_doc,
        contracts_doc=contracts_doc,
        mapping_doc=mapping_doc,
        results_doc=results_doc,
        compliance_doc=compliance_doc or {},
    )
    evidence_register = {
        "schema_version": "baseline_driven_optimization_evidence_register_v1",
        "case_id": case_model.get("case_id"),
        "evidence_policy": {
            "internal_evidence": "Baseline hotspots, database candidates, and LCIA calculations are recorded as internal pipeline evidence.",
            "parameter_evidence": "Only LLM-provided or scenario-provided parameter assumptions and source claims are recorded as parameter evidence.",
            "external_source_claims": "External DOI/URL/report/standard/EPD/supplier claims are recorded without truth verification; human review is required.",
            "non_parameter_sources": "Baseline hotspot evidence, database candidate evidence, and LCIA results must not be used as replacement ratio or reduction parameter evidence.",
        },
        "hotspot_evidence": hotspot_evidence,
        "mechanism_evidence": mechanism_evidence,
        "mapping_evidence": mapping_evidence,
        "calculation_evidence": calculation_evidence,
        "parameter_evidence": parameter_evidence,
        "source_claims": source_claims,
        "parameter_interval_register": parameter_interval_register,
        "strategy_resolution_audit": strategy_resolution_audit,
    }
    doc = {
        "schema_version": "baseline_driven_optimization_evidence_rationale_v1",
        "case_id": case_model.get("case_id"),
        "product_name": case_model.get("product_name"),
        "evidence_policy": {
            "database_evidence": "Brightway database candidates support computability and provider comparability; they do not by themselves prove real-world adoption feasibility.",
            "baseline_hotspot_evidence": "Baseline LCIA contribution and hotspot attribution justify optimization priority.",
            "mechanism_evidence": "Scenario mechanism text and contract type justify why a change is physically meaningful.",
            "parameter_evidence": "Only explicit scenario/LLM parameter values and source claims support amount, ratio, fuel, transport, or external-factor parameters.",
            "source_claims": "External DOI/URL/report/standard/EPD/supplier claims are recorded as not_performed verification and require human review.",
            "interval_evidence": "Headline inclusion follows methodology compliance, relationship graph, parameter evidence, mapping, and combined pathway recalculation.",
            "diagnostic_portfolio_evidence": "Legacy strict/scenario/exploratory portfolios are retained only as diagnostics, not as headline conclusions.",
        },
        "scenario_count": len(rows),
        "counts": {
            "by_evidence_status": _count_by(rows, "evidence_status"),
            "by_generated_by": _count_by(rows, "generated_by"),
            "by_calculation_status": _count_by(rows, "calculation_status"),
            "by_result_layer": _count_by(rows, "result_layer"),
            "by_boundary_risk": _count_by(rows, "boundary_risk"),
        },
        "review_queues": {
            "needs_external_source": [
                r["scenario_id"] for r in rows if "needs_external_source_for_parameter" in r.get("review_flags", [])
            ],
            "proxy_or_high_boundary_risk": [
                r["scenario_id"] for r in rows if "proxy_or_high_boundary_risk" in r.get("review_flags", [])
            ],
            "not_computed": [
                r["scenario_id"] for r in rows if r.get("calculation_status") != "computed"
            ],
            "computed_without_portfolio": [
                r["scenario_id"] for r in rows if "computed_without_portfolio" in r.get("review_flags", [])
            ],
        },
        "scenario_rationales": rows,
        "evidence_register_outputs": {
            "hotspot_evidence_count": len(hotspot_evidence),
            "mechanism_evidence_count": len(mechanism_evidence),
            "mapping_evidence_count": len(mapping_evidence),
            "calculation_evidence_count": len(calculation_evidence),
            "parameter_evidence_count": len(parameter_evidence),
            "source_claim_count": len(source_claims),
            "parameter_interval_count": len(parameter_interval_register),
            "strategy_resolution_count": len(strategy_resolution_audit),
        },
    }
    report_dir = output_dir / "07_report"
    if verbose_report_outputs_enabled():
        write_json(report_dir / "evidence_rationale.json", doc)
        write_csv(report_dir / "evidence_rationale.csv", _flatten_rows(rows))
        write_json(report_dir / "evidence_register.json", evidence_register)
        write_csv(report_dir / "evidence_register.csv", _flatten_evidence_register(evidence_register))
        write_csv(report_dir / "hotspot_evidence.csv", hotspot_evidence)
        write_csv(report_dir / "mechanism_evidence.csv", mechanism_evidence)
        write_csv(report_dir / "mapping_evidence.csv", mapping_evidence)
        write_csv(report_dir / "calculation_evidence.csv", calculation_evidence)
        write_csv(report_dir / "parameter_evidence.csv", parameter_evidence)
        write_csv(report_dir / "source_claims.csv", source_claims)
        write_json(report_dir / "parameter_interval_register.json", {"rows": parameter_interval_register})
        write_csv(report_dir / "parameter_interval_register.csv", parameter_interval_register)
        write_json(report_dir / "strategy_resolution_audit.json", {"rows": strategy_resolution_audit})
        write_csv(report_dir / "strategy_resolution_audit.csv", strategy_resolution_audit)
        (report_dir / "evidence_rationale_readable.md").write_text(_readable_evidence_report(doc), encoding="utf-8")
    return doc


def _flatten_evidence_register(evidence_register: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for section in [
        "hotspot_evidence",
        "mechanism_evidence",
        "mapping_evidence",
        "calculation_evidence",
        "parameter_evidence",
        "source_claims",
    ]:
        for row in evidence_register.get(section) or []:
            if isinstance(row, dict):
                rows.append({"register_section": section, **row})
    return rows


def _strategy_resolution_rows(
    *,
    scenario_doc: dict[str, Any],
    contracts_doc: dict[str, Any],
    mapping_doc: dict[str, Any],
    results_doc: dict[str, Any],
    compliance_doc: dict[str, Any],
) -> list[dict[str, Any]]:
    contracts_by_sid = {c.get("scenario_id"): c for c in contracts_doc.get("contracts") or [] if isinstance(c, dict)}
    mappings_by_cid = {m.get("contract_id"): m for m in mapping_doc.get("mappings") or [] if isinstance(m, dict)}
    results_by_sid = {r.get("scenario_id"): r for r in results_doc.get("results") or [] if isinstance(r, dict)}
    compliance_by_sid = {r.get("scenario_id"): r for r in compliance_doc.get("rows") or [] if isinstance(r, dict)}
    rows: list[dict[str, Any]] = []
    for scenario in scenario_doc.get("scenarios") or []:
        if not isinstance(scenario, dict):
            continue
        sid = scenario.get("scenario_id")
        contract = contracts_by_sid.get(sid, {})
        mapping = mappings_by_cid.get(contract.get("contract_id"), {})
        result = results_by_sid.get(sid, {})
        compliance = compliance_by_sid.get(sid, {})
        params = contract.get("parameters") if isinstance(contract.get("parameters"), dict) else {}
        rows.append({
            "scenario_id": sid,
            "name": scenario.get("name"),
            "generated_by": scenario.get("generated_by"),
            "llm_declared_calculation_mode": contract.get("llm_declared_calculation_mode") or scenario.get("calculation_mode"),
            "system_calculation_mode": contract.get("calculation_mode"),
            "llm_not_computable_reason": contract.get("llm_not_computable_reason") or scenario.get("not_computable_reason") or "",
            "system_computability_status": contract.get("computability_status"),
            "system_not_computable_reason": contract.get("not_computable_reason") or "",
            "mapping_status": mapping.get("status") or "",
            "mapping_reason": mapping.get("reason") or "",
            "calculation_status": result.get("calculation_status") or "not_computed",
            "not_computed_reason": result.get("not_computed_reason") or "",
            "headline_eligibility": compliance.get("headline_eligibility") or "",
            "parameter_source_type": contract.get("parameter_source_type") or "",
            "parameter_source_claim": contract.get("parameter_source_claim") or "",
            "parameter_verification_status": contract.get("parameter_verification_status") or "",
            "has_replacement_ratio": bool(params.get("replacement_ratios")),
            "has_relative_factor": bool(params.get("relative_impact_reduction_percents") or params.get("substitute_intensity_ratios")),
            "has_absolute_substitute_intensity": bool(params.get("substitute_absolute_intensities")),
            "has_direct_burden_displacement_factor": bool(params.get("direct_burden_displacement_factor")),
            "system_normalization_notes": "; ".join(str(x) for x in contract.get("system_normalization_notes") or []),
            "affected_record_ids": "; ".join(str(x) for x in contract.get("affected_record_ids") or []),
            "target_scope": contract.get("target_scope") or scenario.get("target_scope") or "",
            "target_material": contract.get("target_material") or scenario.get("target_material") or "",
            "review_notes": compliance.get("review_notes") or "",
        })
    return rows


def _evidence_packets(
    *,
    case_model: dict[str, Any],
    scenario: dict[str, Any],
    contract: dict[str, Any],
    mapping: dict[str, Any],
    result: dict[str, Any],
    affected_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    packets: list[dict[str, Any]] = []
    for packet in scenario.get("evidence_packets") or []:
        if isinstance(packet, dict):
            packets.append({
                "evidence_type": packet.get("evidence_type") or "planner_evidence",
                "source": packet.get("source") or "llm_scenario_planner",
                "status": packet.get("status") or "requires_verification",
                "summary": packet.get("summary") or "",
                "citation_or_url": packet.get("citation_or_url") or "",
                "provided_by": scenario.get("generated_by"),
            })
    for record in affected_records:
        packets.append({
            "evidence_type": "baseline_hotspot",
            "source": "baseline_case_model",
            "status": "available",
            "record_id": record.get("record_id"),
            "summary": (
                f"{record.get('flow_name')} contributes {_fmt_percent(record.get('impact_share'), already_fraction=True)} "
                f"of baseline impact ({_fmt_num(record.get('impact'))} {case_model.get('impact_unit')})."
            ),
        })
    if scenario.get("mechanism"):
        packets.append({
            "evidence_type": "technical_mechanism",
            "source": "scenario_design",
            "status": "available",
            "summary": scenario.get("mechanism"),
        })
    if contract:
        packets.append({
            "evidence_type": "calculation_contract",
            "source": "contract_normalization",
            "status": contract.get("computability_status") or "unknown",
            "summary": (
                f"{contract.get('contract_type')} using {contract.get('calculation_mode')} "
                f"for records {', '.join(contract.get('affected_record_ids') or [])}."
            ),
            "not_computable_reason": contract.get("not_computable_reason") or "",
        })
    packets.extend(_mapping_packets(mapping))
    packets.extend(_parameter_packets(scenario, result))
    if result:
        packets.append({
            "evidence_type": "lcia_result",
            "source": "lcia_executor",
            "status": result.get("calculation_status") or "unknown",
            "summary": _result_summary(result),
        })
    return packets


def _mapping_packets(mapping: dict[str, Any]) -> list[dict[str, Any]]:
    if not mapping:
        return []
    packets: list[dict[str, Any]] = [{
        "evidence_type": "mapping_search",
        "source": "brightway_database",
        "status": mapping.get("status") or "unknown",
        "summary": (
            f"Searched database candidates; candidate_count={mapping.get('candidate_count')}, "
            f"accepted_candidate_count={mapping.get('accepted_candidate_count')}; reason={mapping.get('reason')}."
        ),
    }]
    accepted = [c for c in mapping.get("accepted_candidates") or [] if isinstance(c, dict)]
    for candidate in accepted[:5]:
        packets.append({
            "evidence_type": "database_candidate",
            "source": "brightway_database",
            "status": "accepted",
            "summary": _candidate_text(candidate),
            "accept_reason": candidate.get("accept_reason"),
        })
    rejected = [c for c in mapping.get("rejected_candidates") or [] if isinstance(c, dict)]
    if not accepted and rejected:
        packets.append({
            "evidence_type": "database_candidate",
            "source": "brightway_database",
            "status": "rejected_or_unaccepted",
            "summary": f"{len(rejected)} top candidates were recorded but none passed mechanism/function filters.",
        })
    return packets


def _parameter_packets(scenario: dict[str, Any], result: dict[str, Any]) -> list[dict[str, Any]]:
    packets = []
    assumptions = [a for a in scenario.get("assumptions") or [] if isinstance(a, dict)]
    for assumption in assumptions:
        source_claim = assumption.get("source_claim") or assumption.get("citation_or_url") or assumption.get("source") or ""
        packets.append({
            "evidence_type": "parameter_assumption",
            "source": source_claim or "scenario_assumption_register",
            "status": _parameter_status(scenario, assumption),
            "source_verification": "not_performed" if source_claim else "missing",
            "human_review_required": True,
            "summary": (
                f"{assumption.get('name')}={assumption.get('values')} {assumption.get('unit') or ''}; "
                f"selected_level={result.get('selected_level') or 'not selected'}."
            ),
        })
    if scenario.get("evidence_level") == "literature_parameter" and not _has_named_external_source(scenario):
        packets.append({
            "evidence_type": "external_source_gap",
            "source": "evidence_audit",
            "status": "missing",
            "summary": "Scenario is labelled literature_parameter but no named source, URL, DOI, report, or citation is attached.",
        })
    for gap in scenario.get("evidence_gaps") or []:
        packets.append({
            "evidence_type": "planner_evidence_gap",
            "source": "llm_scenario_planner",
            "status": "missing",
            "summary": str(gap),
        })
    for requirement in scenario.get("source_requirements") or []:
        packets.append({
            "evidence_type": "source_requirement",
            "source": "llm_scenario_planner",
            "status": "requires_verification",
            "summary": str(requirement),
        })
    return packets


def _split_register_rows(
    *,
    case_model: dict[str, Any],
    scenario: dict[str, Any],
    contract: dict[str, Any],
    mapping: dict[str, Any],
    result: dict[str, Any],
    compliance: dict[str, Any],
    relationship: dict[str, Any],
    affected_records: list[dict[str, Any]],
    packets: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    sid = str(scenario.get("scenario_id") or "")
    base = {
        "scenario_id": sid,
        "name": scenario.get("name"),
        "calculation_mode": scenario.get("calculation_mode"),
        "headline_eligibility": compliance.get("headline_eligibility"),
        "relationship_type": relationship.get("relationship_type"),
    }
    hotspot_rows = []
    for record in affected_records:
        hotspot_rows.append({
            **base,
            "evidence_category": "hotspot_evidence",
            "source_type": "internal_baseline_hotspot",
            "record_id": record.get("record_id"),
            "flow_name": record.get("flow_name"),
            "impact": record.get("impact"),
            "impact_share": record.get("impact_share"),
            "source_verification": "internal_pipeline",
            "human_review_required": False,
            "parameter_evidence_allowed": False,
        })
    mechanism_rows = [{
        **base,
        "evidence_category": "mechanism_evidence",
        "source_type": "scenario_design",
        "mechanism": scenario.get("mechanism"),
        "technical_feasibility_rationale": scenario.get("technical_feasibility_rationale"),
        "functional_equivalence_claim": scenario.get("functional_equivalence_claim"),
        "allocation_assumption": scenario.get("allocation_assumption"),
        "source_verification": "not_performed" if scenario.get("generated_by") == "llm_scenario_planner" else "internal_pipeline",
        "human_review_required": scenario.get("generated_by") == "llm_scenario_planner",
        "parameter_evidence_allowed": False,
    }]
    mapping_rows = []
    if mapping:
        mapping_rows.append({
            **base,
            "evidence_category": "mapping_evidence",
            "source_type": "brightway_database_mapping",
            "mapping_status": mapping.get("status"),
            "candidate_count": mapping.get("candidate_count"),
            "accepted_candidate_count": mapping.get("accepted_candidate_count"),
            "reason": mapping.get("reason"),
            "source_verification": "internal_pipeline",
            "human_review_required": False,
            "parameter_evidence_allowed": False,
        })
        for candidate in mapping.get("accepted_candidates") or []:
            if not isinstance(candidate, dict):
                continue
            mapping_rows.append({
                **base,
                "evidence_category": "mapping_evidence",
                "source_type": "brightway_database_candidate",
                "candidate_name": candidate.get("name"),
                "candidate_reference_product": candidate.get("reference_product"),
                "candidate_location": candidate.get("location"),
                "accept_reason": candidate.get("accept_reason"),
                "source_verification": "internal_pipeline",
                "human_review_required": False,
                "parameter_evidence_allowed": False,
            })
    calculation_rows = [{
        **base,
        "evidence_category": "calculation_evidence",
        "source_type": "lcia_executor",
        "calculation_status": result.get("calculation_status") or "not_computed",
        "impact_reduction_percent": result.get("impact_reduction_percent"),
        "calculation_basis": result.get("calculation_basis"),
        "not_computed_reason": result.get("not_computed_reason"),
        "source_verification": "internal_pipeline",
        "human_review_required": False,
        "parameter_evidence_allowed": False,
    }]
    parameter_rows = []
    source_claim_rows = []
    for assumption in scenario.get("assumptions") or []:
        if not isinstance(assumption, dict):
            continue
        claim = assumption.get("source_claim") or assumption.get("citation_or_url") or assumption.get("source") or ""
        source_basis = assumption.get("source_basis") or assumption.get("source_type") or ""
        parameter_rows.append({
            **base,
            "evidence_category": "parameter_evidence",
            "source_type": source_basis or "missing",
            "parameter_name": assumption.get("name"),
            "parameter_values": assumption.get("values"),
            "unit": assumption.get("unit"),
            "source_basis": source_basis,
            "source_claim": claim,
            "source_verification": "not_performed" if claim or source_basis else "missing",
            "human_review_required": True,
            "uncertainty_note": assumption.get("uncertainty_note") or "",
            "parameter_evidence_allowed": True,
        })
        if claim:
            source_claim_rows.append(_source_claim_row(base, claim, source_basis, assumption.get("uncertainty_note") or ""))
    for packet in scenario.get("evidence_packets") or []:
        if not isinstance(packet, dict):
            continue
        claim = packet.get("citation_or_url") or packet.get("source") or ""
        if packet.get("evidence_type") in {"literature_or_report", "standard_or_epd", "supplier_data"} and claim:
            source_claim_rows.append(_source_claim_row(base, claim, packet.get("evidence_type") or "", packet.get("summary") or ""))
    return {
        "hotspot_evidence": hotspot_rows,
        "mechanism_evidence": mechanism_rows,
        "mapping_evidence": mapping_rows,
        "calculation_evidence": calculation_rows,
        "parameter_evidence": parameter_rows,
        "source_claims": source_claim_rows,
    }


def _source_claim_row(base: dict[str, Any], claim: Any, source_basis: Any, note: Any) -> dict[str, Any]:
    return {
        **base,
        "evidence_category": "source_claim",
        "source_basis": source_basis,
        "source_claim": claim,
        "source_verification": "not_performed",
        "human_review_required": True,
        "uncertainty_note": note,
    }


def _parameter_interval_register(
    contracts_doc: dict[str, Any],
    scenario_doc: dict[str, Any],
    compliance_doc: dict[str, Any],
) -> list[dict[str, Any]]:
    scenarios_by_sid = {s.get("scenario_id"): s for s in scenario_doc.get("scenarios") or [] if isinstance(s, dict)}
    compliance_by_sid = {r.get("scenario_id"): r for r in compliance_doc.get("rows") or [] if isinstance(r, dict)}
    rows = []
    for contract in contracts_doc.get("contracts") or []:
        if not isinstance(contract, dict):
            continue
        sid = contract.get("scenario_id")
        scenario = scenarios_by_sid.get(sid, {})
        compliance = compliance_by_sid.get(sid, {})
        intervals = ((contract.get("parameters") or {}).get("parameter_intervals") or {})
        if not intervals and contract.get("calculation_mode") == "database_replacement":
            continue
        for interval, payload in intervals.items():
            if not isinstance(payload, dict):
                continue
            rows.append({
                "scenario_id": sid,
                "name": scenario.get("name"),
                "interval": interval,
                "calculation_mode": contract.get("calculation_mode"),
                "parameter_name": payload.get("parameter_name"),
                "parameter_value": payload.get("value"),
                "unit": payload.get("unit"),
                "source_basis": payload.get("source_basis") or contract.get("parameter_source_type"),
                "source_claim": payload.get("source_claim") or contract.get("parameter_source_claim"),
                "source_verification": "not_performed" if (payload.get("source_claim") or contract.get("parameter_source_claim")) else contract.get("parameter_verification_status"),
                "human_review_required": True,
                "uncertainty_note": payload.get("uncertainty_note") or contract.get("uncertainty_note"),
                "headline_eligibility": compliance.get("headline_eligibility"),
            })
        if contract.get("computability_status") == "not_computable" and contract.get("not_computable_reason") == "not_computable_missing_parameter":
            rows.append({
                "scenario_id": sid,
                "name": scenario.get("name"),
                "interval": "all",
                "calculation_mode": contract.get("calculation_mode"),
                "parameter_name": "",
                "parameter_value": "",
                "unit": "",
                "source_basis": contract.get("parameter_source_type") or "missing",
                "source_claim": contract.get("parameter_source_claim") or "",
                "source_verification": contract.get("parameter_verification_status") or "missing",
                "human_review_required": True,
                "uncertainty_note": contract.get("uncertainty_note") or "",
                "headline_eligibility": compliance.get("headline_eligibility"),
                "status": "not_computable_missing_parameter",
            })
    return rows


def _interval_membership(interval_doc: dict[str, Any]) -> dict[str, list[str]]:
    membership: dict[str, list[str]] = {}
    for item in interval_doc.get("items") or []:
        if not isinstance(item, dict):
            continue
        sid = item.get("scenario_id")
        interval = item.get("interval")
        if sid and interval:
            membership.setdefault(str(sid), []).append(str(interval))
    return membership


def _selection_rationale(
    case_model: dict[str, Any],
    scenario: dict[str, Any],
    affected_records: list[dict[str, Any]],
    contract: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    mapping: dict[str, Any] | None = None,
) -> str:
    explicit = str(scenario.get("selection_rationale") or "").strip()
    if explicit and not _is_template_selection_rationale(explicit):
        return explicit
    contract = contract or {}
    result = result or {}
    mapping = mapping or {}
    mode = str(scenario.get("calculation_mode") or contract.get("calculation_mode") or "")
    target_scope = str(scenario.get("target_scope") or contract.get("target_scope") or "")
    intervention = str(scenario.get("intervention_level") or "")
    text = _scenario_text(scenario)
    top = _top_affected_records(affected_records, limit=3)
    top_text = _top_record_phrase(top)
    total_share = _records_share(affected_records)
    product = case_model.get("product_name") or case_model.get("case_id")

    if mode == "database_replacement" and _has_any(text, ["electricity", "grid", "power", "renewable", "low-carbon", "low carbon"]):
        return (
            f"Electricity decarbonization was selected because the baseline uses grid/cogeneration electricity with a measurable "
            f"foreground climate contribution ({top_text}). The intervention changes the electricity supply mechanism rather than only the geography, "
            "and can be represented by a lower-carbon electricity provider in the LCA database while preserving the functional unit."
        )
    if target_scope == "product_composition" and _has_any(text, ["recycled", "recycling", "secondary", "pcr", "scrap"]):
        return (
            f"Recycled-content substitution was selected as a product-composition scenario because the dominant burdens are tied to virgin material production "
            f"and upstream precursor supply ({top_text}). For {product}, the scenario tests whether part of the virgin production route can be displaced by "
            "secondary material under an explicit allocation and functional-equivalence assumption, rather than treating each precursor row as an unrelated provider swap."
        )
    if _has_any(text, ["bio-based", "bio based", "bioethylene", "bio-ethylene", "sugarcane", "ethanol"]):
        return (
            f"The bio-based route was selected because the fossil carbon feedstock pathway is the main structural hotspot ({top_text}). "
            "It is therefore a pathway-level scenario: it tests a different carbon source for the same product function, with boundary and biogenic-carbon assumptions made explicit."
        )
    if mode == "fuel_switch" or _has_any(text, ["fuel", "hydrogen", "biomethane", "biogas", "heat"]):
        return (
            f"Fuel or heat-carrier switching was retained because the affected energy input is a technically interpretable decarbonization lever ({top_text}). "
            "Its priority depends on the hotspot share and on whether source-supported energy-equivalent parameters are available; without those parameters it remains exploratory."
        )
    if mode == "transport_switch" or _has_any(text, ["transport", "freight", "lorry", "rail", "ship", "pipeline"]):
        return (
            f"Transport optimization was considered because logistics appears in the foreground inventory ({top_text}). "
            "It is selected only when the intervention is physically meaningful as a distance, tonne-kilometre, or mode-split change; pure sourcing geography changes are treated as sensitivity or data gaps."
        )
    if mode == "amount_scaling" or _has_any(text, ["efficiency", "yield", "abatement", "dosage", "process"]):
        return (
            f"Process-efficiency or abatement was considered because the affected foreground exchanges are controllable process inputs or direct emissions ({top_text}). "
            "The scenario is appropriate only when it has a source-supported reduction parameter and does not change the functional unit."
        )
    if affected_records:
        return (
            f"This scenario was retained because it targets foreground exchanges that are relevant to the case mechanism ({top_text}; "
            f"combined affected share {_fmt_percent(total_share, already_fraction=True)}). Its final role is determined by computability, evidence quality, and method consistency."
        )
    return (
        f"This scenario was retained as a product- or system-level opportunity for {product}. Because no single foreground row is the sole basis, "
        "it requires explicit boundary, parameter, and functional-equivalence support before it can enter a quantified interval."
    )


def _opportunity_review_indexes(scenario_doc: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    by_family: dict[str, dict[str, Any]] = {}
    by_sid: dict[str, dict[str, Any]] = {}
    for review in scenario_doc.get("opportunity_reviews") or []:
        if not isinstance(review, dict):
            continue
        family = str(review.get("opportunity_family_id") or "")
        if family:
            by_family[family] = review
        for sid in review.get("related_scenario_ids") or []:
            if sid:
                by_sid[str(sid)] = review
    return by_family, by_sid


def _linked_opportunity_review(
    *,
    scenario: dict[str, Any],
    relationship: dict[str, Any],
    opportunity_reviews_by_family: dict[str, dict[str, Any]],
    opportunity_reviews_by_sid: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    for key in [
        scenario.get("opportunity_family_id"),
        relationship.get("opportunity_family_id"),
        scenario.get("scenario_family_id"),
        relationship.get("scenario_family_id"),
    ]:
        family = str(key or "")
        if family and family in opportunity_reviews_by_family:
            return opportunity_reviews_by_family[family]
    sid = str(scenario.get("scenario_id") or "")
    if sid and sid in opportunity_reviews_by_sid:
        return opportunity_reviews_by_sid[sid]
    return {}


def _rationale_bundle(
    *,
    case_model: dict[str, Any],
    scenario: dict[str, Any],
    affected_records: list[dict[str, Any]],
    contract: dict[str, Any],
    result: dict[str, Any],
    mapping: dict[str, Any],
    compliance: dict[str, Any],
    intervals: list[str],
    opportunity_review: dict[str, Any],
) -> dict[str, str]:
    opportunity_rationale = str(opportunity_review.get("rationale") or "").strip()
    if opportunity_rationale:
        opportunity_source = "llm_opportunity_review"
    else:
        opportunity_rationale = str(scenario.get("opportunity_review_rationale") or "").strip()
        opportunity_source = "llm_opportunity_review" if opportunity_rationale else ""
    if not opportunity_rationale:
        opportunity_rationale = str(scenario.get("selection_rationale") or "").strip()
        opportunity_source = "inferred_from_scenario" if opportunity_rationale else "system_fallback"
    if not opportunity_rationale:
        deterministic = _deterministic_database_rationale(scenario, affected_records, contract, mapping, compliance)
        if deterministic:
            opportunity_rationale = deterministic
            opportunity_source = "system_deterministic"
        else:
            opportunity_rationale = _selection_rationale(case_model, scenario, affected_records, contract, result, mapping)
            opportunity_source = "system_fallback"
    opportunity_rationale = _append_mapping_update_note(opportunity_rationale, mapping, result)

    explicit = str(scenario.get("selection_rationale") or "").strip()
    if explicit and not _is_template_selection_rationale(explicit):
        scenario_rationale = explicit
        if str(scenario.get("generated_by") or "") == "opportunity_review_placeholder":
            scenario_source = "opportunity_review_llm_inherited"
        else:
            scenario_source = "strategy_llm" if _is_llm_materialized_scenario(scenario) else "system_deterministic"
    elif opportunity_rationale and opportunity_source in {"llm_opportunity_review", "inferred_from_scenario"}:
        scenario_rationale = opportunity_rationale
        scenario_source = "opportunity_review_llm_inherited" if opportunity_source == "llm_opportunity_review" else "strategy_llm"
    elif opportunity_rationale and opportunity_source == "system_deterministic":
        scenario_rationale = opportunity_rationale
        scenario_source = "system_deterministic"
    else:
        scenario_rationale = _selection_rationale(case_model, scenario, affected_records, contract, result, mapping)
        scenario_source = "system_fallback"

    row_binding = _row_binding_rationale(scenario, affected_records)
    inclusion = _calculation_inclusion_rationale(scenario, contract, result, mapping, compliance, intervals)
    exclusion = _downgrade_or_exclusion_rationale(scenario, contract, result, mapping, compliance)
    calculation_or_exclusion = inclusion if result.get("calculation_status") == "computed" else exclusion
    return {
        "opportunity_selection_rationale": opportunity_rationale,
        "opportunity_rationale_source": opportunity_source,
        "scenario_selection_rationale": scenario_rationale,
        "scenario_rationale_source": scenario_source,
        "llm_selection_rationale": scenario_rationale if scenario_source in {"strategy_llm", "opportunity_review_llm_inherited"} else "",
        "row_binding_rationale": row_binding,
        "calculation_inclusion_rationale": inclusion,
        "downgrade_or_exclusion_rationale": exclusion,
        "calculation_or_exclusion_rationale": calculation_or_exclusion,
    }


def _is_invalid_materialization_shell(
    *,
    scenario: dict[str, Any],
    contract: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
) -> bool:
    """Drop orphan LLM materializer shells from report/evidence aggregation.

    These objects are not real optimization strategies: they have no bound
    foreground row, no opportunity family, no parameter/mapping payload, and
    failed only because the materializer emitted an empty wrapper.
    """
    contract = contract or {}
    result = result or {}
    affected = (
        scenario.get("affected_record_ids")
        or contract.get("affected_record_ids")
        or result.get("affected_record_ids")
        or []
    )
    if affected:
        return False
    family = (
        scenario.get("opportunity_family_id")
        or contract.get("opportunity_family_id")
        or scenario.get("scenario_family_id")
        or scenario.get("pathway_id")
    )
    if family:
        return False
    reason = str(
        result.get("not_computed_reason")
        or contract.get("not_computable_reason")
        or scenario.get("not_computable_reason")
        or ""
    ).lower()
    if "no_affected_baseline_record" not in reason:
        return False
    generated_by = str(scenario.get("generated_by") or "")
    sid = str(scenario.get("scenario_id") or "").lower()
    name = str(scenario.get("name") or "").strip().lower()
    if generated_by not in {"llm_opportunity_materializer", "llm_scenario_materializer"} and sid != "llm_scenario":
        return False
    if name and name not in {"llm scenario", "llm_scenario"}:
        return False
    meaningful_fields = [
        scenario.get("selection_rationale"),
        scenario.get("opportunity_review_rationale"),
        scenario.get("mechanism"),
        scenario.get("assumptions"),
        scenario.get("evidence_packets"),
        scenario.get("source_requirements"),
    ]
    return not any(meaningful_fields)


def _deterministic_database_rationale(
    scenario: dict[str, Any],
    affected_records: list[dict[str, Any]],
    contract: dict[str, Any],
    mapping: dict[str, Any],
    compliance: dict[str, Any],
) -> str:
    generated_by = str(scenario.get("generated_by") or "")
    mode = str(scenario.get("calculation_mode") or contract.get("calculation_mode") or "")
    if generated_by != "deterministic_scenario_planner" or mode != "database_replacement":
        return ""
    if mapping.get("status") != "mapped" or not (mapping.get("accepted_candidates") or []):
        return ""
    top_rows = _top_record_phrase(affected_records, limit=3) if affected_records else "the bound foreground exchange"
    accepted = mapping.get("accepted_candidates") or []
    candidate = accepted[0] if isinstance(accepted[0], dict) else {}
    candidate_text = _candidate_text(candidate) if candidate else "an accepted database candidate"
    mechanism = scenario.get("mechanism") or contract.get("contract_type") or "database-supported substitution"
    eligibility = compliance.get("headline_eligibility") or "methodology-reviewed"
    return (
        f"This deterministic database scenario was retained because {top_rows} can be represented by "
        f"{candidate_text}. The mechanism is {mechanism}, and the route/provider change passed the "
        f"methodology audit as `{eligibility}`. No LLM opportunity-level rationale was available, so the "
        "rationale is based on internal hotspot, mapping, and methodology evidence."
    )


def _append_mapping_update_note(rationale: str, mapping: dict[str, Any], result: dict[str, Any]) -> str:
    if not rationale:
        return rationale
    if result.get("calculation_status") != "computed" or mapping.get("status") not in {"mapped", "parameter_mapped"}:
        return rationale
    lower = rationale.lower()
    data_gap_markers = [
        "data gap",
        "left as a data gap",
        "without a validated database candidate",
        "without a validated database",
        "no validated database candidate",
        "not specified in the provided opportunity_space",
    ]
    if not any(marker in lower for marker in data_gap_markers):
        return rationale
    candidate = ""
    accepted = mapping.get("accepted_candidates") or []
    if accepted and isinstance(accepted[0], dict):
        candidate = _candidate_text(accepted[0])
    elif mapping.get("status") == "parameter_mapped":
        candidate = "a source-claimed parameter mapping"
    note = (
        " Subsequent mapping update: this was the planner's initial evidence-gap statement; "
        "the later mapping/calculation stage found a computable representation"
    )
    if candidate:
        note += f" ({candidate})"
    return rationale.rstrip(".") + "." + note + "."


def _is_llm_materialized_scenario(scenario: dict[str, Any]) -> bool:
    generated_by = str(scenario.get("generated_by") or "")
    if generated_by.startswith("llm_") or generated_by == "opportunity_review_placeholder":
        return True
    return bool(scenario.get("opportunity_review_rationale"))


def _selection_rationale_source(scenario: dict[str, Any]) -> str:
    explicit = str(scenario.get("selection_rationale") or "").strip()
    if not explicit or _is_template_selection_rationale(explicit):
        return "system_fallback"
    generated_by = str(scenario.get("generated_by") or "")
    if generated_by.startswith("llm_"):
        return generated_by
    if generated_by == "opportunity_review_placeholder" or scenario.get("opportunity_review_rationale"):
        return "llm_opportunity_review"
    if generated_by == "deterministic_scenario_planner":
        return "system_deterministic"
    return generated_by or "scenario_field"


def _llm_selection_rationale(scenario: dict[str, Any]) -> str:
    source = _selection_rationale_source(scenario)
    if source.startswith("llm_"):
        return str(scenario.get("selection_rationale") or "").strip()
    return ""


def _row_binding_rationale(scenario: dict[str, Any], affected_records: list[dict[str, Any]]) -> str:
    if not affected_records:
        return "No foreground row was directly bound; this is treated as a system-level or data-gap opportunity until the affected exchanges are explicit."
    target_scope = str(scenario.get("target_scope") or "")
    mode = str(scenario.get("calculation_mode") or "")
    rows = _top_record_phrase(affected_records, limit=8)
    if target_scope == "product_composition":
        return (
            f"The bound rows represent foreground exchanges expected to change when the product composition or feedstock route changes: {rows}. "
            "The binding is scenario-level, so these rows should not be interpreted as independent additive substitutions."
        )
    if mode == "database_replacement":
        return f"The bound row(s) are the baseline provider exchanges to be replaced in the database search: {rows}."
    if mode in {"amount_scaling", "fuel_switch", "transport_switch", "external_factor"}:
        return f"The bound row(s) define the foreground exchanges to which the parameterized change is applied: {rows}."
    return f"The bound row(s) identify the baseline exchanges used to evaluate applicability: {rows}."


def _calculation_inclusion_rationale(
    scenario: dict[str, Any],
    contract: dict[str, Any],
    result: dict[str, Any],
    mapping: dict[str, Any],
    compliance: dict[str, Any],
    intervals: list[str],
) -> str:
    if result.get("calculation_status") != "computed":
        return "Not included in calculation because the scenario did not produce a computable LCIA result."
    interval_text = ", ".join(intervals) if intervals else "single-scenario result only"
    basis = result.get("calculation_basis") or "unspecified calculation basis"
    if mapping.get("status") == "mapped":
        candidate = result.get("selected_candidate") if isinstance(result.get("selected_candidate"), dict) else {}
        candidate_text = _candidate_text(candidate) if candidate else "an accepted database candidate"
        return (
            f"Computed in {interval_text} because the contract was computable, methodology eligibility was `{compliance.get('headline_eligibility')}`, "
            f"and database mapping accepted {candidate_text}. Calculation basis: {basis}."
        )
    if mapping.get("status") == "parameter_mapped":
        return (
            f"Computed in {interval_text} using source-claimed parameters rather than a database substitute. "
            f"Methodology eligibility was `{compliance.get('headline_eligibility')}`; calculation basis: {basis}."
        )
    return (
        f"Computed in {interval_text}; mapping status `{mapping.get('status')}` and methodology eligibility `{compliance.get('headline_eligibility')}`. "
        f"Calculation basis: {basis}."
    )


def _downgrade_or_exclusion_rationale(
    scenario: dict[str, Any],
    contract: dict[str, Any],
    result: dict[str, Any],
    mapping: dict[str, Any],
    compliance: dict[str, Any],
) -> str:
    if result.get("calculation_status") != "computed":
        reason = result.get("not_computed_reason") or contract.get("not_computable_reason") or mapping.get("reason") or "not computed"
        return f"Excluded from quantified intervals because {reason}."
    headline = str(compliance.get("headline_eligibility") or "")
    if headline == "conservative_bound":
        return "No downgrade from conservative was applied; the scenario is database-supported, low risk, and methodologically strict enough for the conservative bound."
    if headline == "central_interval":
        return (
            "Not placed in conservative because at least one condition requires qualification, such as boundary transformation, route-level interpretation, proxy/parameter support, "
            "or non-trivial implementation assumptions."
        )
    if headline == "ambitious_interval":
        return (
            "Placed in ambitious because the scenario is computable but depends on stronger implementation assumptions, higher boundary risk, unverified external source claims, "
            "or a transformational pathway."
        )
    if headline == "exploratory_only":
        return "Computed only for exploration or excluded from headline intervals because methodology, boundary, parameter, or evidence requirements are not sufficient for a main result."
    return f"Headline eligibility is `{headline or 'unspecified'}`; review methodology and evidence status before use."


def _hotspot_basis(affected_records: list[dict[str, Any]]) -> str:
    if not affected_records:
        return "No direct foreground hotspot record is attached; review system-level applicability."
    parts = []
    for record in affected_records:
        parts.append(
            f"{record.get('record_id')} {record.get('flow_name')}: "
            f"{_fmt_percent(record.get('impact_share'), already_fraction=True)} baseline share"
        )
    return "; ".join(parts)


def _technical_mechanism_rationale(scenario: dict[str, Any], contract: dict[str, Any]) -> str:
    mode = scenario.get("calculation_mode")
    mechanism = scenario.get("mechanism") or ""
    contract_type = contract.get("contract_type") or "no_contract"
    if mode == "amount_scaling":
        return f"{mechanism}; represented as foreground amount/intensity scaling through {contract_type}."
    if mode == "database_replacement":
        return f"{mechanism}; represented as replacing the baseline provider with a database process through {contract_type}."
    if mode == "ratio_replacement":
        return f"{mechanism}; represented as partial material or route substitution through {contract_type}."
    if mode == "fuel_switch":
        return f"{mechanism}; represented as replacing part of fuel/heat demand through {contract_type}."
    if mode == "transport_switch":
        return f"{mechanism}; represented as a freight mode or tonne-kilometre switch through {contract_type}."
    if mode == "external_factor":
        return f"{mechanism}; represented by an external factor because the database does not encode the full intervention."
    return mechanism or f"Mechanism not specified; contract type is {contract_type}."


def _calculation_rationale(scenario: dict[str, Any], contract: dict[str, Any], result: dict[str, Any]) -> str:
    status = result.get("calculation_status") or "not_computed"
    if status == "computed":
        return (
            f"Computed using {scenario.get('calculation_mode')} with contract `{contract.get('contract_id')}`; "
            f"selected level is {result.get('selected_level') or 'n/a'} and reduction is "
            f"{_fmt_percent(result.get('impact_reduction_percent'))}."
        )
    reason = result.get("not_computed_reason") or contract.get("not_computable_reason") or "not computed"
    return f"Not computed because {reason}."


def _parameter_basis(scenario: dict[str, Any], result: dict[str, Any]) -> str:
    assumptions = [a for a in scenario.get("assumptions") or [] if isinstance(a, dict)]
    if not assumptions:
        return "No scenario parameter was required beyond the database candidate and baseline exchange."
    parts = []
    for assumption in assumptions:
        parts.append(f"{assumption.get('name')}={assumption.get('values')} {assumption.get('unit') or ''}".strip())
    selected = result.get("selected_level")
    suffix = f"; selected level: {selected}" if selected else ""
    return "; ".join(parts) + suffix


def _candidate_acceptance_rationale(mapping: dict[str, Any], result: dict[str, Any]) -> str:
    if not mapping:
        return "No database mapping step was required or available."
    if mapping.get("status") == "parameter_mapped":
        return "No substitute provider was needed; calculation uses the baseline foreground exchange and explicit parameters."
    if mapping.get("status") == "no_database_candidate":
        return mapping.get("reason") or "No accepted database candidate was found."
    selected = result.get("selected_candidate") if isinstance(result.get("selected_candidate"), dict) else {}
    accepted = mapping.get("accepted_candidate_count")
    if selected:
        return (
            f"{accepted} candidates passed mechanism/function filters; selected candidate for LCIA result was "
            f"{_candidate_text(selected)}."
        )
    return f"{accepted} candidates passed mechanism/function filters; result selection details are unavailable."


def _portfolio_inclusion_reason(
    *,
    scenario: dict[str, Any],
    result: dict[str, Any],
    portfolio_ids: list[str],
    portfolio_reasons: dict[str, str],
) -> str:
    if portfolio_ids:
        reasons = [portfolio_reasons.get(pid, pid) for pid in portfolio_ids]
        return "Included in " + "; ".join(reasons) + "."
    if result.get("calculation_status") != "computed":
        return "Not included in quantified portfolios because the scenario was not computed."
    if scenario.get("result_layer") == "exploratory":
        return "Excluded from main quantified portfolios because exploratory results are not rolled into headline totals."
    return "Computed individually but excluded by portfolio overlap avoidance or layer/evidence policy."


def _boundary_and_proxy_risk(scenario: dict[str, Any], mapping: dict[str, Any], result: dict[str, Any]) -> str:
    risk = scenario.get("boundary_risk")
    evidence = scenario.get("evidence_level")
    bits = [f"Boundary risk is `{risk}` and evidence level is `{evidence}`."]
    if evidence == "database_proxy":
        bits.append("Proxy database evidence means functional compatibility should be reviewed.")
    if evidence == "assumption_only":
        bits.append("Parameter is not externally sourced; treat as sensitivity or scenario assumption.")
    if scenario.get("result_layer") == "exploratory":
        bits.append("Exploratory layer is excluded from main quantified portfolio totals.")
    if result.get("calculation_status") != "computed" and mapping.get("status") == "no_database_candidate":
        bits.append("No accepted database candidate; the technical direction remains a data-gap item.")
    return " ".join(bits)


def _review_flags(
    scenario: dict[str, Any],
    mapping: dict[str, Any],
    result: dict[str, Any],
    packets: list[dict[str, Any]],
    portfolio_ids: list[str],
) -> list[str]:
    flags: list[str] = []
    if scenario.get("evidence_level") == "literature_parameter" and not _has_named_external_source(scenario):
        flags.append("needs_external_source_for_parameter")
    if scenario.get("evidence_level") in {"database_proxy", "assumption_only"} or scenario.get("boundary_risk") == "high":
        flags.append("proxy_or_high_boundary_risk")
    if mapping.get("status") == "no_database_candidate":
        flags.append("no_accepted_database_candidate")
    if result.get("calculation_status") == "computed" and not portfolio_ids:
        flags.append("computed_without_portfolio")
    if any(p.get("evidence_type") == "external_source_gap" for p in packets):
        flags.append("external_source_gap")
    if scenario.get("evidence_gaps"):
        flags.append("planner_reported_evidence_gap")
    if scenario.get("source_requirements"):
        flags.append("planner_source_requirement")
    return flags


def _evidence_status(scenario: dict[str, Any], packets: list[dict[str, Any]]) -> str:
    if any(p.get("evidence_type") == "external_source_gap" for p in packets):
        return "needs_source_audit"
    if scenario.get("evidence_level") == "assumption_only":
        return "assumption_documented"
    if scenario.get("evidence_level") == "database_proxy":
        return "proxy_evidence_documented"
    if scenario.get("evidence_level") == "database_exact":
        return "database_evidence_documented"
    if scenario.get("evidence_level") == "literature_parameter":
        return "external_parameter_documented"
    return "evidence_unclear"


def _portfolio_index(portfolio_doc: dict[str, Any]) -> tuple[dict[str, list[str]], dict[str, str]]:
    membership: dict[str, list[str]] = {}
    reasons: dict[str, str] = {}
    for portfolio in portfolio_doc.get("portfolios") or []:
        if not isinstance(portfolio, dict):
            continue
        pid = str(portfolio.get("portfolio_id") or "")
        reasons[pid] = (
            f"{portfolio.get('name')} ({portfolio.get('result_layer')}); "
            f"{str(portfolio.get('calculation_note') or '').rstrip('.')}"
        )
        for item in portfolio.get("items") or []:
            if isinstance(item, dict) and item.get("scenario_id"):
                membership.setdefault(str(item.get("scenario_id")), []).append(pid)
    return membership, reasons


def _flatten_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flat = []
    for row in rows:
        flat.append({
            "scenario_id": row.get("scenario_id"),
            "name": row.get("name"),
            "generated_by": row.get("generated_by"),
            "selection_rationale": row.get("selection_rationale"),
            "row_binding_rationale": row.get("row_binding_rationale"),
            "calculation_inclusion_rationale": row.get("calculation_inclusion_rationale"),
            "downgrade_or_exclusion_rationale": row.get("downgrade_or_exclusion_rationale"),
            "hotspot_basis": row.get("hotspot_basis"),
            "technical_mechanism_rationale": row.get("technical_mechanism_rationale"),
            "calculation_rationale": row.get("calculation_rationale"),
            "parameter_basis": row.get("parameter_basis"),
            "candidate_acceptance_rationale": row.get("candidate_acceptance_rationale"),
            "portfolio_inclusion_reason": row.get("portfolio_inclusion_reason"),
            "boundary_and_proxy_risk": row.get("boundary_and_proxy_risk"),
            "evidence_status": row.get("evidence_status"),
            "evidence_gaps": row.get("evidence_gaps"),
            "source_requirements": row.get("source_requirements"),
            "review_flags": row.get("review_flags"),
            "calculation_status": row.get("calculation_status"),
            "impact_reduction_percent": row.get("impact_reduction_percent"),
        })
    return flat


def _readable_evidence_report(doc: dict[str, Any]) -> str:
    lines = [
        f"# Evidence and Rationale Audit: {doc.get('product_name') or doc.get('case_id')}",
        "",
        "## Evidence Policy",
    ]
    for key, value in (doc.get("evidence_policy") or {}).items():
        lines.append(f"- `{key}`: {value}")
    lines.extend([
        "",
        "## Review Queues",
    ])
    for key, values in (doc.get("review_queues") or {}).items():
        text = ", ".join(f"`{v}`" for v in values) if values else "None"
        lines.append(f"- {key}: {text}")
    lines.extend([
        "",
        "## Scenario Rationales",
    ])
    for row in doc.get("scenario_rationales") or []:
        lines.extend([
            f"### `{row.get('scenario_id')}` {row.get('name')}",
            f"- Selection: {row.get('selection_rationale')}",
            f"- Row binding: {row.get('row_binding_rationale')}",
            f"- Calculation inclusion: {row.get('calculation_inclusion_rationale')}",
            f"- Downgrade/exclusion: {row.get('downgrade_or_exclusion_rationale')}",
            f"- Hotspot basis: {row.get('hotspot_basis')}",
            f"- Mechanism: {row.get('technical_mechanism_rationale')}",
            f"- Calculation: {row.get('calculation_rationale')}",
            f"- Parameters: {row.get('parameter_basis')}",
            f"- Candidate: {row.get('candidate_acceptance_rationale')}",
            f"- Portfolio: {row.get('portfolio_inclusion_reason')}",
            f"- Risk: {row.get('boundary_and_proxy_risk')}",
            f"- Evidence status: `{row.get('evidence_status')}`; review flags: {', '.join(row.get('review_flags') or []) or 'none'}",
            f"- Evidence gaps: {', '.join(row.get('evidence_gaps') or []) or 'none'}",
            f"- Source requirements: {', '.join(row.get('source_requirements') or []) or 'none'}",
            "",
        ])
    return "\n".join(lines)


def _parameter_status(scenario: dict[str, Any], assumption: dict[str, Any]) -> str:
    if _has_named_external_source(scenario) and scenario.get("evidence_level") == "literature_parameter":
        return "externally_sourced"
    if scenario.get("evidence_level") == "literature_parameter":
        return "source_missing"
    return "documented_assumption"


def _has_named_external_source(scenario: dict[str, Any]) -> bool:
    for key in ["sources", "source", "citation", "source_url", "doi", "report"]:
        value = scenario.get(key)
        if value:
            return True
    for assumption in scenario.get("assumptions") or []:
        if isinstance(assumption, dict) and any(assumption.get(k) for k in ["source", "citation", "source_url", "doi"]):
            return True
    for packet in scenario.get("evidence_packets") or []:
        if not isinstance(packet, dict):
            continue
        if packet.get("citation_or_url"):
            return True
        evidence_type = str(packet.get("evidence_type") or "")
        source = str(packet.get("source") or "")
        if evidence_type in {"literature_or_report", "standard_or_epd", "supplier_data"} and source not in {"", "llm_scenario_planner"}:
            return True
    return False


def _is_template_selection_rationale(text: str) -> bool:
    lowered = str(text or "").lower()
    return lowered.startswith("selected because affected baseline flow(s)")


def _scenario_text(scenario: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in [
        "scenario_id",
        "name",
        "description",
        "mechanism",
        "target_scope",
        "target_product",
        "target_material",
        "intervention_level",
    ]:
        value = scenario.get(key)
        if value:
            parts.append(str(value))
    for item in scenario.get("assumptions") or []:
        if isinstance(item, dict):
            for key in ["name", "source_basis", "source_claim", "uncertainty_note"]:
                if item.get(key):
                    parts.append(str(item.get(key)))
    return " ".join(parts).lower()


def _has_any(text: str, needles: list[str]) -> bool:
    return any(needle in text for needle in needles)


def _top_affected_records(records: list[dict[str, Any]], *, limit: int = 3) -> list[dict[str, Any]]:
    return sorted(
        [r for r in records if isinstance(r, dict)],
        key=lambda r: float(r.get("impact_share") or 0),
        reverse=True,
    )[:limit]


def _records_share(records: list[dict[str, Any]]) -> float:
    total = 0.0
    for record in records:
        try:
            total += float(record.get("impact_share") or 0)
        except Exception:
            continue
    return total


def _top_record_phrase(records: list[dict[str, Any]], *, limit: int | None = None) -> str:
    if limit is not None:
        records = _top_affected_records(records, limit=limit)
    if not records:
        return "no directly bound foreground hotspot"
    pieces = []
    for record in records:
        pieces.append(
            f"{record.get('record_id')} {record.get('flow_name')} "
            f"({_fmt_percent(record.get('impact_share'), already_fraction=True)})"
        )
    return "; ".join(pieces)


def _record_summary(record: dict[str, Any]) -> str:
    return (
        f"{record.get('record_id')} {record.get('flow_name')} "
        f"({record.get('amount')} {record.get('unit')}; provider={record.get('provider_name')} | "
        f"{record.get('reference_product')} | {record.get('provider_location')})"
    )


def _candidate_text(candidate: dict[str, Any]) -> str:
    return " | ".join(
        str(candidate.get(k) or "")
        for k in ["name", "reference_product", "location"]
        if candidate.get(k) not in (None, "")
    )


def _result_summary(result: dict[str, Any]) -> str:
    if result.get("calculation_status") != "computed":
        return f"Not computed: {result.get('not_computed_reason') or 'no result'}."
    return (
        f"Computed reduction {_fmt_percent(result.get('impact_reduction_percent'))}; "
        f"optimized total impact {_fmt_num(result.get('optimized_total_impact'))}; "
        f"basis={result.get('calculation_basis')}."
    )


def _count_by(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = row.get(key)
        label = "missing" if value in (None, "") else str(value)
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def _fmt_percent(value: Any, *, already_fraction: bool = False) -> str:
    if value in (None, ""):
        return "n/a"
    try:
        number = float(value)
        if already_fraction:
            number *= 100.0
        return f"{number:.2f}%"
    except (TypeError, ValueError):
        return str(value)


def _fmt_num(value: Any) -> str:
    if value in (None, ""):
        return "n/a"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)

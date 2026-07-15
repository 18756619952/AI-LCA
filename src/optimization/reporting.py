from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .io import verbose_report_outputs_enabled, write_csv, write_json
from src.runtime_settings import effective_formal_runtime_settings


def write_reports(
    *,
    case_model: dict[str, Any],
    scenario_doc: dict[str, Any],
    contracts_doc: dict[str, Any],
    mapping_doc: dict[str, Any],
    results_doc: dict[str, Any],
    portfolio_doc: dict[str, Any],
    evidence_doc: dict[str, Any] | None = None,
    compliance_doc: dict[str, Any] | None = None,
    relationships_doc: dict[str, Any] | None = None,
    interval_doc: dict[str, Any] | None = None,
    output_dir: Path,
    write_paper_audit: bool = True,
) -> dict[str, Any]:
    report_dir = output_dir / "07_report"
    contracts_by_sid = {c.get("scenario_id"): c for c in contracts_doc.get("contracts") or [] if isinstance(c, dict)}
    results_by_sid = {r.get("scenario_id"): r for r in results_doc.get("results") or [] if isinstance(r, dict)}
    scenarios = [
        s for s in scenario_doc.get("scenarios") or []
        if isinstance(s, dict)
        and not _is_invalid_materialization_shell_for_report(
            scenario=s,
            contract=contracts_by_sid.get(s.get("scenario_id"), {}),
            result=results_by_sid.get(s.get("scenario_id"), {}),
        )
    ]
    mappings_by_cid = {m.get("contract_id"): m for m in mapping_doc.get("mappings") or [] if isinstance(m, dict)}
    rationales_by_sid = {
        r.get("scenario_id"): r
        for r in (evidence_doc or {}).get("scenario_rationales", [])
        if isinstance(r, dict)
    }
    compliance_by_sid = {
        r.get("scenario_id"): r for r in (compliance_doc or {}).get("rows", []) if isinstance(r, dict)
    }
    relationship_by_sid = {
        r.get("scenario_id"): r for r in (relationships_doc or {}).get("rows", []) if isinstance(r, dict)
    }
    interval_membership = _interval_membership(interval_doc or {})

    matrix_rows = []
    assumption_rows = []
    for scenario in scenarios:
        if not isinstance(scenario, dict):
            continue
        rationale = rationales_by_sid.get(scenario.get("scenario_id"), {})
        contract = contracts_by_sid.get(scenario.get("scenario_id"), {})
        mapping = mappings_by_cid.get(contract.get("contract_id"), {})
        result = results_by_sid.get(scenario.get("scenario_id"), {})
        compliance = compliance_by_sid.get(scenario.get("scenario_id"), {})
        relationship = relationship_by_sid.get(scenario.get("scenario_id"), {})
        calculation_status = result.get("calculation_status")
        not_computed_reason = ""
        if calculation_status != "computed":
            not_computed_reason = result.get("not_computed_reason") or contract.get("not_computable_reason") or mapping.get("reason") or ""
        matrix_rows.append({
            "scenario_id": scenario.get("scenario_id"),
            "name": scenario.get("name"),
            "intervention_level": scenario.get("intervention_level"),
            "target_scope": scenario.get("target_scope") or contract.get("target_scope"),
            "target_product": scenario.get("target_product") or contract.get("target_product"),
            "target_material": scenario.get("target_material") or contract.get("target_material"),
            "opportunity_family_id": scenario.get("opportunity_family_id") or contract.get("opportunity_family_id") or relationship.get("opportunity_family_id"),
            "opportunity_review_status": scenario.get("opportunity_review_status"),
            "opportunity_review_rationale": scenario.get("opportunity_review_rationale"),
            "mechanism": scenario.get("mechanism"),
            "calculation_mode": scenario.get("calculation_mode"),
            "contract_type": contract.get("contract_type"),
            "evidence_level": scenario.get("evidence_level"),
            "result_layer": scenario.get("result_layer"),
            "boundary_risk": scenario.get("boundary_risk"),
            "mapping_status": mapping.get("status"),
            "calculation_status": result.get("calculation_status"),
            "contract_id": contract.get("contract_id"),
            "accepted_candidate_count": mapping.get("accepted_candidate_count"),
            "selected_candidate_name": (result.get("selected_candidate") or {}).get("name") if isinstance(result.get("selected_candidate"), dict) else "",
            "selected_candidate_reference_product": (result.get("selected_candidate") or {}).get("reference_product") if isinstance(result.get("selected_candidate"), dict) else "",
            "selected_candidate_location": (result.get("selected_candidate") or {}).get("location") if isinstance(result.get("selected_candidate"), dict) else "",
            "mapping_reason": mapping.get("reason"),
            "impact_reduction_percent": result.get("impact_reduction_percent"),
            "not_computed_reason": not_computed_reason,
            "headline_eligibility": compliance.get("headline_eligibility"),
            "functional_unit_consistency": compliance.get("functional_unit_consistency"),
            "system_boundary_consistency": compliance.get("system_boundary_consistency"),
            "allocation_consistency": compliance.get("allocation_consistency"),
            "functional_equivalence": compliance.get("functional_equivalence"),
            "boundary_change_type": compliance.get("boundary_change_type"),
            "relationship_type": relationship.get("relationship_type"),
            "scenario_family_id": relationship.get("scenario_family_id"),
            "pathway_id": relationship.get("pathway_id"),
            "interval_membership": interval_membership.get(scenario.get("scenario_id"), []),
            "parameter_source_type": result.get("parameter_source_type") or contract.get("parameter_source_type"),
            "parameter_source_claim": result.get("parameter_source_claim") or contract.get("parameter_source_claim"),
            "parameter_verification_status": result.get("parameter_verification_status") or contract.get("parameter_verification_status"),
            "human_review_required": result.get("human_review_required") if result.get("human_review_required") is not None else contract.get("human_review_required"),
            "uncertainty_note": result.get("uncertainty_note") or contract.get("uncertainty_note"),
            "high_leverage_flags": _result_high_leverage_flags(result, interval_doc or {}, scenario.get("scenario_id")),
            "selection_rationale": _first_text(rationale.get("selection_rationale"), scenario.get("selection_rationale")),
            "selection_rationale_source": rationale.get("selection_rationale_source") or _rationale_source(scenario),
            "llm_selection_rationale": rationale.get("llm_selection_rationale") or _llm_selection_rationale(scenario),
            "hotspot_basis": _first_text(scenario.get("hotspot_basis"), rationale.get("hotspot_basis")),
            "technical_feasibility_rationale": _first_text(
                scenario.get("technical_feasibility_rationale"),
                rationale.get("technical_mechanism_rationale"),
            ),
            "parameter_basis": _first_text(scenario.get("parameter_basis"), rationale.get("parameter_basis")),
            "evidence_status": rationale.get("evidence_status"),
            "evidence_packets": scenario.get("evidence_packets") or rationale.get("evidence_packets") or [],
            "llm_evidence_packets": rationale.get("llm_evidence_packets") or scenario.get("evidence_packets") or [],
            "evidence_gaps": scenario.get("evidence_gaps") or rationale.get("evidence_gaps") or [],
            "source_requirements": scenario.get("source_requirements") or rationale.get("source_requirements") or [],
            "review_flags": rationale.get("review_flags") or [],
        })
        for assumption in scenario.get("assumptions") or []:
            if isinstance(assumption, dict):
                assumption_rows.append({"scenario_id": scenario.get("scenario_id"), **assumption})

    verbose = verbose_report_outputs_enabled()
    if verbose:
        write_json(report_dir / "scenario_matrix.json", {"rows": matrix_rows})
        write_csv(report_dir / "scenario_matrix.csv", matrix_rows)
        write_json(report_dir / "opportunity_space.json", {"rows": scenario_doc.get("opportunity_space") or []})
        write_csv(report_dir / "opportunity_space.csv", _flatten_opportunities(scenario_doc.get("opportunity_space") or []))
        write_json(report_dir / "opportunity_reviews.json", {"rows": scenario_doc.get("opportunity_reviews") or []})
        write_csv(report_dir / "opportunity_reviews.csv", scenario_doc.get("opportunity_reviews") or [])
        write_json(report_dir / "computed_results.json", results_doc)
        write_csv(report_dir / "computed_results.csv", _flatten_results(results_doc.get("results") or []))
        write_json(report_dir / "mapping_audit.json", mapping_doc)
        write_csv(report_dir / "mapping_audit.csv", _flatten_mappings(mapping_doc.get("mappings") or []))
        write_json(report_dir / "assumption_register.json", {"rows": assumption_rows})
        write_csv(report_dir / "assumption_register.csv", assumption_rows)
        if compliance_doc:
            write_json(report_dir / "methodology_compliance.json", compliance_doc)
        if relationships_doc:
            write_json(report_dir / "strategy_relationships.json", relationships_doc)
        if interval_doc:
            write_json(report_dir / "optimization_intervals.json", interval_doc)
    summary_audit = _summary_audit(
        case_model=case_model,
        scenario_doc=scenario_doc,
        contracts_doc=contracts_doc,
        mapping_doc=mapping_doc,
        results_doc=results_doc,
        portfolio_doc=portfolio_doc,
        evidence_doc=evidence_doc or {},
        compliance_doc=compliance_doc or {},
        relationships_doc=relationships_doc or {},
        interval_doc=interval_doc or {},
        matrix_rows=matrix_rows,
    )
    if verbose:
        write_json(report_dir / "optimization_summary_audit.json", summary_audit)
        write_csv(report_dir / "optimization_summary_audit.csv", summary_audit["scenario_audit_rows"])
        (report_dir / "optimization_readable_audit.md").write_text(
            _readable_audit(case_model=case_model, summary_audit=summary_audit),
            encoding="utf-8",
        )
        write_csv(report_dir / "optimization_readable_audit.csv", _compact_audit_rows(summary_audit["scenario_audit_rows"]))
    paper_audit_outputs = {}
    if write_paper_audit:
        paper_audit_outputs = write_paper_audit_report(
            case_model=case_model,
            scenario_doc=scenario_doc,
            contracts_doc=contracts_doc,
            mapping_doc=mapping_doc,
            results_doc=results_doc,
            portfolio_doc=portfolio_doc,
            evidence_doc=evidence_doc or {},
            compliance_doc=compliance_doc or {},
            relationships_doc=relationships_doc or {},
            interval_doc=interval_doc or {},
            output_dir=output_dir,
        )
    interval_doc_for_report = dict(interval_doc or {})
    interval_doc_for_report["opportunity_reviews"] = scenario_doc.get("opportunity_reviews") or []
    md = _technical_report(case_model, matrix_rows, portfolio_doc, compliance_doc or {}, relationships_doc or {}, interval_doc_for_report, language="en")
    md_zh = _technical_report(case_model, matrix_rows, portfolio_doc, compliance_doc or {}, relationships_doc or {}, interval_doc_for_report, language="zh")
    if verbose:
        (report_dir / "technical_optimization_report.md").write_text(md, encoding="utf-8")
        (report_dir / "technical_optimization_report_zh.md").write_text(md_zh, encoding="utf-8")
    outputs = {
        **paper_audit_outputs,
    }
    if verbose:
        outputs.update({
            "technical_report": str(report_dir / "technical_optimization_report.md"),
            "technical_report_zh": str(report_dir / "technical_optimization_report_zh.md"),
            "scenario_matrix_json": str(report_dir / "scenario_matrix.json"),
            "opportunity_space_json": str(report_dir / "opportunity_space.json"),
            "opportunity_reviews_json": str(report_dir / "opportunity_reviews.json"),
            "computed_results_json": str(report_dir / "computed_results.json"),
            "mapping_audit_json": str(report_dir / "mapping_audit.json"),
            "assumption_register_json": str(report_dir / "assumption_register.json"),
            "methodology_compliance_json": str(report_dir / "methodology_compliance.json"),
            "strategy_relationships_json": str(report_dir / "strategy_relationships.json"),
            "optimization_intervals_json": str(report_dir / "optimization_intervals.json"),
            "combined_pathway_results_json": str(report_dir / "combined_pathway_results.json"),
            "evidence_rationale_json": str(report_dir / "evidence_rationale.json"),
            "evidence_rationale_csv": str(report_dir / "evidence_rationale.csv"),
            "evidence_rationale_readable_md": str(report_dir / "evidence_rationale_readable.md"),
            "evidence_register_json": str(report_dir / "evidence_register.json"),
            "parameter_interval_register_json": str(report_dir / "parameter_interval_register.json"),
            "strategy_resolution_audit_json": str(report_dir / "strategy_resolution_audit.json"),
            "strategy_resolution_audit_csv": str(report_dir / "strategy_resolution_audit.csv"),
            "optimization_summary_audit_json": str(report_dir / "optimization_summary_audit.json"),
            "optimization_summary_audit_csv": str(report_dir / "optimization_summary_audit.csv"),
            "optimization_readable_audit_md": str(report_dir / "optimization_readable_audit.md"),
            "optimization_readable_audit_csv": str(report_dir / "optimization_readable_audit.csv"),
        })
    summary = {
        "schema_version": "baseline_driven_optimization_report_summary_v2",
        "case_id": case_model.get("case_id"),
        "report_dir": str(report_dir),
        "scenario_count": len(matrix_rows),
        "computed_count": sum(1 for r in matrix_rows if r.get("calculation_status") == "computed"),
        "not_computed_count": summary_audit.get("not_computed_count"),
        "headline_results": summary_audit.get("headline_interval_summary") or interval_doc_for_report.get("intervals") or [],
        "portfolio_summary": summary_audit.get("portfolio_summary") or [],
        "report_output_mode": "verbose" if verbose else "compact",
        "formal_runtime_settings": effective_formal_runtime_settings(),
        "full_pipeline_runtime": summary_audit.get("full_pipeline_runtime") or {},
        "baseline_stage_runtime": summary_audit.get("baseline_stage_runtime") or {},
        "optimization_stage_runtime": summary_audit.get("optimization_stage_runtime") or {},
        "full_pipeline_token_usage": summary_audit.get("full_pipeline_token_usage") or {},
        "baseline_stage_token_usage": summary_audit.get("baseline_stage_token_usage") or {},
        "optimization_stage_token_usage": summary_audit.get("optimization_stage_token_usage") or {},
        "runtime": {
            "full_pipeline": summary_audit.get("full_pipeline_runtime") or {},
            "baseline_stage": summary_audit.get("baseline_stage_runtime") or {},
            "optimization_stage": summary_audit.get("optimization_stage_runtime") or {},
        },
        "token_usage": {
            "full_pipeline": summary_audit.get("full_pipeline_token_usage") or {},
            "baseline_stage": summary_audit.get("baseline_stage_token_usage") or {},
            "optimization_stage": summary_audit.get("optimization_stage_token_usage") or {},
        },
        "outputs": outputs,
    }
    write_json(report_dir / "report_summary.json", summary)
    return summary


def write_paper_audit_report(
    *,
    case_model: dict[str, Any],
    scenario_doc: dict[str, Any],
    contracts_doc: dict[str, Any],
    mapping_doc: dict[str, Any],
    results_doc: dict[str, Any],
    portfolio_doc: dict[str, Any],
    evidence_doc: dict[str, Any] | None = None,
    compliance_doc: dict[str, Any] | None = None,
    relationships_doc: dict[str, Any] | None = None,
    interval_doc: dict[str, Any] | None = None,
    output_dir: Path,
    pipeline_audit: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Write a consolidated, paper-oriented audit package.

    This is deliberately a read-only aggregation over existing stage artifacts.
    It should not decide strategy eligibility or mutate calculation results.
    """
    report_dir = output_dir / "07_report"
    report_dir.mkdir(parents=True, exist_ok=True)
    audit = _paper_audit_doc(
        case_model=case_model,
        scenario_doc=scenario_doc,
        contracts_doc=contracts_doc,
        mapping_doc=mapping_doc,
        results_doc=results_doc,
        portfolio_doc=portfolio_doc,
        evidence_doc=evidence_doc or {},
        compliance_doc=compliance_doc or {},
        relationships_doc=relationships_doc or {},
        interval_doc=interval_doc or {},
        output_dir=output_dir,
        pipeline_audit=pipeline_audit,
    )
    md_path = report_dir / "paper_audit_report.md"
    json_path = report_dir / "paper_audit_report.json"
    rows_csv_path = report_dir / "paper_audit_rows.csv"
    strategies_csv_path = report_dir / "paper_audit_strategies.csv"
    write_json(json_path, audit)
    write_csv(rows_csv_path, audit["baseline_row_audit"])
    write_csv(strategies_csv_path, audit["strategy_audit_rows"])
    md_path.write_text(_paper_audit_markdown(audit), encoding="utf-8")
    return {
        "paper_audit_report_md": str(md_path),
        "paper_audit_report_json": str(json_path),
        "paper_audit_rows_csv": str(rows_csv_path),
        "paper_audit_strategies_csv": str(strategies_csv_path),
    }


def refresh_paper_audit_runtime(output_dir: Path) -> dict[str, Any]:
    """Refresh paper report runtime/token fields after the outer full pipeline summary exists."""
    report_dir = output_dir / "07_report"
    json_path = report_dir / "paper_audit_report.json"
    md_path = report_dir / "paper_audit_report.md"
    audit = _read_optional_json(json_path)
    if not audit:
        return {
            "status": "skipped",
            "reason": "paper_audit_report_json_missing",
            "path": str(json_path),
        }

    optimization_audit = _read_optional_json(output_dir / "optimization_audit.json")
    source_optimization_audit = _read_optional_json(_find_referenced_optimization_audit_path(audit=audit))
    full_summary_path = _find_full_pipeline_summary_path(output_dir=output_dir, audit=audit)
    full_summary = _read_optional_json(full_summary_path) if full_summary_path else {}
    if audit.get("optimization_stage_runtime") is None:
        audit["optimization_stage_runtime"] = audit.get("runtime") or _runtime_summary(optimization_audit)
    baseline_runtime = _baseline_runtime_summary(optimization_audit)
    if baseline_runtime.get("available"):
        audit["baseline_stage_runtime"] = baseline_runtime
    full_runtime = _full_pipeline_runtime_summary(full_summary)
    if not full_runtime.get("available"):
        full_runtime = _combined_runtime_summary(baseline_runtime, audit.get("optimization_stage_runtime") or {})
    if full_runtime.get("available"):
        if full_summary_path:
            full_runtime["source_path"] = str(full_summary_path)
        audit["full_pipeline_runtime"] = full_runtime
    optimization_token_usage = _token_usage_summary(
        output_dir=output_dir,
        pipeline_audit=full_summary or optimization_audit,
        stage_filter="run_optimization_stage",
    )
    if not optimization_token_usage.get("call_count") and source_optimization_audit:
        optimization_token_usage = _token_usage_summary(
            output_dir=output_dir,
            pipeline_audit=source_optimization_audit,
            stage_filter="run_optimization_stage",
        )
        if optimization_token_usage.get("call_count"):
            optimization_token_usage["note"] = (
                "Token usage was recovered from the source optimization run referenced by this report-only artifact."
            )
    baseline_token_usage = _baseline_token_usage_summary(output_dir=output_dir, pipeline_audit=optimization_audit)
    if not baseline_token_usage.get("call_count"):
        baseline_manifest = _baseline_manifest_from_source(optimization_audit)
        if baseline_manifest:
            fallback_baseline_usage = _fallback_baseline_token_usage_summary(
                output_dir=output_dir,
                audit=optimization_audit,
                manifest=baseline_manifest,
            )
            if fallback_baseline_usage.get("call_count"):
                fallback_baseline_usage["source"] = "baseline_usage_fallback_report_refresh"
                baseline_token_usage = fallback_baseline_usage
    full_token_usage = _combined_token_usage(baseline_token_usage, optimization_token_usage)
    audit["optimization_stage_token_usage"] = optimization_token_usage
    audit["baseline_stage_token_usage"] = baseline_token_usage if baseline_token_usage.get("call_count") else audit.get("baseline_stage_token_usage", {})
    audit["full_pipeline_token_usage"] = full_token_usage if full_token_usage.get("call_count") else audit.get("full_pipeline_token_usage", {})
    audit["token_usage"] = audit["full_pipeline_token_usage"] or optimization_token_usage
    write_json(json_path, audit)
    md_path.write_text(_paper_audit_markdown(audit), encoding="utf-8")
    _refresh_report_summary_runtime_and_tokens(report_dir=report_dir, audit=audit)
    return {
        "status": "ok",
        "paper_audit_report_md": str(md_path),
        "paper_audit_report_json": str(json_path),
        "full_pipeline_runtime_available": bool(full_runtime.get("available")),
        "full_pipeline_summary_path": str(full_summary_path) if full_summary_path else "",
    }


def _paper_audit_doc(
    *,
    case_model: dict[str, Any],
    scenario_doc: dict[str, Any],
    contracts_doc: dict[str, Any],
    mapping_doc: dict[str, Any],
    results_doc: dict[str, Any],
    portfolio_doc: dict[str, Any],
    evidence_doc: dict[str, Any],
    compliance_doc: dict[str, Any],
    relationships_doc: dict[str, Any],
    interval_doc: dict[str, Any],
    output_dir: Path,
    pipeline_audit: dict[str, Any] | None,
) -> dict[str, Any]:
    raw_scenarios_by_sid = {
        str(s.get("scenario_id") or ""): s
        for s in scenario_doc.get("scenarios") or []
        if isinstance(s, dict)
    }
    contracts_by_sid = {
        str(c.get("scenario_id") or ""): c
        for c in contracts_doc.get("contracts") or []
        if isinstance(c, dict)
    }
    mappings_by_cid = {
        str(m.get("contract_id") or ""): m
        for m in mapping_doc.get("mappings") or []
        if isinstance(m, dict)
    }
    results_by_sid = {
        str(r.get("scenario_id") or ""): r
        for r in results_doc.get("results") or []
        if isinstance(r, dict)
    }
    scenarios_by_sid = {
        sid: scenario for sid, scenario in raw_scenarios_by_sid.items()
        if not _is_invalid_materialization_shell_for_report(
            scenario=scenario,
            contract=contracts_by_sid.get(sid, {}),
            result=results_by_sid.get(sid, {}),
        )
    }
    rationales_by_sid = {
        str(r.get("scenario_id") or ""): r
        for r in evidence_doc.get("scenario_rationales") or []
        if isinstance(r, dict)
    }
    opportunity_reviews_by_family, opportunity_reviews_by_sid = _opportunity_review_indexes(scenario_doc)
    compliance_by_sid = {
        str(r.get("scenario_id") or ""): r
        for r in compliance_doc.get("rows") or []
        if isinstance(r, dict)
    }
    relationship_by_sid = {
        str(r.get("scenario_id") or ""): r
        for r in relationships_doc.get("rows") or []
        if isinstance(r, dict)
    }
    interval_membership = _interval_membership(interval_doc)
    interval_item_by_sid = _interval_items_by_sid(interval_doc)
    computed_not_headline_by_sid = _computed_not_headline_by_sid(interval_doc)
    baseline_row_audit = _paper_baseline_row_audit(
        case_model=case_model,
        scenarios_by_sid=scenarios_by_sid,
        contracts_by_sid=contracts_by_sid,
        mappings_by_cid=mappings_by_cid,
        results_by_sid=results_by_sid,
        compliance_by_sid=compliance_by_sid,
        interval_membership=interval_membership,
        interval_item_by_sid=interval_item_by_sid,
    )
    strategy_rows = []
    for sid, scenario in scenarios_by_sid.items():
        contract = contracts_by_sid.get(sid, {})
        mapping = mappings_by_cid.get(str(contract.get("contract_id") or ""), {})
        result = results_by_sid.get(sid, {})
        compliance = compliance_by_sid.get(sid, {})
        relationship = relationship_by_sid.get(sid, {})
        rationale = rationales_by_sid.get(sid, {})
        opportunity_review = _linked_opportunity_review(
            scenario=scenario,
            relationship=relationship,
            opportunity_reviews_by_family=opportunity_reviews_by_family,
            opportunity_reviews_by_sid=opportunity_reviews_by_sid,
        )
        strategy_rows.append(_paper_strategy_row(
            scenario=scenario,
            contract=contract,
            mapping=mapping,
            result=result,
            compliance=compliance,
            relationship=relationship,
            rationale=rationale,
            case_model=case_model,
            interval_membership=interval_membership.get(sid, []),
            interval_items=interval_item_by_sid.get(sid, []),
            computed_not_headline=computed_not_headline_by_sid.get(sid, {}),
            opportunity_review=opportunity_review,
        ))
    summary_audit = _summary_audit(
        case_model=case_model,
        scenario_doc={"scenarios": list(scenarios_by_sid.values()), **{k: v for k, v in scenario_doc.items() if k != "scenarios"}},
        contracts_doc=contracts_doc,
        mapping_doc=mapping_doc,
        results_doc=results_doc,
        portfolio_doc=portfolio_doc,
        evidence_doc=evidence_doc,
        compliance_doc=compliance_doc,
        relationships_doc=relationships_doc,
        interval_doc=interval_doc,
        matrix_rows=strategy_rows,
    )
    optimization_token_usage = _token_usage_summary(
        output_dir=output_dir,
        pipeline_audit=pipeline_audit,
        stage_filter="run_optimization_stage",
    )
    baseline_token_usage = _baseline_token_usage_summary(output_dir=output_dir, pipeline_audit=pipeline_audit)
    full_token_usage = _combined_token_usage(baseline_token_usage, optimization_token_usage)
    optimization_runtime = _runtime_summary(pipeline_audit)
    baseline_runtime = _baseline_runtime_summary(pipeline_audit)
    full_runtime = _full_pipeline_runtime_summary(_read_optional_json(output_dir / "07_report" / "full_pipeline_summary.json"))
    if not full_runtime.get("available"):
        full_runtime = _combined_runtime_summary(baseline_runtime, optimization_runtime)
    runtime = full_runtime if full_runtime.get("available") else optimization_runtime
    return {
        "schema_version": "paper_ready_optimization_audit_v1",
        "case": {
            "case_id": case_model.get("case_id"),
            "product_name": case_model.get("product_name"),
            "functional_unit": case_model.get("functional_unit"),
            "system_boundary": case_model.get("system_boundary"),
            "baseline_total_impact": case_model.get("baseline_total_impact"),
            "impact_unit": case_model.get("impact_unit"),
            "impact_method": case_model.get("impact_method"),
            "source_full_pipeline": (pipeline_audit or {}).get("source_full_pipeline") or "",
            "output_dir": str(output_dir),
        },
        "runtime": runtime,
        "formal_runtime_settings": (pipeline_audit or {}).get("formal_runtime_settings") or effective_formal_runtime_settings(),
        "optimization_stage_runtime": optimization_runtime,
        "baseline_stage_runtime": baseline_runtime if baseline_runtime.get("available") else {},
        "full_pipeline_runtime": full_runtime if full_runtime.get("available") else {},
        "token_usage": full_token_usage if full_token_usage.get("call_count") else optimization_token_usage,
        "optimization_stage_token_usage": optimization_token_usage,
        "baseline_stage_token_usage": baseline_token_usage if baseline_token_usage.get("call_count") else {},
        "full_pipeline_token_usage": full_token_usage if full_token_usage.get("call_count") else {},
        "headline_intervals": interval_doc.get("intervals") or [],
        "headline_results": summary_audit.get("headline_interval_summary") or interval_doc.get("intervals") or [],
        "combined_pathways": interval_doc.get("combined_pathways") or [],
        "computed_but_not_headline_items": interval_doc.get("computed_but_not_headline_items") or [],
        "scenario_count": summary_audit.get("scenario_count"),
        "computed_count": summary_audit.get("computed_count"),
        "not_computed_count": summary_audit.get("not_computed_count"),
        "counts": summary_audit.get("counts") or {},
        "portfolio_summary": summary_audit.get("portfolio_summary") or [],
        "baseline_row_audit": baseline_row_audit,
        "strategy_audit_rows": strategy_rows,
        "opportunity_space": scenario_doc.get("opportunity_space") or [],
        "opportunity_reviews": scenario_doc.get("opportunity_reviews") or [],
        "diagnostic_portfolios": portfolio_doc.get("portfolios") or [],
        "review_queues": _paper_review_queues(strategy_rows),
        "audit_policy": {
            "fact_source": "Baseline snapshot is the only factual source for foreground records, providers, baseline LCIA, and hotspot shares.",
            "headline_result": "Conservative / central / ambitious intervals are based on combined pathway LCIA recalculation.",
            "evidence_verification": "External DOI/URL/report/standard/EPD/supplier claims are recorded as claims; truth verification is not performed by the system.",
            "row_raw_data": "Large raw baseline record payloads are intentionally not duplicated here; use 01_case_model/case_model.json for full raw objects.",
        },
    }


def _paper_baseline_row_audit(
    *,
    case_model: dict[str, Any],
    scenarios_by_sid: dict[str, dict[str, Any]],
    contracts_by_sid: dict[str, dict[str, Any]],
    mappings_by_cid: dict[str, dict[str, Any]],
    results_by_sid: dict[str, dict[str, Any]],
    compliance_by_sid: dict[str, dict[str, Any]],
    interval_membership: dict[str, list[str]],
    interval_item_by_sid: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    selected_hotspots = {str(x) for x in case_model.get("selected_hotspot_record_ids") or []}
    hotspot_rank = {
        str(h.get("record_id") or ""): idx + 1
        for idx, h in enumerate(case_model.get("hotspots") or [])
        if isinstance(h, dict)
    }
    affected_by_record: dict[str, list[str]] = {}
    for sid, scenario in scenarios_by_sid.items():
        contract = contracts_by_sid.get(sid, {})
        result = results_by_sid.get(sid, {})
        for rid in _effective_affected_record_ids(scenario=scenario, contract=contract, result=result):
            affected_by_record.setdefault(str(rid), []).append(sid)

    rows: list[dict[str, Any]] = []
    for record in case_model.get("records") or []:
        if not isinstance(record, dict):
            continue
        rid = str(record.get("record_id") or "")
        linked_strategy_ids = affected_by_record.get(rid, [])
        linked_strategy_summaries = []
        linked_interval_membership: list[str] = []
        for sid in linked_strategy_ids:
            scenario = scenarios_by_sid.get(sid, {})
            contract = contracts_by_sid.get(sid, {})
            mapping = mappings_by_cid.get(str(contract.get("contract_id") or ""), {})
            result = results_by_sid.get(sid, {})
            compliance = compliance_by_sid.get(sid, {})
            for interval in interval_membership.get(sid, []):
                if interval not in linked_interval_membership:
                    linked_interval_membership.append(interval)
            linked_strategy_summaries.append({
                "scenario_id": sid,
                "name": scenario.get("name"),
                "calculation_mode": scenario.get("calculation_mode") or contract.get("calculation_mode"),
                "calculation_status": result.get("calculation_status") or contract.get("computability_status"),
                "headline_eligibility": compliance.get("headline_eligibility"),
                "impact_reduction_percent": result.get("impact_reduction_percent"),
                "headline_reduction_summary": _headline_reduction_summary(
                    _interval_application_summary(interval_item_by_sid.get(sid, [])),
                    result,
                ),
                "mapping_status": mapping.get("status"),
                "mapping_reason": mapping.get("reason"),
            })
        provider = _record_provider(record)
        quality = _record_mapping_quality(record)
        rows.append({
            "record_id": rid,
            "flow_name": record.get("flow_name"),
            "stage": record.get("stage"),
            "flow_type": record.get("flow_type"),
            "flow_class": record.get("flow_class"),
            "amount": record.get("amount"),
            "converted_amount": record.get("converted_amount"),
            "unit": record.get("unit"),
            "provider_name": provider.get("name"),
            "provider_reference_product": provider.get("reference_product"),
            "provider_location": provider.get("location"),
            "provider_unit": provider.get("unit"),
            "provider_id": provider.get("id"),
            "baseline_mapping_quality": quality.get("mapping_quality"),
            "baseline_mapping_decision": quality.get("decision"),
            "baseline_risk_level": quality.get("risk_level"),
            "baseline_review_required": quality.get("review_required"),
            "impact": record.get("impact"),
            "impact_share_percent": _as_percent(record.get("impact_share")),
            "is_hotspot": rid in selected_hotspots or rid in hotspot_rank,
            "hotspot_rank": hotspot_rank.get(rid),
            "linked_strategy_count": len(linked_strategy_ids),
            "linked_strategy_ids": linked_strategy_ids,
            "linked_interval_membership": linked_interval_membership,
            "linked_strategy_summaries": linked_strategy_summaries,
        })
    return rows


def _paper_strategy_row(
    *,
    scenario: dict[str, Any],
    contract: dict[str, Any],
    mapping: dict[str, Any],
    result: dict[str, Any],
    compliance: dict[str, Any],
    relationship: dict[str, Any],
    rationale: dict[str, Any],
    case_model: dict[str, Any],
    interval_membership: list[str],
    interval_items: list[dict[str, Any]],
    computed_not_headline: dict[str, Any] | None = None,
    opportunity_review: dict[str, Any] | None = None,
) -> dict[str, Any]:
    records_by_id = {
        str(r.get("record_id") or ""): r
        for r in case_model.get("records") or []
        if isinstance(r, dict)
    }
    initial_affected_record_ids = [str(x) for x in (scenario.get("affected_record_ids") or []) if x not in (None, "")]
    affected_record_ids = _effective_affected_record_ids(scenario=scenario, contract=contract, result=result)
    affected_records = [records_by_id.get(rid, {}) for rid in affected_record_ids]
    final_binding_note = _binding_update_note_for_report(
        initial_ids=initial_affected_record_ids,
        final_ids=affected_record_ids,
        records_by_id=records_by_id,
    )
    selected_candidate = result.get("selected_candidate") if isinstance(result.get("selected_candidate"), dict) else {}
    accepted_candidates = mapping.get("accepted_candidates") if isinstance(mapping.get("accepted_candidates"), list) else []
    first_accepted = accepted_candidates[0] if accepted_candidates and isinstance(accepted_candidates[0], dict) else {}
    not_computed_reason = (
        result.get("not_computed_reason")
        or contract.get("not_computable_reason")
        or mapping.get("reason")
        or scenario.get("not_computable_reason")
        or ""
    )
    opportunity_review = opportunity_review or {}
    opportunity_rationale = (
        rationale.get("opportunity_selection_rationale")
        or opportunity_review.get("rationale")
        or scenario.get("opportunity_review_rationale")
        or ""
    )
    opportunity_source = (
        rationale.get("opportunity_rationale_source")
        or ("llm_opportunity_review" if opportunity_rationale else "system_fallback")
    )
    if not opportunity_rationale:
        deterministic = _deterministic_database_rationale_for_report(
            scenario=scenario,
            affected_records=affected_records,
            contract=contract,
            mapping=mapping,
            compliance=compliance,
        )
        if deterministic:
            opportunity_rationale = deterministic
            opportunity_source = "system_deterministic"
    opportunity_rationale = _append_mapping_update_note_for_report(opportunity_rationale, mapping, result)
    opportunity_rationale = _append_final_binding_note_for_report(opportunity_rationale, final_binding_note)
    scenario_rationale = (
        rationale.get("scenario_selection_rationale")
        or rationale.get("selection_rationale")
        or scenario.get("selection_rationale")
        or opportunity_rationale
        or ""
    )
    scenario_rationale = _append_final_binding_note_for_report(scenario_rationale, final_binding_note)
    scenario_source = (
        rationale.get("scenario_rationale_source")
        or rationale.get("selection_rationale_source")
        or _scenario_rationale_source(scenario, scenario_rationale, opportunity_rationale)
    )
    if scenario_rationale == opportunity_rationale and opportunity_source == "system_deterministic":
        scenario_source = "system_deterministic"
    calculation_or_exclusion = (
        rationale.get("calculation_or_exclusion_rationale")
        or rationale.get("calculation_inclusion_rationale")
        or rationale.get("downgrade_or_exclusion_rationale")
        or ""
    )
    computed_not_headline = computed_not_headline or {}
    return {
        "scenario_id": scenario.get("scenario_id"),
        "name": scenario.get("name"),
        "description": scenario.get("description"),
        "generated_by": scenario.get("generated_by"),
        "materialization_source": scenario.get("generated_by"),
        "intervention_level": scenario.get("intervention_level"),
        "target_scope": scenario.get("target_scope") or contract.get("target_scope"),
        "target_product": scenario.get("target_product") or contract.get("target_product"),
        "target_material": scenario.get("target_material") or contract.get("target_material"),
        "opportunity_family_id": scenario.get("opportunity_family_id") or contract.get("opportunity_family_id"),
        "mechanism": scenario.get("mechanism"),
        "calculation_mode": scenario.get("calculation_mode") or contract.get("calculation_mode"),
        "contract_type": contract.get("contract_type"),
        "computability_status": contract.get("computability_status"),
        "not_computable_reason": contract.get("not_computable_reason"),
        "calculation_status": result.get("calculation_status"),
        "not_computed_reason": "" if result.get("calculation_status") == "computed" else not_computed_reason,
        "calculation_basis": result.get("calculation_basis"),
        "selected_level": result.get("selected_level"),
        "single_scenario_reduction_percent": result.get("impact_reduction_percent"),
        "impact_reduction": result.get("impact_reduction"),
        "impact_reduction_percent": result.get("impact_reduction_percent"),
        "optimized_total_impact": result.get("optimized_total_impact"),
        "baseline_total_impact": result.get("baseline_total_impact") or case_model.get("baseline_total_impact"),
        "affected_baseline_impact": result.get("affected_baseline_impact"),
        "affected_baseline_share_percent": _baseline_share_percent(result.get("affected_baseline_impact"), case_model.get("baseline_total_impact")),
        "evidence_level": scenario.get("evidence_level") or contract.get("evidence_level"),
        "result_layer": scenario.get("result_layer") or contract.get("result_layer"),
        "boundary_risk": scenario.get("boundary_risk") or contract.get("boundary_risk"),
        "headline_eligibility": compliance.get("headline_eligibility"),
        "interval_membership": interval_membership,
        "interval_application_summary": _interval_application_summary(interval_items),
        "headline_reduction_summary": _headline_reduction_summary(_interval_application_summary(interval_items), result),
        "headline_exclusion_reason": computed_not_headline.get("headline_exclusion_reason"),
        "headline_exclusion_explanation": computed_not_headline.get("headline_exclusion_explanation"),
        "relationship_type": relationship.get("relationship_type") or compliance.get("relationship_hint"),
        "scenario_family_id": relationship.get("scenario_family_id") or scenario.get("scenario_family_id"),
        "pathway_id": relationship.get("pathway_id") or scenario.get("pathway_id"),
        "methodology": {
            "functional_unit_consistency": compliance.get("functional_unit_consistency"),
            "system_boundary_consistency": compliance.get("system_boundary_consistency"),
            "allocation_consistency": compliance.get("allocation_consistency"),
            "functional_equivalence": compliance.get("functional_equivalence"),
            "boundary_change_type": compliance.get("boundary_change_type"),
            "review_notes": compliance.get("review_notes"),
            "allocation_assumption": compliance.get("allocation_assumption") or scenario.get("allocation_assumption"),
            "functional_equivalence_claim": compliance.get("functional_equivalence_claim") or scenario.get("functional_equivalence_claim"),
        },
        "affected_record_ids": affected_record_ids,
        "initial_affected_record_ids": initial_affected_record_ids,
        "affected_records": [_paper_affected_record_summary(r) for r in affected_records if r],
        "database_search_terms": scenario.get("database_search_terms") or contract.get("database_search_terms") or [],
        "mapping_status": mapping.get("status"),
        "mapping_reason": mapping.get("reason"),
        "candidate_count": mapping.get("candidate_count"),
        "accepted_candidate_count": mapping.get("accepted_candidate_count"),
        "selected_replacement_name": selected_candidate.get("name") or first_accepted.get("name"),
        "selected_replacement_reference_product": selected_candidate.get("reference_product") or first_accepted.get("reference_product"),
        "selected_replacement_location": selected_candidate.get("location") or first_accepted.get("location"),
        "selected_replacement_unit": selected_candidate.get("unit") or first_accepted.get("unit"),
        "selected_replacement_database": selected_candidate.get("database") or first_accepted.get("database"),
        "selected_replacement_activity_id": selected_candidate.get("activity_id") or first_accepted.get("activity_id"),
        "selected_replacement_accept_reason": selected_candidate.get("accept_reason") or first_accepted.get("accept_reason"),
        "selected_replacement_unit_impact": selected_candidate.get("unit_impact"),
        "baseline_provider_unit_impact": selected_candidate.get("baseline_unit_impact"),
        "replacement_improvement_ratio": selected_candidate.get("improvement_ratio"),
        "accepted_candidates": _candidate_list_compact(accepted_candidates),
        "rejected_candidate_examples": _candidate_list_compact(mapping.get("rejected_candidates") or [], limit=5),
        "assumptions": scenario.get("assumptions") or [],
        "parameter_intervals": (contract.get("parameters") or {}).get("parameter_intervals") or result.get("parameter_intervals") or {},
        "parameter_source_type": result.get("parameter_source_type") or contract.get("parameter_source_type"),
        "parameter_source_claim": result.get("parameter_source_claim") or contract.get("parameter_source_claim"),
        "parameter_verification_status": result.get("parameter_verification_status") or contract.get("parameter_verification_status"),
        "human_review_required": result.get("human_review_required") if result.get("human_review_required") is not None else contract.get("human_review_required"),
        "uncertainty_note": result.get("uncertainty_note") or contract.get("uncertainty_note"),
        "opportunity_selection_rationale": opportunity_rationale,
        "opportunity_rationale_source": opportunity_source,
        "scenario_selection_rationale": scenario_rationale,
        "scenario_rationale_source": scenario_source,
        "calculation_or_exclusion_rationale": calculation_or_exclusion,
        "selection_rationale": scenario_rationale,
        "selection_rationale_source": scenario_source,
        "llm_selection_rationale": rationale.get("llm_selection_rationale") or (scenario_rationale if scenario_source in {"strategy_llm", "opportunity_review_llm_inherited"} else ""),
        "row_binding_rationale": (
            _final_row_binding_rationale(
                affected_records=[r for r in affected_records if r],
                contract=contract,
                result=result,
                final_binding_note=final_binding_note,
            )
            or rationale.get("row_binding_rationale")
            or ""
        ),
        "final_binding_note": final_binding_note,
        "calculation_inclusion_rationale": rationale.get("calculation_inclusion_rationale") or "",
        "downgrade_or_exclusion_rationale": rationale.get("downgrade_or_exclusion_rationale") or "",
        "hotspot_basis": _first_text(scenario.get("hotspot_basis"), rationale.get("hotspot_basis")),
        "technical_feasibility_rationale": _first_text(scenario.get("technical_feasibility_rationale"), rationale.get("technical_mechanism_rationale")),
        "parameter_basis": _first_text(scenario.get("parameter_basis"), rationale.get("parameter_basis")),
        "evidence_status": rationale.get("evidence_status"),
        "evidence_packets": scenario.get("evidence_packets") or rationale.get("evidence_packets") or [],
        "llm_evidence_packets": rationale.get("llm_evidence_packets") or [],
        "evidence_gaps": scenario.get("evidence_gaps") or rationale.get("evidence_gaps") or [],
        "source_requirements": scenario.get("source_requirements") or rationale.get("source_requirements") or [],
        "source_claims": _source_claims_from_assumptions(scenario.get("assumptions") or []),
        "review_flags": rationale.get("review_flags") or [],
        "system_normalization_notes": contract.get("system_normalization_notes") or result.get("system_normalization_notes") or [],
    }


def _paper_audit_markdown(audit: dict[str, Any]) -> str:
    case = audit.get("case") or {}
    optimization_runtime = audit.get("optimization_stage_runtime") or audit.get("runtime") or {}
    full_runtime = audit.get("full_pipeline_runtime") or {}
    token_usage = audit.get("token_usage") or {}
    runtime_settings = audit.get("formal_runtime_settings") or {}
    strategy_rows = audit.get("strategy_audit_rows") or []
    row_audit = audit.get("baseline_row_audit") or []
    computed = [r for r in strategy_rows if r.get("calculation_status") == "computed"]
    not_computed = [r for r in strategy_rows if r.get("calculation_status") != "computed"]
    lines = [
        f"# Paper-Ready Optimization Audit Report: {case.get('product_name') or case.get('case_id')}",
        "",
        "## 1. Case And Run Overview",
        f"- Case ID: `{case.get('case_id')}`",
        f"- Functional unit: {case.get('functional_unit')}",
        f"- System boundary: {case.get('system_boundary')}",
        f"- Baseline: {_fmt_num(case.get('baseline_total_impact'))} {case.get('impact_unit')}",
        f"- LCIA method: {_method_text(case.get('impact_method'))}",
        f"- Run directory: `{case.get('output_dir')}`",
        f"- Baseline source directory: `{case.get('source_full_pipeline')}`",
        "",
        "### 1.1 Runtime And Token Usage",
        f"- Full-pipeline elapsed time: {_fmt_seconds(full_runtime.get('total_elapsed_seconds'))}",
        f"- Baseline elapsed time: {_fmt_seconds(_runtime_step_seconds(full_runtime, 'baseline'))}",
        f"- Benchmark validation elapsed time: {_fmt_seconds(_runtime_step_seconds(full_runtime, 'benchmark_validation'))}",
        f"- Optimization elapsed time: {_fmt_seconds(_runtime_step_seconds(full_runtime, 'optimization') or optimization_runtime.get('total_elapsed_seconds'))}",
        f"- Full-pipeline recorded steps: {full_runtime.get('step_count', 0)}",
        f"- Full-pipeline runtime source: {_clean(full_runtime.get('source_path') or full_runtime.get('note') or ('not recorded for this artifact' if not full_runtime.get('available') else 'full_pipeline_summary.json'))}",
        f"- Optimization-stage internal elapsed time: {_fmt_seconds(optimization_runtime.get('total_elapsed_seconds'))}",
        f"- Optimization-stage internal steps: {optimization_runtime.get('step_count', 0)}",
        f"- LLM calls: {token_usage.get('call_count', 0)}",
        f"- Prompt tokens: {_fmt_int(token_usage.get('prompt_tokens'))}",
        f"- Completion tokens: {_fmt_int(token_usage.get('completion_tokens'))}",
        f"- Total tokens: {_fmt_int(token_usage.get('total_tokens'))}",
        f"- Token files: {_clean(', '.join(token_usage.get('files') or []) or token_usage.get('note') or 'No token usage record was found for this run.')}",
        "",
        "### 1.2 Effective Runtime Settings",
        _runtime_settings_table(runtime_settings),
        "",
        "### 1.3 Full Pipeline Step Runtime",
        _runtime_step_table(full_runtime.get("steps") or []),
        "",
        "### 1.4 Optimization-Stage Internal Runtime",
        _runtime_step_table(optimization_runtime.get("steps") or []),
        "",
        "## 2. Headline Optimization Interval",
        _interval_table(_interval_rows_for_paper(audit)),
        "",
        "### 2.1 Computed Strategies Not Selected In Headline",
        _paper_computed_not_headline_table(audit.get("computed_but_not_headline_items") or []),
        "",
        "## 3. Baseline Rows, Mapping, And Hotspots",
        _paper_row_table(row_audit),
        "",
        "## 4. Strategy Overview",
        f"- Total strategies: {len(strategy_rows)}",
        f"- Computed strategies: {len(computed)}",
        f"- Not-computed or exploratory strategies: {len(not_computed)}",
        "",
        _paper_strategy_overview_table(strategy_rows),
        "",
        "## 5. Computed Strategy Details",
        _paper_strategy_detail_sections(computed),
        "",
        "## 6. Not-Computed Or Exploratory Strategies",
        _paper_not_computed_table(not_computed),
        "",
        "## 7. Opportunity-Space Coverage And Data Needs",
        _paper_opportunity_table(
            audit.get("opportunity_space") or [],
            audit.get("opportunity_reviews") or [],
            strategy_rows,
        ),
        "",
        "## 8. Review Queues",
        _paper_review_queue_table(audit.get("review_queues") or {}),
        "",
        "## 9. Audit Policy",
        f"- {audit.get('audit_policy', {}).get('fact_source')}",
        f"- {audit.get('audit_policy', {}).get('headline_result')}",
        f"- {audit.get('audit_policy', {}).get('evidence_verification')}",
        f"- {audit.get('audit_policy', {}).get('row_raw_data')}",
    ]
    return "\n".join(lines) + "\n"


def _interval_rows_for_paper(audit: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [dict(row) for row in audit.get("headline_intervals") or [] if isinstance(row, dict)]
    by_interval: dict[str, list[dict[str, Any]]] = {}
    for pathway in audit.get("combined_pathways") or []:
        if not isinstance(pathway, dict):
            continue
        interval = str(pathway.get("interval") or "")
        by_interval[interval] = _unique_scenario_items(pathway.get("applications") or [])
    for row in rows:
        row["applications"] = by_interval.get(str(row.get("interval") or ""), [])
    return rows


def _paper_computed_not_headline_table(rows: list[dict[str, Any]]) -> str:
    rows = [row for row in rows if isinstance(row, dict)]
    if not rows:
        return "_No computed strategies were excluded from the headline interval._"
    lines = [
        "| Strategy | Single-scenario reduction | Machine reason | Explanation |",
        "|---|---:|---|---|",
    ]
    for row in sorted(rows, key=_paper_computed_not_headline_sort_key):
        strategy = f"`{_clean(row.get('scenario_id'))}`<br>{_clean(row.get('name'))}"
        reduction = row.get("single_scenario_reduction_percent")
        if reduction in (None, ""):
            reduction = row.get("impact_reduction_percent")
        lines.append(
            "| "
            f"{strategy} | "
            f"{_fmt_percent(reduction)} | "
            f"`{_clean(row.get('headline_exclusion_reason') or 'not_selected_by_pathway_compatibility_or_interval_branching')}` | "
            f"{_clean(row.get('headline_exclusion_explanation') or 'Computed individually but not selected by pathway compatibility and interval branching.')} |"
        )
    return "\n".join(lines)


def _paper_computed_not_headline_sort_key(row: dict[str, Any]) -> tuple[float, str]:
    try:
        reduction = float(row.get("single_scenario_reduction_percent") or row.get("impact_reduction_percent") or 0.0)
    except Exception:
        reduction = 0.0
    return (-reduction, str(row.get("scenario_id") or ""))


def _runtime_step_table(steps: list[dict[str, Any]]) -> str:
    if not steps:
        return "_No step runtime was recorded._"
    lines = ["| Step | Status | Runtime |", "|---|---|---:|"]
    for step in steps:
        status = step.get("status")
        if status in (None, "") and step.get("returncode") not in (None, ""):
            status = "ok" if step.get("returncode") == 0 else f"returncode={step.get('returncode')}"
        lines.append(
            f"| `{_clean(step.get('name'))}` | {_clean(status)} | {_fmt_seconds(step.get('elapsed_seconds'))} |"
        )
    return "\n".join(lines)


def _runtime_settings_table(settings: dict[str, Any]) -> str:
    if not settings:
        return "_No effective runtime settings were recorded._"
    keys = [
        "preset_name",
        "effective_model_profile",
        "effective_model",
        "effective_base_url",
        "max_hotspots",
        "min_hotspots",
        "hotspot_coverage_threshold",
        "effective_llm_timeout_seconds",
        "effective_llm_temperature",
        "baseline_search_enabled",
        "effective_provider_search_mode",
        "effective_deepseek_anthropic_search",
        "effective_deterministic_as_scaffold",
    ]
    lines = ["| Setting | Value |", "|---|---|"]
    for key in keys:
        lines.append(f"| `{_clean(key)}` | {_clean(settings.get(key))} |")
    return "\n".join(lines)


def _paper_row_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No baseline rows were found._"
    sorted_rows = sorted(rows, key=lambda r: (not bool(r.get("is_hotspot")), -(float(r.get("impact_share_percent") or 0)), str(r.get("record_id") or "")))
    lines = [
        "| Row | Flow / amount | Baseline provider mapping | Impact share | Hotspot | Linked optimization strategies |",
        "|---|---|---|---:|---|---|",
    ]
    for row in sorted_rows:
        flow = (
            f"{_clean(row.get('flow_name'))}<br>"
            f"{_row_amount_text(row)}"
        )
        provider = "<br>".join(x for x in [
            _clean(row.get("provider_name")),
            _clean(row.get("provider_reference_product")),
            _clean(row.get("provider_location")),
            f"quality={_clean(row.get('baseline_mapping_quality'))}; risk={_clean(row.get('baseline_risk_level'))}",
        ] if x)
        strategies = _paper_linked_strategy_cell(row.get("linked_strategy_summaries") or [])
        hotspot = "yes" if row.get("is_hotspot") else "no"
        if row.get("hotspot_rank"):
            hotspot = f"yes, rank {row.get('hotspot_rank')}"
        lines.append(
            "| "
            f"`{_clean(row.get('record_id'))}` | "
            f"{flow} | "
            f"{provider} | "
            f"{_fmt_percent(row.get('impact_share_percent'))} | "
            f"{hotspot} | "
            f"{strategies} |"
        )
    return "\n".join(lines)


def _paper_linked_strategy_cell(strategies: list[dict[str, Any]]) -> str:
    if not strategies:
        return "None"
    parts = []
    for item in strategies:
        reduction = item.get("headline_reduction_summary") or _fmt_percent(item.get("impact_reduction_percent"))
        if reduction == "not quantified":
            reduction = _clean(item.get("calculation_status"))
        parts.append(f"`{_clean(item.get('scenario_id'))}` ({_clean(item.get('calculation_mode'))}, {reduction})")
    return "<br>".join(parts)


def _paper_strategy_overview_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No strategies were generated._"
    lines = [
        "| Strategy | Scope / mode | Target rows | Interval | Status | Reduction | Mapping / parameter | Evidence / risk |",
        "|---|---|---|---|---|---:|---|---|",
    ]
    for row in sorted(rows, key=_paper_strategy_sort_key):
        mapping = row.get("selected_replacement_name") or row.get("parameter_source_type") or row.get("mapping_reason") or ""
        evidence = "; ".join(
            str(x)
            for x in [
                row.get("evidence_level"),
                row.get("evidence_status"),
                row.get("boundary_risk"),
                row.get("scenario_rationale_source") or row.get("selection_rationale_source"),
            ]
            if x
        )
        lines.append(
            "| "
            f"`{_clean(row.get('scenario_id'))}`<br>{_clean(row.get('name'))} | "
            f"{_clean(row.get('target_scope'))}<br>{_clean(row.get('calculation_mode'))} | "
            f"{_clean(', '.join(row.get('affected_record_ids') or []))} | "
            f"{_clean(', '.join(row.get('interval_membership') or []) or row.get('headline_eligibility'))} | "
            f"{_clean(row.get('calculation_status') or row.get('computability_status'))} | "
            f"{_clean(row.get('headline_reduction_summary') or _fmt_percent(row.get('impact_reduction_percent')))} | "
            f"{_clean(mapping)} | "
            f"{_clean(evidence)} |"
        )
    return "\n".join(lines)


def _paper_strategy_detail_sections(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No computed strategies._"
    sections = []
    for row in sorted(rows, key=_paper_strategy_sort_key):
        sections.append(_paper_strategy_detail(row))
    return "\n\n".join(sections)


def _paper_strategy_detail(row: dict[str, Any]) -> str:
    affected = row.get("affected_records") or []
    methodology = row.get("methodology") or {}
    replacement = _replacement_text(row)
    params = _parameter_text(row)
    source_claims = _source_claim_text(row)
    inclusion_rationale = (
        row.get("calculation_or_exclusion_rationale")
        or row.get("calculation_inclusion_rationale")
        or row.get("headline_exclusion_explanation")
        or "not explicitly recorded"
    )
    return "\n".join([
        f"### `{_clean(row.get('scenario_id'))}` {row.get('name') or ''}",
        f"- Interval membership: {_clean(', '.join(row.get('interval_membership') or []) or row.get('headline_eligibility'))}",
        f"- Interval-applied reduction: {_clean(row.get('headline_reduction_summary') or 'not included in the headline interval')}; single-scenario result: {_fmt_percent(row.get('single_scenario_reduction_percent'))}; calculation status: {_clean(row.get('calculation_status'))}; calculation basis: `{_clean(row.get('calculation_basis'))}`",
        f"- Strategy mechanism: {_clean(row.get('mechanism'))}",
        f"- Opportunity selection rationale: {_clean(row.get('opportunity_selection_rationale') or 'not explicitly recorded')}",
        f"- Opportunity rationale source: {_clean(row.get('opportunity_rationale_source') or 'unknown')}",
        f"- Scenario selection rationale: {_clean(row.get('scenario_selection_rationale') or row.get('hotspot_basis') or 'not explicitly recorded')}",
        f"- Scenario rationale source: {_clean(row.get('scenario_rationale_source') or 'unknown')}",
        f"- Materialization source: {_clean(row.get('materialization_source') or 'unknown')}",
        f"- Row-binding rationale: {_clean(row.get('row_binding_rationale') or 'not explicitly recorded')}",
        f"- Calculation inclusion rationale: {_clean(inclusion_rationale)}",
        f"- Target rows: {_clean(_affected_records_text(affected))}",
        f"- Replacement mapping / parameter: {replacement}",
        f"- Parameter package: {params}",
        f"- Evidence and source claims: {source_claims}",
        f"- Methodology audit: FU={_clean(methodology.get('functional_unit_consistency'))}; boundary={_clean(methodology.get('system_boundary_consistency'))}; allocation={_clean(methodology.get('allocation_consistency'))}; equivalence={_clean(methodology.get('functional_equivalence'))}; notes={_clean(methodology.get('review_notes'))}",
        f"- Human review required: {_clean(row.get('human_review_required'))}; uncertainty: {_clean(row.get('uncertainty_note'))}",
    ])


def _paper_not_computed_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No not-computed strategies._"
    sections = []
    for row in sorted(rows, key=_paper_strategy_sort_key):
        gaps = row.get("evidence_gaps") or row.get("source_requirements") or row.get("not_computed_reason") or ""
        if isinstance(gaps, list):
            gaps = "; ".join(str(x) for x in gaps)
        sections.append("\n".join([
            f"### `{_clean(row.get('scenario_id'))}` {row.get('name') or ''}",
            f"- Mode / retained layer: `{_clean(row.get('calculation_mode'))}` / `{_clean(row.get('headline_eligibility'))}`",
            f"- Opportunity selection rationale: {_clean(row.get('opportunity_selection_rationale') or 'not explicitly recorded')}",
            f"- Opportunity rationale source: {_clean(row.get('opportunity_rationale_source') or 'unknown')}",
            f"- Scenario selection rationale: {_clean(row.get('scenario_selection_rationale') or row.get('selection_rationale') or 'not explicitly recorded')}",
            f"- Scenario rationale source: {_clean(row.get('scenario_rationale_source') or row.get('selection_rationale_source') or 'unknown')}",
            f"- Materialization source: {_clean(row.get('materialization_source') or 'unknown')}",
            f"- Row-binding rationale: {_clean(row.get('row_binding_rationale') or 'not explicitly recorded')}",
            f"- Exclusion rationale: {_clean(row.get('calculation_or_exclusion_rationale') or row.get('downgrade_or_exclusion_rationale') or row.get('not_computed_reason') or row.get('not_computable_reason') or row.get('mapping_reason') or 'not explicitly recorded')}",
            f"- Target rows: {_clean(', '.join(row.get('affected_record_ids') or []) or 'none')}",
            f"- Evidence / data gaps: {_clean(gaps or 'none recorded')}",
        ]))
    return "\n\n".join(sections)


def _paper_opportunity_table(
    opportunities: list[dict[str, Any]],
    reviews: list[dict[str, Any]],
    strategy_rows: list[dict[str, Any]] | None = None,
) -> str:
    if not opportunities and not reviews:
        return "_No opportunity space was generated._"
    lines = ["| Opportunity | Target | Allowed modes | Linked rows/scenarios | Review status | LLM opportunity rationale | Data needed |", "|---|---|---|---|---|---|---|"]
    reviews_by_family = {str(r.get("opportunity_family_id") or ""): r for r in reviews if isinstance(r, dict)}
    rows_by_family: dict[str, list[dict[str, Any]]] = {}
    for row in strategy_rows or []:
        family = str(row.get("opportunity_family_id") or row.get("scenario_family_id") or "")
        if family:
            rows_by_family.setdefault(family, []).append(row)
    for opp in opportunities:
        if not isinstance(opp, dict):
            continue
        family = str(opp.get("opportunity_family_id") or "")
        review = reviews_by_family.get(family, {})
        needed = review.get("evidence_or_data_needed") or opp.get("evidence_or_data_needed") or []
        if isinstance(needed, list):
            needed = "; ".join(str(x) for x in needed)
        linked_ids = list(review.get("related_scenario_ids") or [])
        for row in rows_by_family.get(family, []):
            sid = row.get("scenario_id")
            if sid and sid not in linked_ids:
                linked_ids.append(str(sid))
        linked = ", ".join(str(x) for x in (linked_ids or opp.get("linked_record_ids") or []))
        status = review.get("status")
        rationale = str(review.get("rationale") or "")
        computed_rows = [row for row in rows_by_family.get(family, []) if row.get("calculation_status") == "computed"]
        if computed_rows:
            status = "selected" if status in (None, "", "data_gap") else status
            if _rationale_mentions_data_gap(rationale):
                mapped = []
                for row in computed_rows:
                    mapped.append(
                        " ".join(
                            part for part in [
                                str(row.get("scenario_id") or ""),
                                f"mapped to {row.get('selected_replacement_name')}" if row.get("selected_replacement_name") else "",
                            ]
                            if part
                        )
                    )
                update = "Subsequent mapping/calculation update: " + "; ".join(mapped) + " is now computable."
                rationale = rationale.rstrip(".") + ". " + update if rationale else update
        binding_notes = []
        for row in rows_by_family.get(family, []):
            note = str(row.get("final_binding_note") or "").strip()
            if note and note not in binding_notes:
                binding_notes.append(note)
        if binding_notes:
            binding_update = "Final binding audit: " + " ".join(binding_notes)
            rationale = rationale.rstrip(".") + ". " + binding_update if rationale else binding_update
        lines.append(
            "| "
            f"`{_clean(family)}`<br>{_clean(opp.get('name'))} | "
            f"{_clean(opp.get('target_scope'))}<br>{_clean(opp.get('target_material'))} | "
            f"{_clean(', '.join(str(x) for x in opp.get('allowed_calculation_modes') or []))} | "
            f"{_clean(linked)} | "
            f"{_clean(status)} | "
            f"{_clean(rationale)} | "
            f"{_clean(needed)} |"
        )
    return "\n".join(lines)


def _paper_review_queue_table(queues: dict[str, Any]) -> str:
    if not queues:
        return "_No review queues were generated._"
    lines = ["| Queue | Strategies |", "|---|---|"]
    for key, values in queues.items():
        if isinstance(values, list):
            text = ", ".join(f"`{_clean(v)}`" for v in values) or "None"
        else:
            text = _clean(values)
        lines.append(f"| `{_clean(key)}` | {text} |")
    return "\n".join(lines)


def _paper_review_queues(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    return {
        "human_review_required": [
            str(r.get("scenario_id")) for r in rows if r.get("human_review_required")
        ],
        "computed_high_boundary_risk": [
            str(r.get("scenario_id")) for r in rows
            if r.get("calculation_status") == "computed" and r.get("boundary_risk") == "high"
        ],
        "computed_without_headline_interval": [
            str(r.get("scenario_id")) for r in rows
            if r.get("calculation_status") == "computed" and not r.get("interval_membership")
        ],
        "not_computed": [
            str(r.get("scenario_id")) for r in rows if r.get("calculation_status") != "computed"
        ],
        "no_accepted_database_candidate": [
            str(r.get("scenario_id")) for r in rows
            if r.get("mapping_status") == "no_database_candidate"
            or "no candidate" in str(r.get("not_computed_reason") or "").lower()
        ],
        "unverified_external_source_claim": [
            str(r.get("scenario_id")) for r in rows
            if r.get("parameter_verification_status") == "not_performed"
            and bool(r.get("parameter_source_claim") or r.get("source_claims"))
        ],
    }


def _runtime_summary(pipeline_audit: dict[str, Any] | None) -> dict[str, Any]:
    audit = pipeline_audit or {}
    steps = [s for s in audit.get("steps") or [] if isinstance(s, dict)]
    total = 0.0
    for step in steps:
        try:
            total += float(step.get("elapsed_seconds") or 0)
        except Exception:
            continue
    return {
        "created_at": audit.get("created_at"),
        "completed_at": audit.get("completed_at"),
        "total_elapsed_seconds": total if steps else None,
        "step_count": len(steps),
        "steps": steps,
    }


def _full_pipeline_runtime_summary(full_summary: dict[str, Any] | None) -> dict[str, Any]:
    summary = full_summary or {}
    steps = [s for s in summary.get("steps") or [] if isinstance(s, dict)]
    elapsed = summary.get("elapsed_seconds")
    if elapsed in (None, ""):
        total = 0.0
        for step in steps:
            try:
                total += float(step.get("elapsed_seconds") or 0)
            except Exception:
                continue
        elapsed = total if steps else None
    return {
        "available": bool(summary),
        "created_at": summary.get("created_at"),
        "status": summary.get("status"),
        "total_elapsed_seconds": elapsed,
        "step_count": len(steps),
        "steps": steps,
    }


def _baseline_runtime_summary(pipeline_audit: dict[str, Any] | None) -> dict[str, Any]:
    manifest = _baseline_manifest_from_source(pipeline_audit)
    if not manifest:
        return {"available": False}
    elapsed = manifest.get("elapsed_seconds") or manifest.get("total_elapsed_seconds") or manifest.get("runtime_seconds")
    return {
        "available": elapsed not in (None, ""),
        "source": "baseline_run_manifest",
        "run_tag": manifest.get("run_tag"),
        "status": manifest.get("status") or manifest.get("result_class"),
        "total_elapsed_seconds": elapsed,
        "step_count": 0,
        "steps": [],
    }


def _combined_runtime_summary(baseline_runtime: dict[str, Any], optimization_runtime: dict[str, Any]) -> dict[str, Any]:
    if not baseline_runtime.get("available"):
        return {"available": False}
    try:
        baseline_elapsed = float(baseline_runtime.get("total_elapsed_seconds") or 0)
        optimization_elapsed = float(optimization_runtime.get("total_elapsed_seconds") or 0)
    except Exception:
        return {"available": False}
    return {
        "available": True,
        "source": "baseline_manifest_plus_optimization_audit",
        "total_elapsed_seconds": baseline_elapsed + optimization_elapsed,
        "baseline_elapsed_seconds": baseline_elapsed,
        "optimization_elapsed_seconds": optimization_elapsed,
        "steps": [
            {"name": "baseline_stage", "elapsed_seconds": baseline_elapsed, "source": baseline_runtime.get("source")},
            {"name": "optimization_stage", "elapsed_seconds": optimization_elapsed, "source": "optimization_audit"},
        ],
        "step_count": 2,
    }


def _find_full_pipeline_summary_path(*, output_dir: Path, audit: dict[str, Any]) -> Path | None:
    candidates: list[Path] = [output_dir / "07_report" / "full_pipeline_summary.json"]
    case = audit.get("case") if isinstance(audit.get("case"), dict) else {}
    source = case.get("source_full_pipeline") if isinstance(case, dict) else None
    if source:
        source_path = Path(str(source))
        if not source_path.is_absolute():
            source_path = Path.cwd() / source_path
        candidates.append(source_path / "07_report" / "full_pipeline_summary.json")
        if source_path.name.endswith("_baseline_source"):
            parent = source_path.parent
            full_name = source_path.name[: -len("_baseline_source")]
            candidates.append(parent / full_name / "07_report" / "full_pipeline_summary.json")
    seen: set[Path] = set()
    for candidate in candidates:
        key = candidate.resolve() if candidate.exists() else candidate
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists():
            return candidate
    return None


def _baseline_manifest_from_source(pipeline_audit: dict[str, Any] | None) -> dict[str, Any]:
    source_path = _source_full_pipeline_path(pipeline_audit)
    if not source_path:
        return {}
    candidates = [
        source_path / "run_summary.json",
        source_path / "00_baseline_snapshot" / "run_summary.json",
        source_path / "00_baseline" / "run_summary.json",
        *(source_path / "00_baseline_snapshot").glob("run_manifest_*.json"),
        *(source_path / "00_baseline").glob("run_manifest_*.json"),
    ]
    for candidate in sorted(candidates):
        doc = _read_optional_json(candidate)
        if doc:
            return doc
    return {}


def _source_full_pipeline_path(pipeline_audit: dict[str, Any] | None) -> Path | None:
    audit = pipeline_audit or {}
    source = audit.get("source_full_pipeline")
    if not source:
        return None
    source_path = Path(str(source))
    if not source_path.is_absolute():
        source_path = Path.cwd() / source_path
    return source_path


def _find_referenced_optimization_audit_path(*, audit: dict[str, Any]) -> Path | None:
    candidates: list[Path] = []
    case = audit.get("case") if isinstance(audit.get("case"), dict) else {}
    source = case.get("source_full_pipeline") if isinstance(case, dict) else None
    if source:
        source_path = Path(str(source))
        if not source_path.is_absolute():
            source_path = Path.cwd() / source_path
        candidates.append(source_path / "optimization_audit.json")
    seen: set[Path] = set()
    for candidate in candidates:
        key = candidate.resolve() if candidate.exists() else candidate
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists():
            return candidate
    return None


def _runtime_step_seconds(runtime: dict[str, Any], step_name: str) -> Any:
    aliases = {
        "baseline": {"baseline", "baseline_stage"},
        "optimization": {"optimization", "optimization_stage"},
        "benchmark_validation": {"benchmark_validation", "validation"},
    }
    names = aliases.get(step_name, {step_name})
    for step in runtime.get("steps") or []:
        if isinstance(step, dict) and step.get("name") in names:
            return step.get("elapsed_seconds")
    return None


def _refresh_report_summary_runtime_and_tokens(*, report_dir: Path, audit: dict[str, Any]) -> None:
    summary_path = report_dir / "report_summary.json"
    summary = _read_optional_json(summary_path)
    if not summary:
        return
    summary["runtime"] = {
        "full_pipeline": audit.get("full_pipeline_runtime") or {},
        "baseline_stage": audit.get("baseline_stage_runtime") or {},
        "optimization_stage": audit.get("optimization_stage_runtime") or {},
    }
    summary["token_usage"] = {
        "full_pipeline": audit.get("full_pipeline_token_usage") or {},
        "baseline_stage": audit.get("baseline_stage_token_usage") or {},
        "optimization_stage": audit.get("optimization_stage_token_usage") or {},
    }
    summary["full_pipeline_runtime"] = audit.get("full_pipeline_runtime") or {}
    summary["baseline_stage_runtime"] = audit.get("baseline_stage_runtime") or {}
    summary["optimization_stage_runtime"] = audit.get("optimization_stage_runtime") or {}
    summary["full_pipeline_token_usage"] = audit.get("full_pipeline_token_usage") or {}
    summary["baseline_stage_token_usage"] = audit.get("baseline_stage_token_usage") or {}
    summary["optimization_stage_token_usage"] = audit.get("optimization_stage_token_usage") or {}
    for key in [
        "scenario_count",
        "computed_count",
        "not_computed_count",
        "headline_results",
        "portfolio_summary",
    ]:
        if key in audit:
            summary[key] = audit.get(key)
    summary["formal_runtime_settings"] = audit.get("formal_runtime_settings") or summary.get("formal_runtime_settings") or effective_formal_runtime_settings()
    write_json(summary_path, summary)


def _token_usage_summary(
    *,
    output_dir: Path,
    pipeline_audit: dict[str, Any] | None,
    stage_filter: str | None = None,
) -> dict[str, Any]:
    audit = pipeline_audit or _read_optional_json(output_dir / "optimization_audit.json")
    case_id = str(audit.get("case_id") or "")
    run_label = str(audit.get("run_label") or "")
    files: list[Path] = []
    seen_files: set[Path] = set()
    expected = f"llm_usage_calls_{_usage_slug(case_id)}_{_usage_slug(run_label)}.jsonl"
    for usage_dir in _usage_dirs(output_dir=output_dir, audit=audit):
        path = usage_dir / expected
        resolved = path.resolve() if path.exists() else path
        if path.exists() and resolved not in seen_files:
            files.append(path)
            seen_files.add(resolved)
    return _summarize_usage_files(
        files=files,
        case_id=case_id,
        run_label=run_label,
        stage_filter=stage_filter,
        missing_note="No token usage jsonl file matched this case_id and run_label.",
    )


def _usage_dirs(*, output_dir: Path, audit: dict[str, Any]) -> list[Path]:
    usage_dirs = []
    repo = audit.get("repo")
    if repo:
        usage_dirs.append(Path(str(repo)) / "artifacts" / "llm_usage")
    usage_dirs.append(Path.cwd() / "artifacts" / "llm_usage")
    usage_dirs.append(output_dir.parents[2] / "llm_usage" if len(output_dir.parents) > 2 else output_dir / "artifacts" / "llm_usage")
    out: list[Path] = []
    seen: set[Path] = set()
    for path in usage_dirs:
        key = path.resolve() if path.exists() else path
        if key not in seen:
            out.append(path)
            seen.add(key)
    return out


def _summarize_usage_files(
    *,
    files: list[Path],
    case_id: str,
    run_label: str,
    stage_filter: str | None = None,
    missing_note: str = "No token usage jsonl file was found.",
) -> dict[str, Any]:
    prompt = completion = total = 0
    call_count = usage_available = error_count = 0
    models: dict[str, int] = {}
    providers: dict[str, int] = {}
    stages: dict[str, int] = {}
    used_files: list[Path] = []
    for path in files:
        file_call_count = 0
        for event in _read_jsonl(path):
            if event.get("schema_version") != "llm_usage_call_v1":
                continue
            if stage_filter and event.get("stage") != stage_filter:
                continue
            call_count += 1
            file_call_count += 1
            if event.get("usage_available"):
                usage_available += 1
            if event.get("status") == "error" or event.get("error"):
                error_count += 1
            prompt += _safe_int_value(event.get("prompt_tokens"))
            completion += _safe_int_value(event.get("completion_tokens"))
            total += _safe_int_value(event.get("total_tokens"))
            _count_nonempty(models, event.get("model_requested") or event.get("model_returned") or event.get("model"))
            _count_nonempty(providers, event.get("provider"))
            _count_nonempty(stages, event.get("stage"))
        if file_call_count:
            used_files.append(path)
    return {
        "case_id": case_id,
        "run_label": run_label,
        "call_count": call_count,
        "usage_available_count": usage_available,
        "error_count": error_count,
        "prompt_tokens": prompt if call_count else None,
        "completion_tokens": completion if call_count else None,
        "total_tokens": total if call_count else None,
        "models": models,
        "providers": providers,
        "stages": stages,
        "files": [str(p) for p in used_files],
        "note": "" if call_count else missing_note,
    }


def _baseline_token_usage_summary(*, output_dir: Path, pipeline_audit: dict[str, Any] | None) -> dict[str, Any]:
    manifest = _baseline_manifest_from_source(pipeline_audit)
    if not manifest:
        return {"call_count": 0, "note": "No baseline run manifest was found."}
    audit = pipeline_audit or {}
    current_run_usage = _token_usage_summary(
        output_dir=output_dir,
        pipeline_audit=audit,
        stage_filter="run_baseline_stage",
    )
    if current_run_usage.get("call_count"):
        current_run_usage["source"] = "current_pipeline_run_label"
        return current_run_usage
    baseline_audit = {
        "repo": audit.get("repo"),
        "case_id": audit.get("case_id"),
        "run_label": manifest.get("run_tag") or manifest.get("run_label") or "",
    }
    usage = _token_usage_summary(
        output_dir=output_dir,
        pipeline_audit=baseline_audit,
        stage_filter="run_baseline_stage",
    )
    if usage.get("call_count"):
        usage["source"] = "baseline_run_manifest"
        return usage
    run_label = str(manifest.get("run_tag") or manifest.get("run_label") or "")
    return {
        "case_id": str(audit.get("case_id") or manifest.get("case_id") or ""),
        "run_label": run_label,
        "call_count": 0,
        "usage_available_count": 0,
        "error_count": 0,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "models": {},
        "providers": {},
        "stages": {},
        "files": [],
        "source": "baseline_run_manifest",
        "note": "No exact baseline-stage token usage jsonl file matched the current pipeline run_label or baseline run manifest; stale same-case fallback is disabled.",
    }


def _fallback_baseline_token_usage_summary(
    *,
    output_dir: Path,
    audit: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    case_id = str(audit.get("case_id") or manifest.get("case_id") or "")
    if not case_id:
        return {"call_count": 0, "note": "No case_id was available for baseline token fallback."}
    run_label = str(manifest.get("run_tag") or manifest.get("run_label") or "")
    candidates: list[Path] = []
    seen: set[Path] = set()
    for usage_dir in _usage_dirs(output_dir=output_dir, audit=audit):
        if not usage_dir.exists():
            continue
        for path in usage_dir.glob(f"llm_usage_calls_{_usage_slug(case_id)}_*.jsonl"):
            key = path.resolve()
            if key not in seen and _usage_file_has_stage(path, "run_baseline_stage"):
                candidates.append(path)
                seen.add(key)
    if not candidates:
        return {"case_id": case_id, "run_label": run_label, "call_count": 0, "note": "No baseline-stage token usage jsonl file matched this case_id."}
    selected = _select_baseline_usage_fallback_file(candidates=candidates, manifest=manifest)
    usage = _summarize_usage_files(
        files=[selected],
        case_id=case_id,
        run_label=run_label,
        stage_filter="run_baseline_stage",
        missing_note="No baseline-stage token usage events were found in the fallback file.",
    )
    if usage.get("call_count"):
        usage["fallback_reason"] = "Baseline run manifest did not include a matching token usage file; selected the nearest same-case baseline-stage usage file."
        usage["fallback_selected_file"] = str(selected)
    return usage


def _usage_file_has_stage(path: Path, stage: str) -> bool:
    return any(event.get("schema_version") == "llm_usage_call_v1" and event.get("stage") == stage for event in _read_jsonl(path))


def _select_baseline_usage_fallback_file(*, candidates: list[Path], manifest: dict[str, Any]) -> Path:
    run_tag = str(manifest.get("run_tag") or manifest.get("run_label") or "")
    source_path = _manifest_source_path(manifest)
    source_mtime = source_path.stat().st_mtime if source_path and source_path.exists() else None

    def score(path: Path) -> tuple[int, float, float]:
        name = path.name
        if run_tag and run_tag in name:
            tag_score = 0
        elif "integrated" in name:
            tag_score = 1
        elif "final" in name:
            tag_score = 2
        elif "repair" in name:
            tag_score = 3
        else:
            tag_score = 4
        if source_mtime is None:
            time_score = -path.stat().st_mtime
        else:
            mtime = path.stat().st_mtime
            time_score = abs(source_mtime - mtime) if mtime <= source_mtime + 300 else 1_000_000_000 + abs(source_mtime - mtime)
        return (tag_score, time_score, -path.stat().st_mtime)

    return sorted(candidates, key=score)[0]


def _manifest_source_path(manifest: dict[str, Any]) -> Path | None:
    output_dir = manifest.get("output_dir")
    if output_dir:
        path = Path(str(output_dir)) / "run_summary.json"
        if not path.is_absolute():
            path = Path.cwd() / path
        return path
    run_tag = manifest.get("run_tag") or manifest.get("run_label")
    if run_tag:
        return Path.cwd() / "artifacts" / "baseline" / "full_pipeline" / str(run_tag) / "run_summary.json"
    return None


def _combined_token_usage(*summaries: dict[str, Any]) -> dict[str, Any]:
    present = [s for s in summaries if isinstance(s, dict) and s.get("call_count")]
    if not present:
        return {"call_count": 0, "note": "No token usage files were available for baseline or optimization stages."}
    out = {
        "call_count": 0,
        "usage_available_count": 0,
        "error_count": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "models": {},
        "providers": {},
        "stages": {},
        "files": [],
        "source": "baseline_plus_optimization_token_usage",
    }
    seen_files: set[str] = set()
    for summary in present:
        out["call_count"] += _safe_int_value(summary.get("call_count"))
        out["usage_available_count"] += _safe_int_value(summary.get("usage_available_count"))
        out["error_count"] += _safe_int_value(summary.get("error_count"))
        out["prompt_tokens"] += _safe_int_value(summary.get("prompt_tokens"))
        out["completion_tokens"] += _safe_int_value(summary.get("completion_tokens"))
        out["total_tokens"] += _safe_int_value(summary.get("total_tokens"))
        for key in ["models", "providers", "stages"]:
            for label, count in (summary.get(key) or {}).items():
                out[key][label] = out[key].get(label, 0) + _safe_int_value(count)
        for path in summary.get("files") or []:
            path_text = str(path)
            if path_text in seen_files:
                continue
            seen_files.add(path_text)
            out["files"].append(path_text)
    return out


def _usage_slug(value: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in str(value or "unknown"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    except Exception:
        return []
    return rows


def _read_optional_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _safe_int_value(value: Any) -> int:
    try:
        if value in (None, ""):
            return 0
        return int(float(value))
    except Exception:
        return 0


def _count_nonempty(counts: dict[str, int], value: Any) -> None:
    if value in (None, ""):
        return
    label = str(value)
    counts[label] = counts.get(label, 0) + 1


def _record_provider(record: dict[str, Any]) -> dict[str, Any]:
    raw = record.get("raw") if isinstance(record.get("raw"), dict) else {}
    metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    semantic_contract = raw.get("semantic_contract") if isinstance(raw.get("semantic_contract"), dict) else {}
    contract_meta = semantic_contract.get("metadata") if isinstance(semantic_contract.get("metadata"), dict) else {}
    lci_mapping = metadata.get("lci_sg_mapping", {}) if isinstance(metadata.get("lci_sg_mapping"), dict) else {}
    lci_provider = lci_mapping.get("provider", {}) if isinstance(lci_mapping.get("provider"), dict) else {}
    return {
        "name": record.get("provider_name") or contract_meta.get("provider_name") or lci_provider.get("name"),
        "reference_product": record.get("reference_product") or contract_meta.get("provider_reference_product") or lci_provider.get("reference_product"),
        "location": record.get("provider_location") or contract_meta.get("provider_location") or lci_provider.get("location"),
        "unit": record.get("provider_unit") or contract_meta.get("provider_unit") or lci_provider.get("unit"),
        "id": record.get("provider_id") or contract_meta.get("provider_id") or lci_provider.get("id"),
    }


def _record_mapping_quality(record: dict[str, Any]) -> dict[str, Any]:
    raw = record.get("raw") if isinstance(record.get("raw"), dict) else {}
    metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    semantic_contract = raw.get("semantic_contract") if isinstance(raw.get("semantic_contract"), dict) else {}
    contract_meta = semantic_contract.get("metadata") if isinstance(semantic_contract.get("metadata"), dict) else {}
    policy = metadata.get("calculation_policy") if isinstance(metadata.get("calculation_policy"), dict) else {}
    return {
        "mapping_quality": record.get("mapping_quality") or contract_meta.get("mapping_quality") or policy.get("mapping_quality"),
        "decision": contract_meta.get("decision") or contract_meta.get("resolution_decision") or raw.get("decision"),
        "risk_level": record.get("risk_level") or contract_meta.get("risk_level") or policy.get("risk_level"),
        "review_required": contract_meta.get("required_human_check") or raw.get("review_required") or policy.get("required_human_check"),
    }


def _paper_affected_record_summary(record: dict[str, Any]) -> dict[str, Any]:
    provider = _record_provider(record)
    return {
        "record_id": record.get("record_id"),
        "flow_name": record.get("flow_name"),
        "amount": record.get("amount"),
        "converted_amount": record.get("converted_amount"),
        "unit": record.get("unit"),
        "provider_name": provider.get("name"),
        "provider_reference_product": provider.get("reference_product"),
        "provider_location": provider.get("location"),
        "impact": record.get("impact"),
        "impact_share_percent": _as_percent(record.get("impact_share")),
    }


def _effective_affected_record_ids(
    *,
    scenario: dict[str, Any],
    contract: dict[str, Any],
    result: dict[str, Any],
) -> list[str]:
    """Return the final executable foreground rows for reporting.

    Scenario-level row ids are the planner's intent. Contract/result row ids
    are the normalized execution binding after scope gates, row typing, and
    computability checks. Reports must use the latter when available so an
    early LLM row reference cannot override the audited calculation contract.
    """
    ordered_sources: list[Any] = [
        contract.get("affected_record_ids"),
        result.get("affected_record_ids"),
        contract.get("target_record_ids"),
        result.get("target_record_ids"),
        contract.get("record_ids"),
        result.get("record_ids"),
        _baseline_flow_record_ids(contract),
        _baseline_flow_record_ids(result),
        scenario.get("affected_record_ids"),
    ]
    for source in ordered_sources:
        ids = _unique_record_ids(source)
        if ids:
            return ids
    return []


def _baseline_flow_record_ids(obj: dict[str, Any]) -> list[str]:
    params = obj.get("parameters") if isinstance(obj.get("parameters"), dict) else {}
    flows = params.get("baseline_flows")
    if flows is None:
        flows = obj.get("baseline_flows")
    ids = []
    for item in flows or []:
        if isinstance(item, dict) and item.get("record_id") not in (None, ""):
            ids.append(str(item.get("record_id")))
    return ids


def _unique_record_ids(value: Any) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        raw = [value]
    elif isinstance(value, list):
        raw = value
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if item in (None, ""):
            continue
        rid = str(item)
        if rid not in seen:
            out.append(rid)
            seen.add(rid)
    return out


def _binding_update_note_for_report(
    *,
    initial_ids: list[str],
    final_ids: list[str],
    records_by_id: dict[str, dict[str, Any]],
) -> str:
    if not initial_ids or not final_ids:
        return ""
    initial_set = set(initial_ids)
    final_set = set(final_ids)
    if initial_set == final_set:
        return ""
    removed = [rid for rid in initial_ids if rid not in final_set]
    added = [rid for rid in final_ids if rid not in initial_set]
    parts = [
        "Final executable binding is based on the normalized contract/result rows, not the initial planner row list.",
        f"Final rows: {_record_refs_for_report(final_ids, records_by_id)}.",
    ]
    if removed:
        parts.append(f"Initial planner row references superseded by normalization: {_record_refs_for_report(removed, records_by_id)}.")
    if added:
        parts.append(f"Rows added by normalization: {_record_refs_for_report(added, records_by_id)}.")
    return " ".join(parts)


def _record_refs_for_report(ids: list[str], records_by_id: dict[str, dict[str, Any]]) -> str:
    refs = []
    for rid in ids:
        record = records_by_id.get(rid, {})
        label = str(record.get("flow_name") or "").strip()
        flow_class = str(record.get("flow_class") or record.get("flow_type") or "").strip()
        suffix = f" ({flow_class})" if flow_class else ""
        refs.append(f"{rid} {label}{suffix}".strip())
    return "; ".join(refs) or "none"


def _append_final_binding_note_for_report(text: str, note: str) -> str:
    if not note:
        return text
    text = str(text or "").strip()
    if not text:
        return note
    if note in text:
        return text
    return text.rstrip(".") + ". " + note


def _final_row_binding_rationale(
    *,
    affected_records: list[dict[str, Any]],
    contract: dict[str, Any],
    result: dict[str, Any],
    final_binding_note: str,
) -> str:
    if not affected_records:
        return final_binding_note
    mode = result.get("calculation_mode") or contract.get("calculation_mode") or "strategy"
    rows = []
    for record in affected_records:
        rid = record.get("record_id")
        flow = record.get("flow_name")
        share = _fmt_percent(_as_percent(record.get("impact_share")))
        rows.append(f"{rid} {flow} ({share})")
    basis = (
        f"Final executable binding for {mode} uses the normalized calculation contract rows: "
        + "; ".join(rows)
        + "."
    )
    if final_binding_note:
        basis += " " + final_binding_note
    return basis


def _candidate_list_compact(candidates: list[Any], *, limit: int = 20) -> list[dict[str, Any]]:
    rows = []
    for item in candidates[:limit]:
        if not isinstance(item, dict):
            continue
        rows.append({
            "name": item.get("name"),
            "reference_product": item.get("reference_product"),
            "location": item.get("location"),
            "unit": item.get("unit"),
            "database": item.get("database"),
            "activity_id": item.get("activity_id"),
            "score": item.get("score"),
            "accept_reason": item.get("accept_reason"),
            "reject_reason": item.get("reject_reason") or item.get("reason"),
        })
    return rows


def _source_claims_from_assumptions(assumptions: list[Any]) -> list[dict[str, Any]]:
    claims = []
    for item in assumptions:
        if not isinstance(item, dict):
            continue
        claim = item.get("source_claim") or item.get("citation_or_url") or item.get("source")
        if not claim:
            continue
        claims.append({
            "parameter_name": item.get("name") or item.get("parameter_name"),
            "source_basis": item.get("source_basis") or item.get("source_type"),
            "source_claim": claim,
            "source_verification": item.get("source_verification") or "not_performed",
            "human_review_required": item.get("human_review_required", True),
        })
    return claims


def _interval_items_by_sid(interval_doc: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    sources = []
    for key in ["items", "application_items", "record_application_items", "exploratory_items"]:
        sources.extend(interval_doc.get(key) or [])
    for pathway in interval_doc.get("combined_pathways") or []:
        if isinstance(pathway, dict):
            sources.extend(pathway.get("applications") or [])
    for item in sources:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("scenario_id") or "")
        if not sid:
            continue
        out.setdefault(sid, []).append(item)
    return out


def _computed_not_headline_by_sid(interval_doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = interval_doc.get("computed_but_not_headline_items") or []
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        sid = str(row.get("scenario_id") or "")
        if sid:
            out[sid] = row
    return out


def _interval_application_summary(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        key = (
            item.get("interval"),
            item.get("scenario_id"),
            item.get("selected_level"),
            item.get("impact_reduction_percent"),
        )
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "interval": item.get("interval"),
            "selected_level": item.get("selected_level"),
            "impact_reduction_percent": item.get("impact_reduction_percent"),
            "calculation_basis": item.get("calculation_basis"),
            "affected_record_ids": item.get("affected_record_ids"),
            "high_leverage_flags": item.get("high_leverage_flags"),
        })
    return rows


def _headline_reduction_summary(applications: list[dict[str, Any]], result: dict[str, Any]) -> str:
    useful = [
        app for app in applications
        if app.get("interval") and app.get("impact_reduction_percent") not in (None, "")
    ]
    if useful:
        pieces = []
        for app in useful:
            label = str(app.get("interval") or "")
            level = str(app.get("selected_level") or "")
            reduction = _fmt_percent(app.get("impact_reduction_percent"))
            pieces.append(" ".join(x for x in [label, reduction, f"({level})" if level else ""] if x))
        return "; ".join(pieces)
    if result.get("calculation_status") == "computed":
        return f"single {_fmt_percent(result.get('impact_reduction_percent'))}"
    return "not quantified"


def _baseline_share_percent(affected_impact: Any, baseline_total: Any) -> float | None:
    try:
        baseline = float(baseline_total)
        if baseline == 0:
            return None
        return 100.0 * float(affected_impact or 0) / baseline
    except Exception:
        return None


def _as_percent(value: Any) -> float | None:
    try:
        numeric = float(value)
    except Exception:
        return None
    if -1.5 <= numeric <= 1.5:
        return numeric * 100.0
    return numeric


def _fmt_seconds(value: Any) -> str:
    if value in (None, ""):
        return "not recorded"
    try:
        seconds = float(value)
    except Exception:
        return str(value)
    if seconds < 60:
        return f"{seconds:.2f} s"
    minutes = seconds / 60
    if minutes < 60:
        return f"{minutes:.2f} min"
    return f"{minutes / 60:.2f} h"


def _fmt_int(value: Any) -> str:
    if value in (None, ""):
        return "not recorded"
    try:
        return f"{int(value):,}"
    except Exception:
        return str(value)


def _paper_strategy_sort_key(row: dict[str, Any]) -> tuple[int, float, str]:
    interval_rank = {"conservative": 0, "central": 1, "ambitious": 2}
    intervals = row.get("interval_membership") or []
    first_interval = intervals[0] if intervals else ""
    try:
        reduction = -float(row.get("impact_reduction_percent") or 0)
    except Exception:
        reduction = 0.0
    return (interval_rank.get(str(first_interval), 9), reduction, str(row.get("scenario_id") or ""))


def _affected_records_text(records: list[dict[str, Any]]) -> str:
    if not records:
        return "no baseline row is directly bound"
    return "; ".join(
        f"{r.get('record_id')} {r.get('flow_name')} ({_row_amount_text(r)}, impact share {_fmt_percent(r.get('impact_share_percent'))})"
        for r in records
    )


def _row_amount_text(row: dict[str, Any]) -> str:
    original = f"{_fmt_num(row.get('amount'))} {_clean(row.get('unit'))}".strip()
    converted = row.get("converted_amount")
    provider_unit = row.get("provider_unit") or row.get("baseline_provider_unit")
    if converted in (None, "") or not provider_unit:
        return original
    try:
        converted_value = float(converted)
        original_value = float(row.get("amount"))
    except Exception:
        converted_value = None
        original_value = None
    if (
        converted_value is not None
        and original_value is not None
        and abs(converted_value - original_value) < 1e-12
        and str(provider_unit).lower() == str(row.get("unit") or "").lower()
    ):
        return original
    if str(provider_unit).lower() == str(row.get("unit") or "").lower():
        return original
    return f"{original}<br>calculation amount: {_fmt_num(converted)} {_clean(provider_unit)}"


def _replacement_text(row: dict[str, Any]) -> str:
    if row.get("selected_replacement_name"):
        return _clean(
            " | ".join(
                str(x)
                for x in [
                    row.get("selected_replacement_name"),
                    row.get("selected_replacement_reference_product"),
                    row.get("selected_replacement_location"),
                    row.get("selected_replacement_unit"),
                    row.get("selected_replacement_accept_reason"),
                ]
                if x not in (None, "")
            )
        )
    if row.get("parameter_source_type"):
        return _clean(f"parameter-based calculation: {row.get('parameter_source_type')}")
    return _clean(row.get("mapping_reason") or "no replacement candidate was mapped")


def _parameter_text(row: dict[str, Any]) -> str:
    pieces = []
    if row.get("selected_level"):
        pieces.append(f"selected_level={row.get('selected_level')}")
    if row.get("parameter_intervals"):
        pieces.append(f"intervals={_short_json(row.get('parameter_intervals'))}")
    assumptions = row.get("assumptions") or []
    if assumptions:
        names = []
        for item in assumptions:
            if isinstance(item, dict):
                names.append(str(item.get("name") or item.get("parameter_name") or "parameter"))
        pieces.append("assumptions=" + ", ".join(names))
    if row.get("parameter_source_type"):
        pieces.append(f"source_type={row.get('parameter_source_type')}")
    return _clean("; ".join(pieces) or "no explicit parameter is required, or the database replacement does not need one")


def _source_claim_text(row: dict[str, Any]) -> str:
    claims = row.get("source_claims") or []
    if claims:
        text = "; ".join(str(c.get("source_claim") or "") for c in claims if isinstance(c, dict))
    else:
        text = str(row.get("parameter_source_claim") or "")
    packets = row.get("evidence_packets") or row.get("llm_evidence_packets") or []
    if packets:
        text = "; ".join(x for x in [text, _short_json(packets)] if x)
    status = "; ".join(str(x) for x in [row.get("evidence_level"), row.get("evidence_status"), row.get("parameter_verification_status")] if x)
    return _clean("; ".join(x for x in [status, text] if x) or "no external source claim; only internal baseline, mapping, and calculation evidence is used")


def _short_json(value: Any, *, max_chars: int = 700) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False)
    except Exception:
        text = str(value)
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def _summary_audit(
    *,
    case_model: dict[str, Any],
    scenario_doc: dict[str, Any],
    contracts_doc: dict[str, Any],
    mapping_doc: dict[str, Any],
    results_doc: dict[str, Any],
    portfolio_doc: dict[str, Any],
    evidence_doc: dict[str, Any],
    compliance_doc: dict[str, Any],
    relationships_doc: dict[str, Any],
    interval_doc: dict[str, Any],
    matrix_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    scenarios_by_sid = {
        s.get("scenario_id"): s for s in scenario_doc.get("scenarios") or [] if isinstance(s, dict)
    }
    contracts_by_sid = {
        c.get("scenario_id"): c for c in contracts_doc.get("contracts") or [] if isinstance(c, dict)
    }
    mappings_by_cid = {
        m.get("contract_id"): m for m in mapping_doc.get("mappings") or [] if isinstance(m, dict)
    }
    results_by_sid = {
        r.get("scenario_id"): r for r in results_doc.get("results") or [] if isinstance(r, dict)
    }
    rationales_by_sid = {
        r.get("scenario_id"): r for r in evidence_doc.get("scenario_rationales") or [] if isinstance(r, dict)
    }
    compliance_by_sid = {
        r.get("scenario_id"): r for r in compliance_doc.get("rows") or [] if isinstance(r, dict)
    }
    relationship_by_sid = {
        r.get("scenario_id"): r for r in relationships_doc.get("rows") or [] if isinstance(r, dict)
    }
    interval_membership = _interval_membership(interval_doc)
    records_by_id = {
        r.get("record_id"): r for r in case_model.get("records") or [] if isinstance(r, dict)
    }
    portfolio_membership: dict[str, list[str]] = {}
    portfolio_summaries = []
    for portfolio in portfolio_doc.get("portfolios") or []:
        if not isinstance(portfolio, dict):
            continue
        portfolio_id = str(portfolio.get("portfolio_id") or "")
        portfolio_summaries.append({
            "portfolio_id": portfolio_id,
            "name": portfolio.get("name"),
            "result_layer": portfolio.get("result_layer"),
            "item_count": portfolio.get("item_count"),
            "impact_reduction_percent_additive_estimate": portfolio.get("impact_reduction_percent_additive_estimate"),
        })
        for item in portfolio.get("items") or []:
            if isinstance(item, dict) and item.get("scenario_id"):
                portfolio_membership.setdefault(str(item.get("scenario_id")), []).append(portfolio_id)

    rows = []
    for matrix in matrix_rows:
        sid = str(matrix.get("scenario_id") or "")
        scenario = scenarios_by_sid.get(sid, {})
        contract = contracts_by_sid.get(sid, {})
        mapping = mappings_by_cid.get(contract.get("contract_id"), {})
        result = results_by_sid.get(sid, {})
        compliance = compliance_by_sid.get(sid, {})
        relationship = relationship_by_sid.get(sid, {})
        affected = [
            records_by_id.get(rid, {})
            for rid in scenario.get("affected_record_ids") or []
            if records_by_id.get(rid)
        ]
        selected_candidate = result.get("selected_candidate") if isinstance(result.get("selected_candidate"), dict) else {}
        not_computed_reason = (
            result.get("not_computed_reason")
            or contract.get("not_computable_reason")
            or mapping.get("reason")
            or matrix.get("not_computed_reason")
            or ""
        )
        flags = _audit_flags(
            scenario=scenario,
            contract=contract,
            mapping=mapping,
            result=result,
            portfolio_ids=portfolio_membership.get(sid, []),
            not_computed_reason=str(not_computed_reason or ""),
        )
        rows.append({
            "scenario_id": sid,
            "name": scenario.get("name") or matrix.get("name"),
            "generated_by": scenario.get("generated_by"),
            "affected_record_ids": scenario.get("affected_record_ids") or [],
            "affected_flows": [_record_label(r) for r in affected],
            "intervention_level": scenario.get("intervention_level") or matrix.get("intervention_level"),
            "target_scope": scenario.get("target_scope") or contract.get("target_scope") or matrix.get("target_scope"),
            "target_product": scenario.get("target_product") or contract.get("target_product") or matrix.get("target_product"),
            "target_material": scenario.get("target_material") or contract.get("target_material") or matrix.get("target_material"),
            "opportunity_family_id": scenario.get("opportunity_family_id") or contract.get("opportunity_family_id") or relationship.get("opportunity_family_id") or matrix.get("opportunity_family_id"),
            "opportunity_review_status": scenario.get("opportunity_review_status") or matrix.get("opportunity_review_status"),
            "opportunity_review_rationale": scenario.get("opportunity_review_rationale") or matrix.get("opportunity_review_rationale"),
            "calculation_mode": scenario.get("calculation_mode") or matrix.get("calculation_mode"),
            "contract_type": contract.get("contract_type") or matrix.get("contract_type"),
            "computability_status": contract.get("computability_status"),
            "evidence_level": scenario.get("evidence_level") or matrix.get("evidence_level"),
            "result_layer": scenario.get("result_layer") or matrix.get("result_layer"),
            "boundary_risk": scenario.get("boundary_risk") or matrix.get("boundary_risk"),
            "mapping_status": mapping.get("status") or matrix.get("mapping_status"),
            "mapping_reason": mapping.get("reason") or matrix.get("mapping_reason"),
            "candidate_count": mapping.get("candidate_count"),
            "accepted_candidate_count": mapping.get("accepted_candidate_count"),
            "calculation_status": result.get("calculation_status") or matrix.get("calculation_status"),
            "impact_reduction_percent": result.get("impact_reduction_percent") if result else matrix.get("impact_reduction_percent"),
            "impact_reduction": result.get("impact_reduction"),
            "optimized_total_impact": result.get("optimized_total_impact"),
            "selected_level": result.get("selected_level"),
            "selected_candidate_name": selected_candidate.get("name") or matrix.get("selected_candidate_name"),
            "selected_candidate_reference_product": selected_candidate.get("reference_product") or matrix.get("selected_candidate_reference_product"),
            "selected_candidate_location": selected_candidate.get("location") or matrix.get("selected_candidate_location"),
            "portfolio_membership": portfolio_membership.get(sid, []),
            "interval_membership": interval_membership.get(sid, []),
            "headline_eligibility": compliance.get("headline_eligibility"),
            "functional_unit_consistency": compliance.get("functional_unit_consistency"),
            "system_boundary_consistency": compliance.get("system_boundary_consistency"),
            "allocation_consistency": compliance.get("allocation_consistency"),
            "functional_equivalence": compliance.get("functional_equivalence"),
            "relationship_type": relationship.get("relationship_type"),
            "scenario_family_id": relationship.get("scenario_family_id"),
            "pathway_id": relationship.get("pathway_id"),
            "parameter_source_type": result.get("parameter_source_type") or contract.get("parameter_source_type"),
            "parameter_source_claim": result.get("parameter_source_claim") or contract.get("parameter_source_claim"),
            "parameter_verification_status": result.get("parameter_verification_status") or contract.get("parameter_verification_status"),
            "human_review_required": result.get("human_review_required") if result.get("human_review_required") is not None else contract.get("human_review_required"),
            "high_leverage_flags": matrix.get("high_leverage_flags") or _result_high_leverage_flags(result, interval_doc, sid),
            "not_computed_reason": "" if result.get("calculation_status") == "computed" else not_computed_reason,
            "selection_rationale": rationales_by_sid.get(sid, {}).get("selection_rationale", ""),
            "evidence_status": rationales_by_sid.get(sid, {}).get("evidence_status", ""),
            "evidence_review_flags": rationales_by_sid.get(sid, {}).get("review_flags", []),
            "audit_flags": flags,
        })

    computed_rows = [r for r in rows if r.get("calculation_status") == "computed"]
    not_computed_rows = [r for r in rows if r.get("calculation_status") != "computed"]
    return {
        "schema_version": "baseline_driven_optimization_summary_audit_v1",
        "case_id": case_model.get("case_id"),
        "product_name": case_model.get("product_name"),
        "functional_unit": case_model.get("functional_unit"),
        "system_boundary": case_model.get("system_boundary"),
        "baseline_total_impact": case_model.get("baseline_total_impact"),
        "impact_unit": case_model.get("impact_unit"),
        "impact_method": case_model.get("impact_method"),
        "scenario_count": len(rows),
        "computed_count": len(computed_rows),
        "not_computed_count": len(not_computed_rows),
        "counts": {
            "by_generated_by": _count_by(rows, "generated_by"),
            "by_result_layer": _count_by(rows, "result_layer"),
            "by_calculation_mode": _count_by(rows, "calculation_mode"),
            "by_evidence_level": _count_by(rows, "evidence_level"),
            "by_boundary_risk": _count_by(rows, "boundary_risk"),
            "by_mapping_status": _count_by(rows, "mapping_status"),
            "by_calculation_status": _count_by(rows, "calculation_status"),
            "by_evidence_status": _count_by(rows, "evidence_status"),
            "by_not_computed_reason": _count_by(not_computed_rows, "not_computed_reason"),
        },
        "portfolio_summary": portfolio_summaries,
        "opportunity_reviews": scenario_doc.get("opportunity_reviews") or [],
        "opportunity_space": scenario_doc.get("opportunity_space") or [],
        "headline_interval_summary": interval_doc.get("intervals") or [],
        "review_queues": {
            "computed_high_boundary_risk": [r["scenario_id"] for r in rows if "computed_high_boundary_risk" in r.get("audit_flags", [])],
            "computed_assumption_only": [r["scenario_id"] for r in rows if "computed_assumption_only" in r.get("audit_flags", [])],
            "computed_exploratory": [r["scenario_id"] for r in rows if "computed_exploratory_not_in_main_total" in r.get("audit_flags", [])],
            "not_computed_no_database_candidate": [
                r["scenario_id"]
                for r in rows
                if r.get("calculation_status") != "computed" and "no_database_candidate" in r.get("audit_flags", [])
            ],
            "computed_literature_factor_no_database_candidate": [
                r["scenario_id"]
                for r in rows
                if "computed_literature_factor_without_database_candidate" in r.get("audit_flags", [])
            ],
            "computed_not_in_portfolio": [r["scenario_id"] for r in rows if "computed_not_in_portfolio" in r.get("audit_flags", [])],
            "not_in_headline_interval": [r["scenario_id"] for r in rows if r.get("calculation_status") == "computed" and not r.get("interval_membership")],
        },
            "audit_policy": {
            "headline_result": "conservative/central/ambitious intervals from combined pathway recalculation",
            "conservative_interval": "source-backed lower-implementation bound; not restricted to database-exact provider swaps",
            "strict_database_exact": "database-exact low-risk replacements are retained as diagnostic evidence, not as the definition of conservative",
            "diagnostic_portfolios": "legacy strict/scenario/exploratory portfolios are retained only for diagnostics and are not the main conclusion",
            "source_claim_verification": "external DOI/URL/report/standard/EPD/supplier claims are recorded without truth verification and require human review",
        },
        "scenario_audit_rows": rows,
    }


def _audit_flags(
    *,
    scenario: dict[str, Any],
    contract: dict[str, Any],
    mapping: dict[str, Any],
    result: dict[str, Any],
    portfolio_ids: list[str],
    not_computed_reason: str,
) -> list[str]:
    flags: list[str] = []
    status = result.get("calculation_status")
    if contract.get("computability_status") == "not_computable":
        flags.append("contract_not_computable")
    if mapping.get("status") == "no_database_candidate" or "no candidate" in not_computed_reason:
        flags.append("no_database_candidate")
    if "geography" in not_computed_reason:
        flags.append("geography_only_or_sensitivity")
    if status == "computed" and scenario.get("boundary_risk") == "high":
        flags.append("computed_high_boundary_risk")
    if status == "computed" and scenario.get("evidence_level") == "assumption_only":
        flags.append("computed_assumption_only")
    if status == "computed" and scenario.get("result_layer") == "exploratory":
        flags.append("computed_exploratory_not_in_main_total")
    if status == "computed" and not portfolio_ids:
        flags.append("computed_not_in_portfolio")
    if status != "computed" and scenario.get("result_layer") == "strict":
        flags.append("strict_candidate_not_computed")
    if scenario.get("calculation_mode") == "external_factor" and status == "computed":
        flags.append("external_factor_quantified")
    if status == "computed" and str(result.get("calculation_basis") or "").startswith("literature_relative_impact_factor_"):
        flags.append("computed_literature_factor_without_database_candidate")
    target_scope = str(scenario.get("target_scope") or contract.get("target_scope") or "")
    if status == "computed" and target_scope in {"product_composition", "production_route"}:
        flags.append(f"computed_{target_scope}")
    return flags


def _readable_audit(*, case_model: dict[str, Any], summary_audit: dict[str, Any]) -> str:
    rows = summary_audit.get("scenario_audit_rows") or []
    computed = [r for r in rows if r.get("calculation_status") == "computed"]
    not_computed = [r for r in rows if r.get("calculation_status") != "computed"]
    lines = [
        f"# Optimization Audit: {case_model.get('product_name') or case_model.get('case_id')}",
        "",
        "## Case",
        f"- Case ID: `{case_model.get('case_id')}`",
        f"- Functional unit: {case_model.get('functional_unit')}",
        f"- System boundary: {case_model.get('system_boundary')}",
        f"- Baseline impact: {_fmt_num(case_model.get('baseline_total_impact'))} {case_model.get('impact_unit')}",
        f"- Impact method: {_method_text(case_model.get('impact_method'))}",
        "",
        "## Run Summary",
        f"- Scenarios generated: {summary_audit.get('scenario_count')}",
        f"- Computed scenarios: {summary_audit.get('computed_count')}",
        f"- Not computed scenarios: {summary_audit.get('not_computed_count')}",
        f"- Legacy layer counts: {_layer_counts(summary_audit)}",
        f"- Evidence counts: {_dict_counts(summary_audit, 'by_evidence_level')}",
        f"- Boundary risk counts: {_dict_counts(summary_audit, 'by_boundary_risk')}",
        f"- Opportunity reviews: {len(summary_audit.get('opportunity_reviews') or [])}",
        "",
        "## Headline Optimization Interval",
        _interval_table(summary_audit.get("headline_interval_summary") or []),
        "",
        "## Diagnostic Portfolio Summary",
        _portfolio_table(summary_audit.get("portfolio_summary") or []),
        "",
        "## Review Queues",
        *_review_queue_lines(summary_audit.get("review_queues") or {}),
        "",
        "## Opportunity Review",
        _opportunity_review_table(summary_audit.get("opportunity_reviews") or []),
        "",
        "## Computed Scenarios",
        _scenario_table(computed, include_reason=False),
        "",
        "## Not Computed Scenarios",
        _scenario_table(not_computed, include_reason=True),
        "",
        "## Audit Flag Meaning",
        "- `computed_high_boundary_risk`: quantified but boundary risk is high; review before using in headline claims.",
        "- `computed_assumption_only`: quantified from a parameter assumption rather than database or literature evidence.",
        "- `computed_exploratory_not_in_main_total`: quantified for reference but excluded from main portfolio totals.",
        "- `no_database_candidate`: database retrieval or mechanism filters did not produce an accepted candidate.",
        "- `computed_literature_factor_without_database_candidate`: quantified using a source-claimed relative impact factor because no database substitute passed filters.",
        "- `computed_not_in_portfolio`: computed individually but excluded by portfolio overlap or layer policy.",
        "- `not_in_headline_interval`: computed individually but excluded from the conservative/central/ambitious headline interval.",
    ]
    return "\n".join(lines) + "\n"


def _compact_audit_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compact = []
    for row in rows:
        compact.append({
            "scenario_id": row.get("scenario_id"),
            "name": row.get("name"),
            "source": row.get("generated_by"),
            "layer": row.get("result_layer"),
            "mode": row.get("calculation_mode"),
            "target_scope": row.get("target_scope"),
            "opportunity_family_id": row.get("opportunity_family_id"),
            "evidence": row.get("evidence_level"),
            "risk": row.get("boundary_risk"),
            "status": row.get("calculation_status"),
            "reduction_percent": _fmt_num(row.get("impact_reduction_percent")),
            "evidence_status": row.get("evidence_status"),
            "selection_rationale": row.get("selection_rationale"),
            "portfolio": ", ".join(row.get("portfolio_membership") or []),
            "selected_candidate": _candidate_summary(row),
            "reason_or_flags": _reason_or_flags(row),
        })
    return compact


def _opportunity_review_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No opportunity review was generated._"
    lines = [
        "| Opportunity | Status | Related scenarios | Rationale / data needed |",
        "|---|---|---|---|",
    ]
    for row in rows:
        related = ", ".join(f"`{x}`" for x in row.get("related_scenario_ids") or [])
        needed = "; ".join(str(x) for x in row.get("evidence_or_data_needed") or [])
        reason = "; ".join(x for x in [str(row.get("rationale") or ""), needed] if x)
        lines.append(
            "| "
            f"`{_clean(row.get('opportunity_family_id'))}` | "
            f"{_clean(row.get('status'))} | "
            f"{_clean(related)} | "
            f"{_clean(reason)} |"
        )
    return "\n".join(lines)


def _opportunity_review_table_zh(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_未生成机会审核。_"
    lines = [
        "| 机会族 | 状态 | 相关策略 | 理由 / 数据需求 |",
        "|---|---|---|---|",
    ]
    for row in rows:
        related = ", ".join(f"`{x}`" for x in row.get("related_scenario_ids") or [])
        needed = "; ".join(str(x) for x in row.get("evidence_or_data_needed") or [])
        reason = "; ".join(x for x in [str(row.get("rationale") or ""), needed] if x)
        lines.append(
            "| "
            f"`{_clean(row.get('opportunity_family_id'))}` | "
            f"{_clean(row.get('status'))} | "
            f"{_clean(related)} | "
            f"{_clean(reason)} |"
        )
    return "\n".join(lines)


def _result_high_leverage_flags(result: dict[str, Any], interval_doc: dict[str, Any], sid: Any) -> list[str]:
    flags: list[str] = []
    target = str(sid or "")
    for item in interval_doc.get("items") or []:
        if isinstance(item, dict) and str(item.get("scenario_id") or "") == target:
            for flag in item.get("high_leverage_flags") or []:
                if flag not in flags:
                    flags.append(str(flag))
    for pathway in interval_doc.get("combined_pathways") or []:
        if not isinstance(pathway, dict):
            continue
        for item in pathway.get("applications") or []:
            if isinstance(item, dict) and str(item.get("scenario_id") or "") == target:
                for flag in item.get("high_leverage_flags") or []:
                    if flag not in flags:
                        flags.append(str(flag))
    return flags


def _portfolio_table(portfolios: list[dict[str, Any]]) -> str:
    if not portfolios:
        return "_No portfolios were generated._"
    lines = [
        "| Portfolio | Layer | Items | Additive reduction estimate |",
        "|---|---:|---:|---:|",
    ]
    for portfolio in portfolios:
        lines.append(
            "| "
            f"{_clean(portfolio.get('name'))} | "
            f"{_clean(portfolio.get('result_layer'))} | "
            f"{portfolio.get('item_count')} | "
            f"{_fmt_percent(portfolio.get('impact_reduction_percent_additive_estimate'))} |"
        )
    return "\n".join(lines)


def _review_queue_lines(queues: dict[str, Any]) -> list[str]:
    if not queues:
        return ["_No review queues were generated._"]
    lines = []
    labels = {
        "computed_high_boundary_risk": "Computed but high boundary risk",
        "computed_assumption_only": "Computed from assumption only",
        "computed_exploratory": "Computed exploratory, excluded from main total",
        "not_computed_no_database_candidate": "Not computed because no accepted database candidate",
        "computed_not_in_portfolio": "Computed but not included in a portfolio",
        "not_in_headline_interval": "Computed but not included in headline interval",
    }
    for key, label in labels.items():
        values = queues.get(key) or []
        text = ", ".join(f"`{v}`" for v in values) if values else "None"
        lines.append(f"- {label}: {text}")
    return lines


def _scenario_table(rows: list[dict[str, Any]], *, include_reason: bool) -> str:
    if not rows:
        return "_None._"
    if include_reason:
        lines = [
            "| Scenario | Source | Layer | Mode | Evidence status | Risk | Reason |",
            "|---|---|---|---|---|---|---|",
        ]
    else:
        lines = [
            "| Scenario | Source | Layer | Mode | Evidence status | Risk | Reduction | Candidate / Portfolio | Flags |",
            "|---|---|---|---|---|---|---:|---|---|",
        ]
    for row in sorted(rows, key=_scenario_sort_key):
        scenario = f"`{_clean(row.get('scenario_id'))}`<br>{_clean(row.get('name'))}"
        if include_reason:
            lines.append(
                "| "
                f"{scenario} | "
                f"{_short_source(row.get('generated_by'))} | "
                f"{_clean(row.get('result_layer'))} | "
                f"{_clean(row.get('calculation_mode'))} | "
                f"{_evidence_cell(row)} | "
                f"{_clean(row.get('boundary_risk'))} | "
                f"{_clean(row.get('not_computed_reason'))} |"
            )
        else:
            portfolio = ", ".join(row.get("portfolio_membership") or [])
            candidate = _candidate_summary(row)
            candidate_portfolio = "<br>".join(x for x in [candidate, portfolio] if x)
            lines.append(
                "| "
                f"{scenario} | "
                f"{_short_source(row.get('generated_by'))} | "
                f"{_clean(row.get('result_layer'))} | "
                f"{_clean(row.get('calculation_mode'))} | "
                f"{_evidence_cell(row)} | "
                f"{_clean(row.get('boundary_risk'))} | "
                f"{_fmt_percent(row.get('impact_reduction_percent'))} | "
                f"{_clean(candidate_portfolio)} | "
                f"{_clean(', '.join(row.get('audit_flags') or []))} |"
            )
    return "\n".join(lines)


def _scenario_sort_key(row: dict[str, Any]) -> tuple[int, float, str]:
    layer_order = {"strict": 0, "scenario": 1, "exploratory": 2}
    reduction = row.get("impact_reduction_percent")
    try:
        reduction_value = -float(reduction)
    except (TypeError, ValueError):
        reduction_value = 0.0
    return (layer_order.get(str(row.get("result_layer")), 9), reduction_value, str(row.get("scenario_id") or ""))


def _candidate_summary(row: dict[str, Any]) -> str:
    name = row.get("selected_candidate_name")
    ref = row.get("selected_candidate_reference_product")
    loc = row.get("selected_candidate_location")
    pieces = [str(x) for x in [name, ref, loc] if x not in (None, "")]
    return " | ".join(pieces)


def _is_invalid_materialization_shell_for_report(
    *,
    scenario: dict[str, Any],
    contract: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
) -> bool:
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


def _deterministic_database_rationale_for_report(
    *,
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
    rows = _top_record_phrase_for_report(affected_records, limit=3) if affected_records else "the bound foreground exchange"
    accepted = mapping.get("accepted_candidates") or []
    candidate = accepted[0] if isinstance(accepted[0], dict) else {}
    candidate_text = _candidate_text_for_report(candidate) if candidate else "an accepted database candidate"
    mechanism = scenario.get("mechanism") or contract.get("contract_type") or "database-supported substitution"
    eligibility = compliance.get("headline_eligibility") or "methodology-reviewed"
    return (
        f"This deterministic database scenario was retained because {rows} can be represented by "
        f"{candidate_text}. The mechanism is {mechanism}, and the route/provider change passed the "
        f"methodology audit as `{eligibility}`. No LLM opportunity-level rationale was available, so the "
        "rationale is based on internal hotspot, mapping, and methodology evidence."
    )


def _append_mapping_update_note_for_report(rationale: str, mapping: dict[str, Any], result: dict[str, Any]) -> str:
    if not rationale:
        return rationale
    if result.get("calculation_status") != "computed" or mapping.get("status") not in {"mapped", "parameter_mapped"}:
        return rationale
    if not _rationale_mentions_data_gap(rationale):
        return rationale
    accepted = mapping.get("accepted_candidates") or []
    candidate = ""
    if accepted and isinstance(accepted[0], dict):
        candidate = _candidate_text_for_report(accepted[0])
    elif mapping.get("status") == "parameter_mapped":
        candidate = "a source-claimed parameter mapping"
    note = (
        "Subsequent mapping update: this was the planner's initial evidence-gap statement; "
        "the later mapping/calculation stage found a computable representation"
    )
    if candidate:
        note += f" ({candidate})"
    return rationale.rstrip(".") + ". " + note + "."


def _rationale_mentions_data_gap(text: Any) -> bool:
    lower = str(text or "").lower()
    markers = [
        "data gap",
        "left as a data gap",
        "without a validated database candidate",
        "without a validated database",
        "no validated database candidate",
        "not specified in the provided opportunity_space",
    ]
    return any(marker in lower for marker in markers)


def _top_record_phrase_for_report(records: list[dict[str, Any]], *, limit: int = 3) -> str:
    usable = [r for r in records if isinstance(r, dict)]
    usable.sort(key=lambda r: float(r.get("impact_share_percent") or 0), reverse=True)
    pieces = []
    for record in usable[:limit]:
        pieces.append(
            f"{record.get('record_id')} {record.get('flow_name')} "
            f"({_fmt_percent(record.get('impact_share_percent'))})"
        )
    return "; ".join(pieces) or "no directly bound foreground hotspot"


def _candidate_text_for_report(candidate: dict[str, Any]) -> str:
    return " | ".join(
        str(candidate.get(k) or "")
        for k in ["name", "reference_product", "location"]
        if candidate.get(k) not in (None, "")
    )


def _evidence_cell(row: dict[str, Any]) -> str:
    level = str(row.get("evidence_level") or "")
    status = str(row.get("evidence_status") or "")
    flags = row.get("evidence_review_flags") or []
    flag_text = ", ".join(str(x) for x in flags)
    pieces = [x for x in [level, status, flag_text] if x]
    return _clean("<br>".join(pieces))


def _reason_or_flags(row: dict[str, Any]) -> str:
    reason = row.get("not_computed_reason")
    if reason:
        return str(reason)
    flags = list(row.get("audit_flags") or []) + list(row.get("evidence_review_flags") or [])
    return ", ".join(str(x) for x in flags)


def _layer_counts(summary_audit: dict[str, Any]) -> str:
    counts = ((summary_audit.get("counts") or {}).get("by_result_layer") or {})
    return " / ".join(f"{k}: {v}" for k, v in counts.items()) or "n/a"


def _dict_counts(summary_audit: dict[str, Any], key: str) -> str:
    counts = ((summary_audit.get("counts") or {}).get(key) or {})
    return ", ".join(f"{k}: {v}" for k, v in counts.items()) or "n/a"


def _fmt_percent(value: Any) -> str:
    if value in (None, ""):
        return "not quantified"
    try:
        return f"{float(value):.2f}%"
    except (TypeError, ValueError):
        return str(value)


def _fmt_num(value: Any) -> str:
    if value in (None, ""):
        return ""
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


def _first_text(*values: Any) -> str:
    for value in values:
        text = str(value or "").strip()
        if text:
            return text
    return ""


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


def _scenario_rationale_source(scenario: dict[str, Any], scenario_rationale: str, opportunity_rationale: str) -> str:
    explicit = str(scenario.get("selection_rationale") or "").strip()
    if explicit and not _is_template_selection_rationale(explicit):
        if str(scenario.get("generated_by") or "") == "opportunity_review_placeholder":
            return "opportunity_review_llm_inherited"
        return "strategy_llm" if _is_llm_materialized_scenario(scenario) else "system_deterministic"
    if opportunity_rationale and scenario_rationale == opportunity_rationale:
        return "opportunity_review_llm_inherited"
    return _rationale_source(scenario)


def _is_llm_materialized_scenario(scenario: dict[str, Any]) -> bool:
    generated_by = str(scenario.get("generated_by") or "")
    return generated_by.startswith("llm_") or generated_by == "opportunity_review_placeholder" or bool(scenario.get("opportunity_review_rationale"))


def _rationale_source(scenario: dict[str, Any]) -> str:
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
    source = _rationale_source(scenario)
    if source.startswith("llm_"):
        return str(scenario.get("selection_rationale") or "").strip()
    return ""


def _is_template_selection_rationale(text: str) -> bool:
    lowered = str(text or "").strip().lower()
    return lowered.startswith("selected because affected baseline flow(s)")


def _method_text(method: Any) -> str:
    if isinstance(method, list):
        return " / ".join(str(x) for x in method)
    return str(method or "")


def _short_source(value: Any) -> str:
    text = str(value or "")
    return text.replace("_scenario_planner", "").replace("deterministic", "rule").replace("llm", "LLM")


def _clean(value: Any) -> str:
    text = str(value or "") if value is not None else ""
    return text.replace("\n", " ").replace("|", "\\|")


def _record_label(record: dict[str, Any]) -> str:
    flow = str(record.get("flow_name") or record.get("record_id") or "")
    provider = str(record.get("provider_name") or "")
    ref = str(record.get("reference_product") or "")
    location = str(record.get("provider_location") or "")
    parts = [flow]
    provider_text = " | ".join(p for p in [provider, ref, location] if p)
    if provider_text:
        parts.append(provider_text)
    return ": ".join(parts)


def _count_by(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = row.get(key)
        label = "missing" if value in (None, "") else str(value)
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def _interval_membership(interval_doc: dict[str, Any]) -> dict[str, list[str]]:
    membership: dict[str, list[str]] = {}
    for pathway in interval_doc.get("combined_pathways") or []:
        if not isinstance(pathway, dict):
            continue
        interval = pathway.get("interval")
        for item in pathway.get("applications") or []:
            if not isinstance(item, dict):
                continue
            sid = item.get("scenario_id")
            if sid and interval:
                values = membership.setdefault(str(sid), [])
                if str(interval) not in values:
                    values.append(str(interval))
    return membership


def _technical_report(
    case_model: dict[str, Any],
    matrix_rows: list[dict[str, Any]],
    portfolio_doc: dict[str, Any],
    compliance_doc: dict[str, Any],
    relationships_doc: dict[str, Any],
    interval_doc: dict[str, Any],
    *,
    language: str,
) -> str:
    zh = language == "zh"
    title = "技术优化报告" if zh else "Technical Optimization Report"
    lines = [
        f"# {title}: {case_model.get('product_name') or case_model.get('case_id')}",
        "",
        f"- {'功能单位' if zh else 'Functional unit'}: {case_model.get('functional_unit')}",
        f"- {'系统边界' if zh else 'System boundary'}: {case_model.get('system_boundary')}",
        f"- {'基准影响' if zh else 'Baseline impact'}: {case_model.get('baseline_total_impact')} {case_model.get('impact_unit')}",
        f"- {'影响方法' if zh else 'Impact method'}: {_method_text(case_model.get('impact_method'))}",
        "",
        f"## {'主结果：优化潜力区间' if zh else 'Headline Optimization Interval'}",
        _interval_table_zh(_interval_rows_with_items(interval_doc)) if zh else _interval_table(_interval_rows_with_items(interval_doc)),
        "",
        f"## {'方法说明' if zh else 'Method Note'}",
        (
            "主结果采用 conservative / central / ambitious 三点区间。conservative 表示有来源支持的保守实施下界，不再等同于 database-exact provider swap；严格数据库精确替换作为诊断证据单独保留。进入主区间的策略先经过方法学合规审计和策略关系图分类，随后重建优化后的 Brightway foreground process 并进行组合 LCIA 重算。若 Brightway 组合重算不可用，系统只使用带 fallback 标记的诊断性贡献乘数回退结果。外部 DOI/URL/报告/标准/EPD/供应商声明只记录为 source claim，系统不判断真实性，统一需要人工复核。旧 strict/scenario/exploratory portfolio 只保留为诊断输出。"
            if zh
            else "The headline result is reported as conservative / central / ambitious bounds. Conservative is the source-backed lower-implementation bound, not a database-exact-only provider-swap subset; strict database-exact replacements are retained separately as diagnostic evidence. Eligible strategies pass methodology compliance and relationship-graph classification, then a Brightway foreground process is rebuilt for combined LCIA recalculation. If Brightway combined recalculation is unavailable, the system uses only a fallback-labelled diagnostic contribution-multiplier result. External DOI/URL/report/standard/EPD/supplier statements are recorded as source claims only; truth verification is not performed and human review is required. Legacy strict/scenario/exploratory portfolios are diagnostic outputs only."
        ),
        "",
        f"## {'情景矩阵' if zh else 'Scenario Matrix'}",
        _scenario_matrix_report(matrix_rows, zh=zh),
        "",
        f"## {'机会审核' if zh else 'Opportunity Review'}",
        _opportunity_review_table_zh(interval_doc.get("opportunity_reviews") or []) if zh else _opportunity_review_table(interval_doc.get("opportunity_reviews") or []),
        "",
        f"## {'方法学合规审计' if zh else 'Methodology Compliance'}",
        _compliance_table(compliance_doc.get("rows") or [], zh=zh),
        "",
        f"## {'策略关系' if zh else 'Strategy Relationships'}",
        _relationship_table(relationships_doc.get("rows") or [], zh=zh),
        "",
        f"## {'参数与证据声明' if zh else 'Parameter And Source Claims'}",
        _parameter_source_table(matrix_rows, zh=zh),
        "",
        f"## {'理论、探索性与未计算项' if zh else 'Theoretical, Exploratory, And Not Computed Items'}",
        _exploratory_table(interval_doc.get("exploratory_items") or [], matrix_rows, zh=zh),
        "",
        f"## {'诊断组合包' if zh else 'Diagnostic Portfolios'}",
        _portfolio_table(portfolio_doc.get("portfolios") or []),
    ]
    return "\n".join(lines) + "\n"


def _interval_table_zh(intervals: list[dict[str, Any]]) -> str:
    if not intervals:
        return "_未生成主区间。_"
    lines = [
        "| 区间 | 策略数 | 减排 | 优化后影响 | 进入组合重算的策略 | 计算依据 |",
        "|---|---:|---:|---:|---|---|",
    ]
    for row in intervals:
        label = {"conservative": "保守", "central": "中位", "ambitious": "进取"}.get(str(row.get("interval")), str(row.get("interval")))
        lines.append(
            "| "
            f"{label} | {row.get('item_count')} | {_fmt_percent(row.get('impact_reduction_percent'))} | "
            f"{_fmt_num(row.get('optimized_total_impact'))} | {_clean(_interval_item_names(row))} | "
            f"{_clean(row.get('calculation_basis'))} |"
        )
    return "\n".join(lines)


def _interval_rows_with_items(interval_doc: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [dict(row) for row in interval_doc.get("intervals") or [] if isinstance(row, dict)]
    applications_by_interval = {}
    for pathway in interval_doc.get("combined_pathways") or []:
        if isinstance(pathway, dict):
            applications_by_interval[str(pathway.get("interval") or "")] = _unique_scenario_items(pathway.get("applications") or [])
    for row in rows:
        row["applications"] = applications_by_interval.get(str(row.get("interval") or ""), [])
    return rows


def _interval_table(intervals: list[dict[str, Any]]) -> str:
    if not intervals:
        return "_No headline interval generated._"
    lines = [
        "| Bound | Items | Reduction | Optimized impact | Strategies in combined recalculation | Calculation basis |",
        "|---|---:|---:|---:|---|---|",
    ]
    for row in intervals:
        lines.append(
            "| "
            f"{_clean(row.get('interval'))} | {row.get('item_count')} | {_fmt_percent(row.get('impact_reduction_percent'))} | "
            f"{_fmt_num(row.get('optimized_total_impact'))} | {_clean(_interval_item_names(row))} | "
            f"{_clean(row.get('calculation_basis'))} |"
        )
    return "\n".join(lines)


def _interval_item_names(row: dict[str, Any]) -> str:
    names = []
    for item in _unique_scenario_items(row.get("items") or row.get("applications") or []):
        if isinstance(item, dict):
            names.append(str(item.get("name") or item.get("scenario_id") or ""))
    return "; ".join(x for x in names if x) or "see optimization_interval_items.csv"


def _unique_scenario_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        if not item.get("scenario_id") and str(item.get("combined_application_status") or "").startswith("preserved_"):
            continue
        key = str(item.get("scenario_id") or item.get("name") or "")
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _scenario_matrix_report(rows: list[dict[str, Any]], *, zh: bool) -> str:
    if not rows:
        return "_无情景。_" if zh else "_No scenarios._"
    header = (
        ["策略", "目标层级", "模式", "状态", "主区间", "合规", "关系", "减排", "理由"]
        if zh
        else ["Scenario", "Target", "Mode", "Status", "Headline", "Compliance", "Relationship", "Reduction", "Rationale"]
    )
    lines = ["| " + " | ".join(header) + " |", "|---|---|---|---|---|---|---|---:|---|"]
    for row in sorted(rows, key=_scenario_sort_key):
        compliance = "/".join(str(row.get(k) or "") for k in ["functional_unit_consistency", "system_boundary_consistency", "allocation_consistency", "functional_equivalence"])
        rationale = row.get("selection_rationale") or row.get("hotspot_basis") or ""
        lines.append(
            "| "
            f"`{_clean(row.get('scenario_id'))}`<br>{_clean(row.get('name'))} | "
            f"{_clean(row.get('target_scope'))}<br>{_clean(row.get('opportunity_family_id'))} | "
            f"{_clean(row.get('calculation_mode'))} | "
            f"{_clean(row.get('calculation_status') or row.get('mapping_status'))} | "
            f"{_clean(', '.join(row.get('interval_membership') or []) or row.get('headline_eligibility'))} | "
            f"{_clean(compliance)} | "
            f"{_clean(row.get('relationship_type'))} | "
            f"{_fmt_percent(row.get('impact_reduction_percent'))} | "
            f"{_clean(rationale)} |"
        )
    return "\n".join(lines)


def _compliance_table(rows: list[dict[str, Any]], *, zh: bool) -> str:
    if not rows:
        return "_无合规审计。_" if zh else "_No compliance audit._"
    header = (
        ["策略", "功能单位", "系统边界", "分配", "功能等价", "主结果资格", "说明"]
        if zh
        else ["Scenario", "FU", "Boundary", "Allocation", "Equivalence", "Eligibility", "Notes"]
    )
    lines = ["| " + " | ".join(header) + " |", "|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(
            "| "
            f"`{_clean(row.get('scenario_id'))}`<br>{_clean(row.get('name'))} | "
            f"{_clean(row.get('functional_unit_consistency'))} | "
            f"{_clean(row.get('system_boundary_consistency'))} | "
            f"{_clean(row.get('allocation_consistency'))} | "
            f"{_clean(row.get('functional_equivalence'))} | "
            f"{_clean(row.get('headline_eligibility'))} | "
            f"{_clean(row.get('review_notes'))} |"
        )
    return "\n".join(lines)


def _relationship_table(rows: list[dict[str, Any]], *, zh: bool) -> str:
    if not rows:
        return "_无策略关系。_" if zh else "_No relationship graph._"
    header = ["策略", "关系", "族", "路径", "说明"] if zh else ["Scenario", "Relationship", "Family", "Pathway", "Rationale"]
    lines = ["| " + " | ".join(header) + " |", "|---|---|---|---|---|"]
    for row in rows:
        lines.append(
            "| "
            f"`{_clean(row.get('scenario_id'))}`<br>{_clean(row.get('name'))} | "
            f"{_clean(row.get('relationship_type'))} | "
            f"{_clean(row.get('scenario_family_id'))} | "
            f"{_clean(row.get('pathway_id'))} | "
            f"{_clean(row.get('rationale'))} |"
        )
    return "\n".join(lines)


def _parameter_source_table(rows: list[dict[str, Any]], *, zh: bool) -> str:
    selected = [r for r in rows if r.get("parameter_source_type") not in (None, "", "not_applicable", "not_required")]
    if not selected:
        return "_无参数化证据声明。_" if zh else "_No parameterized source claims._"
    header = ["策略", "参数来源", "source claim", "核验", "人工复核", "不确定性"] if zh else ["Scenario", "Source basis", "Source claim", "Verification", "Human review", "Uncertainty"]
    lines = ["| " + " | ".join(header) + " |", "|---|---|---|---|---|---|"]
    for row in selected:
        lines.append(
            "| "
            f"`{_clean(row.get('scenario_id'))}`<br>{_clean(row.get('name'))} | "
            f"{_clean(row.get('parameter_source_type'))} | "
            f"{_clean(row.get('parameter_source_claim'))} | "
            f"{_clean(row.get('parameter_verification_status'))} | "
            f"{_clean(row.get('human_review_required'))} | "
            f"{_clean(row.get('uncertainty_note'))} |"
        )
    return "\n".join(lines)


def _exploratory_table(exploratory: list[dict[str, Any]], matrix_rows: list[dict[str, Any]], *, zh: bool) -> str:
    ids = {str(row.get("scenario_id")) for row in exploratory if isinstance(row, dict)}
    rows = [
        r for r in matrix_rows
        if str(r.get("scenario_id")) in ids
        or r.get("calculation_status") != "computed"
        or r.get("result_layer") == "exploratory"
        or r.get("opportunity_review_status") == "data_gap"
    ]
    if not rows:
        return "_无理论、探索性或未计算项。_" if zh else "_No theoretical, exploratory, or not-computed items._"
    header = (
        ["策略", "机会状态", "计算状态", "主资格", "保留原因 / 数据需求"]
        if zh
        else ["Scenario", "Opportunity status", "Calculation status", "Eligibility", "Reason / data needed"]
    )
    lines = ["| " + " | ".join(header) + " |", "|---|---|---|---|---|"]
    for row in rows:
        reason = row.get("not_computed_reason") or row.get("mapping_reason") or row.get("source_requirements") or row.get("evidence_gaps") or ""
        if isinstance(reason, list):
            reason = "; ".join(str(x) for x in reason)
        rationale = row.get("selection_rationale") or row.get("opportunity_review_rationale") or ""
        if rationale and reason:
            reason = f"{rationale}; {reason}"
        elif rationale:
            reason = rationale
        lines.append(
            "| "
            f"`{_clean(row.get('scenario_id'))}`<br>{_clean(row.get('name'))} | "
            f"{_clean(row.get('opportunity_review_status'))} | "
            f"{_clean(row.get('calculation_status') or row.get('mapping_status'))} | "
            f"{_clean(row.get('headline_eligibility'))} | "
            f"{_clean(reason)} |"
        )
    return "\n".join(lines)


def _flatten_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for r in results:
        if isinstance(r, dict):
            rows.append({
                "scenario_id": r.get("scenario_id"),
                "contract_id": r.get("contract_id"),
                "calculation_mode": r.get("calculation_mode"),
                "result_layer": r.get("result_layer"),
                "evidence_level": r.get("evidence_level"),
                "boundary_risk": r.get("boundary_risk"),
                "calculation_status": r.get("calculation_status"),
                "selected_level": r.get("selected_level"),
                "impact_reduction_percent": r.get("impact_reduction_percent"),
                "impact_reduction": r.get("impact_reduction"),
                "not_computed_reason": r.get("not_computed_reason"),
                "selected_candidate": r.get("selected_candidate"),
                "level_results": r.get("levels"),
                "parameter_source_type": r.get("parameter_source_type"),
                "parameter_source_claim": r.get("parameter_source_claim"),
                "parameter_verification_status": r.get("parameter_verification_status"),
                "human_review_required": r.get("human_review_required"),
                "uncertainty_note": r.get("uncertainty_note"),
                "parameter_intervals": r.get("parameter_intervals"),
                "llm_declared_calculation_mode": r.get("llm_declared_calculation_mode"),
                "system_normalization_notes": r.get("system_normalization_notes"),
            })
    return rows


def _flatten_opportunities(opportunities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for row in opportunities:
        if not isinstance(row, dict):
            continue
        rows.append({
            "opportunity_family_id": row.get("opportunity_family_id"),
            "name": row.get("name"),
            "target_scope": row.get("target_scope"),
            "intervention_level": row.get("intervention_level"),
            "target_product": row.get("target_product"),
            "target_material": row.get("target_material"),
            "linked_record_ids": ", ".join(str(x) for x in row.get("linked_record_ids") or []),
            "linked_impact_share": row.get("linked_impact_share"),
            "allowed_calculation_modes": ", ".join(str(x) for x in row.get("allowed_calculation_modes") or []),
            "evidence_or_data_needed": "; ".join(str(x) for x in row.get("evidence_or_data_needed") or []),
            "description": row.get("description"),
        })
    return rows


def _flatten_mappings(mappings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for m in mappings:
        if isinstance(m, dict):
            accepted = m.get("accepted_candidates") or []
            first = accepted[0] if accepted and isinstance(accepted[0], dict) else {}
            rows.append({
                "scenario_id": m.get("scenario_id"),
                "contract_id": m.get("contract_id"),
                "status": m.get("status"),
                "reason": m.get("reason"),
                "candidate_count": m.get("candidate_count"),
                "accepted_candidate_count": m.get("accepted_candidate_count"),
                "selected_candidate_name": first.get("name"),
                "selected_candidate_reference_product": first.get("reference_product"),
                "selected_candidate_location": first.get("location"),
            })
    return rows

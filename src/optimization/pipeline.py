from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from .baseline import build_case_model
from .compliance import build_methodology_compliance
from .contracts import build_contracts
from .evidence import build_evidence_rationale
from .executors import run_executors
from .intervals import build_optimization_intervals
from .io import read_json, write_json
from .mapping import map_contracts
from .portfolio import build_portfolios
from .relationships import build_strategy_relationships
from .reporting import refresh_paper_audit_runtime, write_paper_audit_report, write_reports
from .scenario_planner import build_scenarios
from src.runtime_settings import effective_formal_runtime_settings


def run_optimization_stage(
    *,
    repo: Path,
    case_id: str,
    source_full_pipeline: Path,
    output_dir: Path,
    run_label: str,
    model: str | None,
    max_hotspots: int = 12,
    hotspot_coverage_threshold: float = 0.90,
    min_hotspots: int = 3,
    project: str | None = None,
    database: str | None = None,
    use_llm: bool = True,
    scenario_doc_path: Path | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    audit: dict[str, Any] = {
        "schema_version": "baseline_driven_optimization_pipeline_audit_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "case_id": case_id,
        "run_label": run_label,
        "repo": str(repo),
        "source_full_pipeline": str(source_full_pipeline),
        "output_dir": str(output_dir),
        "model": model,
        "project": project,
        "database": database,
        "scenario_doc_path": str(scenario_doc_path) if scenario_doc_path else "",
        "formal_runtime_settings": effective_formal_runtime_settings(),
        "hotspot_selection_policy": {
            "policy": "cumulative_absolute_impact_share_threshold_with_min_and_max",
            "coverage_threshold": hotspot_coverage_threshold,
            "min_hotspots": min_hotspots,
            "max_hotspots": max_hotspots,
        },
        "policy": "baseline_snapshot_is_only_fact_source; legacy taxonomy/report/provider-substitution pipeline is not used",
        "steps": [],
    }

    def step(name: str, fn):
        started = datetime.now()
        result = fn()
        elapsed = (datetime.now() - started).total_seconds()
        audit["steps"].append({"name": name, "status": "ok", "elapsed_seconds": elapsed})
        write_json(output_dir / "optimization_audit.json", audit)
        return result

    case_model = step("case_model_from_baseline", lambda: build_case_model(
        source_full_pipeline=source_full_pipeline,
        output_dir=output_dir,
        case_id=case_id,
        max_hotspots=max_hotspots,
        hotspot_coverage_threshold=hotspot_coverage_threshold,
        min_hotspots=min_hotspots,
    ))
    if scenario_doc_path:
        def load_existing_scenarios():
            doc = read_json(scenario_doc_path)
            write_json(output_dir / "02_scenarios" / "optimization_scenarios.json", doc)
            return doc

        scenario_doc = step("scenario_design_reuse_existing", load_existing_scenarios)
    else:
        scenario_doc = step("scenario_design", lambda: build_scenarios(
            case_model=case_model,
            output_dir=output_dir,
            model=model,
            use_llm=use_llm,
            project=project,
            database=database,
        ))
    contracts_doc = step("contract_normalization", lambda: build_contracts(
        scenario_doc=scenario_doc,
        case_model=case_model,
        output_dir=output_dir,
    ))
    compliance_doc = step("methodology_compliance", lambda: build_methodology_compliance(
        case_model=case_model,
        scenario_doc=scenario_doc,
        contracts_doc=contracts_doc,
        output_dir=output_dir,
    ))
    mapping_doc = step("database_and_parameter_mapping", lambda: map_contracts(
        contracts_doc=contracts_doc,
        case_model=case_model,
        output_dir=output_dir,
        project=project,
        database=database,
    ))
    results_doc = step("lcia_execution", lambda: run_executors(
        contracts_doc=contracts_doc,
        mapping_doc=mapping_doc,
        case_model=case_model,
        output_dir=output_dir,
        project=project,
        database=database,
    ))
    portfolio_doc = step("portfolio_construction", lambda: build_portfolios(
        results_doc=results_doc,
        scenario_doc=scenario_doc,
        output_dir=output_dir,
    ))
    relationships_doc = step("strategy_relationship_graph", lambda: build_strategy_relationships(
        scenario_doc=scenario_doc,
        compliance_doc=compliance_doc,
        output_dir=output_dir,
    ))
    interval_doc = step("combined_pathway_intervals", lambda: build_optimization_intervals(
        case_model=case_model,
        scenario_doc=scenario_doc,
        results_doc=results_doc,
        compliance_doc=compliance_doc,
        relationships_doc=relationships_doc,
        output_dir=output_dir,
        project=project,
        database=database,
    ))
    evidence_doc = step("evidence_and_rationale", lambda: build_evidence_rationale(
        case_model=case_model,
        scenario_doc=scenario_doc,
        contracts_doc=contracts_doc,
        mapping_doc=mapping_doc,
        results_doc=results_doc,
        portfolio_doc=portfolio_doc,
        compliance_doc=compliance_doc,
        relationships_doc=relationships_doc,
        interval_doc=interval_doc,
        output_dir=output_dir,
    ))
    report_summary = step("technical_report", lambda: write_reports(
        case_model=case_model,
        scenario_doc=scenario_doc,
        contracts_doc=contracts_doc,
        mapping_doc=mapping_doc,
        results_doc=results_doc,
        portfolio_doc=portfolio_doc,
        evidence_doc=evidence_doc,
        compliance_doc=compliance_doc,
        relationships_doc=relationships_doc,
        interval_doc=interval_doc,
        output_dir=output_dir,
        write_paper_audit=False,
    ))
    llm_audit = scenario_doc.get("llm_planner_audit") if isinstance(scenario_doc.get("llm_planner_audit"), dict) else {}
    llm_error_sections = _llm_error_sections(llm_audit) if use_llm else []
    audit["completed_at"] = datetime.now().isoformat(timespec="seconds")
    audit["status"] = "completed_with_llm_errors" if llm_error_sections else "ok"
    if llm_error_sections:
        audit["llm_error_sections"] = llm_error_sections
        audit["llm_status_note"] = (
            "Optimization completed, but one or more requested LLM planning/parameterization calls failed; "
            "deterministic scenarios and data-gap shells may dominate the result."
        )
    audit["outputs"] = {
        "case_model": str(output_dir / "01_case_model" / "case_model.json"),
        "scenarios": str(output_dir / "02_scenarios" / "optimization_scenarios.json"),
        "contracts": str(output_dir / "03_contracts" / "calculation_contracts.json"),
        "methodology_compliance": str(output_dir / "04_methodology" / "methodology_compliance.json"),
        "mapping_audit": str(output_dir / "04_mapping" / "mapping_audit.json"),
        "computed_results": str(output_dir / "05_lcia" / "computed_results.json"),
        "combined_pathway_results": str(output_dir / "05_lcia" / "combined_pathway_results.json"),
        "diagnostic_portfolios": str(output_dir / "06_portfolios" / "portfolios.json"),
        "strategy_relationships": str(output_dir / "06_relationships" / "strategy_relationships.json"),
        "optimization_intervals": str(output_dir / "08_intervals" / "optimization_intervals.json"),
    }
    for optional_key, output_key in [
        ("evidence_rationale", "evidence_rationale_json"),
        ("evidence_register", "evidence_register_json"),
        ("parameter_interval_register", "parameter_interval_register_json"),
        ("strategy_resolution_audit", "strategy_resolution_audit_json"),
        ("technical_report", "technical_report"),
        ("technical_report_zh", "technical_report_zh"),
        ("optimization_summary_audit", "optimization_summary_audit_json"),
        ("optimization_readable_audit", "optimization_readable_audit_md"),
    ]:
        if output_key in report_summary.get("outputs", {}):
            audit["outputs"][optional_key] = report_summary["outputs"][output_key]
    write_json(output_dir / "optimization_audit.json", audit)
    paper_outputs = write_paper_audit_report(
        case_model=case_model,
        scenario_doc=scenario_doc,
        contracts_doc=contracts_doc,
        mapping_doc=mapping_doc,
        results_doc=results_doc,
        portfolio_doc=portfolio_doc,
        evidence_doc=evidence_doc,
        compliance_doc=compliance_doc,
        relationships_doc=relationships_doc,
        interval_doc=interval_doc,
        output_dir=output_dir,
        pipeline_audit=audit,
    )
    audit["outputs"].update({
        "paper_audit_report": paper_outputs["paper_audit_report_md"],
        "paper_audit_report_json": paper_outputs["paper_audit_report_json"],
        "paper_audit_rows_csv": paper_outputs["paper_audit_rows_csv"],
        "paper_audit_strategies_csv": paper_outputs["paper_audit_strategies_csv"],
    })
    report_summary.setdefault("outputs", {}).update(paper_outputs)
    write_json(output_dir / "optimization_audit.json", audit)
    write_json(output_dir / "07_report" / "report_summary.json", report_summary)
    runtime_refresh = refresh_paper_audit_runtime(output_dir)
    audit["runtime_refresh"] = runtime_refresh
    write_json(output_dir / "optimization_audit.json", audit)
    return audit


def _llm_error_sections(llm_audit: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def walk(node: Any, path: list[str]) -> None:
        if isinstance(node, dict):
            status = str(node.get("status") or "").lower()
            if status in {"error", "json_error", "llm_json_error"}:
                out.append({
                    "path": ".".join(path) or "llm_planner_audit",
                    "status": node.get("status"),
                    "error": str(node.get("error") or node.get("repair_error") or "")[:1000],
                })
            for key, value in node.items():
                if isinstance(value, dict):
                    walk(value, [*path, str(key)])
        elif isinstance(node, list):
            for idx, value in enumerate(node):
                if isinstance(value, dict):
                    walk(value, [*path, str(idx)])

    walk(llm_audit, ["llm_planner_audit"])
    return out

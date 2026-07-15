from __future__ import annotations

import shutil
import time
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import compile_contracts
from .decisions import make_computability_decisions
from .ingestion import (
    apply_source_component_recipes,
    apply_source_external_factor_rules,
    apply_source_transport_distance_rules,
    infer_case_context_from_lci,
    ingest_lci_csv,
)
from .interpreter import interpret_rows
from .lcia import DEFAULT_IMPACT_METHOD, run_baseline_lcia
from .llm_planning import apply_llm_mapping_plan_to_contracts, build_llm_mapping_plan
from .mapping import retrieve_and_evaluate
from .materialization import materialize_inventory, structured_lci_to_bundle
from .repair import apply_repair_queries_to_contracts, build_query_repair_audit
from .reporting import readable_report, row_audit_rows, validity_from_decisions
from .schema import CaseRunSpec, SourceMethodProfile, to_plain
from .source_profile import build_source_method_profile, normalize_target_metric
from .utils import first_present, sha256_file, slug, write_csv, write_json
from src.pipeline.source_alignment_contract import apply_source_allocation_contract_to_records
from src.runtime_settings import effective_formal_runtime_settings


@dataclass
class BaselineRunConfig:
    input_path: str
    run_tag: str
    case_id: str = ""
    product_name: str = ""
    functional_unit: str = ""
    system_boundary: str = ""
    target_metric: str = ""
    target_location: str = ""
    location_fallback: list[str] | None = None
    project: str = "llm_lca_bw2_clean"
    database: str = "ecoinvent-3.9.1-cutoff"
    source_alignment_config: str = ""
    use_llm: bool = False
    use_llm_query_expansion: bool = False
    enable_search: bool = False
    output_root: str = "artifacts/baseline/full_pipeline"
    legacy_artifact_root: str = "artifacts"


class BaselineEngine:
    def __init__(self, config: BaselineRunConfig):
        self.config = config
        self.tag = slug(config.run_tag, "baseline")
        self.case_id = slug(config.case_id or config.run_tag, self.tag)
        self.output_dir = Path(config.output_root) / self.tag
        self.legacy_root = Path(config.legacy_artifact_root)
        self.started = time.time()

    def run(self) -> dict[str, Any]:
        cfg = self.config
        self._ensure_dirs()
        input_path = Path(cfg.input_path)
        source_profile = build_source_method_profile(
            config_path=cfg.source_alignment_config or None,
            cli_functional_unit=cfg.functional_unit,
            cli_system_boundary=cfg.system_boundary,
            cli_target_metric=cfg.target_metric,
            cli_target_location=cfg.target_location,
            cli_location_fallback=list(cfg.location_fallback or []),
            project=cfg.project,
        )
        rows = ingest_lci_csv(input_path)
        rows, component_recipe_audit = apply_source_component_recipes(
            rows,
            source_profile.component_recipe_rules,
        )
        rows, remaining_external_factor_rules, external_factor_expansion_audit = apply_source_external_factor_rules(
            rows,
            source_profile.external_factor_rules,
        )
        source_profile.external_factor_rules = remaining_external_factor_rules
        rows, source_transport_distance_audit = apply_source_transport_distance_rules(
            rows,
            source_profile.transport_distance_rules,
        )
        rows, source_allocation_audit = self._apply_source_allocation_to_rows(rows, source_profile)
        inferred = infer_case_context_from_lci(rows)
        product_name = str(first_present(cfg.product_name, inferred.get("product_name"), "foreground_product"))
        functional_unit = str(first_present(cfg.functional_unit, source_profile.functional_unit, inferred.get("functional_unit"), "unit"))
        system_boundary = str(first_present(cfg.system_boundary, source_profile.system_boundary, inferred.get("system_boundary"), "unspecified_lci_boundary"))
        target_metric_value = first_present(cfg.target_metric, source_profile.target_metric, inferred.get("target_metric"), "gwp100")
        target_metric, normalized_impact_method = normalize_target_metric(target_metric_value)
        impact_method = source_profile.impact_method or normalized_impact_method
        if cfg.target_metric:
            impact_method = normalized_impact_method
        source_profile.target_metric = target_metric
        source_profile.impact_method = impact_method
        source_profile.functional_unit = source_profile.functional_unit or functional_unit
        source_profile.system_boundary = source_profile.system_boundary or system_boundary
        case_spec = CaseRunSpec(
            case_id=self.case_id,
            run_tag=self.tag,
            input_path=str(input_path),
            input_sha256=sha256_file(input_path),
            product_name=product_name,
            functional_unit=functional_unit,
            system_boundary=system_boundary,
            target_metric=target_metric,
            target_location=cfg.target_location or source_profile.target_location,
            location_fallback=list(cfg.location_fallback or source_profile.location_fallback or ["RoW", "GLO"]),
            project=cfg.project,
            database=cfg.database,
            source_alignment_config=cfg.source_alignment_config,
            source_alignment_config_sha256=sha256_file(cfg.source_alignment_config) if cfg.source_alignment_config and Path(cfg.source_alignment_config).exists() else "",
            use_llm=cfg.use_llm,
            use_llm_query_expansion=cfg.use_llm_query_expansion,
            enable_search=cfg.enable_search,
            metadata={"case_context_uncertainty": inferred.get("case_context_uncertainty") or []},
        )
        case_context = {
            **inferred,
            "product_name": product_name,
            "functional_unit": functional_unit,
            "system_boundary": system_boundary,
            "target_metric": target_metric,
        }

        self._write_inputs(
            case_spec,
            rows,
            case_context,
            source_profile,
            component_recipe_audit,
            external_factor_expansion_audit,
            source_transport_distance_audit,
            source_allocation_audit,
        )

        interpretations = interpret_rows(
            rows=rows,
            case_context=case_context,
            source_profile=source_profile.to_dict(),
            use_llm=cfg.use_llm,
            enable_search=cfg.enable_search,
        )
        contracts = compile_contracts(rows, interpretations, source_profile.to_dict(), case_context=case_context)
        semantic_llm_search = str(os.environ.get("BASELINE_ENABLE_LLM_SEMANTIC_SEARCH") or "").strip().lower() in {
            "1",
            "true",
            "yes",
            "y",
            "on",
        }
        llm_mapping_plan = build_llm_mapping_plan(
            rows=rows,
            contracts=contracts,
            case_context=case_context,
            source_profile=source_profile.to_dict(),
            use_llm=cfg.use_llm,
            enable_search=semantic_llm_search,
        )
        contracts = apply_llm_mapping_plan_to_contracts(contracts=contracts, llm_plan=llm_mapping_plan)
        retrieval_requests, evaluations, mapping_audit = retrieve_and_evaluate(
            rows=rows,
            contracts=contracts,
            project=cfg.project,
            database=cfg.database,
            target_location=case_spec.target_location,
            location_fallback=list(case_spec.location_fallback or ["RoW", "GLO"]),
        )
        repair_audit = build_query_repair_audit(
            contracts=contracts,
            evaluations=evaluations,
            use_llm_query_expansion=cfg.use_llm_query_expansion,
            enable_search=semantic_llm_search,
        )
        if repair_audit.get("status") == "attempted":
            repaired_contracts = apply_repair_queries_to_contracts(contracts=contracts, repair_audit=repair_audit)
            repair_requests, repair_evals, repair_mapping_audit = retrieve_and_evaluate(
                rows=rows,
                contracts=repaired_contracts,
                project=cfg.project,
                database=cfg.database,
                target_location=case_spec.target_location,
                location_fallback=list(case_spec.location_fallback or ["RoW", "GLO"]),
            )
            contracts = repaired_contracts
            retrieval_requests.extend(repair_requests)
            evaluations.extend(repair_evals)
            mapping_audit["repair_mapping_audit"] = repair_mapping_audit

        decisions = make_computability_decisions(
            rows=rows,
            contracts=contracts,
            evaluations=evaluations,
            source_profile=source_profile.to_dict(),
        )
        structured, exchanges, materialization_audit = materialize_inventory(
            rows=rows,
            decisions=decisions,
            product_name=product_name,
            functional_unit=functional_unit,
            system_boundary=system_boundary,
            source_profile=source_profile.to_dict(),
        )
        materialization_audit["source_allocation_audit"] = source_allocation_audit
        materialization_audit["source_transport_distance_audit"] = source_transport_distance_audit
        preliminary_validity = validity_from_decisions(decisions, None)
        result = None
        lcia_error = None
        if preliminary_validity.get("unresolved_required_count") == 0:
            try:
                result = run_baseline_lcia(
                    structured_lci=structured,
                    target_metric=target_metric,
                    project=cfg.project,
                    database=cfg.database,
                    impact_method=source_profile.impact_method or DEFAULT_IMPACT_METHOD,
                    foreground_db=f"llm_lca_foreground_{self.tag}",
                    contribution_db=f"llm_lca_foreground_{self.tag}_contribution",
                )
            except Exception as exc:
                lcia_error = repr(exc)
        validity = validity_from_decisions(decisions, result)
        if lcia_error:
            validity.update(
                {
                    "result_class": "diagnostic_lcia_execution_failed",
                    "can_be_used_as_final_lca": False,
                    "can_report_final_lca": False,
                    "lcia_error": lcia_error,
                }
            )
        row_audit = row_audit_rows(
            rows=rows,
            contracts=contracts,
            evaluations=evaluations,
            decisions=decisions,
            exchanges=exchanges,
            result=result,
        )

        paths = self._write_outputs(
            case_spec=case_spec,
            source_profile=source_profile,
            case_context=case_context,
            rows=rows,
            interpretations=interpretations,
            contracts=contracts,
            retrieval_requests=retrieval_requests,
            evaluations=evaluations,
            mapping_audit=mapping_audit,
            repair_audit=repair_audit,
            llm_mapping_plan=llm_mapping_plan,
            decisions=decisions,
            structured=structured,
            exchanges=exchanges,
            materialization_audit=materialization_audit,
            result=result,
            validity=validity,
            row_audit=row_audit,
        )
        summary = {
            "schema_version": "lci_first_baseline_run_summary_v1",
            "case_id": self.case_id,
            "run_tag": self.tag,
            "status": validity.get("result_class"),
            "can_be_used_as_final_lca": validity.get("can_be_used_as_final_lca"),
            "elapsed_seconds": round(time.time() - self.started, 3),
            "output_dir": str(self.output_dir),
            "legacy_artifacts": paths.get("legacy_artifacts"),
            "validity": validity,
            "formal_runtime_settings": effective_formal_runtime_settings(os.environ),
        }
        write_json(self.output_dir / "run_summary.json", summary)
        self._write_manifest(case_spec, summary, paths)
        return summary

    def _ensure_dirs(self) -> None:
        for rel in [
            "00_inputs",
            "01_case_context",
            "02_row_interpretation",
            "03_contracts",
            "04_mapping",
            "05_decisions",
            "06_inventory",
            "07_lcia",
            "08_report",
        ]:
            (self.output_dir / rel).mkdir(parents=True, exist_ok=True)
        (self.legacy_root / "mapping").mkdir(parents=True, exist_ok=True)
        (self.legacy_root / "results").mkdir(parents=True, exist_ok=True)
        (self.legacy_root / "input").mkdir(parents=True, exist_ok=True)

    def _apply_source_allocation_to_rows(
        self,
        rows: list[Any],
        source_profile: SourceMethodProfile,
    ) -> tuple[list[Any], dict[str, Any]]:
        if not self.config.source_alignment_config:
            return rows, {
                "schema_version": "lci_first_source_allocation_audit_v1",
                "status": "not_checked_no_source_alignment_config",
            }
        row_dicts = [r.to_dict() if hasattr(r, "to_dict") else dict(r) for r in rows]
        try:
            scaled_dicts, audit = apply_source_allocation_contract_to_records(
                row_dicts,
                case_id=self.case_id,
                config_path=self.config.source_alignment_config,
            )
        except Exception as exc:
            audit = {
                "schema_version": "lci_first_source_allocation_audit_v1",
                "status": "error",
                "error": repr(exc),
            }
            raise
        audit = {
            "schema_version": "lci_first_source_allocation_audit_v1",
            **(audit or {}),
        }
        source_profile.constraints.setdefault("source_allocation_audit", audit)
        source_profile.constraints.setdefault("source_alignment_profile", {})
        if isinstance(source_profile.constraints["source_alignment_profile"], dict):
            source_profile.constraints["source_alignment_profile"]["source_allocation_audit"] = audit
        return [self._row_from_plain_dict(row) for row in scaled_dicts], audit

    @staticmethod
    def _row_from_plain_dict(row: dict[str, Any]) -> Any:
        from .schema import LciRowObservation

        return LciRowObservation(
            record_id=str(row.get("record_id") or ""),
            flow_name=str(row.get("flow_name") or ""),
            amount=float(row.get("amount") or 0),
            unit=str(row.get("unit") or ""),
            direction=str(row.get("direction") or "input"),
            flow_type=str(row.get("flow_type") or ""),
            category=str(row.get("category") or ""),
            stage=str(row.get("stage") or ""),
            process_name=str(row.get("process_name") or ""),
            notes=str(row.get("notes") or ""),
            raw=dict(row.get("raw") or {}),
            metadata=dict(row.get("metadata") or {}),
        )

    def _write_inputs(
        self,
        case_spec: CaseRunSpec,
        rows: list[Any],
        case_context: dict[str, Any],
        source_profile: SourceMethodProfile,
        component_recipe_audit: dict[str, Any] | None = None,
        external_factor_expansion_audit: dict[str, Any] | None = None,
        source_transport_distance_audit: dict[str, Any] | None = None,
        source_allocation_audit: dict[str, Any] | None = None,
    ) -> None:
        write_json(self.output_dir / "00_inputs" / "case_input_manifest.json", case_spec.to_dict())
        write_json(self.output_dir / "00_inputs" / "lci_rows.json", [r.to_dict() for r in rows])
        write_json(self.output_dir / "00_inputs" / "source_component_recipe_audit.json", component_recipe_audit or {})
        write_json(self.output_dir / "00_inputs" / "source_external_factor_expansion_audit.json", external_factor_expansion_audit or {})
        write_json(self.output_dir / "00_inputs" / "source_transport_distance_audit.json", source_transport_distance_audit or {})
        write_json(self.output_dir / "00_inputs" / "source_allocation_audit.json", source_allocation_audit or {})
        write_json(self.output_dir / "01_case_context" / "case_context.json", case_context)
        write_json(self.output_dir / "01_case_context" / "source_method_profile.json", source_profile.to_dict())

    def _write_outputs(self, **kwargs: Any) -> dict[str, Any]:
        case_spec: CaseRunSpec = kwargs["case_spec"]
        source_profile: SourceMethodProfile = kwargs["source_profile"]
        rows = kwargs["rows"]
        interpretations = kwargs["interpretations"]
        contracts = kwargs["contracts"]
        retrieval_requests = kwargs["retrieval_requests"]
        evaluations = kwargs["evaluations"]
        decisions = kwargs["decisions"]
        structured = kwargs["structured"]
        exchanges = kwargs["exchanges"]
        result = kwargs["result"]
        validity = kwargs["validity"]
        row_audit = kwargs["row_audit"]

        write_json(self.output_dir / "02_row_interpretation" / "row_role_interpretations.json", {"records": [x.to_dict() for x in interpretations]})
        write_json(self.output_dir / "03_contracts" / "baseline_row_contracts.json", {"records": [x.to_dict() for x in contracts]})
        write_json(self.output_dir / "03_contracts" / "llm_mapping_plan.json", kwargs.get("llm_mapping_plan") or {})
        write_json(self.output_dir / "04_mapping" / "retrieval_requests.json", {"requests": retrieval_requests})
        write_json(self.output_dir / "04_mapping" / "candidate_evaluations.json", {"records": [x.to_dict() for x in evaluations], "audit": kwargs["mapping_audit"]})
        write_json(self.output_dir / "04_mapping" / "query_repair_audit.json", kwargs["repair_audit"])
        write_json(self.output_dir / "05_decisions" / "computability_decisions.json", {"records": [x.to_dict() for x in decisions]})
        write_json(self.output_dir / "06_inventory" / "materialized_inventory.json", {"structured_lci": _structured_to_dict(structured), "exchanges": [x.to_dict() for x in exchanges], "audit": kwargs["materialization_audit"]})
        if result is not None:
            write_json(self.output_dir / "07_lcia" / "baseline_lcia_result.json", result.to_dict())
        else:
            write_json(self.output_dir / "07_lcia" / "baseline_lcia_result.json", {"status": "not_run", "validity": validity})
        write_json(self.output_dir / "08_report" / "baseline_row_audit.json", {"records": row_audit})
        write_csv(self.output_dir / "08_report" / "baseline_row_audit.csv", row_audit)
        report = readable_report(
            case_spec=case_spec.to_dict(),
            source_profile=source_profile.to_dict(),
            row_audit=row_audit,
            result=result,
            validity=validity,
        )
        (self.output_dir / "08_report" / "baseline_readable_report.md").write_text(report, encoding="utf-8")
        write_json(self.output_dir / "08_report" / "baseline_validity.json", validity)

        bundle = structured_lci_to_bundle(
            structured,
            metadata={
                "case_spec": case_spec.to_dict(),
                "source_method_profile": source_profile.to_dict(),
                "validity": validity,
                "baseline_row_contracts": [x.to_dict() for x in contracts],
                "computability_decisions": [x.to_dict() for x in decisions],
            },
        )
        mapping_snapshot = _mapping_snapshot(
            case_spec=case_spec,
            rows=rows,
            contracts=contracts,
            evaluations=evaluations,
            decisions=decisions,
        )
        legacy_mapping = self.legacy_root / "mapping" / f"mapping_{self.tag}_bw2ready_conversion_annotated.json"
        legacy_mapping_governed = self.legacy_root / "mapping" / f"mapping_{self.tag}_governed.json"
        legacy_bundle = self.legacy_root / "mapping" / f"bw2_ready_bundle_{self.tag}.json"
        legacy_bundle_audit = self.legacy_root / "mapping" / f"bw2_ready_bundle_{self.tag}_auditfixed.json"
        legacy_result = self.legacy_root / "results" / f"bw2_result_{self.tag}.json"
        legacy_result_audit = self.legacy_root / "results" / f"bw2_result_{self.tag}_auditfixed.json"
        legacy_validity = self.legacy_root / "results" / f"result_validity_{self.tag}.json"
        legacy_manifest = self.legacy_root / "results" / f"run_manifest_{self.tag}.json"
        write_json(legacy_mapping, mapping_snapshot)
        write_json(legacy_mapping_governed, mapping_snapshot)
        write_json(legacy_bundle, bundle)
        write_json(legacy_bundle_audit, bundle)
        if result is not None:
            write_json(legacy_result, result.to_dict())
            write_json(legacy_result_audit, result.to_dict())
        else:
            write_json(legacy_result, {"status": "not_run", "validity": validity})
            write_json(legacy_result_audit, {"status": "not_run", "validity": validity})
        write_json(legacy_validity, validity)
        if Path(case_spec.input_path).exists():
            shutil.copy2(case_spec.input_path, self.output_dir / "00_inputs" / Path(case_spec.input_path).name)
        return {
            "legacy_artifacts": {
                "mapping": str(legacy_mapping),
                "governed_mapping": str(legacy_mapping_governed),
                "bundle": str(legacy_bundle),
                "bundle_auditfixed": str(legacy_bundle_audit),
                "result": str(legacy_result),
                "result_auditfixed": str(legacy_result_audit),
                "validity": str(legacy_validity),
                "manifest": str(legacy_manifest),
            }
        }

    def _write_manifest(self, case_spec: CaseRunSpec, summary: dict[str, Any], paths: dict[str, Any]) -> None:
        manifest = {
            "schema_version": "lci_first_baseline_run_manifest_v1",
            "case_id": self.case_id,
            "run_tag": self.tag,
            "elapsed_seconds": summary.get("elapsed_seconds"),
            "input_path": case_spec.input_path,
            "output_dir": str(self.output_dir),
            "legacy_artifacts": paths.get("legacy_artifacts"),
            "status": summary.get("status"),
            "can_be_used_as_final_lca": summary.get("can_be_used_as_final_lca"),
            "formal_runtime_settings": effective_formal_runtime_settings(os.environ),
        }
        write_json(self.output_dir / "run_manifest.json", manifest)
        write_json(self.legacy_root / "results" / f"run_manifest_{self.tag}.json", manifest)


def _structured_to_dict(structured: Any) -> dict[str, Any]:
    return {
        "product_name": structured.product_name,
        "functional_unit": structured.functional_unit,
        "system_boundary": structured.system_boundary,
        "records": [r.to_dict() for r in structured.records],
        "metadata": structured.metadata,
    }


def _mapping_snapshot(
    *,
    case_spec: CaseRunSpec,
    rows: list[Any],
    contracts: list[Any],
    evaluations: list[Any],
    decisions: list[Any],
) -> dict[str, Any]:
    evals_by_id: dict[str, list[Any]] = {}
    for ev in evaluations:
        evals_by_id.setdefault(ev.record_id, []).append(ev)
    decisions_by_id = {d.record_id: d for d in decisions}
    contracts_by_id = {c.record_id: c for c in contracts}
    requests: list[dict[str, Any]] = []
    for row_obj in rows:
        row = row_obj.to_dict() if hasattr(row_obj, "to_dict") else dict(row_obj)
        rid = str(row.get("record_id") or "")
        decision = decisions_by_id.get(rid)
        contract = contracts_by_id.get(rid)
        accepted = [ev for ev in evals_by_id.get(rid, []) if ev.decision == "accept"]
        decision_selected = decision.selected_candidate if decision and isinstance(decision.selected_candidate, dict) else {}
        selected = decision_selected or (accepted[0].raw_candidate if accepted else {})
        requests.append(
            {
                "record_id": rid,
                "raw_flow_name": row.get("flow_name"),
                "canonical_flow_name": row.get("flow_name"),
                "amount": row.get("amount"),
                "unit": row.get("unit"),
                "flow_type": row.get("flow_type"),
                "direction": row.get("direction"),
                "stage": row.get("stage"),
                "object_type": contract.provider_family if contract else "",
                "mapping_contract": {
                    "provider_family": contract.provider_family if contract else "",
                    "provider_family_contract": contract.provider_family_contract if contract else {},
                    "forbidden_candidate_patterns": contract.forbidden_candidate_patterns if contract else [],
                },
                "resolution_candidates": [ev.raw_candidate for ev in evals_by_id.get(rid, [])],
                "mapped_dataset": selected.get("candidate_name") or selected.get("activity_name"),
                "mapped_candidate_id": selected.get("candidate_id") or selected.get("provider_id"),
                "resolution_decision": "accept" if selected else "reject",
                "decision": "accept" if selected else "reject",
                "review_state": "accepted_by_lci_first_evaluator" if selected else "not_accepted_by_lci_first_evaluator",
                "mapping_path": "lci_first_contract_engine",
                "calculation_policy": {
                    "include_in_calculation": bool(decision.include_in_lcia) if decision else False,
                    "calculation_route": decision.calculation_route if decision else "",
                    "mapping_quality": decision.final_status if decision else "",
                    "required_human_check": bool(decision.review_required) if decision else True,
                    "policy_source": "lci_first_computability_decision",
                },
                "metadata": {
                    "lci_first_contract": contract.to_dict() if contract else {},
                    "lci_first_computability_decision": decision.to_dict() if decision else {},
                    "raw_row": row.get("raw") or row,
                },
            }
        )
    return {
        "schema_version": "lci_first_mapping_snapshot_v1",
        "request_count": len(requests),
        "requests": requests,
        "metadata": {
            "mapping_backend": "lci_first_contract_engine",
            "case_id": case_spec.case_id,
            "run_tag": case_spec.run_tag,
        },
    }

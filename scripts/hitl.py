#!/usr/bin/env python3
from __future__ import annotations

"""CLI for the optional HITL optimization-strategy workflow."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hitl.io import read_json
from src.hitl.excel_adapter import import_independent_xlsx, import_review_xlsx
from src.hitl.proposal_pipeline import evaluate_independent_proposals
from src.hitl.reporting import export_audit_report
from src.hitl.revalidate import revalidate_run
from src.hitl.reviews import build_consensus, import_review
from src.hitl.tasks import (
    create_run,
    export_independent_tasks,
    export_system_review_tasks,
    freeze_independent,
    import_independent_submission,
)
from src.hitl.versions import create_revision


def _path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Human-in-the-loop strategy validation workflow")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("replan-expert-strategy", help="bounded LLM feedback planning with explicit parameter origins and original-engine exploratory calculation")
    p.add_argument("--submission", required=True)
    p.add_argument("--case-model", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--source-project", required=True)
    p.add_argument("--database", required=True)
    p.add_argument("--archived-plan")
    p.add_argument("--system-snapshot")
    p.add_argument("--max-rounds", type=int, default=3)

    p = sub.add_parser("execute-expert-case", help="plan expert revisions and supplements through the existing LLM and LCA engines in a new isolated branch")
    p.add_argument("--intake-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--expert-id", required=True)
    p.add_argument("--case", required=True, dest="case_key")
    p.add_argument("--model", required=True)
    p.add_argument("--project", required=True)
    p.add_argument("--database", required=True)
    p.add_argument("--source-context-dir", default=None)

    p = sub.add_parser("validate-expert-plan", help="revalidate archived expert plans and rebuild combinations in a copied Brightway project")
    p.add_argument("--source-branch", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--source-project", required=True)
    p.add_argument("--database", required=True)
    p.add_argument("--fidelity-audit-root", default=None)

    p = sub.add_parser("create", help="create an isolated HITL run")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--case-model", required=True)
    p.add_argument("--expert-roster", required=True)
    p.add_argument("--assignments", required=True)
    p.add_argument("--workflow-mode", choices=["independent_then_system", "system_first"], default="independent_then_system")

    p = sub.add_parser("export-independent", help="export strategy-blind independent expert tasks")
    p.add_argument("--run-dir", required=True)

    p = sub.add_parser("import-independent", help="import one independent proposal")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--submission", required=True)
    p.add_argument("--allow-late", action="store_true")

    p = sub.add_parser("freeze-independent", help="freeze independent submissions with an explicit completion record")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--completion-records", required=True)

    p = sub.add_parser("export-system-review", help="export system strategy five-dimension review tasks")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--scenario-doc", required=True)
    p.add_argument("--contracts", required=True)
    p.add_argument("--compliance", required=True)
    p.add_argument("--mapping", required=True)
    p.add_argument("--results", required=True)

    p = sub.add_parser(
        "evaluate-independent-proposals",
        help="run frozen independent proposals through the existing optimization engine",
    )
    p.add_argument("--run-dir", required=True)
    p.add_argument("--proposal-specs", required=True, help="researcher-authored JSON mapping every frozen proposal to an explicit scenario, planner_parameterization request, or blocker")
    p.add_argument("--scenario-doc", required=True)
    p.add_argument("--contracts", required=True)
    p.add_argument("--compliance", required=True)
    p.add_argument("--mapping", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--project", default=None)
    p.add_argument("--database", default=None)
    p.add_argument("--actor", default="hitl_cli")
    p.add_argument("--model", default=None, help="model for the existing scenario parameterizer and optional external evidence retrieval")
    p.add_argument("--evidence-search", action="store_true", help="after a completed database search has no accepted match, ask the configured search-enabled LLM for unverified source leads")

    p = sub.add_parser("import-review", help="import one immutable strategy review")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--review", required=True)

    p = sub.add_parser("import-independent-xlsx", help="archive and validate one independent proposal workbook")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--submission-xlsx", required=True)
    p.add_argument("--allow-late", action="store_true")

    p = sub.add_parser("import-review-xlsx", help="archive and validate one five-dimension review workbook")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--review-xlsx", required=True)

    p = sub.add_parser("revise", help="create a parent/child strategy version")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--strategy-id", required=True)
    p.add_argument("--changes", required=True, help="JSON list or object containing changes")
    p.add_argument("--modified-by", required=True)
    p.add_argument("--source-review-id", required=True)

    p = sub.add_parser("consensus", help="apply explicit multi-expert consensus decisions")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--decisions", required=True)
    p.add_argument("--operator-id", required=True)

    p = sub.add_parser("revalidate", help="run approved strategy versions through existing calculation chain")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--project", default=None)
    p.add_argument("--database", default=None)
    p.add_argument("--actor", default="hitl_cli")
    p.add_argument("--model", default=None, help="model used only for optional external evidence retrieval")
    p.add_argument("--evidence-search", action="store_true", help="after a completed database search has no accepted match, ask the configured search-enabled LLM for unverified source leads")

    p = sub.add_parser("report", help="export audit summaries")
    p.add_argument("--run-dir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate-expert-plan":
        from src.hitl.isolation import copy_brightway_project
        from src.hitl.planned_validation import validate_archived_branch
        output = _path(args.output_dir)
        if output.exists():
            raise ValueError("new output directory required")
        # The isolation manifest is placed alongside the append-only output.
        isolation_dir = output.parent / (output.name + "_isolation")
        isolation_dir.mkdir(parents=True, exist_ok=False)
        project = copy_brightway_project(args.source_project, isolation_dir)
        _print(validate_archived_branch(
            _path(args.source_branch), output_dir=output, project=project, database=args.database,
            fidelity_audit_root=_path(args.fidelity_audit_root) if args.fidelity_audit_root else None,
        ))
    elif args.command == "replan-expert-strategy":
        import os
        from src.llm.model_profiles import apply_llm_model_profile
        from src.hitl.feedback_planning import replan_with_feedback
        from src.hitl.isolation import copy_brightway_project
        apply_llm_model_profile(args.model, force=True)
        output = _path(args.output_dir)
        if output.exists():
            raise FileExistsError("new append-only output required")
        isolation = output.parent / (output.name + "_isolation")
        isolation.mkdir(parents=True, exist_ok=False)
        project = copy_brightway_project(args.source_project, isolation)
        os.environ["LLM_LCA_TOKEN_USAGE_DIR"] = str(output.parent / "token_usage" / output.name)
        os.environ["LLM_LCA_RUN_LABEL"] = "hitl_feedback_replanning"
        source = read_json(_path(args.submission))
        case = read_json(_path(args.case_model))
        os.environ["LLM_LCA_CASE_ID"] = case["case_id"]
        snapshot = read_json(_path(args.system_snapshot)) if args.system_snapshot else {}
        parent = next((s for s in snapshot.get("scenarios", []) if s["scenario_id"] == source.get("strategy_id")), None)
        fields = ("scenario_id", "name", "description", "target_scope", "target_material", "affected_record_ids", "calculation_mode", "assumptions", "allocation_assumption", "functional_equivalence_claim")
        examples = [{k: s.get(k) for k in fields} for s in snapshot.get("scenarios", []) if s.get("calculation_mode") in {"external_factor", "ratio_replacement"}][:4]
        _print(replan_with_feedback(submission=source, case_model=case, output_dir=output,
            model=args.model, project=project, database=args.database, parent_strategy=parent,
            archived_plan=_path(args.archived_plan) if args.archived_plan else None,
            examples=examples, max_rounds=args.max_rounds))
    elif args.command == "execute-expert-case":
        import os
        from src.llm.model_profiles import apply_llm_model_profile
        apply_llm_model_profile(args.model, force=True)
        os.environ["LLM_LCA_TOKEN_USAGE_DIR"] = str(_path(args.output_dir).parent / "token_usage" / args.expert_id / args.case_key)
        os.environ["LLM_LCA_RUN_LABEL"] = "hitl_unified_expert_planning"
        os.environ["LLM_LCA_CASE_ID"] = args.case_key
        from src.hitl.expert_execution import run_expert_case
        _print(run_expert_case(
            intake_dir=_path(args.intake_dir), output_dir=_path(args.output_dir),
            expert_id=args.expert_id, case_key=args.case_key, model=args.model,
            project=args.project, database=args.database,
            source_context_dir=_path(args.source_context_dir) if args.source_context_dir else None,
        ))
    elif args.command == "create":
        _print(create_run(run_dir=_path(args.run_dir), case_model_path=_path(args.case_model), roster_path=_path(args.expert_roster), assignments_path=_path(args.assignments), workflow_mode=args.workflow_mode))
    elif args.command == "export-independent":
        _print(export_independent_tasks(_path(args.run_dir)))
    elif args.command == "import-independent":
        _print(import_independent_submission(_path(args.run_dir), _path(args.submission), allow_late=args.allow_late))
    elif args.command == "freeze-independent":
        _print(freeze_independent(_path(args.run_dir), _path(args.completion_records)))
    elif args.command == "export-system-review":
        _print(export_system_review_tasks(_path(args.run_dir), scenario_doc_path=_path(args.scenario_doc), contracts_path=_path(args.contracts), compliance_path=_path(args.compliance), mapping_path=_path(args.mapping), results_path=_path(args.results)))
    elif args.command == "evaluate-independent-proposals":
        _print(evaluate_independent_proposals(
            _path(args.run_dir),
            proposal_specs_path=_path(args.proposal_specs),
            scenario_doc_path=_path(args.scenario_doc),
            contracts_path=_path(args.contracts),
            compliance_path=_path(args.compliance),
            mapping_path=_path(args.mapping),
            results_path=_path(args.results),
            project=args.project,
            database=args.database,
            actor=args.actor,
            model=args.model,
            enable_evidence_search=args.evidence_search,
        ))
    elif args.command == "import-review":
        _print(import_review(_path(args.run_dir), _path(args.review)))
    elif args.command == "import-independent-xlsx":
        _print(import_independent_xlsx(_path(args.run_dir), _path(args.submission_xlsx), allow_late=args.allow_late))
    elif args.command == "import-review-xlsx":
        _print(import_review_xlsx(_path(args.run_dir), _path(args.review_xlsx)))
    elif args.command == "revise":
        changes = read_json(_path(args.changes))
        if isinstance(changes, dict):
            changes = changes.get("changes")
        _print(create_revision(_path(args.run_dir), strategy_id=args.strategy_id, changes=changes, modified_by=args.modified_by, source_review_id=args.source_review_id))
    elif args.command == "consensus":
        _print(build_consensus(_path(args.run_dir), _path(args.decisions), actor=args.operator_id))
    elif args.command == "revalidate":
        _print(revalidate_run(_path(args.run_dir), project=args.project, database=args.database, actor=args.actor, model=args.model, enable_evidence_search=args.evidence_search))
    elif args.command == "report":
        _print(export_audit_report(_path(args.run_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

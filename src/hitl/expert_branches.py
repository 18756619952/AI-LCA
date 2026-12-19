from __future__ import annotations

"""Run each expert's system-strategy decisions in an isolated HITL branch."""

from copy import deepcopy
import json
import math
import re
from pathlib import Path
import shutil
from typing import Any

from .io import read_json, write_json, write_csv
from .revalidate import revalidate_run
from .reviews import import_review
from .schema import canonical_hash, sha256_file, utc_now
from .expert_strategy_adapter import normalize_expert_revision
from .revision_retrieval import retrieve_revision_context
from .versions import classify_changes, create_revision


def _load_submissions(source_root: Path) -> list[dict[str, Any]]:
    submissions: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    normalized_root = source_root / "normalized_submissions"
    for path in sorted(normalized_root.glob("*/*.json")):
        review = read_json(path)
        key = (str(review["case_id"]), str(review["expert_id"]), str(review["strategy_id"]))
        if key in seen:
            raise ValueError(f"duplicate normalized case/expert/strategy review: {key}")
        seen.add(key)
        submissions.append({
            "review": review,
            "source": path,
            "source_hash": sha256_file(path),
            "source_workbook": review.get("source_workbook"),
            "source_workbook_sha256": review.get("source_sha256"),
        })
    if len(submissions) != 26:
        raise ValueError(f"normalized intake must contain exactly 26 case/expert/strategy reviews; found {len(submissions)}")
    return sorted(submissions, key=lambda item: (item["review"]["case_id"], item["review"]["expert_id"], item["review"]["strategy_id"]))


def _case_key(case_id: str) -> str:
    if case_id.startswith("PP_Virgin_"):
        return "PP_Virgin"
    if case_id.startswith("PET_Virgin_"):
        return "PET_Virgin"
    raise ValueError(f"unsupported expert case_id: {case_id}")


def _new_branch(source_case: Path, destination: Path, expert_id: str) -> None:
    shutil.copytree(source_case, destination)
    for name in ("reviews", "strategy_versions", "consensus_history", "recomputed_01", "recomputed_02", "recomputed_03"):
        path = destination / name
        if path.exists():
            shutil.rmtree(path)
    for name in ("review_index.json", "strategy_versions.json", "consensus_decisions.json", "revalidation_results.json", "hitl_reviews.csv", "hitl_consensus.csv", "hitl_strategy_versions.csv", "expert_quantified_results.json", "before_after_gwp.csv", "hitl_audit_manifest.json", "hitl_audit_report.json", "hitl_audit_report.md"):
        path = destination / name
        if path.exists():
            path.unlink()
    state = read_json(source_case / "state.json")
    state.update({"run_id": destination.name, "state": "SYSTEM_REVIEW_TASK_EXPORTED", "workflow_mode": "system_first", "independent_phase_locked": False, "expert_count": 1, "assignment_count": 1, "updated_at": utc_now()})
    write_json(destination / "state.json", state)
    write_json(destination / "expert_roster.json", [{"expert_id": expert_id, "display_name": "", "affiliation": ""}])
    write_json(destination / "task_assignments.json", [{"expert_id": expert_id, "case_id": state["case_id"]}])
    write_json(destination / "review_index.json", [])
    write_json(destination / "strategy_versions.json", [])
    write_json(destination / "state_events.json", [])
    write_json(destination / "branch_decisions.json", [])
    write_json(destination / "branch_revision_blockers.json", [])


_PARAMETER_LABELS = {
    "conservative": ("conservative", "保守"),
    "central": ("central", "中心", "中位"),
    "ambitious": ("ambitious", "积极", "乐观"),
}


def _scenario_for_review(review: dict[str, Any], snapshot: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(snapshot, dict):
        return None
    return next((row for row in snapshot.get("scenarios") or []
                 if isinstance(row, dict) and str(row.get("scenario_id")) == str(review.get("strategy_id"))), None)


def _parse_explicit_parameter_set(value: Any) -> dict[str, float] | None:
    """Parse only a complete, explicitly labelled three-level numeric set.

    This is intentionally narrower than natural-language interpretation. It
    accepts structured JSON or literal label/value pairs such as
    ``conservative 40 / central 60 / ambitious 70``; requests such as
    "lower the headline" remain non-executable.
    """
    if isinstance(value, dict):
        aliases = {alias: key for key, names in _PARAMETER_LABELS.items() for alias in names}
        parsed: dict[str, float] = {}
        for raw_key, raw_value in value.items():
            key = aliases.get(str(raw_key).strip().lower())
            if not key or isinstance(raw_value, bool):
                return None
            try:
                number = float(raw_value)
            except (TypeError, ValueError):
                return None
            if key in parsed or not math.isfinite(number):
                return None
            parsed[key] = number
        return parsed if set(parsed) == set(_PARAMETER_LABELS) else None
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    parsed = {}
    for canonical, aliases in _PARAMETER_LABELS.items():
        matches: list[float] = []
        for alias in aliases:
            # A value must immediately follow its label, with only punctuation
            # or whitespace between them. No number is inferred from prose.
            pattern = rf"(?<![\w]){re.escape(alias.lower())}\s*(?::|=|为|是)?\s*(-?\d+(?:\.\d+)?)"
            matches.extend(float(item) for item in re.findall(pattern, text))
        if len(matches) != 1:
            return None
        parsed[canonical] = matches[0]
        if not math.isfinite(matches[0]):
            return None
    return parsed


def _parameter_assumption_paths(scenario: dict[str, Any], parameter_name: str) -> list[str]:
    paths: list[str] = []
    for index, assumption in enumerate(scenario.get("assumptions") or []):
        if not isinstance(assumption, dict) or str(assumption.get("name") or "").strip().lower() != parameter_name.lower():
            continue
        parameter_set = assumption.get("parameter_set")
        if isinstance(parameter_set, dict) and set(parameter_set) >= set(_PARAMETER_LABELS):
            paths.append(f"assumptions[{index}].parameter_set")
    return paths


def _revision_plan(
    review: dict[str, Any], *, scenario: dict[str, Any] | None = None
) -> tuple[list[dict[str, Any]], str | None]:
    changes = review.get("revision_changes") or []
    if not changes:
        return [], "The submission selects REVISE but contains no concrete revision payload."
    mapped: list[dict[str, Any]] = []
    for change in changes:
        if not isinstance(change, dict):
            return [], "Each revision item must be a structured object."
        field = str(change.get("field") or change.get("target_field") or "").strip()
        if not field or "after" not in change and "new_value" not in change:
            return [], "Each revision item must name an engine field and provide an explicit after/new_value payload."
        value = change.get("after", change.get("new_value"))
        # Spreadsheet text is accepted only when it is already the actual field
        # value. Natural-language requests are never guessed into parameters.
        if isinstance(value, str) and change.get("value_encoding") == "json":
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                return [], f"The structured value for {field} is not valid JSON."
        # Expert workbooks sometimes name a parameter (rather than an internal
        # JSON path) and provide all three scenario values. Resolve that alias
        # only when it uniquely identifies an existing, parameterized engine
        # assumption. This does not apply to headline/reporting requests.
        if scenario is not None and not field.startswith(("assumptions.", "assumptions[")):
            parameter_set = _parse_explicit_parameter_set(value)
            assumption_paths = _parameter_assumption_paths(scenario, field)
            if parameter_set is not None and len(assumption_paths) == 1:
                parameter_path = assumption_paths[0]
                index_match = re.search(r"assumptions\[(\d+)\]", parameter_path)
                assumption = scenario["assumptions"][int(index_match.group(1))]
                declared_unit = str(assumption.get("unit") or "").strip().lower()
                submitted_unit = str(change.get("unit") or declared_unit).strip().lower()
                if submitted_unit != declared_unit:
                    return [], f"Revision unit {submitted_unit!r} does not match the strategy parameter unit {declared_unit!r}."
                lower_value, upper_value = min(parameter_set.values()), max(parameter_set.values())
                if any(token in declared_unit for token in ("fraction", "ratio", "share")):
                    if lower_value < 0 or upper_value > 1:
                        return [], f"Explicit values for fraction parameter {field} must be between 0 and 1."
                elif "percent" in declared_unit or "%" in declared_unit:
                    if lower_value < 0 or upper_value > 100:
                        return [], f"Explicit percentage values for {field} must be between 0 and 100."
                mapped.append({"field": parameter_path, "after": parameter_set, "unit": change.get("unit") or ""})
                continue
        mapped.append({"field": field, "after": value, "unit": change.get("unit")})
    try:
        change_class = classify_changes(mapped)
    except Exception as exc:
        return [], f"Revision is not an executable supported field change: {type(exc).__name__}: {exc}"
    if change_class == "unsupported_change":
        return [], "The requested field is not in the supported strategy schema; preserve it for human clarification rather than guessing a computation."
    if scenario is not None:
        for item in mapped:
            if not _scenario_path_exists(scenario, item["field"]):
                return [], f"The requested engine field does not exist on this strategy: {item['field']}."
    return mapped, None


def _scenario_path_exists(scenario: dict[str, Any], path: str) -> bool:
    if path in {"target_material", "target_product", "database_search_terms", "pathway_id", "scenario_family_id", "affected_record_ids"}:
        return True
    if path.startswith("reporting_selection."):
        return True
    parts = [int(part) if part.isdigit() else part
             for part in path.replace("]", "").replace("[", ".").split(".") if part]
    cursor: Any = scenario
    for part in parts:
        if isinstance(cursor, dict) and isinstance(part, str) and part in cursor:
            cursor = cursor[part]
        elif isinstance(cursor, list) and isinstance(part, int) and 0 <= part < len(cursor):
            cursor = cursor[part]
        else:
            return False
    return True


def _plan_expert_revision(
    review: dict[str, Any],
    strategy: dict[str, Any],
    adapter_result: dict[str, Any],
) -> tuple[list[dict[str, Any]], str | None, str]:
    """Prefer the LLM-normalized patch, then accept only a fully explicit payload.

    The fallback is deliberately limited to fields and values that the expert
    supplied in a structure already understood by ``_revision_plan``. It does
    not interpret free text or invent a replacement value.
    """
    adapter_status = str(adapter_result.get("status") or "error")
    if adapter_status == "ready":
        planned, reason = _revision_plan(
            {**review, "revision_changes": adapter_result.get("changes") or []},
            scenario=strategy,
        )
        if not reason:
            return planned, None, "llm_normalized"
        adapter_reason = reason
    else:
        adapter_reason = "; ".join(adapter_result.get("unresolved_items") or [])
        adapter_reason = adapter_reason or str(adapter_result.get("error") or "adapter_requires_clarification")

    explicit, explicit_reason = _revision_plan(review, scenario=strategy)
    if not explicit_reason:
        return explicit, None, "explicit_expert_payload_fallback"
    return [], f"{adapter_reason}; explicit expert payload: {explicit_reason}", "blocked"
    return True


def run_expert_branches(
    source_root: Path,
    output_root: Path,
    *,
    project: str,
    database: str,
    model: str | None = None,
    enable_evidence_search: bool = False,
) -> dict[str, Any]:
    from src.runtime_settings import FORMAL_MODEL

    effective_model = model or FORMAL_MODEL
    source_root = source_root.resolve()
    output_root = output_root.resolve()
    submissions = _load_submissions(source_root)
    if len(submissions) != 26:
        raise ValueError(f"expected 26 unique source reviews, found {len(submissions)}")
    by_branch: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in submissions:
        review = item["review"]
        key = (str(review["expert_id"]), _case_key(str(review["case_id"])))
        by_branch.setdefault(key, []).append(item)

    output_root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source_root / "source_workbooks", output_root / "source_workbooks")
    write_json(output_root / "source_submission_index.json", [{"review_id": item["review"]["review_id"], "expert_id": item["review"]["expert_id"], "case": _case_key(str(item["review"]["case_id"])), "source_file": str(item["source"].relative_to(source_root)), "normalized_review_sha256": item["source_hash"], "source_workbook": item["source_workbook"], "source_workbook_sha256": item["source_workbook_sha256"]} for item in submissions])
    runs: list[dict[str, Any]] = []
    for (expert_id, case_key), rows in sorted(by_branch.items()):
        branch_dir = output_root / expert_id / case_key
        _new_branch(source_root / case_key, branch_dir, expert_id)
        decisions: list[dict[str, Any]] = []
        blockers: list[dict[str, Any]] = []
        for item in rows:
            review = deepcopy(item["review"])
            source_copy_dir = branch_dir / "source_submissions"
            source_copy_dir.mkdir(exist_ok=True)
            source_copy = source_copy_dir / f"{review['review_id']}.json"
            write_json(source_copy, review, overwrite=False)
            import_review(branch_dir, source_copy, actor=expert_id)
            decision = str(review["final_decision"])
            row: dict[str, Any] = {"strategy_id": review["strategy_id"], "expert_id": expert_id, "review_id": review["review_id"], "source_submission_sha256": item["source_hash"], "source_workbook_sha256": item["source_workbook_sha256"], "final_decision": decision, "status": "FINAL_REVIEW_REQUIRED", "branch_action": ""}
            if decision == "ACCEPT":
                row.update({"status": "ACCEPTED", "branch_action": "USE_UNMODIFIED_SYSTEM_STRATEGY"})
            elif decision == "REJECT":
                row.update({"status": "REJECTED", "branch_action": "EXCLUDE_FROM_THIS_EXPERT_BRANCH"})
            elif decision == "INSUFFICIENT_EVIDENCE":
                row.update({"status": "FINAL_REVIEW_REQUIRED", "branch_action": "EXCLUDE_PENDING_EVIDENCE", "block_reason": "The expert marked insufficient evidence; this strategy is not included in the expert branch."})
            else:
                source_snapshot = read_json(branch_dir / "system_strategy_snapshot.json")
                original_strategy = _scenario_for_review(review, source_snapshot)
                adapter_audit_path = None
                adapter_result = None
                if original_strategy is not None:
                    try:
                        case_model = read_json(branch_dir / "case_model_snapshot.json")
                        retrieval_context = None
                        if enable_evidence_search:
                            retrieval_context = retrieve_revision_context(
                                review=review, parent_strategy=original_strategy,
                                case_model=case_model, model=effective_model,
                                project=project, database=database,
                            )
                            retrieval_path = branch_dir / 'revision_retrieval' / f"{review['review_id']}.json"
                            write_json(retrieval_path, retrieval_context, overwrite=False)
                        adapter_result = normalize_expert_revision(
                            review=review,
                            parent_strategy=original_strategy,
                            case_model=case_model,
                            model=effective_model,
                            enable_search=enable_evidence_search,
                            require_web_sources=enable_evidence_search,
                            retrieval_context=retrieval_context,
                        )
                        adapter_audit_path = branch_dir / "revision_planning" / str(review["strategy_id"]) / f"{review['review_id']}.json"
                        adapter_audit_path.parent.mkdir(parents=True, exist_ok=True)
                        write_json(adapter_audit_path, {
                            "schema_version": "hitl_expert_revision_llm_adapter_v1",
                            "review_id": review["review_id"],
                            "strategy_id": review["strategy_id"],
                            "expert_id": expert_id,
                            "source_review_sha256": item["source_hash"],
                            **adapter_result,
                        }, overwrite=False)
                        planned, block_reason, planning_route = _plan_expert_revision(
                            review,
                            original_strategy,
                            adapter_result,
                        )
                        adapter_result["planning_outcome"] = {
                            "route": planning_route,
                            "status": "ready" if planned else "blocked",
                            "reason": block_reason,
                            "expert_patch": planned,
                        }
                        write_json(adapter_audit_path, {
                            "schema_version": "hitl_expert_revision_llm_adapter_v1",
                            "review_id": review["review_id"],
                            "strategy_id": review["strategy_id"],
                            "expert_id": expert_id,
                            "source_review_sha256": item["source_hash"],
                            **adapter_result,
                        }, overwrite=True)
                    except Exception as exc:
                        planned = []
                        block_reason = f"expert_revision_llm_adapter_error: {type(exc).__name__}: {exc}"
                else:
                    planned, block_reason = _revision_plan(review, scenario=original_strategy)
                if block_reason:
                    row.update({"status": "REVISION_BLOCKED", "branch_action": "PRESERVE_REVISION_AND_EXCLUDE_PENDING_INPUT", "block_reason": block_reason})
                    blocker = {**row, "revision_changes": review.get("revision_changes") or []}
                    blockers.append(blocker)
                    proposal_dir = branch_dir / "revision_proposals" / str(review["strategy_id"])
                    proposal_dir.mkdir(parents=True, exist_ok=True)
                    write_json(proposal_dir / "v2.json", {"schema_version": "hitl_revision_proposal_v1", "strategy_id": review["strategy_id"], "expert_id": expert_id, "case_id": review["case_id"], "parent_version": 1, "proposed_version": 2, "source_review_id": review["review_id"], "source_review_sha256": canonical_hash(review), "proposed_changes": review.get("revision_changes") or [], "status": "RECOMPUTATION_BLOCKED", "block_reason": block_reason, "original_strategy_unchanged": True}, overwrite=False)
                else:
                    version = create_revision(
                        branch_dir,
                        strategy_id=str(review["strategy_id"]),
                        changes=planned,
                        modified_by=expert_id,
                        source_review_id=str(review["review_id"]),
                        revision_context={
                            "final_reason": review.get("final_reason") or "",
                            "source_revision_items": deepcopy(review.get("revision_changes") or []),
                            "source_workbook": review.get("source_workbook"),
                            "source_workbook_sha256": review.get("source_sha256"),
                            "source_task_id": review.get("source_task_id"),
                            "revision_adapter": ({
                                "type": planning_route,
                                "model": adapter_result.get("model"),
                                "audit_path": str(adapter_audit_path.relative_to(branch_dir)) if adapter_audit_path else None,
                                "audit_sha256": sha256_file(adapter_audit_path) if adapter_audit_path and adapter_audit_path.exists() else None,
                                "interpretation": adapter_result.get("interpretation"),
                                "evidence_candidates": adapter_result.get("evidence_candidates") or [],
                                "search_info": adapter_result.get("search_info") or {},
                                "numeric_source_mode": adapter_result.get("numeric_source_mode") or "expert_or_parent_only",
                                "human_review_required": bool(adapter_result.get("human_review_required", True)),
                            } if adapter_result else {"type": "deterministic_explicit_field_adapter"}),
                        },
                    )
                    row.update({"status": "ACCEPTED", "branch_action": "APPLY_EXPERT_VERSION_AND_RECOMPUTE", "strategy_version": version["child_version"], "change_class": version["change_class"], "revision_changes": review.get("revision_changes") or []})
            decisions.append(row)
        write_json(branch_dir / "branch_decisions.json", decisions)
        write_json(branch_dir / "branch_revision_blockers.json", blockers)
        run_result = revalidate_run(
            branch_dir,
            project=project,
            database=database,
            actor=expert_id,
            model=effective_model,
            enable_evidence_search=enable_evidence_search,
        )
        imported_count = len([x for x in __import__("src.hitl.reviews", fromlist=["load_reviews"]).load_reviews(branch_dir)])
        runs.append({"expert_id": expert_id, "case": case_key, "run_dir": str(branch_dir), "reviews_imported": imported_count, "review_count": len(rows), "decision_counts": {key: sum(1 for x in decisions if x["final_decision"] == key) for key in ("ACCEPT", "REVISE", "REJECT", "INSUFFICIENT_EVIDENCE")}, "revision_versions_created": sum(1 for x in decisions if x["branch_action"] == "APPLY_EXPERT_VERSION_AND_RECOMPUTE"), "revision_blocked": len(blockers), "revalidation": run_result})
    summary = {"schema_version": "hitl_expert_branch_execution_v1", "status": "COMPLETED_WITH_BRANCH_BLOCKS", "created_at": utc_now(), "source_run": str(source_root), "source_review_count": len(submissions), "experts": sorted({key[0] for key in by_branch}), "independent_branch_count": len(runs), "branches": runs, "no_cross_expert_merge": True, "source_reviews_sha256": canonical_hash([{ "review_id": item["review"]["review_id"], "source_hash": item["source_hash"]} for item in submissions])}
    write_json(output_root / "branch_execution_summary.json", summary)
    rows = []
    for branch in runs:
        for row in read_json(Path(branch["run_dir"]) / "branch_decisions.json"):
            rows.append({"expert_id": branch["expert_id"], "case": branch["case"], **row})
    write_csv(output_root / "branch_decisions.csv", rows)
    return summary

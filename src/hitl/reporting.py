from __future__ import annotations

"""Auditable summaries for HITL runs."""

from pathlib import Path
from typing import Any

from .io import read_json, write_csv, write_json
from .reviews import load_reviews
from .schema import canonical_hash, sha256_file, utc_now
from .versions import load_latest_versions


def export_audit_report(run_dir: Path) -> dict[str, Any]:
    state = read_json(run_dir / "state.json")
    reviews = load_reviews(run_dir)
    versions = load_latest_versions(run_dir)
    consensus = read_json(run_dir / "consensus_decisions.json") if (run_dir / "consensus_decisions.json").exists() else []
    proposals = read_json(run_dir / "independent_submissions_index.json") if (run_dir / "independent_submissions_index.json").exists() else []
    recomputations = sorted(run_dir.glob("recomputed_*/revalidation_status.json"))
    recompute_rows = [read_json(path) for path in recomputations]
    dimension_counts: dict[str, dict[str, int]] = {name: {"PASS": 0, "CONDITIONAL": 0, "FAIL": 0, "INSUFFICIENT_EVIDENCE": 0} for name in ("technical_validity", "functional_equivalence", "boundary_consistency", "parameter_credibility", "practical_feasibility")}
    decision_counts: dict[str, int] = {"ACCEPT": 0, "REVISE": 0, "REJECT": 0, "INSUFFICIENT_EVIDENCE": 0}
    for review in reviews:
        decision = str(review.get("final_decision"))
        if decision in decision_counts:
            decision_counts[decision] += 1
        for name, value in (review.get("dimensions") or {}).items():
            rating = str((value or {}).get("rating"))
            if name in dimension_counts and rating in dimension_counts[name]:
                dimension_counts[name][rating] += 1
    summary = {
        "schema_version": "hitl_audit_report_v1",
        "run_id": run_dir.name,
        "created_at": utc_now(),
        "state": state,
        "counts": {
            "independent_proposals": len(proposals),
            "reviews": len(reviews),
            "strategy_versions": len(versions),
            "consensus_decisions": len(consensus),
            "recomputation_attempts": len(recompute_rows),
        },
        "dimension_rating_counts": dimension_counts,
        "final_decision_counts": decision_counts,
        "consensus_status_counts": _count(consensus, "status"),
        "recomputation_status_counts": _count(recompute_rows, "status"),
        "limitations": [
            "This report records external expert submissions; it does not create or infer expert opinions.",
            "A computed strategy is not automatically a final accepted strategy; consensus and unresolved review states remain separate.",
        ],
    }
    write_json(run_dir / "hitl_audit_report.json", summary)
    write_csv(run_dir / "hitl_reviews.csv", reviews)
    write_csv(run_dir / "hitl_consensus.csv", consensus)
    write_csv(run_dir / "hitl_strategy_versions.csv", list(versions.values()))
    _write_quantified_outputs(run_dir, consensus, recompute_rows)
    _write_submission_exports(run_dir, proposals)
    _write_review_task_exports(run_dir)
    markdown = _markdown(summary)
    (run_dir / "hitl_audit_report.md").write_text(markdown, encoding="utf-8")
    _write_audit_manifest(run_dir)
    return summary


def _write_submission_exports(run_dir: Path, proposal_index: list[dict[str, Any]]) -> None:
    proposals = []
    for row in proposal_index:
        path = run_dir / str(row["path"])
        if path.exists():
            proposals.append(read_json(path))
    write_json(run_dir / "independent_proposals.json", proposals)
    write_csv(run_dir / "independent_proposals.csv", proposals)


def _write_review_task_exports(run_dir: Path) -> None:
    task_manifest_path = run_dir / "system_review_task_manifest.json"
    tasks = []
    if task_manifest_path.exists():
        for row in read_json(task_manifest_path):
            path = run_dir / str(row["path"])
            if path.exists():
                tasks.append(read_json(path))
    write_json(run_dir / "system_strategy_review_tasks.json", tasks)
    write_csv(run_dir / "system_strategy_review_tasks.csv", tasks)


def _write_quantified_outputs(
    run_dir: Path,
    consensus: list[dict[str, Any]],
    recompute_rows: list[dict[str, Any]],
) -> None:
    """Export post-review quantities without turning blocked rows into zeros."""
    consensus_by_strategy = {str(row.get("strategy_id")): row for row in consensus}
    all_comparisons: list[dict[str, Any]] = []
    for status in recompute_rows:
        comparison_path = Path(str(status.get("output_dir", ""))) / "before_after_strategy_results.json"
        if comparison_path.exists():
            rows = read_json(comparison_path)
            if isinstance(rows, list):
                all_comparisons.extend(rows)

    quantified: list[dict[str, Any]] = []
    gwp_rows: list[dict[str, Any]] = []
    for row in all_comparisons:
        sid = str(row.get("strategy_id"))
        consensus_row = consensus_by_strategy.get(sid, {})
        consensus_status = consensus_row.get("status")
        new_status = row.get("new_calculation_status")
        eligible = consensus_status == "ACCEPTED" and new_status == "computed"
        gwp_row = {
            "strategy_id": sid,
            "consensus_status": consensus_status,
            "original_calculation_status": row.get("original_calculation_status"),
            "new_calculation_status": new_status,
            "original_impact_reduction_percent": row.get("original_impact_reduction_percent"),
            "new_impact_reduction_percent": row.get("new_impact_reduction_percent"),
            "original_optimized_total_impact": row.get("original_optimized_total_impact"),
            "new_optimized_total_impact": row.get("new_optimized_total_impact"),
            "eligible_for_expert_quantified_results": eligible,
            "new_not_computed_reason": row.get("new_not_computed_reason"),
        }
        gwp_rows.append(gwp_row)
        if eligible:
            quantified.append(gwp_row)

    write_json(run_dir / "expert_quantified_results.json", quantified)
    write_json(run_dir / "revalidation_results.json", recompute_rows)
    write_csv(run_dir / "before_after_gwp.csv", gwp_rows)


def _write_audit_manifest(run_dir: Path) -> None:
    """Hash all derived run files so the audit package is self-describing."""
    files = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or path.name == "hitl_audit_manifest.json" or path.name.endswith(".tmp"):
            continue
        files.append({"path": str(path.relative_to(run_dir)), "sha256": sha256_file(path)})
    write_json(
        run_dir / "hitl_audit_manifest.json",
        {
            "schema_version": "hitl_audit_manifest_v1",
            "run_id": run_dir.name,
            "created_at": utc_now(),
            "file_count": len(files),
            "files": files,
            "notes": [
                "All files are derived HITL artifacts; source optimization artifacts are referenced by hash in snapshots.",
                "This manifest does not represent expert agreement or scientific validity by itself.",
            ],
        },
    )


def _count(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key) or "")
        if value:
            out[value] = out.get(value, 0) + 1
    return out


def _markdown(summary: dict[str, Any]) -> str:
    lines = [f"# HITL audit report: {summary['run_id']}", "", f"State: `{summary['state'].get('state')}`", "", "## Counts", ""]
    for key, value in summary["counts"].items():
        lines.append(f"- {key}: {value}")
    lines += ["", "## Final decisions", ""]
    for key, value in summary["final_decision_counts"].items():
        lines.append(f"- {key}: {value}")
    lines += ["", "## Limitations", ""]
    lines.extend(f"- {item}" for item in summary["limitations"])
    return "\n".join(lines) + "\n"

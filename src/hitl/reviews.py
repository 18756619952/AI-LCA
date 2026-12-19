from __future__ import annotations

"""Immutable import of expert reviews and explicit consensus decisions."""

from pathlib import Path
from typing import Any

from .io import append_index, read_json, read_state, write_json, write_state, add_event
from .schema import (
    DECISIONS,
    DIMENSIONS,
    ValidationError,
    validate_review,
    validate_consensus_decision,
    utc_now,
)


def _snapshot_strategy(run_dir: Path, strategy_id: str) -> dict[str, Any]:
    snapshot = read_json(run_dir / "system_strategy_snapshot.json")
    for row in snapshot.get("review_rows") or []:
        if str(row.get("strategy_id")) == strategy_id:
            return row
    raise ValidationError(f"unknown strategy_id: {strategy_id}")


def _review_files(run_dir: Path, expert_id: str, strategy_id: str) -> list[Path]:
    return sorted((run_dir / "reviews" / expert_id / strategy_id).glob("*.json"))


def import_review(run_dir: Path, review_path: Path, *, actor: str = "hitl_cli") -> dict[str, Any]:
    state = read_state(run_dir)
    if state.get("workflow_mode") != "system_first" and not state.get("independent_phase_locked"):
        raise ValidationError("system reviews require a locked independent phase")
    review = validate_review(read_json(review_path))
    roster = {str(row.get("expert_id")) for row in read_json(run_dir / "expert_roster.json")}
    if str(review["expert_id"]) not in roster:
        raise ValidationError(f"review uses an expert outside the frozen roster: {review['expert_id']}")
    strategy_id = str(review["strategy_id"])
    snapshot = _snapshot_strategy(run_dir, strategy_id)
    if int(review["strategy_version"]) != int(snapshot.get("strategy_version") or 1):
        raise ValidationError("review.strategy_version does not match the frozen strategy snapshot")
    if str(review["case_id"]) != str(state.get("case_id")):
        raise ValidationError("review.case_id does not match the HITL run")
    if any(path.stem == str(review["review_id"]) for path in _review_files(run_dir, str(review["expert_id"]), strategy_id)):
        raise FileExistsError(f"review_id already exists: {review['review_id']}")
    record = {**review, "source_file": str(review_path), "received_at": utc_now()}
    destination = run_dir / "reviews" / str(review["expert_id"]) / strategy_id / f"{review['review_id']}.json"
    write_json(destination, record, overwrite=False)
    append_index(run_dir / "review_index.json", {"review_id": review["review_id"], "expert_id": review["expert_id"], "strategy_id": strategy_id, "final_decision": review["final_decision"], "path": str(destination.relative_to(run_dir))}, unique_key="review_id")
    if review["final_decision"] == "ACCEPT":
        next_state = "ACCEPTED"
    elif review["final_decision"] == "REVISE":
        next_state = "REVISION_REQUESTED"
    elif review["final_decision"] == "REJECT":
        next_state = "REJECTED"
    else:
        next_state = "INSUFFICIENT_EVIDENCE"
    add_event(run_dir, entity_id=str(review["review_id"]), new_state=next_state, actor=actor, reason="expert strategy review imported")
    return {"status": "IMPORTED", "review_id": review["review_id"], "path": str(destination), "strategy_state": next_state}


def load_reviews(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "review_index.json"
    if not path.exists():
        return []
    rows = []
    for index_row in read_json(path):
        path_row = run_dir / str(index_row["path"])
        rows.append(read_json(path_row))
    return rows


def _critical_fail_review(review: dict[str, Any]) -> bool:
    dimensions = review.get("dimensions") if isinstance(review.get("dimensions"), dict) else {}
    for name in DIMENSIONS:
        rating = (dimensions.get(name) or {}).get("rating")
        if rating in {"FAIL", "INSUFFICIENT_EVIDENCE"}:
            return True
        if name in {"functional_equivalence", "boundary_consistency"} and rating == "CONDITIONAL":
            return True
    return False


def _conflicting_review_ids(reviews: list[dict[str, Any]]) -> list[str]:
    """Identify all reviews participating in an explicit expert disagreement."""
    if len(reviews) < 2:
        return []
    conflicting: set[str] = set()
    dimensions_with_disagreement: set[str] = set()
    for name in DIMENSIONS:
        ratings = {(row.get("dimensions") or {}).get(name, {}).get("rating") for row in reviews}
        if len(ratings) > 1:
            dimensions_with_disagreement.add(name)
    decisions = {row.get("final_decision") for row in reviews}
    if len(decisions) > 1:
        conflicting.update(str(row["review_id"]) for row in reviews)
    for name in dimensions_with_disagreement:
        conflicting.update(
            str(row["review_id"])
            for row in reviews
            if isinstance((row.get("dimensions") or {}).get(name), dict)
        )
    return sorted(conflicting)


def build_consensus(run_dir: Path, decisions_path: Path, *, actor: str) -> dict[str, Any]:
    """Apply explicit operator decisions; never infer approval by majority vote."""
    decisions_raw = read_json(decisions_path)
    if isinstance(decisions_raw, dict):
        decisions_raw = decisions_raw.get("decisions")
    decisions = [validate_consensus_decision(row) for row in (decisions_raw or [])]
    reviews = load_reviews(run_dir)
    strategy_ids = {str(row.get("strategy_id")) for row in reviews}
    by_strategy: dict[str, list[dict[str, Any]]] = {}
    for review in reviews:
        by_strategy.setdefault(str(review["strategy_id"]), []).append(review)
    seen: set[str] = set()
    output: list[dict[str, Any]] = []
    for decision in decisions:
        sid = str(decision["strategy_id"])
        if sid in seen:
            raise ValidationError(f"duplicate consensus decision for strategy_id: {sid}")
        seen.add(sid)
        if sid not in strategy_ids:
            raise ValidationError(f"consensus decision has no imported reviews: {sid}")
        rows = by_strategy[sid]
        critical_fail_ids = [str(row["review_id"]) for row in rows if _critical_fail_review(row)]
        conflict_ids = _conflicting_review_ids(rows)
        resolved_ids = set(decision.get("resolved_review_ids") or [])
        unresolved_critical = [rid for rid in critical_fail_ids if rid not in resolved_ids]
        unresolved_conflicts = [rid for rid in conflict_ids if rid not in resolved_ids]
        outcome = decision["outcome"]
        status = "FINAL_REVIEW_REQUIRED"
        reason = decision["rationale"]
        if outcome == "EXCLUDE":
            status = "REJECTED"
        elif outcome == "DEFER" or unresolved_critical or unresolved_conflicts:
            status = "FINAL_REVIEW_REQUIRED"
            if unresolved_critical:
                reason += " Unresolved critical FAIL/insufficient-evidence reviews: " + ", ".join(unresolved_critical)
            if unresolved_conflicts:
                reason += " Unresolved expert disagreement reviews: " + ", ".join(unresolved_conflicts)
        elif outcome == "INCLUDE":
            status = "ACCEPTED"
        output.append({**decision, "strategy_id": sid, "status": status, "critical_fail_review_ids": critical_fail_ids, "unresolved_critical_fail_review_ids": unresolved_critical, "conflicting_review_ids": conflict_ids, "unresolved_conflict_review_ids": unresolved_conflicts, "decided_at": utc_now(), "decided_by": actor, "rationale": reason})
    if seen != strategy_ids:
        raise ValidationError(f"consensus must cover every reviewed strategy; missing={sorted(strategy_ids - seen)}")
    history_dir = run_dir / "consensus_history"
    history_dir.mkdir(parents=True, exist_ok=True)
    round_number = 1
    while (history_dir / f"round_{round_number:02d}.json").exists():
        round_number += 1
    write_json(history_dir / f"round_{round_number:02d}.json", output, overwrite=False)
    # This is the current-state pointer consumed by revalidation; immutable
    # prior decisions remain in consensus_history/round_NN.json.
    write_json(run_dir / "consensus_decisions.json", output)
    write_state(run_dir, {**read_state(run_dir), "state": "FINAL_REVIEW_REQUIRED" if any(x["status"] == "FINAL_REVIEW_REQUIRED" for x in output) else "ACCEPTED"})
    for row in output:
        add_event(run_dir, entity_id=row["strategy_id"], new_state=row["status"], actor=actor, reason=row["rationale"])
    return {"strategy_count": len(output), "accepted": sum(x["status"] == "ACCEPTED" for x in output), "rejected": sum(x["status"] == "REJECTED" for x in output), "final_review_required": sum(x["status"] == "FINAL_REVIEW_REQUIRED" for x in output)}

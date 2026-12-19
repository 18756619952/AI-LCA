from __future__ import annotations

"""Strict, dependency-free schemas used by the HITL workflow.

The production package intentionally uses plain dictionaries at its public
boundaries because the existing optimization code does the same.  These
validators provide the missing strictness without introducing a second model
or calculation engine.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


class ValidationError(ValueError):
    """Raised when an external HITL document is invalid."""


DIMENSIONS = (
    "technical_validity",
    "functional_equivalence",
    "boundary_consistency",
    "parameter_credibility",
    "practical_feasibility",
)
DIMENSION_RATINGS = ("PASS", "CONDITIONAL", "FAIL", "INSUFFICIENT_EVIDENCE")
DECISIONS = ("ACCEPT", "REVISE", "REJECT", "INSUFFICIENT_EVIDENCE")
CHANGE_CLASSES = (
    "quantifiable_parameter",
    "mapping_change",
    "structural_change",
    "unsupported_change",
    "reporting_only",
)
HITL_STATES = (
    "PENDING_EXPERT_REVIEW",
    "INDEPENDENT_PROPOSAL_SUBMITTED",
    "INDEPENDENT_PHASE_LOCKED",
    "SYSTEM_REVIEW_TASK_EXPORTED",
    "ACCEPTED",
    "REVISION_REQUESTED",
    "REJECTED",
    "INSUFFICIENT_EVIDENCE",
    "REVALIDATION_REQUIRED",
    "RECOMPUTATION_BLOCKED",
    "RECOMPUTED",
    "FINAL_REVIEW_REQUIRED",
)
ChangeClass = str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_hash(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError(f"{label} must be a JSON object")
    return value


def require_text(value: Any, label: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValidationError(f"{label} is required")
    return text


def optional_text(value: Any, label: str, *, max_len: int = 20000) -> str:
    text = str(value or "").strip()
    if len(text) > max_len:
        raise ValidationError(f"{label} exceeds {max_len} characters")
    return text


def require_list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValidationError(f"{label} must be a list")
    return value


def validate_roster(roster: Any) -> list[dict[str, Any]]:
    rows = require_list(roster, "expert_roster")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(rows):
        row = require_mapping(raw, f"expert_roster[{index}]")
        expert_id = require_text(row.get("expert_id"), f"expert_roster[{index}].expert_id")
        if expert_id in seen:
            raise ValidationError(f"duplicate expert_id: {expert_id}")
        seen.add(expert_id)
        out.append({
            "expert_id": expert_id,
            "display_name": optional_text(row.get("display_name"), "display_name"),
            "affiliation": optional_text(row.get("affiliation"), "affiliation"),
        })
    if not out:
        raise ValidationError("expert_roster cannot be empty")
    return out


def validate_assignments(assignments: Any, roster_ids: Iterable[str]) -> list[dict[str, str]]:
    rows = require_list(assignments, "task_assignments")
    allowed = set(roster_ids)
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for index, raw in enumerate(rows):
        row = require_mapping(raw, f"task_assignments[{index}]")
        expert_id = require_text(row.get("expert_id"), f"task_assignments[{index}].expert_id")
        case_id = require_text(row.get("case_id"), f"task_assignments[{index}].case_id")
        if expert_id not in allowed:
            raise ValidationError(f"assignment uses unknown expert_id: {expert_id}")
        key = (expert_id, case_id)
        if key in seen:
            raise ValidationError(f"duplicate assignment: {expert_id}/{case_id}")
        seen.add(key)
        out.append({"expert_id": expert_id, "case_id": case_id})
    if not out:
        raise ValidationError("task_assignments cannot be empty")
    return out


def validate_case_model_for_independent(case_model: Any) -> dict[str, Any]:
    doc = require_mapping(case_model, "case_model")
    for key in ("case_id", "product_name", "functional_unit", "system_boundary"):
        require_text(doc.get(key), f"case_model.{key}")
    records = require_list(doc.get("records"), "case_model.records")
    hotspots = require_list(doc.get("hotspots"), "case_model.hotspots")
    record_ids = {str(r.get("record_id")) for r in records if isinstance(r, dict) and r.get("record_id")}
    for index, hotspot in enumerate(hotspots):
        row = require_mapping(hotspot, f"case_model.hotspots[{index}]")
        rid = require_text(row.get("record_id"), f"case_model.hotspots[{index}].record_id")
        if rid not in record_ids:
            raise ValidationError(f"hotspot record_id is absent from records: {rid}")
    return doc


def _bounded_list(value: Any, label: str, max_items: int = 200) -> list[Any]:
    values = require_list(value, label)
    if len(values) > max_items:
        raise ValidationError(f"{label} has more than {max_items} entries")
    return values


def validate_independent_proposal(proposal: Any) -> dict[str, Any]:
    row = require_mapping(proposal, "independent proposal")
    for key in ("proposal_id", "expert_id", "case_id", "strategy_description"):
        require_text(row.get(key), f"proposal.{key}")
    hotspot_ids = _bounded_list(row.get("hotspot_record_ids"), "proposal.hotspot_record_ids")
    if not all(str(x).strip() for x in hotspot_ids):
        raise ValidationError("proposal.hotspot_record_ids contains an empty id")
    _bounded_list(row.get("parameter_suggestions", []), "proposal.parameter_suggestions")
    _bounded_list(row.get("evidence", []), "proposal.evidence")
    return row


def validate_dimension(name: str, value: Any) -> dict[str, str]:
    row = require_mapping(value, f"dimensions.{name}")
    rating = require_text(row.get("rating"), f"dimensions.{name}.rating").upper()
    if rating not in DIMENSION_RATINGS:
        raise ValidationError(f"invalid rating for {name}: {rating}")
    reason = optional_text(row.get("reason"), f"dimensions.{name}.reason")
    conditions = optional_text(row.get("conditions"), f"dimensions.{name}.conditions")
    if rating in {"FAIL", "INSUFFICIENT_EVIDENCE", "CONDITIONAL"} and not (reason or conditions):
        raise ValidationError(f"{name}={rating} requires reason or conditions")
    return {"rating": rating, "reason": reason, "conditions": conditions}


def validate_review(review: Any) -> dict[str, Any]:
    row = require_mapping(review, "strategy review")
    for key in ("review_id", "expert_id", "case_id", "strategy_id"):
        require_text(row.get(key), f"review.{key}")
    try:
        version = int(row.get("strategy_version"))
    except (TypeError, ValueError) as exc:
        raise ValidationError("review.strategy_version must be an integer") from exc
    if version < 1:
        raise ValidationError("review.strategy_version must be >= 1")
    dimensions = require_mapping(row.get("dimensions"), "review.dimensions")
    normalized_dimensions: dict[str, dict[str, str]] = {}
    for name in DIMENSIONS:
        if name not in dimensions:
            raise ValidationError(f"review.dimensions missing {name}")
        normalized_dimensions[name] = validate_dimension(name, dimensions[name])
    decision = require_text(row.get("final_decision"), "review.final_decision").upper()
    if decision not in DECISIONS:
        raise ValidationError(f"invalid final_decision: {decision}")
    reason = optional_text(row.get("final_reason"), "review.final_reason")
    if decision != "ACCEPT" and not reason:
        raise ValidationError(f"final_decision={decision} requires final_reason")
    # Dimension ratings are preserved as diagnostic evidence. The expert's
    # explicit final decision controls this reviewer's branch independently.
    return {**row, "strategy_version": version, "dimensions": normalized_dimensions, "final_decision": decision, "final_reason": reason}


def validate_completion_record(record: Any) -> dict[str, str]:
    row = require_mapping(record, "completion record")
    expert_id = require_text(row.get("expert_id"), "completion.expert_id")
    case_id = require_text(row.get("case_id"), "completion.case_id")
    status = require_text(row.get("status"), "completion.status").lower()
    if status not in {"submitted", "not_submitted"}:
        raise ValidationError("completion.status must be submitted or not_submitted")
    reason = optional_text(row.get("reason"), "completion.reason")
    if status == "not_submitted" and not reason:
        raise ValidationError("not_submitted completion requires reason")
    return {"expert_id": expert_id, "case_id": case_id, "status": status, "reason": reason}


def validate_consensus_decision(decision: Any) -> dict[str, Any]:
    row = require_mapping(decision, "consensus decision")
    for key in ("strategy_id", "operator_id", "rationale"):
        require_text(row.get(key), f"consensus.{key}")
    outcome = require_text(row.get("outcome"), "consensus.outcome").upper()
    if outcome not in {"INCLUDE", "EXCLUDE", "DEFER"}:
        raise ValidationError("consensus.outcome must be INCLUDE, EXCLUDE or DEFER")
    resolved = row.get("resolved_review_ids", [])
    if not isinstance(resolved, list) or not all(str(x).strip() for x in resolved):
        raise ValidationError("consensus.resolved_review_ids must be a list of non-empty ids")
    return {**row, "outcome": outcome, "resolved_review_ids": [str(x) for x in resolved]}


def scan_forbidden_independent_leakage(value: Any) -> list[str]:
    """Return paths containing system-strategy-only fields or markers."""
    forbidden_keys = {
        "scenario_id", "scenarios", "contracts", "calculation_mode", "parameter_set",
        "impact_reduction_percent", "computed_results", "mapping_audit", "system_strategy",
        "generated_by", "llm_planner_audit", "optimizer", "optimization_scenarios",
    }
    forbidden_markers = ("system strategy", "llm-generated strategy", "candidate strategy", "optimization_scenario")
    hits: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                key_text = str(key).lower()
                current = f"{path}.{key}" if path else str(key)
                if key_text in forbidden_keys:
                    hits.append(current)
                walk(child, current)
        elif isinstance(node, list):
            for index, child in enumerate(node):
                walk(child, f"{path}[{index}]")
        elif isinstance(node, str):
            lowered = node.lower()
            if any(marker in lowered for marker in forbidden_markers):
                hits.append(path)

    walk(value, "")
    return hits


@dataclass(frozen=True)
class StatusEvent:
    entity_id: str
    previous_state: str | None
    new_state: str
    actor: str
    timestamp: str
    reason: str

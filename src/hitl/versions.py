from __future__ import annotations

"""Parent/child strategy versions and conservative change classification."""

from copy import deepcopy
from pathlib import Path
import re
from typing import Any

from .io import append_index, read_json, read_state, write_json, add_event
from .schema import CHANGE_CLASSES, ValidationError, canonical_hash, require_text, sha256_file, utc_now


QUANTIFIABLE_PREFIXES = (
    "assumptions.",
    "assumptions[",
    "parameter_set.",
    "parameter_intervals.",
)
MAPPING_FIELDS = {"target_material", "target_product", "database_search_terms", "pathway_id", "scenario_family_id"}
STRUCTURAL_FIELDS = {
    "functional_unit", "system_boundary", "allocation_assumption", "target_scope",
    "calculation_mode", "product_name", "reference_product",
    "functional_equivalence_claim", "expected_boundary_change", "boundary_risk",
}
UNSUPPORTED_FIELDS = {"expected_reduction_percent", "formula", "calculation_expression", "python", "command", "code"}


def classify_changes(changes: list[dict[str, Any]]) -> str:
    if not changes:
        raise ValidationError("a revision must contain at least one field change")
    classes: set[str] = set()
    for change in changes:
        field = require_text(change.get("field"), "change.field")
        lower = field.lower()
        if lower in UNSUPPORTED_FIELDS or any(token in lower for token in ("formula", "expression", "command", "python", "script")):
            classes.add("unsupported_change")
        elif lower.startswith("reporting_selection."):
            classes.add("reporting_only")
        elif lower == "affected_record_ids":
            classes.add("mapping_change")
        elif lower in STRUCTURAL_FIELDS:
            classes.add("structural_change")
        elif lower in MAPPING_FIELDS:
            classes.add("mapping_change")
        elif lower.startswith(QUANTIFIABLE_PREFIXES):
            classes.add("quantifiable_parameter")
        else:
            classes.add("unsupported_change")
    for priority in ("unsupported_change", "structural_change", "mapping_change", "quantifiable_parameter", "reporting_only"):
        if priority in classes:
            return priority
    raise ValidationError("could not classify revision")


def _path_parts(path: str) -> list[str | int]:
    parts: list[str | int] = []
    for token in path.replace("]", "").replace("[", ".").split("."):
        if not token:
            continue
        parts.append(int(token) if token.isdigit() else token)
    return parts


def _set_path(target: dict[str, Any], path: str, value: Any) -> None:
    parts = _path_parts(path)
    if not parts:
        raise ValidationError("empty change path")
    cursor: Any = target
    for index, part in enumerate(parts[:-1]):
        if isinstance(cursor, dict):
            if part not in cursor:
                cursor[part] = {} if not isinstance(parts[index + 1], int) else []
            cursor = cursor[part]
        elif isinstance(cursor, list) and isinstance(part, int):
            if part >= len(cursor):
                raise ValidationError(f"list index out of range: {path}")
            cursor = cursor[part]
        else:
            raise ValidationError(f"cannot descend into non-object field: {path}")
    last = parts[-1]
    if isinstance(cursor, dict) and isinstance(last, str):
        cursor[last] = value
    elif isinstance(cursor, list) and isinstance(last, int) and last < len(cursor):
        cursor[last] = value
    else:
        raise ValidationError(f"cannot set field: {path}")


def _get_path(target: dict[str, Any], path: str) -> Any:
    cursor: Any = target
    for part in _path_parts(path):
        if isinstance(cursor, dict) and isinstance(part, str):
            cursor = cursor.get(part)
        elif isinstance(cursor, list) and isinstance(part, int) and part < len(cursor):
            cursor = cursor[part]
        else:
            return None
    return cursor


def _path_exists(target: dict[str, Any], path: str) -> bool:
    cursor: Any = target
    for part in _path_parts(path):
        if isinstance(cursor, dict) and isinstance(part, str) and part in cursor:
            cursor = cursor[part]
        elif isinstance(cursor, list) and isinstance(part, int) and 0 <= part < len(cursor):
            cursor = cursor[part]
        else:
            return False
    return True


def _apply_parameter_interval_revision(
    strategy: dict[str, Any],
    assumption_index: int,
    values: dict[str, Any],
    revision_context: dict[str, Any] | None,
) -> None:
    """Keep duplicated interval fields and provenance coherent in child versions."""
    assumption = strategy["assumptions"][assumption_index]
    labels = ("conservative", "central", "ambitious")
    parameter_name = str(assumption.get("name") or "")
    unit = str(assumption.get("unit") or "")

    scenario_set = strategy.get("parameter_set")
    if isinstance(scenario_set, dict):
        for label in labels:
            item = scenario_set.get(label)
            if isinstance(item, dict) and str(item.get("parameter_name") or parameter_name) == parameter_name:
                item["parameter_name"] = parameter_name
                item["value"] = values[label]
                item["unit"] = unit or item.get("unit")

    source_items = (revision_context or {}).get("source_revision_items") or []
    matching = [
        item for item in source_items
        if isinstance(item, dict)
        and str(item.get("target_field") or "").strip() == parameter_name
    ]
    evidence = list(dict.fromkeys(
        str(item.get("evidence") or "").strip() for item in matching
        if str(item.get("evidence") or "").strip()
    ))
    conditions = list(dict.fromkeys(
        str(item.get("applicability_conditions") or "").strip() for item in matching
        if str(item.get("applicability_conditions") or "").strip()
    ))
    if evidence or conditions:
        prior_claim = str(assumption.get("source_claim") or "").strip()
        if prior_claim:
            inherited = list(assumption.get("inherited_source_claims") or [])
            if prior_claim not in inherited:
                inherited.append(prior_claim)
            assumption["inherited_source_claims"] = inherited
        claim_parts = []
        if evidence:
            claim_parts.append("Expert-supplied citation(s): " + "; ".join(evidence))
        if conditions:
            claim_parts.append("Applicability condition(s): " + "; ".join(conditions))
        claim_parts.append("Not independently verified; expert parameter revision is not evidence verification.")
        assumption["source_claim"] = " ".join(claim_parts)
        assumption["source_basis"] = "expert_assumption"
        assumption["source_verification"] = "not_performed"
        assumption["human_review_required"] = True
        if strategy.get("parameter_basis"):
            strategy["parameter_basis"] = (
                f"Expert-revised {parameter_name} interval: "
                f"conservative {values['conservative']}, central {values['central']}, "
                f"ambitious {values['ambitious']} {unit}; "
                f"expert-cited basis and conditions are retained on the parameter; "
                "independent source verification remains pending."
            )


def _revision_source_review(run_dir: Path, strategy_id: str, source_review_id: str) -> dict[str, Any]:
    index_path = run_dir / "review_index.json"
    if not index_path.exists():
        raise ValidationError("a revision requires an imported REVISE review")
    for row in read_json(index_path):
        if (
            str(row.get("review_id")) == str(source_review_id)
            and str(row.get("strategy_id")) == str(strategy_id)
            and row.get("final_decision") == "REVISE"
        ):
            return row
    raise ValidationError(
        f"source_review_id must identify an imported REVISE review for strategy {strategy_id}: {source_review_id}"
    )


def create_revision(
    run_dir: Path,
    *,
    strategy_id: str,
    changes: list[dict[str, Any]],
    modified_by: str,
    source_review_id: str,
    revision_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source_review = _revision_source_review(run_dir, strategy_id, source_review_id)
    roster = {str(row.get("expert_id")) for row in read_json(run_dir / "expert_roster.json")}
    if str(modified_by) not in roster:
        raise ValidationError("strategy revisions must be authored by an expert in the frozen roster")
    snapshot = read_json(run_dir / "system_strategy_snapshot.json")
    original = next((row for row in snapshot.get("scenarios") or [] if str(row.get("scenario_id")) == strategy_id), None)
    if not isinstance(original, dict):
        raise ValidationError(f"unknown strategy_id: {strategy_id}")
    versions_path = run_dir / "strategy_versions.json"
    versions = read_json(versions_path) if versions_path.exists() else []
    prior = [row for row in versions if str(row.get("strategy_id")) == strategy_id]
    parent_version = max([int(row.get("child_version") or 1) for row in prior] + [1])
    child_version = parent_version + 1
    revised = deepcopy(original)
    normalized_changes = []
    for raw in changes:
        if not isinstance(raw, dict):
            raise ValidationError("each change must be an object")
        field = require_text(raw.get("field"), "change.field")
        if field in {"scenario_id", "case_id"} or field.startswith("scenario_id."):
            raise ValidationError("scenario_id and case_id cannot be modified")
        change_class_for_field = classify_changes([raw])
        if not _path_exists(revised, field) and change_class_for_field not in {"structural_change", "reporting_only"} and field not in MAPPING_FIELDS:
            raise ValidationError(f"revision field does not exist in the parent strategy: {field}")
        before = _get_path(revised, field)
        if "after" not in raw:
            raise ValidationError(f"change.after is required: {field}")
        after = raw.get("after")
        _set_path(revised, field, after)
        normalized_changes.append({"field": field, "before": before, "after": after, "unit": raw.get("unit")})
        # Keep the three representations consumed by the existing contract
        # builder coherent whenever an expert edits an assumption interval:
        # parameter_set is the readable interval map, values is used by older
        # parameter extractors, and parameter_value is the central point.
        match = re.fullmatch(r"assumptions\[(\d+)\]\.parameter_set", field)
        if match and isinstance(after, dict):
            assumption_index = int(match.group(1))
            assumption = revised["assumptions"][assumption_index]
            labels = ("conservative", "central", "ambitious")
            if all(label in after and isinstance(after[label], (int, float)) and not isinstance(after[label], bool) for label in labels):
                new_values = [after[label] for label in labels]
                for sibling, sibling_value in ((f"assumptions[{assumption_index}].values", new_values), (f"assumptions[{assumption_index}].parameter_value", after["central"])):
                    if _path_exists(revised, sibling):
                        sibling_before = _get_path(revised, sibling)
                        _set_path(revised, sibling, sibling_value)
                        normalized_changes.append({"field": sibling, "before": sibling_before, "after": sibling_value, "unit": raw.get("unit") or assumption.get("unit")})
                _apply_parameter_interval_revision(revised, assumption_index, after, revision_context)
    change_class = classify_changes(normalized_changes)
    record = {
        "schema_version": "hitl_strategy_version_v1",
        "strategy_id": strategy_id,
        "case_id": str(read_state(run_dir).get("case_id") or ""),
        "parent_version": parent_version,
        "child_version": child_version,
        "parent_hash": canonical_hash(original),
        "child_hash": canonical_hash(revised),
        "modified_by": modified_by,
        "source_review_id": source_review_id,
        "source_review_hash": sha256_file(run_dir / str(source_review["path"])),
        "changes": normalized_changes,
        "revision_context": deepcopy(revision_context or {}),
        "change_class": change_class,
        "strategy": revised,
        "status": "REVALIDATION_REQUIRED" if change_class in {"quantifiable_parameter", "mapping_change", "reporting_only"} else "RECOMPUTATION_BLOCKED",
        "created_at": utc_now(),
    }
    write_json(run_dir / "strategy_versions" / strategy_id / f"v{child_version}.json", record, overwrite=False)
    version_index = read_json(versions_path) if versions_path.exists() else []
    if any(str(row.get("strategy_id")) == strategy_id and int(row.get("child_version") or 0) == child_version for row in version_index):
        raise FileExistsError(f"duplicate strategy version: {strategy_id}:v{child_version}")
    version_index.append({"strategy_id": strategy_id, "parent_version": parent_version, "child_version": child_version, "change_class": change_class, "status": record["status"], "path": str(Path("strategy_versions") / strategy_id / f"v{child_version}.json")})
    write_json(versions_path, version_index)
    add_event(run_dir, entity_id=strategy_id, new_state=record["status"], actor=modified_by, reason=f"strategy version {child_version} created from {source_review_id}")
    return record


def load_latest_versions(run_dir: Path) -> dict[str, dict[str, Any]]:
    path = run_dir / "strategy_versions.json"
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in read_json(path):
        sid = str(row.get("strategy_id"))
        if sid not in out or int(row.get("child_version") or 0) > int(out[sid].get("child_version") or 0):
            out[sid] = read_json(run_dir / str(row["path"]))
    return out

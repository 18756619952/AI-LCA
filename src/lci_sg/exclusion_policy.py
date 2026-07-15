from __future__ import annotations

"""Shared propagation helpers for LCI-SG internal/structural exclusions.

These helpers keep old pipeline layers from reclassifying records that the
LCI Semantic Graph executor already marked as not requiring external provider
mapping or BW2 technosphere calculation.
"""

from typing import Any

EXCLUDED_REVIEW_STATE = "lci_sg_internal_or_structural_excluded"
EXCLUDED_MAPPING_QUALITY = "lci_sg_not_external_exchange"
EXCLUDED_ROUTE_PREFIXES = (
    "lci_sg_supply_mode_internal_excluded",
    "lci_sg_mapping_not_required",
    "lci_sg_foreground_connector_excluded",
    "lci_sg_target_product_excluded",
    "lci_sg_coproduct_output_excluded",
    "lci_sg_output_excluded",
)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _lower(value: Any) -> str:
    return str(value or "").strip().lower()


def _first_dict(*values: Any) -> dict[str, Any]:
    for value in values:
        if isinstance(value, dict) and value:
            return value
    return {}


def get_lci_sg_metadata(record: dict[str, Any]) -> dict[str, Any]:
    """Return the strongest LCI-SG metadata block visible on a record.

    The same record may appear as a bundle record, mapping request, selected
    mapping record, or governed mapping record. This function searches all of
    those common locations without assuming one exact schema.
    """
    md = _as_dict(record.get("metadata"))
    rec = _as_dict(record.get("record"))
    rec_md = _as_dict(rec.get("metadata"))
    ctx = _as_dict(record.get("context_pack"))
    ctx_md = _as_dict(ctx.get("metadata"))
    closure = _as_dict(record.get("closure_metadata"))
    closure_lci_sg = _as_dict(closure.get("lci_sg"))
    policy = _as_dict(record.get("calculation_policy"))
    md_policy = _as_dict(md.get("calculation_policy"))
    rec_policy = _as_dict(rec_md.get("calculation_policy"))
    lci_sg = _first_dict(record.get("lci_sg"), md.get("lci_sg"), rec_md.get("lci_sg"), ctx_md.get("lci_sg"), closure_lci_sg)
    return {
        "lci_sg": lci_sg,
        "calculation_policy": _first_dict(policy, md_policy, rec_policy),
        "metadata": md,
    }


def is_lci_sg_excluded(record: dict[str, Any]) -> bool:
    info = get_lci_sg_metadata(record)
    lci_sg = info["lci_sg"]
    policy = info["calculation_policy"]
    route = _lower(policy.get("calculation_route") or lci_sg.get("mapping_route") or record.get("calculation_route"))
    reason = _lower(policy.get("veto_reason") or lci_sg.get("mapping_exclusion_reason") or record.get("mapping_path"))
    review_state = _lower(record.get("review_state"))
    obj_type = _lower(record.get("object_type"))

    if policy.get("include_in_mapping") is False:
        return True
    if policy.get("include_in_calculation") is False and (route.startswith("lci_sg") or "lci_sg" in reason):
        return True
    if lci_sg.get("mapping_eligible") is False:
        return True
    if route.startswith(EXCLUDED_ROUTE_PREFIXES):
        return True
    if review_state == EXCLUDED_REVIEW_STATE:
        return True
    if obj_type == "lci_sg_excluded_non_external_exchange":
        return True
    return False


def exclusion_reason(record: dict[str, Any]) -> str:
    info = get_lci_sg_metadata(record)
    lci_sg = info["lci_sg"]
    policy = info["calculation_policy"]
    return str(
        policy.get("veto_reason")
        or lci_sg.get("mapping_exclusion_reason")
        or record.get("mapping_path")
        or "lci_sg_not_required_for_external_mapping_or_bw2_technosphere"
    )


def exclusion_route(record: dict[str, Any]) -> str:
    info = get_lci_sg_metadata(record)
    lci_sg = info["lci_sg"]
    policy = info["calculation_policy"]
    return str(policy.get("calculation_route") or lci_sg.get("mapping_route") or "lci_sg_mapping_not_required")


def apply_lci_sg_exclusion(record: dict[str, Any], *, source: str = "lci_sg_exclusion_policy") -> dict[str, Any]:
    """Mutate a mapping/governance record to carry resolved exclusion status."""
    reason = exclusion_reason(record)
    route = exclusion_route(record)
    record["resolution_decision"] = "exclude"
    record["decision"] = "exclude"
    record["review_state"] = EXCLUDED_REVIEW_STATE
    record["mapping_path"] = f"lci_sg_mapping_plan:{reason}"
    record["needs_attention"] = False
    record["risk_level"] = None
    record.setdefault("object_type", "lci_sg_excluded_non_external_exchange")
    policy = _as_dict(record.get("calculation_policy"))
    policy.update({
        "include_in_mapping": False,
        "include_in_calculation": False,
        "calculation_route": route,
        "mapping_quality": EXCLUDED_MAPPING_QUALITY,
        "risk_level": None,
        "required_human_check": False,
        "policy_source": source,
        "veto_reason": reason,
    })
    record["calculation_policy"] = policy
    record["final_mapping_gate"] = {
        "source": source,
        "status": "excluded",
        "reason": reason,
        "calculation_route": route,
        "supersedes_selector_or_reviewer": True,
    }
    return record

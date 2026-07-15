from __future__ import annotations

"""Central conversion policy helpers.

This module is intentionally thin at N59A. Cross-dimensional property
conversions still use configured bridge profiles or LLM candidates, but
deterministic same-dimension alignment must come from the central unit registry.
"""

from typing import Any

from src.core.unit_registry import (
    deterministic_unit_factor,
    unit_dimension,
    validate_same_dimension_parameter,
)


def deterministic_alignment(from_unit: Any, to_unit: Any) -> dict[str, Any] | None:
    factor = deterministic_unit_factor(from_unit, to_unit)
    if factor is None:
        return None
    return {
        "factor": factor,
        "operation": "multiply_amount_by_factor",
        "relation_type": "physical_unit_conversion",
        "validation": {
            "dimension_check": "pass",
            "direction_check": "pass",
            "source_dimension": unit_dimension(from_unit),
            "provider_dimension": unit_dimension(to_unit),
            "policy_source": "src.core.conversion_policy.deterministic_alignment",
        },
        "assumption_required": False,
        "status": "resolved_deterministic",
    }


def validate_llm_same_dimension_candidate(candidate: dict[str, Any], gap: dict[str, Any]) -> dict[str, Any] | None:
    try:
        value = float(candidate.get("value"))
    except Exception:
        return None
    return validate_same_dimension_parameter(
        value=value,
        parameter_unit=candidate.get("unit"),
        from_unit=gap.get("from_unit"),
        to_unit=gap.get("to_unit"),
    )

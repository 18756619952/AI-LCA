from __future__ import annotations

import re
from typing import Any

from src.mapping.category_policies import (
    contains_any,
    infer_bio_process_role,
    looks_like_bio_process_input,
    looks_like_energy_carrier,
    looks_like_formulated_material,
    looks_like_transport_service,
)
from src.mapping.family_policies import get_carrier_family_policy


def _norm(value: str | None) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def infer_contextual_query_prior(
    *,
    context_pack: dict[str, Any],
    raw_flow_name: str,
    object_type: str,
    semantic_profile: dict[str, Any],
    config: Any = None,
) -> dict[str, Any]:
    """
    Return a brand-new prior dict for each record.

    Important rule:
    - Never mutate or reuse a shared dict/list across records.
    - Only formulate formulated-material priors when the current flow itself
      indicates a formulated material / active ingredient pattern.
    """
    flow_l = _norm(raw_flow_name)
    stage_l = _norm(context_pack.get("stage"))
    process_l = _norm(context_pack.get("process_name"))
    product_l = _norm(context_pack.get("product_name"))
    same_stage_text = " ".join(_norm(x) for x in (context_pack.get("same_stage_flows") or []))
    text = " ".join([flow_l, stage_l, process_l, product_l, same_stage_text])

    prior: dict[str, Any] = {
        "inference_mode": "heuristic",
        "functional_role": None,
        "likely_state": None,
        "confidence": "low",
        "preferred_candidate_patterns": [],
        "forbidden_candidate_patterns": [],
        "notes": [],
    }

    # Formulated material / active ingredient support:
    # Generic rule: use a parenthetical active ingredient as a search anchor,
    # without embedding a named pesticide/compound as a special case.
    active_ingredient = None
    if looks_like_formulated_material(raw_flow_name) and "(" in raw_flow_name and ")" in raw_flow_name:
        active_ingredient = raw_flow_name.split("(", 1)[1].rsplit(")", 1)[0].strip()

    if active_ingredient:
        prior.update(
            {
                "functional_role": "formulated_material_identity_support",
                "confidence": "low",
                "preferred_candidate_patterns": [f"market for {active_ingredient}", active_ingredient],
                "forbidden_candidate_patterns": [],
                "notes": ["active_ingredient_anchor_detected"],
            }
        )
        return prior

    # Utility and energy carriers: get preferred market anchors from the reusable
    # carrier-family policy. Context can add state hints, but product names such as
    # a specific fuel pathway are not used as hard-coded branches.
    if looks_like_energy_carrier(flow_l):
        policy = get_carrier_family_policy(raw_flow_name, str((semantic_profile or {}).get("canonical_flow_name") or raw_flow_name))
        preferred = list(policy.get("preferred_candidate_patterns") or [])
        family = str(policy.get("family") or "utility_generic")
        likely_state = None
        if family == "industrial_hydrogen" and contains_any(flow_l, ["gaseous", "gas"]):
            likely_state = "gaseous"
        elif family == "industrial_hydrogen" and contains_any(flow_l, ["liquid", "liquefied"]):
            likely_state = "liquid"
        elif family == "combustible_gas" and contains_any(text, ["boiler", "steam", "heat", "combustion"]):
            likely_state = "low pressure"
        elif family == "electricity" and not contains_any(flow_l, ["high voltage", "low voltage"]):
            likely_state = "medium voltage"

        prior.update(
            {
                "functional_role": f"{family}_market_supply",
                "likely_state": likely_state,
                "confidence": "medium",
                "preferred_candidate_patterns": preferred,
                "forbidden_candidate_patterns": list(policy.get("hard_forbidden_patterns") or []),
            }
        )
        return prior

    if looks_like_transport_service(flow_l, unit=None, flow_type=object_type):
        prior.update(
            {
                "functional_role": "freight_transport_service",
                "confidence": "medium",
                "preferred_candidate_patterns": [
                    "market group for transport, freight",
                    "market for transport, freight",
                    "transport, freight",
                ],
            }
        )
        return prior

    if looks_like_bio_process_input(flow_l):
        role, preferred = infer_bio_process_role(flow_l)
        prior.update(
            {
                "functional_role": role,
                "confidence": "medium",
                "preferred_candidate_patterns": preferred,
            }
        )
        return prior

    return prior


def merge_context_prior_into_strategy_hints(
    strategy_hints: dict[str, Any],
    context_prior: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Pure merge:
    - copy incoming dicts
    - do not mutate caller-owned dicts/lists
    """
    hints = dict(strategy_hints or {})
    prior = dict(context_prior or {})
    if not prior:
        return hints

    def dedup(items):
        out = []
        seen = set()
        for item in items:
            s = str(item or "").strip()
            if not s:
                continue
            k = s.lower()
            if k in seen:
                continue
            seen.add(k)
            out.append(s)
        return out

    hints["preferred_candidate_patterns"] = dedup(
        list(hints.get("preferred_candidate_patterns") or [])
        + list(prior.get("preferred_candidate_patterns") or [])
    )
    hints["forbidden_candidate_patterns"] = dedup(
        list(hints.get("forbidden_candidate_patterns") or [])
        + list(prior.get("forbidden_candidate_patterns") or [])
    )

    # Store a per-record copy, not a shared object
    hints["context_prior"] = {
        "inference_mode": prior.get("inference_mode"),
        "functional_role": prior.get("functional_role"),
        "likely_state": prior.get("likely_state"),
        "confidence": prior.get("confidence"),
        "preferred_candidate_patterns": list(prior.get("preferred_candidate_patterns") or []),
        "forbidden_candidate_patterns": list(prior.get("forbidden_candidate_patterns") or []),
        "notes": list(prior.get("notes") or []),
    }

    if prior.get("likely_state"):
        hints["context_likely_state"] = prior.get("likely_state")
    if prior.get("functional_role"):
        hints["context_functional_role"] = prior.get("functional_role")
    return hints
from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable


DEFAULT_SYSTEM_BOUNDARY_POLICY: dict[str, Any] = {
    "policy_version": "system_boundary_governance_v2_biosphere_aware",
    "cutoff_policy": {
        "enabled": False,
        "mode": "removed_no_auto_cutoff",
        "note": "Automatic cut-off is removed. User-provided LCI rows are treated as intentional inventory records; unresolved records remain explicit needs-attention items rather than being silently truncated."
    },
    "allocation_policy": {
        "mode": "none_declared",  # none_declared | none | energy | mass | economic
        "apply_allocation_factor_to_inputs": False,
        "main_product": None,
        "main_product_amount": None,
        "main_product_unit": None,
        "co_products": [],
        "allocation_factor": None,
    },
    "excluded_flow_policy": {
        "enabled": True,
        "record_all_exclusions": True,
        "include_mapping_omissions": True,
        "include_cutoff_records": True,
        "include_coproduct_records": True,
        "include_biosphere_records": True,
    },
    "biosphere_policy": {
        "enabled": True,
        # Brightway backend now supports biosphere exchange mapping. Direct emissions are audited as
        # biosphere candidates and build_bw2_ready_bundle passes verified candidates onward.
        "mode": "biosphere_candidate",  # audit_only | biosphere_candidate | audit_and_exclude_unmapped
        "direct_emission_flow_types": ["emission", "biosphere", "elementary_flow"],
        "direct_emission_directions": ["emission", "output_to_environment", "air", "water", "soil"],
        "direct_emission_keywords": [
            "carbon dioxide",
            "co2",
            "methane",
            "ch4",
            "nitrous oxide",
            "n2o",
            "dinitrogen monoxide",
            "sulfur dioxide",
            "sulphur dioxide",
            "so2",
            "nitrogen oxides",
            "nox",
        ],
        "require_biosphere_mapping_for_direct_emissions": True,
    },
}


MASS_TO_KG = {
    "kg": 1.0,
    "kilogram": 1.0,
    "kilograms": 1.0,
    "g": 1.0e-3,
    "gram": 1.0e-3,
    "grams": 1.0e-3,
    "mg": 1.0e-6,
    "milligram": 1.0e-6,
    "milligrams": 1.0e-6,
    "t": 1000.0,
    "tonne": 1000.0,
    "tonnes": 1000.0,
    "ton": 907.18474,
    "lb": 0.45359237,
}

ENERGY_TO_MJ = {
    "mj": 1.0,
    "megajoule": 1.0,
    "megajoules": 1.0,
    "kj": 1.0e-3,
    "kilojoule": 1.0e-3,
    "kilojoules": 1.0e-3,
    "gj": 1000.0,
    "gigajoule": 1000.0,
    "gigajoules": 1000.0,
    "kwh": 3.6,
    "kw h": 3.6,
    "kilowatt hour": 3.6,
    "kilowatt-hour": 3.6,
}

TRANSPORT_TO_TKM = {
    "tkm": 1.0,
    "ton kilometer": 1.0,
    "ton kilometre": 1.0,
    "ton-kilometer": 1.0,
    "ton-kilometre": 1.0,
    "tonne kilometer": 1.0,
    "tonne kilometre": 1.0,
}

OUTPUT_DIRECTIONS = {"output", "co-product", "coproduct", "product", "byproduct", "by-product"}
INPUT_DIRECTIONS = {"input", "technosphere", "from technosphere"}

PRODUCTIVITY_UNIT_PATTERNS = (
    r"\b(?:g|kg|t|tonne|mj|kwh)\s*m\s*\^?\s*-?2\s*d\s*\^?\s*-?1\b",
    r"\b(?:g|kg|t|tonne|mj|kwh)\s*m-2\s*d-1\b",
    r"\b(?:g|kg|t|tonne|mj|kwh)\s*/\s*(?:m2|m\^2|ha|hectare)\s*/\s*(?:d|day|yr|year|a)\b",
    r"\b(?:g|kg|t|tonne|mj|kwh)\s+(?:ha|hectare)\s*\^?\s*-?1\s*(?:yr|year|a)\s*\^?\s*-?1\b",
)


def is_productivity_or_context_parameter(record: dict[str, Any]) -> bool:
    """Return True for rates/yields/context parameters, not exchange amounts.

    These records may be useful in a foreground conversion graph, but they are
    not valid external technosphere exchanges unless area/time/process extent
    parameters have already converted them into a per-functional-unit amount.
    """
    raw = _norm(record.get("unit"))
    compact = raw.replace(" ", "").replace("−", "-").replace("–", "-").replace("—", "-")
    if not raw:
        return False
    if any(re.search(p, raw, flags=re.IGNORECASE) for p in PRODUCTIVITY_UNIT_PATTERNS):
        return True
    has_area = any(tok in compact for tok in ["m^-2", "m-2", "/m2", "/m^2", "ha^-1", "/ha", "hectare"])
    has_time = any(tok in compact for tok in ["d^-1", "day^-1", "/d", "/day", "yr^-1", "year^-1", "/yr", "/year", "a^-1"])
    return bool(has_area and has_time)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def load_system_boundary_policy(path: str | Path | None = None) -> dict[str, Any]:
    if not path:
        return deepcopy(DEFAULT_SYSTEM_BOUNDARY_POLICY)
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    return deep_merge(DEFAULT_SYSTEM_BOUNDARY_POLICY, data)


def _norm(text: Any) -> str:
    return str(text or "").strip().lower()


def _contains_any(text: str, keywords: Iterable[str]) -> bool:
    t = _norm(text)
    return any(_norm(k) and _norm(k) in t for k in keywords or [])


def _safe_float(value: Any) -> float | None:
    try:
        if value is None or str(value).strip() == "":
            return None
        x = float(value)
        if not math.isfinite(x):
            return None
        return x
    except Exception:
        return None


def is_source_alignment_credit_record(record: dict[str, Any]) -> bool:
    """Return True for generated avoided-product credit exchanges.

    Credit exchanges are technosphere inputs with a negative amount. Their
    labels often mention the co-product that triggered the avoided burden, but
    they are not themselves co-product output rows and must remain eligible for
    BW2 calculation after provider mapping.
    """

    record_id = _norm(record.get("record_id") or record.get("row_id"))
    if record_id.startswith("source_credit_"):
        return True

    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    semantic_contract = metadata.get("semantic_contract") if isinstance(metadata.get("semantic_contract"), dict) else {}
    calculation_policy = metadata.get("calculation_policy") if isinstance(metadata.get("calculation_policy"), dict) else {}
    semantic_profile = metadata.get("semantic_profile") if isinstance(metadata.get("semantic_profile"), dict) else {}

    parts = [
        record.get("semantic_class"),
        record.get("semantic_category"),
        metadata.get("semantic_class"),
        metadata.get("semantic_category"),
        semantic_contract.get("semantic_class"),
        semantic_contract.get("calculation_route"),
        semantic_profile.get("semantic_class"),
        calculation_policy.get("calculation_route"),
        calculation_policy.get("mapping_quality"),
        calculation_policy.get("policy_source"),
    ]
    joined = _norm(" ".join(str(x or "") for x in parts))
    return (
        "source_alignment_avoided_product_credit" in joined
        or "source_alignment_generated_credit_exchange" in joined
    )


def _quantity(record: dict[str, Any], table: dict[str, float]) -> float | None:
    amount = _safe_float(record.get("amount"))
    if amount is None:
        return None
    unit = _norm(record.get("unit"))
    factor = table.get(unit)
    if factor is None:
        return None
    return abs(amount) * factor


def record_mass_kg(record: dict[str, Any]) -> float | None:
    return _quantity(record, MASS_TO_KG)


def record_energy_MJ(record: dict[str, Any]) -> float | None:
    return _quantity(record, ENERGY_TO_MJ)


def record_transport_tkm(record: dict[str, Any]) -> float | None:
    return _quantity(record, TRANSPORT_TO_TKM)


def is_coproduct_or_product_output(record: dict[str, Any]) -> bool:
    if is_source_alignment_credit_record(record):
        return False

    direction = _norm(record.get("direction"))
    flow_type = _norm(record.get("flow_type"))
    category = _norm(record.get("category"))
    text = " ".join([_norm(record.get("flow_name")), flow_type, category, direction])

    # Hard structural rule: any output row is not an external technosphere input.
    # This covers products, intermediate foreground outputs, biomass outputs,
    # co-products, by-products, waste outputs, and sector-specific product names.
    if direction in OUTPUT_DIRECTIONS or direction == "output":
        return True

    if flow_type in {"co-product", "co_product", "coproduct", "byproduct", "by-product", "product", "reference_product", "main_product"}:
        return True

    if any(w in text for w in ["co-product", "co product", "coproduct", "byproduct", "by-product"]):
        return True

    return False

def is_direct_emission(record: dict[str, Any], policy: dict[str, Any]) -> bool:
    bp = policy.get("biosphere_policy", {}) or {}
    flow_type = _norm(record.get("flow_type"))
    direction = _norm(record.get("direction"))
    flow_name = _norm(record.get("flow_name"))
    category = _norm(record.get("category"))
    if flow_type in {_norm(x) for x in bp.get("direct_emission_flow_types", [])}:
        return True
    if direction in {_norm(x) for x in bp.get("direct_emission_directions", [])}:
        return True
    if _contains_any(" ".join([flow_name, category]), bp.get("direct_emission_keywords", [])) and direction not in INPUT_DIRECTIONS:
        return True
    return False


def compute_allocation_factor(policy: dict[str, Any]) -> dict[str, Any]:
    ap = policy.get("allocation_policy", {}) or {}
    mode = _norm(ap.get("mode") or "none_declared")
    explicit = _safe_float(ap.get("allocation_factor"))
    if explicit is not None:
        return {
            "mode": mode or "explicit",
            "allocation_factor": explicit,
            "status": "explicit_allocation_factor",
            "warning": None,
        }

    if mode in {"", "none", "none_declared", "no_allocation"}:
        return {
            "mode": mode or "none_declared",
            "allocation_factor": 1.0,
            "status": "no_allocation_applied",
            "warning": "No co-product allocation config supplied; foreground inputs are assumed already normalized to the functional unit.",
        }

    metric_key = {
        "energy": "energy_output_MJ",
        "mass": "mass_output_kg",
        "economic": "economic_value",
    }.get(mode)
    if not metric_key:
        return {
            "mode": mode,
            "allocation_factor": 1.0,
            "status": "unsupported_allocation_mode",
            "warning": f"Unsupported allocation mode '{mode}', no allocation applied.",
        }

    main = _safe_float(ap.get("main_product_amount"))
    co_products = ap.get("co_products") or []
    co_total = 0.0
    coproduct_details = []
    for cp in co_products:
        if not isinstance(cp, dict):
            continue
        val = _safe_float(cp.get(metric_key))
        if val is None:
            # Accept generic amount as fallback if user used the same key as main amount.
            val = _safe_float(cp.get("amount"))
        if val is not None and val >= 0:
            co_total += val
            coproduct_details.append({"name": cp.get("name"), metric_key: val})

    if main is None or main < 0:
        return {
            "mode": mode,
            "allocation_factor": 1.0,
            "status": "allocation_config_incomplete",
            "warning": f"Allocation mode '{mode}' requires allocation_policy.main_product_amount; no allocation applied.",
            "co_products": coproduct_details,
        }
    denom = main + co_total
    if denom <= 0:
        return {
            "mode": mode,
            "allocation_factor": 1.0,
            "status": "allocation_denominator_zero",
            "warning": "Allocation denominator is zero; no allocation applied.",
            "co_products": coproduct_details,
        }
    factor = main / denom
    return {
        "mode": mode,
        "allocation_factor": factor,
        "status": "allocation_factor_computed",
        "warning": None,
        "main_product": ap.get("main_product"),
        "main_product_amount": main,
        "metric_key": metric_key,
        "co_products": coproduct_details,
        "co_product_total": co_total,
    }


def classify_cutoff(record: dict[str, Any], metadata: dict[str, Any], policy: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Automatic cut-off is intentionally removed/disabled.

    User-provided LCI rows are treated as intentional inventory records. Unresolved
    records remain explicit needs-attention items instead of being silently
    truncated by the model. This function is kept for backward API compatibility
    and always returns False.
    """
    quantities = {
        "mass_kg": record_mass_kg(record),
        "energy_MJ": record_energy_MJ(record),
        "transport_tkm": record_transport_tkm(record),
    }
    return False, "auto_cutoff_removed_user_lci_records_not_silently_truncated", quantities


def apply_allocation_to_record(record: dict[str, Any], allocation_audit: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    ap = policy.get("allocation_policy", {}) or {}
    if not ap.get("apply_allocation_factor_to_inputs", False):
        return record
    factor = _safe_float(allocation_audit.get("allocation_factor"))
    if factor is None or factor == 1.0:
        return record
    copied = deepcopy(record)
    amount = _safe_float(copied.get("amount"))
    if amount is not None:
        copied["amount_before_allocation"] = amount
        copied["amount"] = amount * factor
        copied.setdefault("metadata", {})["allocation_applied"] = {
            "allocation_factor": factor,
            "amount_before_allocation": amount,
            "amount_after_allocation": copied["amount"],
            "allocation_mode": allocation_audit.get("mode"),
        }
    return copied


def apply_system_boundary_governance(
    records: list[dict[str, Any]],
    *,
    policy: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Apply system-boundary governance after mapping metadata has been written but before
    the BW2-ready bundle is finalized.

    This function does not perform Brightway calculations. It decides which records are
    eligible to enter the technosphere foreground and creates a complete audit of records
    excluded as co-products/product outputs, direct emissions/biosphere, or mapping failures. Automatic cut-off is removed.
    """
    policy = policy or load_system_boundary_policy(None)
    allocation_audit = compute_allocation_factor(policy)

    included: list[dict[str, Any]] = []
    excluded_records: list[dict[str, Any]] = []
    cutoff_records: list[dict[str, Any]] = []
    coproduct_records: list[dict[str, Any]] = []
    biosphere_records: list[dict[str, Any]] = []
    mapping_excluded_records: list[dict[str, Any]] = []

    total_mass = 0.0
    cutoff_mass = 0.0
    total_energy = 0.0
    cutoff_energy = 0.0

    for original in records:
        record = deepcopy(original)
        metadata = record.setdefault("metadata", {})
        rid = record.get("record_id")
        flow = record.get("flow_name")
        mass = record_mass_kg(record)
        energy = record_energy_MJ(record)
        if mass is not None:
            total_mass += mass
        if energy is not None:
            total_energy += energy

        base_item = {
            "record_id": rid,
            "flow_name": flow,
            "stage": record.get("stage"),
            "flow_type": record.get("flow_type"),
            "direction": record.get("direction"),
            "amount": record.get("amount"),
            "unit": record.get("unit"),
            "resolution_decision": metadata.get("resolution_decision"),
            "review_state": metadata.get("review_state"),
            "mapping_path": metadata.get("mapping_path"),
            "mapped_candidate_id": metadata.get("mapped_candidate_id"),
            "mass_kg": mass,
            "energy_MJ": energy,
            "transport_tkm": record_transport_tkm(record),
        }

        if is_productivity_or_context_parameter(record):
            metadata["system_boundary_status"] = "excluded_productivity_or_context_parameter"
            metadata["system_boundary_reason"] = "productivity_or_context_parameter_not_technosphere_exchange"
            item = {**base_item, "reason": metadata["system_boundary_reason"]}
            coproduct_records.append(item)
            excluded_records.append(item)
            continue

        if is_coproduct_or_product_output(record):
            metadata["system_boundary_status"] = "excluded_coproduct_or_product_output"
            metadata["system_boundary_reason"] = "co_product_or_product_output_not_technosphere_input"
            item = {**base_item, "reason": metadata["system_boundary_reason"]}
            coproduct_records.append(item)
            excluded_records.append(item)
            continue

        if is_direct_emission(record, policy):
            metadata["system_boundary_status"] = "biosphere_candidate_requires_backend_mapping"
            metadata["system_boundary_reason"] = "direct_emission_or_biosphere_flow_requires_brightway_biosphere_mapping"
            item = {**base_item, "reason": metadata["system_boundary_reason"]}
            biosphere_records.append(item)
            excluded_records.append(item)
            continue

        external_factor = metadata.get("external_factor") if isinstance(metadata.get("external_factor"), dict) else {}
        calculation_policy = metadata.get("calculation_policy") if isinstance(metadata.get("calculation_policy"), dict) else {}
        if (
            external_factor.get("factor_value") is not None
            or external_factor.get("value") is not None
            or calculation_policy.get("calculation_route") in {"literature_imputed_factor", "engineering_estimate_factor", "source_alignment_external_factor"}
            or metadata.get("bw2_inclusion_status") == "included_external_factor"
        ):
            metadata["system_boundary_status"] = "included_external_factor_contribution"
            metadata["system_boundary_reason"] = "source_alignment_external_factor_contribution"
            included.append(record)
            continue

        accepted_for_bw2 = metadata.get("bw2_inclusion_status") == "included"

        if not accepted_for_bw2:
            metadata["system_boundary_status"] = "excluded_mapping_or_review_gate"
            metadata["system_boundary_reason"] = metadata.get("bw2_inclusion_reason") or "not_accepted_for_bw2"
            item = {**base_item, "reason": metadata["system_boundary_reason"]}
            mapping_excluded_records.append(item)
            excluded_records.append(item)
            continue

        record = apply_allocation_to_record(record, allocation_audit, policy)
        record.setdefault("metadata", {})["system_boundary_status"] = "included_technosphere_input"
        record.setdefault("metadata", {})["system_boundary_reason"] = "accepted_mapping_and_system_boundary_gate"
        record.setdefault("metadata", {})["allocation_audit"] = allocation_audit
        included.append(record)

    cumulative_cutoff_mass_share = (cutoff_mass / total_mass) if total_mass > 0 else None
    cumulative_cutoff_energy_share = (cutoff_energy / total_energy) if total_energy > 0 else None

    audit = {
        "policy_version": policy.get("policy_version", "system_boundary_governance_v1"),
        "records_total_after_mapping": len(records),
        "included_technosphere_records": len(included),
        "excluded_records_total": len(excluded_records),
        "cutoff_records_count": 0,
        "coproduct_records_count": len(coproduct_records),
        "biosphere_records_count": len(biosphere_records),
        "mapping_excluded_records_count": len(mapping_excluded_records),
        "allocation_audit": allocation_audit,
        "cutoff_audit": {
            "enabled": False,
            "cutoff_records": [],
            "total_mass_kg_observed": total_mass if total_mass > 0 else None,
            "cutoff_mass_kg": cutoff_mass if cutoff_mass > 0 else 0.0,
            "cumulative_cutoff_mass_share": cumulative_cutoff_mass_share,
            "total_energy_MJ_observed": total_energy if total_energy > 0 else None,
            "cutoff_energy_MJ": cutoff_energy if cutoff_energy > 0 else 0.0,
            "cumulative_cutoff_energy_share": cumulative_cutoff_energy_share,
            "max_cumulative_mass_share": policy.get("cutoff_policy", {}).get("max_cumulative_mass_share"),
            "max_cumulative_energy_share": policy.get("cutoff_policy", {}).get("max_cumulative_energy_share"),
            "cutoff_share_warning": (
                "cutoff_mass_share_exceeds_threshold"
                if cumulative_cutoff_mass_share is not None
                and cumulative_cutoff_mass_share > float(policy.get("cutoff_policy", {}).get("max_cumulative_mass_share", 1e-4))
                else None
            ),
        },
        "coproduct_audit": {
            "mode": allocation_audit.get("mode"),
            "co_product_records_detected": coproduct_records,
            "note": "Co-product/product output rows are audited and excluded from technosphere input exchanges. Use allocation_policy to apply an allocation factor when inventory is not already normalized to the functional unit.",
        },
        "biosphere_audit": {
            "mode": policy.get("biosphere_policy", {}).get("mode"),
            "direct_emission_records_detected": biosphere_records,
            "note": "Direct emissions are audited as biosphere candidates and are passed downstream to BrightwayBackend for biosphere-flow verification and LCIA inclusion when build_bw2_ready_bundle enables biosphere exchange inclusion.",
        },
        "excluded_flow_audit": {
            "excluded_records": excluded_records,
            "mapping_excluded_records": mapping_excluded_records,
            "cutoff_records": [],
            "coproduct_records": coproduct_records,
            "biosphere_records": biosphere_records,
        },
    }
    return included, audit

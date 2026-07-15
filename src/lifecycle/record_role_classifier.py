from __future__ import annotations

from typing import Any

from .utils import normalize_text, flow_name, metadata


def classify_record_role(
    record: dict[str, Any],
    *,
    product_name: str | None = None,
) -> tuple[str, str]:
    """Classify the lifecycle role of an LCI record.

    This function intentionally classifies the record itself, not a selected
    database candidate. Candidate-level accept/reject decisions must not change
    structural record roles such as product output or normalization relation.
    """
    md = metadata(record)
    explicit = normalize_text((md.get("lifecycle") or {}).get("record_role") if isinstance(md.get("lifecycle"), dict) else "")
    if explicit:
        return explicit, "explicit_lifecycle_record_role"

    name = normalize_text(flow_name(record))
    product = normalize_text(product_name)
    direction = normalize_text(record.get("direction") or md.get("direction"))
    flow_type = normalize_text(record.get("flow_type") or md.get("flow_type"))
    review_state = normalize_text(record.get("review_state") or md.get("review_state"))
    mapping_path = normalize_text(record.get("mapping_path") or md.get("mapping_path"))
    reason = normalize_text(record.get("reason") or md.get("reason") or md.get("bw2_inclusion_reason"))
    stage = normalize_text(record.get("stage") or md.get("stage"))
    process = normalize_text(record.get("process_name") or md.get("process_name"))

    # Locked structural statuses from previous system-boundary steps.
    if "normalization_relation" in review_state or "normalization_relation" in mapping_path or "normalization_intermediate" in reason:
        return "normalization_intermediate", "existing_normalization_relation_status"

    if "foreground_connector" in review_state or "foreground_connector" in mapping_path:
        return "foreground_connector", "existing_foreground_connector_status"

    if "structural_non_input" in review_state or "system_boundary_output" in review_state or "co_product_or_product_output" in reason:
        if "co-product" in name or "coproduct" in name or "co product" in name:
            return "coproduct_output", "existing_system_boundary_output_status"
        if product and (name == product or product in name or name in product):
            return "product_output", "existing_system_boundary_output_status"
        # Do not overfit to product names. An output excluded by system-boundary policy is structural.
        return "coproduct_output", "existing_system_boundary_output_status"

    # Direction-based structural outputs.
    if direction in {"output", "product", "co-product", "coproduct"}:
        if "co-product" in name or "coproduct" in name or "co product" in name or direction in {"co-product", "coproduct"}:
            return "coproduct_output", "output_direction_coproduct"
        if product and (name == product or product in name or name in product):
            return "product_output", "output_direction_product"
        return "coproduct_output", "output_direction_non_input"

    # Biosphere emissions must use a separate resolver, not technosphere provider mapping.
    if direction == "emission" or flow_type in {"emission", "biosphere", "elementary flow"}:
        return "biosphere_emission", "direction_or_flow_type_is_emission"

    emission_terms = ("emission", "emissions", "co2", "carbon dioxide", "ch4", "methane", "n2o", "nitrous oxide", "dinitrogen monoxide")
    if any(term in name for term in emission_terms) and direction != "input":
        return "biosphere_emission", "emission_name_without_input_direction"

    # Informational/reference lines should not enter provider resolution.
    if flow_type in {"information", "informational", "metadata", "reference"}:
        return "informational_record", "informational_flow_type"

    # Most normalized material/energy/service input lines are required inventory items.
    if direction in {"input", "technosphere", "technosphere input"}:
        return "technosphere_input", "input_direction"

    if flow_type in {"material", "energy", "service", "transport", "fuel", "chemical", "water", "waste treatment"}:
        return "technosphere_input", "technosphere_like_flow_type"

    # Conservative default: unknown non-structural records are required until proven otherwise.
    return "unknown_required_input", "default_required_until_classified"

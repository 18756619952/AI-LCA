from __future__ import annotations

import re
from typing import Any

from src.mapping.types import ObjectType
from src.mapping.category_policies import (
    high_risk_mapping_category,
    looks_like_bio_process_input,
    looks_like_commodity_chemical,
    looks_like_energy_carrier,
    looks_like_formulated_material,
    looks_like_nutrient,
    looks_like_transport_service,
)


def normalize_name(name: str) -> str:
    text = (name or "").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def classify_object_type(
    raw_flow_name: str,
    canonical_flow_name: str,
    flow_type: str | None,
    unit: str | None,
) -> ObjectType:
    text = f"{raw_flow_name} {canonical_flow_name}"
    flow_type_l = str(flow_type or "").lower()
    unit_l = str(unit or "").lower()

    if looks_like_transport_service(text, unit=unit_l, flow_type=flow_type_l) or flow_type_l == "transport":
        return ObjectType.TRANSPORT_SERVICE
    if looks_like_commodity_chemical(text):
        return ObjectType.MATERIAL
    if looks_like_nutrient(text):
        return ObjectType.NUTRIENT
    if looks_like_energy_carrier(text):
        return ObjectType.ENERGY_CARRIER
    if looks_like_bio_process_input(text):
        return ObjectType.BIO_INPUT
    if looks_like_formulated_material(text):
        return ObjectType.FORMULATED_MATERIAL
    if flow_type_l == "energy":
        return ObjectType.UTILITY
    if flow_type_l == "material":
        return ObjectType.MATERIAL
    return ObjectType.OTHER


def infer_semantic_profile(
    record: Any,
    object_type: ObjectType,
    canonical_name: str,
) -> dict[str, Any]:
    flow_name = str(getattr(record, "flow_name", "") or "")
    semantic_class = object_type.value
    constraint_tags: list[str] = []

    if object_type in {ObjectType.ENERGY_CARRIER, ObjectType.UTILITY}:
        constraint_tags += ["market_preferred", "geography_sensitive"]
    if object_type == ObjectType.TRANSPORT_SERVICE:
        constraint_tags += ["service_unit_required", "market_preferred"]
    if object_type == ObjectType.BIO_INPUT:
        constraint_tags += ["proxy_allowed", "biological_entity"]

    profile = {
        "canonical_flow_name": canonical_name,
        "semantic_class": semantic_class,
        "typing_confidence": "rule_based",
        "constraint_tags": constraint_tags,
    }

    high_risk_category = high_risk_mapping_category(flow_name)
    if high_risk_category:
        profile["high_risk_mapping_category"] = high_risk_category

    # Generic active-ingredient anchor: parenthetical names in formulated materials
    # such as "herbicide (active ingredient)" are recorded, without hard-coding
    # a particular compound.
    if object_type == ObjectType.FORMULATED_MATERIAL and "(" in flow_name and ")" in flow_name:
        inner = flow_name.split("(", 1)[1].rsplit(")", 1)[0].strip()
        if inner:
            profile["active_ingredient_anchor"] = inner

    return profile

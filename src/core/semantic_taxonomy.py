from __future__ import annotations

"""Central semantic taxonomy and state classifier for LLM-LCA.

Single source for record identity classes:
- product / coproduct / structural
- biosphere elementary and land-use flows
- technosphere subclasses
- transport and infrastructure source compatibility

Downstream stages should call this module rather than re-implementing local
transport/biosphere/land/infrastructure/product rules.
"""

from dataclasses import dataclass
from typing import Any, Mapping

try:
    from src.core.unit_registry import unit_dimension
except Exception:  # pragma: no cover
    from unit_registry import unit_dimension


ROLE_TECHNOSPHERE = "technosphere_input"
ROLE_BIOSPHERE = "biosphere_emission"
ROLE_PRODUCT = "product_output"
ROLE_COPRODUCT = "coproduct_output"
ROLE_NORMALIZATION = "normalization_intermediate"
ROLE_FOREGROUND_CONNECTOR = "foreground_connector"
ROLE_INFORMATIONAL = "informational_record"
ROLE_UNKNOWN_REQUIRED = "unknown_required_input"

STATUS_BIOSPHERE = "biosphere"
STATUS_STRUCTURAL = "structural_excluded"
STATUS_TECHNOSPHERE = "technosphere_required"

PATH_BIOSPHERE = "biosphere_flow_mapping"
PATH_STRUCTURAL = "semantic_contract_excluded_non_external_exchange"
PATH_EXTERNAL = "lci_sg_external_exchange"

ROUTE_PRODUCT_OUTPUT = "product_output"
ROUTE_COPRODUCT_OUTPUT = "coproduct_or_byproduct_output"
ROUTE_EXTERNAL_TECHNOSPHERE = "external_technosphere_input"
ROUTE_BIOSPHERE = "biosphere_emission"
ROUTE_INTERNAL_CONNECTOR = "foreground_internal_connector"
ROUTE_SOURCE_CREDIT = "source_credit_or_avoided_burden"
ROUTE_WASTE_RECOVERY_OUTPUT = "waste_or_recovery_output"
ROUTE_TRANSPORT_SERVICE = "transport_service"
ROUTE_WASTE_TREATMENT_SERVICE = "waste_treatment_service"
ROUTE_INFRASTRUCTURE = "infrastructure_or_capital_goods"
ROUTE_RESOURCE_CONSUMPTION_INDICATOR = "resource_consumption_indicator"
ROUTE_AMBIENT_AIR_INPUT = "ambient_air_input_no_upstream_supply"
ROUTE_UNKNOWN_REQUIRED = "unknown_required_review"


@dataclass(frozen=True)
class TaxonomyState:
    schema_version: str
    status_class: str
    record_role: str
    semantic_category: str
    mapping_eligible: bool
    requires_provider: bool
    requires_calculation: bool
    provider_allowed: bool
    biosphere_route: bool
    calculation_path: str
    role_reason: str
    risk_level: str | None = None
    requires_human_check: bool = False
    authoritative: bool = True
    route_class: str = ROUTE_UNKNOWN_REQUIRED
    fallback_status: str = "requires_review"


def lower(x: Any) -> str:
    return str(x or "").strip().lower()


def as_dict(x: Any) -> dict[str, Any]:
    return x if isinstance(x, dict) else {}


def nested(record: Mapping[str, Any], *paths: str) -> Any:
    for path in paths:
        cur: Any = record
        ok = True
        for part in path.split("."):
            if not isinstance(cur, Mapping) or part not in cur:
                ok = False
                break
            cur = cur[part]
        if ok and cur not in (None, "", [], {}):
            return cur
    return None


def infer_route_class(
    *,
    status: str,
    role: str,
    semantic_category: str,
    mapping_eligible: bool,
    requires_provider: bool,
    biosphere_route: bool,
) -> str:
    if biosphere_route or status == STATUS_BIOSPHERE or role == ROLE_BIOSPHERE:
        return ROUTE_BIOSPHERE
    if role == ROLE_PRODUCT:
        return ROUTE_PRODUCT_OUTPUT
    if role == ROLE_COPRODUCT:
        return ROUTE_COPRODUCT_OUTPUT
    if role == ROLE_FOREGROUND_CONNECTOR:
        return ROUTE_INTERNAL_CONNECTOR
    if semantic_category == "source_alignment_credit_or_avoided_product":
        return ROUTE_SOURCE_CREDIT
    if semantic_category == "recovered_waste_or_recycling_output":
        return ROUTE_WASTE_RECOVERY_OUTPUT
    if semantic_category in {"freight_transport", "freight_transport_service"}:
        return ROUTE_TRANSPORT_SERVICE
    if semantic_category == "waste_treatment_or_disposal" and requires_provider:
        return ROUTE_WASTE_TREATMENT_SERVICE
    if semantic_category == "infrastructure_or_capital_equipment":
        return ROUTE_INFRASTRUCTURE
    if status == STATUS_TECHNOSPHERE and requires_provider and mapping_eligible:
        if semantic_category == "generic_technosphere_input":
            return ROUTE_UNKNOWN_REQUIRED
        return ROUTE_EXTERNAL_TECHNOSPHERE
    return ROUTE_UNKNOWN_REQUIRED


def infer_fallback_status(route_class: str, semantic_category: str, *, requires_provider: bool, requires_human_check: bool) -> str:
    if route_class in {
        ROUTE_PRODUCT_OUTPUT,
        ROUTE_COPRODUCT_OUTPUT,
        ROUTE_INTERNAL_CONNECTOR,
        ROUTE_SOURCE_CREDIT,
        ROUTE_WASTE_RECOVERY_OUTPUT,
        ROUTE_RESOURCE_CONSUMPTION_INDICATOR,
    }:
        return "excluded_or_special_route_audited"
    if route_class == ROUTE_BIOSPHERE:
        return "biosphere_mapping_required"
    if route_class == ROUTE_UNKNOWN_REQUIRED or semantic_category == "generic_technosphere_input":
        return "requires_provider_family_or_llm_review"
    if requires_human_check:
        return "requires_human_or_llm_review"
    if requires_provider:
        return "ready_for_provider_family_mapping"
    return "no_provider_required"


def metadata(record: Mapping[str, Any]) -> dict[str, Any]:
    return as_dict(record.get("metadata"))


def semantic_contract(record: Mapping[str, Any]) -> dict[str, Any]:
    md = metadata(record)
    return as_dict(record.get("semantic_contract") or md.get("semantic_contract"))


def raw_row(record: Mapping[str, Any]) -> dict[str, Any]:
    md = metadata(record)
    return as_dict(md.get("raw_row"))


def flow_name(record: Mapping[str, Any]) -> str:
    raw = as_dict(record.get("raw"))
    sem = as_dict(record.get("semantic"))
    return str(
        nested(record, "flow_name", "raw_flow_name", "canonical_flow_name", "name", "context_pack.flow_name", "input_record.flow_name")
        or sem.get("flow_name_canonical")
        or raw.get("flow_name")
        or ""
    )


def flow_type(record: Mapping[str, Any]) -> str:
    raw = as_dict(record.get("raw"))
    sem = as_dict(record.get("semantic"))
    rr = raw_row(record)
    return lower(
        nested(record, "flow_type", "context_pack.flow_type", "input_record.flow_type", "original_record.flow_type")
        or raw.get("flow_type")
        or sem.get("flow_family")
        or rr.get("flow_type")
    )


def category(record: Mapping[str, Any]) -> str:
    raw = as_dict(record.get("raw"))
    sem = as_dict(record.get("semantic"))
    rr = raw_row(record)
    return lower(
        nested(record, "category", "context_pack.category", "input_record.category", "original_record.category")
        or raw.get("category")
        or sem.get("category")
        or rr.get("category")
    )


def direction(record: Mapping[str, Any]) -> str:
    raw = as_dict(record.get("raw"))
    sem = as_dict(record.get("semantic"))
    rr = raw_row(record)
    return lower(
        nested(record, "direction", "context_pack.direction", "input_record.direction", "original_record.direction")
        or sem.get("direction")
        or raw.get("direction")
        or rr.get("direction")
    )


def object_type(record: Mapping[str, Any]) -> str:
    return lower(nested(record, "object_type", "context_pack.object_type", "input_record.object_type", "original_record.object_type"))


def unit(record: Mapping[str, Any]) -> str:
    raw = as_dict(record.get("raw"))
    q = as_dict(record.get("quantity"))
    norm = as_dict(q.get("normalized"))
    rr = raw_row(record)
    return lower(
        nested(record, "unit", "source_unit", "input_unit", "context_pack.unit", "input_record.unit", "original_record.unit")
        or norm.get("unit")
        or raw.get("unit")
        or raw.get("units")
        or rr.get("unit")
        or rr.get("units")
    )


def review_state(record: Mapping[str, Any]) -> str:
    return lower(record.get("review_state"))


def decision(record: Mapping[str, Any]) -> str:
    return lower(record.get("decision") or record.get("resolution_decision"))


def calculation_route(record: Mapping[str, Any]) -> str:
    md = metadata(record)
    pol = as_dict(record.get("calculation_policy") or md.get("calculation_policy"))
    return lower(pol.get("calculation_route") or nested(record, "metadata.lci_sg.mapping_route"))


def mapping_quality(record: Mapping[str, Any]) -> str:
    md = metadata(record)
    pol = as_dict(record.get("calculation_policy") or md.get("calculation_policy"))
    return lower(record.get("mapping_quality") or pol.get("mapping_quality"))


def semantic_category_hint(record: Mapping[str, Any]) -> str:
    c = semantic_contract(record)
    return lower(
        record.get("semantic_class")
        or record.get("semantic_category")
        or c.get("semantic_class")
        or nested(record, "semantic_record_contract.semantic_category")
    )


def source_component_recipe_semantic_category(record: Mapping[str, Any]) -> str:
    md = metadata(record)
    c = semantic_contract(record)
    generated = md.get("source_alignment_component_recipe_generated")
    rid = lower(record.get("record_id") or record.get("row_id") or record.get("id"))
    is_component = (
        isinstance(generated, dict)
        or object_type(record) == "source_alignment_component_recipe_exchange"
        or rid.startswith("source_component_")
    )
    if not is_component:
        return ""
    cls = lower(c.get("semantic_class") or record.get("semantic_class"))
    if cls in {"", "unknown", "none", "generic_technosphere_input", "source_alignment_component_recipe_input"}:
        return ""
    return cls


def _state(
    status: str,
    role: str,
    semantic_category: str,
    *,
    mapping_eligible: bool,
    requires_provider: bool,
    requires_calculation: bool,
    provider_allowed: bool,
    biosphere_route: bool,
    calculation_path: str,
    reason: str,
    risk_level: str | None = None,
    requires_human_check: bool = False,
    authoritative: bool = True,
    route_class: str | None = None,
    fallback_status: str | None = None,
) -> TaxonomyState:
    resolved_route = route_class or infer_route_class(
        status=status,
        role=role,
        semantic_category=semantic_category,
        mapping_eligible=mapping_eligible,
        requires_provider=requires_provider,
        biosphere_route=biosphere_route,
    )
    return TaxonomyState(
        schema_version="semantic_taxonomy_v1",
        status_class=status,
        record_role=role,
        semantic_category=semantic_category,
        mapping_eligible=mapping_eligible,
        requires_provider=requires_provider,
        requires_calculation=requires_calculation,
        provider_allowed=provider_allowed,
        biosphere_route=biosphere_route,
        calculation_path=calculation_path,
        role_reason=reason,
        risk_level=risk_level,
        requires_human_check=requires_human_check,
        authoritative=authoritative,
        route_class=resolved_route,
        fallback_status=fallback_status or infer_fallback_status(
            resolved_route,
            semantic_category,
            requires_provider=requires_provider,
            requires_human_check=requires_human_check,
        ),
    )


def is_land_use_or_transformation(record: Mapping[str, Any]) -> bool:
    name = lower(flow_name(record))
    ft = flow_type(record)
    cat = category(record)
    dim = unit_dimension(unit(record))
    return bool(
        dim == "area"
        and (
            ft in {"land_use", "land transformation", "land_transformation", "land occupation", "land_occupation"}
            or cat in {"land_use", "land use", "land_transformation", "land transformation", "land_occupation", "land occupation"}
            or name.startswith("transformation, to ")
            or name.startswith("transformation, from ")
            or name.startswith("occupation, ")
        )
    )


def is_resource_consumption_indicator(record: Mapping[str, Any]) -> bool:
    """Return True for inventory indicator rows that are not provider demands.

    Rows such as "Water consumption" report a resource-use result from the
    source study. They are not process water purchases and must not be mapped to
    technosphere datasets such as sewage sludge or tap-water markets in an IPCC
    GWP run.
    """
    name = lower(flow_name(record))
    ft = flow_type(record)
    cat = category(record)
    dr = direction(record)

    if dr == "output":
        return False

    if ft in {
        "resource_consumption",
        "resource_use",
        "resource use",
        "water_consumption",
        "water_use",
        "water use",
        "consumptive_water_use",
    }:
        return True

    if cat in {
        "resource_consumption",
        "resource use",
        "water_consumption",
        "water consumption",
        "water_use",
        "water use",
        "consumptive_water_use",
        "consumptive water use",
        "freshwater_consumption",
        "freshwater consumption",
    }:
        return True

    return bool(
        ("water consumption" in name or "consumptive water use" in name)
        and ft not in {"material", "technosphere_input", "input"}
    )


def is_unburdened_ambient_air_input(record: Mapping[str, Any]) -> bool:
    """Return True for atmospheric air inputs that are not purchased utilities.

    Combustion air is physically part of the inventory, but it must not be
    mapped to a fuel or industrial-gas provider. Explicitly supplied gases such
    as compressed air remain technosphere inputs.
    """
    name = lower(flow_name(record))
    cat = category(record)
    dr = direction(record)

    if dr in {"output", "emission", "output_to_environment"}:
        return False
    if "air" not in name and cat != "air_natural_input":
        return False
    if any(
        token in name or token in cat
        for token in (
            "compressed air",
            "liquid air",
            "industrial air",
            "instrument air",
            "medical air",
            "purified air",
            "air separation",
            "oxygen-enriched air",
            "oxygen enriched air",
            "air freight",
            "air transport",
            "aircraft",
            "emission",
            "exhaust",
            "flue gas",
        )
    ):
        return False
    return bool(
        name == "air"
        or (
            name.startswith("air ")
            and any(token in name for token in (" burning", " combustion", " burner", " furnace", " boiler"))
        )
        or cat == "air_natural_input"
        or any(
            token in name
            for token in (
                "ambient air",
                "atmospheric air",
                "combustion air",
                "air for combustion",
                "air used for combustion",
                "air used for burning",
                "burning air",
                "intake air",
            )
        )
    )


def resource_consumption_category(record: Mapping[str, Any]) -> str:
    name = lower(flow_name(record))
    ft = flow_type(record)
    cat = category(record)
    if "water" in name or "water" in ft or "water" in cat:
        return "water_consumption_indicator"
    return "resource_consumption_indicator"


def land_biosphere_category(record: Mapping[str, Any]) -> str:
    name = lower(flow_name(record))
    ft = flow_type(record)
    cat = category(record)
    if name.startswith("occupation") or "occupation" in ft or "occupation" in cat:
        return "biosphere_land_occupation"
    return "biosphere_land_transformation"


def is_solid_waste_residue_indicator(record: Mapping[str, Any]) -> bool:
    """Return True for reported solid residue totals, not elementary flows.

    Source inventories sometimes list "sewage sludge", "production waste", or
    "overburden" beside emissions. These are residue/output indicators unless
    the row explicitly asks for a treatment service. They should not be forced
    into arbitrary biosphere elementary flows.
    """
    ft = flow_type(record)
    cat = category(record)
    name = lower(flow_name(record))
    if "solid_waste" not in cat and "solid waste" not in cat:
        return False
    if is_waste_treatment_service_record(record):
        return False
    return "waste" in ft or "waste" in cat or any(t in name for t in ("sludge", "waste", "overburden", "residue"))


def is_waste_treatment_service_record(record: Mapping[str, Any]) -> bool:
    """Return True when a row is a waste treatment/disposal service demand.

    A waste output such as "red mud" or "recovered waste paper" is structural
    inventory information.  A row named "solid wastes to landfill" is instead a
    technosphere service that should be mapped to a treatment provider.
    """
    text = " ".join(
        lower(x)
        for x in (
            flow_name(record),
            flow_type(record),
            category(record),
            object_type(record),
            direction(record),
            nested(record, "semantic_class"),
            nested(record, "semantic_category"),
            nested(record, "metadata.semantic_class"),
            nested(record, "metadata.semantic_category"),
        )
        if x is not None
    )
    if any(token in text for token in ("landfill gas", "landfill methane")):
        return False
    if any(token in text for token in ("energy credit", "avoided product", "substitution credit", "credit from waste-to-energy")):
        return False
    if any(
        token in text
        for token in (
            "to landfill",
            "landfill",
            "sanitary landfill",
            "inert material landfill",
            "to incineration",
            "incineration",
            "waste incineration",
            "waste-to-energy",
            "waste to energy",
            "waste to-energy",
            "wte",
            "final disposal",
            "waste treatment",
            "waste disposal",
            "solid waste treatment",
            "municipal solid waste treatment",
        )
    ):
        return True
    return False


def is_biosphere_record(record: Mapping[str, Any]) -> bool:
    c = semantic_contract(record)
    if c.get("biosphere_route") is True or lower(c.get("record_role")) == ROLE_BIOSPHERE:
        if is_solid_waste_residue_indicator(record):
            return False
        return True
    if is_solid_waste_residue_indicator(record):
        return False
    if bool(nested(record, "semantic.is_biosphere_emission")):
        return True
    if is_land_use_or_transformation(record):
        return True

    ft = flow_type(record)
    cat = category(record)
    ot = object_type(record)
    dr = direction(record)
    sc = semantic_category_hint(record)
    name = lower(flow_name(record))

    if sc in {
        "biosphere_emission",
        "biosphere",
        "direct_emission",
        "elementary_flow",
        "environmental_emission",
        "biosphere_resource_input",
        "resource_water_consumption",
        "biosphere_land_transformation",
        "biosphere_land_occupation",
    }:
        return True
    if dr != "output" and ("water" in name or "water" in cat) and (
        ft in {"resource_flow", "resource flow", "resource", "natural_resource_input", "natural resource input"}
        or cat in {"resource_water", "water_resource", "natural_resource_input", "water_natural_input"}
        or cat.startswith("resource_")
    ):
        return True
    if ft in {"elementary_flow", "emission", "biosphere", "direct_emission", "environmental_emission"}:
        return True
    if "emission_to_" in ft or ft.endswith("_emission") or "emission" in cat or "waterborne" in cat or "release" in cat:
        return True
    if cat in {"air_natural_input", "natural_resource_input"} or (cat.endswith("_natural_input") and "water" not in cat):
        return True
    if ot in {"elementary_flow", "emission", "biosphere", "direct_emission", "environmental_emission"}:
        return True
    if dr in {"emission", "output_to_environment", "air", "water", "soil"}:
        return True

    return False


def is_product_or_coproduct(record: Mapping[str, Any]) -> TaxonomyState | None:
    sem = as_dict(record.get("semantic"))
    dr = direction(record)
    ft = flow_type(record)
    ot = object_type(record)
    name = lower(flow_name(record))
    if is_waste_treatment_service_record(record):
        return None

    if bool(sem.get("is_target_product")) or ft in {"product", "reference_product", "main_product"} or ot in {"product", "reference_product"}:
        return _state(
            STATUS_STRUCTURAL,
            ROLE_PRODUCT,
            "target_product_output",
            mapping_eligible=False,
            requires_provider=False,
            requires_calculation=False,
            provider_allowed=False,
            biosphere_route=False,
            calculation_path="lci_sg_target_product_excluded",
            reason="semantic_taxonomy:product_output",
        )

    if bool(sem.get("is_co_product")) or ft in {"co_product", "coproduct", "co-product"} or ot in {"co_product", "coproduct", "co-product"} or "co-product" in name or "coproduct" in name:
        return _state(
            STATUS_STRUCTURAL,
            ROLE_COPRODUCT,
            "co_product_output",
            mapping_eligible=False,
            requires_provider=False,
            requires_calculation=False,
            provider_allowed=False,
            biosphere_route=False,
            calculation_path="lci_sg_coproduct_output_excluded",
            reason="semantic_taxonomy:coproduct_output",
        )

    if dr == "output" and not is_biosphere_record(record):
        return _state(
            STATUS_STRUCTURAL,
            ROLE_PRODUCT,
            "product_output",
            mapping_eligible=False,
            requires_provider=False,
            requires_calculation=False,
            provider_allowed=False,
            biosphere_route=False,
            calculation_path="lci_sg_output_excluded",
            reason="semantic_taxonomy:foreground_output_not_external_input",
        )

    return None


def is_internal_or_structural(record: Mapping[str, Any]) -> TaxonomyState | None:
    c = semantic_contract(record)
    route = calculation_route(record)
    rv = review_state(record)
    dec = decision(record)
    ot = object_type(record)
    ft = flow_type(record)
    cat = category(record)
    name = lower(flow_name(record))
    notes = lower(nested(record, "notes", "raw.notes", "metadata.raw_row.notes", "input_record.notes", "original_record.notes"))

    if is_resource_consumption_indicator(record):
        return _state(
            STATUS_STRUCTURAL,
            ROLE_INFORMATIONAL,
            resource_consumption_category(record),
            mapping_eligible=False,
            requires_provider=False,
            requires_calculation=False,
            provider_allowed=False,
            biosphere_route=False,
            calculation_path=PATH_STRUCTURAL,
            reason="semantic_taxonomy:resource_consumption_indicator_not_technosphere_provider_for_gwp",
            risk_level="none",
            route_class=ROUTE_RESOURCE_CONSUMPTION_INDICATOR,
        )

    if is_unburdened_ambient_air_input(record):
        return _state(
            STATUS_STRUCTURAL,
            ROLE_INFORMATIONAL,
            "ambient_air_input",
            mapping_eligible=False,
            requires_provider=False,
            requires_calculation=False,
            provider_allowed=False,
            biosphere_route=False,
            calculation_path=PATH_STRUCTURAL,
            reason="semantic_taxonomy:ambient_air_input_has_no_upstream_supply_burden",
            risk_level="none",
            route_class=ROUTE_AMBIENT_AIR_INPUT,
        )

    if c and c.get("biosphere_route") is not True and c.get("mapping_eligible") is False and c.get("requires_calculation") is False:
        return _state(
            STATUS_STRUCTURAL,
            ROLE_INFORMATIONAL,
            lower(c.get("semantic_class")) or "informational_record",
            mapping_eligible=False,
            requires_provider=False,
            requires_calculation=False,
            provider_allowed=False,
            biosphere_route=False,
            calculation_path=str(c.get("calculation_route") or PATH_STRUCTURAL),
            reason="semantic_taxonomy:semantic_contract_excluded",
        )

    structural_tokens = (
        "lci_sg_internal_subsystem_connector_excluded",
        "lci_sg_foreground_connector_excluded",
        "lci_sg_supply_mode_internal_excluded",
        "lci_sg_ambient_air_input_excluded",
        "lci_sg_mapping_not_required",
        "semantic_contract_excluded",
        "not_external_exchange",
        "foreground_connector",
        "normalization_relation",
        "structural_non_input",
    )

    if any(t in route for t in structural_tokens) or any(t in rv for t in structural_tokens) or any(t in mapping_quality(record) for t in structural_tokens):
        cat = "foreground_connector_or_normalization_relation" if ("connector" in route or "connector" in rv) else "informational_record"
        return _state(
            STATUS_STRUCTURAL,
            ROLE_INFORMATIONAL,
            cat,
            mapping_eligible=False,
            requires_provider=False,
            requires_calculation=False,
            provider_allowed=False,
            biosphere_route=False,
            calculation_path=route or PATH_STRUCTURAL,
            reason="semantic_taxonomy:structural_or_internal_exclusion",
        )

    if ot in {"normalization", "context", "indicator", "informational"}:
        return _state(
            STATUS_STRUCTURAL,
            ROLE_INFORMATIONAL,
            "informational_record",
            mapping_eligible=False,
            requires_provider=False,
            requires_calculation=False,
            provider_allowed=False,
            biosphere_route=False,
            calculation_path=PATH_STRUCTURAL,
            reason="semantic_taxonomy:object_type_structural",
        )

    if ft in {
        "internal_intermediate_input",
        "internal_intermediate_output",
        "internal_utility",
        "foreground_connector",
        "normalization_intermediate",
    }:
        return _state(
            STATUS_STRUCTURAL,
            ROLE_FOREGROUND_CONNECTOR,
            "foreground_connector_or_normalization_relation",
            mapping_eligible=False,
            requires_provider=False,
            requires_calculation=False,
            provider_allowed=False,
            biosphere_route=False,
            calculation_path=PATH_STRUCTURAL,
            reason="semantic_taxonomy:internal_intermediate_not_external_exchange",
        )

    if (
        ("expanded below" in notes and ("do not also map" in notes or "external input" in notes))
        or ("recycled in the process" in notes and "source" in notes and "system-expansion" in notes)
    ):
        return _state(
            STATUS_STRUCTURAL,
            ROLE_FOREGROUND_CONNECTOR,
            "foreground_connector_or_normalization_relation",
            mapping_eligible=False,
            requires_provider=False,
            requires_calculation=False,
            provider_allowed=False,
            biosphere_route=False,
            calculation_path=PATH_STRUCTURAL,
            reason="semantic_taxonomy:internal_or_recycled_process_flow_not_external_exchange",
        )

    if (
        ft in {"energy_credit", "avoided_product", "credit"}
        or cat in {"energy_credit", "avoided_product"}
        or "energy credit" in ft
        or "avoided product" in ft
    ):
        return _state(
            STATUS_STRUCTURAL,
            ROLE_INFORMATIONAL,
            "source_alignment_credit_or_avoided_product",
            mapping_eligible=False,
            requires_provider=False,
            requires_calculation=False,
            provider_allowed=False,
            biosphere_route=False,
            calculation_path=PATH_STRUCTURAL,
            reason="semantic_taxonomy:credit_requires_source_alignment_credit_engine",
            risk_level="medium",
            requires_human_check=True,
        )

    if is_waste_treatment_service_record(record):
        return _state(
            STATUS_TECHNOSPHERE,
            ROLE_TECHNOSPHERE,
            "waste_treatment_or_disposal",
            mapping_eligible=True,
            requires_provider=True,
            requires_calculation=True,
            provider_allowed=True,
            biosphere_route=False,
            calculation_path=PATH_EXTERNAL,
            reason="semantic_taxonomy:waste_treatment_service_requires_provider",
            risk_level="medium",
            requires_human_check=True,
        )

    if is_solid_waste_residue_indicator(record):
        return _state(
            STATUS_STRUCTURAL,
            ROLE_INFORMATIONAL,
            "solid_waste_inventory_indicator",
            mapping_eligible=False,
            requires_provider=False,
            requires_calculation=False,
            provider_allowed=False,
            biosphere_route=False,
            calculation_path=PATH_STRUCTURAL,
            reason="semantic_taxonomy:solid_waste_residue_indicator_not_elementary_biosphere_flow",
            risk_level="medium",
            requires_human_check=True,
        )

    if ft in {"waste_output", "recovered_waste_output"} or (
        ("waste" in cat or "waste" in ft or "waste" in name)
        and any(t in name or t in cat or t in ft or t in notes for t in ("recovery", "recovered", "recycling", "recycled"))
    ) or (
        "waste_or_emission" in ft and "solid_waste" in cat
    ):
        return _state(
            STATUS_STRUCTURAL,
            ROLE_INFORMATIONAL,
            "recovered_waste_or_recycling_output",
            mapping_eligible=False,
            requires_provider=False,
            requires_calculation=False,
            provider_allowed=False,
            biosphere_route=False,
            calculation_path=PATH_STRUCTURAL,
            reason="semantic_taxonomy:recovered_waste_output_not_external_input",
            risk_level="medium",
            requires_human_check=True,
        )

    if dec == "exclude":
        return _state(
            STATUS_STRUCTURAL,
            ROLE_INFORMATIONAL,
            semantic_category_hint(record) or "informational_record",
            mapping_eligible=False,
            requires_provider=False,
            requires_calculation=False,
            provider_allowed=False,
            biosphere_route=False,
            calculation_path=PATH_STRUCTURAL,
            reason="semantic_taxonomy:exclude_non_required",
        )

    return None


def technosphere_category(record: Mapping[str, Any]) -> str:
    hint = semantic_category_hint(record)
    source_component_hint = source_component_recipe_semantic_category(record)
    if source_component_hint:
        return source_component_hint

    name = lower(flow_name(record))
    ft = flow_type(record)
    cat = category(record)
    dim = unit_dimension(unit(record))
    ot = object_type(record)

    if is_resource_consumption_indicator(record):
        return resource_consumption_category(record)

    if ot == "transport_service" or dim == "transport_service" or ("transport" in name and any(t in name for t in ("freight", "lorry", "truck", "barge", "rail"))):
        return "freight_transport_service"

    if dim == "count_or_unknown" and any(t in name or t in cat for t in ("plant", "facility", "equipment", "infrastructure", "installation", "construction")):
        return "infrastructure_or_capital_equipment"

    if "infrastructure" in ft or "infrastructure" in cat or "descriptor" in ft:
        return "infrastructure_or_capital_equipment"

    if "electricity" in name or cat == "electricity":
        return "electricity"

    if "water" in name and dim in {"mass", "volume"}:
        if any(t in name or t in cat for t in ("cooling", "boiler", "steam production", "process", "natural origin")):
            return "process_water_or_cooling_water"
        return "water_supply"

    if any(t in name or t in cat for t in ("landfill", "incineration", "waste treatment", "solid_waste_treatment", "sanitary landfill")):
        return "waste_treatment_or_disposal"

    if any(t in name or t in cat for t in ("forest residue", "forest residues", "biomass feedstock", "wood residue", "wood residues", "used cooking oil", "uco")):
        return "biomass_residue_feedstock"

    if any(t in name or t in cat for t in ("diethanolamine", "ethanolamine", "alkanolamine")):
        return "solvent_or_organic_chemical"

    if any(t in name or t in cat for t in ("silica gel", "activated silica", "silica fume", "silica support", "silica adsorbent", "silicon dioxide", "sio2")):
        return "silica_or_silicate_chemical"

    if any(t in name or t in cat for t in ("methoxide", "methylate", "catalyst", "reagent", "antimony")):
        return "catalyst_or_process_reagent"

    if any(t in name for t in ("lubricant", "lubricants", "lubricating oil")):
        return "lubricant_or_auxiliary_material"

    if any(t in name for t in (
        "defoamer", "defoamers", "defoamant", "defoamants",
        "anti-foam", "anti foam", "antifoam", "antifoaming agent",
        "washing agent", "washing agents", "cleaning agent", "cleaning agents",
        "alkaline cleaner", "alkaline cleaners", "alkaline cleaning agent", "alkaline cleaning agents",
        "alkaline detergent", "alkaline detergents",
        "detergent", "detergents", "surfactant", "surfactants",
        "wetting agent", "wetting agents", "surface active agent", "surface-active agent",
        "refining agent", "process additive", "chemical additive",
        "citrus extract", "citrus oil", "citrus solvent", "citrus terpenes",
        "d-limonene", "limonene", "terpene solvent",
    )):
        return "generic_chemical_aggregate"

    if hint and hint not in {"unknown", "none", "generic_technosphere_input", "energy_carrier"}:
        return hint

    if any(t in name for t in (
        "heat", "steam", "natural gas", "diesel", "gasoline", "petrol", "fuel",
        "coal", "anthracite", "coke", "coke breeze", "coke oven gas", "charcoal",
        "petroleum coke", "residual oil", "fuel oil", "biogas", "biomethane",
    )):
        return "energy_carrier"

    if any(t in name or t in cat for t in ("sowing", "harvesting", "fertilising", "fertilizing", "field operation", "application of plant protection")):
        return "agricultural_operation"

    if any(t in name or t in cat for t in ("fertilizer production", "fertiliser production", "urea", "ammonium", "phosphate", "potassium chloride", "potassium sulphate", "potassium sulfate")):
        return "fertilizer_or_nutrient"

    if any(t in name or t in cat for t in ("pesticide", "herbicide", "plant protection", "glyphosate", "atrazine", "insecticide", "fungicide")):
        return "agrochemical_or_pesticide"

    if any(t in name for t in ("ethylene", "terephthalic acid", "isophthalic acid", "glycol", "cyclohexane", "dioxane", "biphenyl", "acetaldehyde")):
        return "commodity_chemical"

    if any(t in name for t in ("hydrogen", "nitrogen")):
        return "industrial_gas"

    if any(t in name for t in ("cobalt", "titanium", "platinum", "palladium", "iridium", "rhodium", "ruthenium", "silicon metal", "ferrosilicon")) or ("silicon" in name and "dioxide" not in name):
        return "metal_or_metal_catalyst"

    if any(t in cat for t in ("chemical", "reagent")):
        return "commodity_chemical"

    if "enzyme" in name or "amylase" in name:
        return "industrial_enzyme"

    return "generic_technosphere_input"


def classify_record(record: Mapping[str, Any]) -> TaxonomyState:
    product_state = is_product_or_coproduct(record)
    if product_state:
        return product_state

    if is_unburdened_ambient_air_input(record):
        return _state(
            STATUS_STRUCTURAL,
            ROLE_INFORMATIONAL,
            "ambient_air_input",
            mapping_eligible=False,
            requires_provider=False,
            requires_calculation=False,
            provider_allowed=False,
            biosphere_route=False,
            calculation_path=PATH_STRUCTURAL,
            reason="semantic_taxonomy:ambient_air_input_has_no_upstream_supply_burden",
            risk_level="none",
            route_class=ROUTE_AMBIENT_AIR_INPUT,
        )

    if is_biosphere_record(record):
        raw_cat = category(record)
        ft = flow_type(record)
        name = lower(flow_name(record))
        cat = (
            land_biosphere_category(record)
            if is_land_use_or_transformation(record)
            else (
                "biosphere_resource_input"
                if raw_cat.endswith("_natural_input")
                or raw_cat.startswith("resource_")
                or (("water" in name or "water" in raw_cat) and ft in {"resource_flow", "resource flow", "resource"})
                else "biosphere_emission"
            )
        )
        return _state(
            STATUS_BIOSPHERE,
            ROLE_BIOSPHERE,
            cat,
            mapping_eligible=True,
            requires_provider=False,
            requires_calculation=True,
            provider_allowed=False,
            biosphere_route=True,
            calculation_path="lci_sg_biosphere_exchange",
            reason=("semantic_taxonomy:land_use_or_transformation_biosphere" if cat.startswith("biosphere_land") else "semantic_taxonomy:elementary_or_biosphere_flow"),
            risk_level="low",
        )

    structural_state = is_internal_or_structural(record)
    if structural_state:
        return structural_state

    cat = technosphere_category(record)
    return _state(
        STATUS_TECHNOSPHERE,
        ROLE_TECHNOSPHERE,
        cat,
        mapping_eligible=True,
        requires_provider=True,
        requires_calculation=True,
        provider_allowed=True,
        biosphere_route=False,
        calculation_path=PATH_EXTERNAL,
        reason="semantic_taxonomy:required_technosphere_input",
        authoritative=False,
    )


def classify_lci_sg_record(record: Mapping[str, Any]) -> TaxonomyState:
    return classify_record(record)


def lci_sg_is_land_transformation_biosphere(record: Mapping[str, Any]) -> bool:
    st = classify_lci_sg_record(record)
    return st.status_class == STATUS_BIOSPHERE and st.semantic_category in {"biosphere_land_transformation", "biosphere_land_occupation"}


def lci_sg_route_role_class(record: Mapping[str, Any], route: str, include: bool) -> tuple[str, str]:
    st = classify_lci_sg_record(record)
    if st.status_class == STATUS_BIOSPHERE or route == "lci_sg_biosphere_exchange":
        return ROLE_BIOSPHERE, st.semantic_category if st.status_class == STATUS_BIOSPHERE else "biosphere_emission"
    if st.record_role in {ROLE_PRODUCT, ROLE_COPRODUCT, ROLE_FOREGROUND_CONNECTOR, ROLE_INFORMATIONAL} and not include:
        return st.record_role, st.semantic_category

    if route == "lci_sg_target_product_excluded":
        return ROLE_PRODUCT, "target_product_output"
    if route == "lci_sg_coproduct_output_excluded":
        return ROLE_COPRODUCT, "co_product_output"
    if route in {"lci_sg_internal_subsystem_connector_excluded", "lci_sg_foreground_connector_excluded"}:
        return ROLE_FOREGROUND_CONNECTOR, "foreground_connector_or_normalization_relation"
    if route in {"lci_sg_output_excluded", "lci_sg_mapping_not_required", "lci_sg_supply_mode_internal_excluded"} and not include:
        return ROLE_INFORMATIONAL, "informational_record"

    return ROLE_TECHNOSPHERE, technosphere_category(record)


def lci_sg_refined_semantic_class(record: Mapping[str, Any], flow_name_value: str, current_class: str) -> str:
    st = classify_lci_sg_record(record)
    if st.status_class in {STATUS_BIOSPHERE, STATUS_STRUCTURAL}:
        return st.semantic_category
    if st.semantic_category and st.semantic_category != "generic_technosphere_input":
        return st.semantic_category
    return current_class or "generic_technosphere_input"


def taxonomy_state_dict(state: TaxonomyState) -> dict[str, Any]:
    return {
        "schema_version": state.schema_version,
        "status_class": state.status_class,
        "record_role": state.record_role,
        "semantic_category": state.semantic_category,
        "mapping_eligible": state.mapping_eligible,
        "requires_provider": state.requires_provider,
        "requires_calculation": state.requires_calculation,
        "provider_allowed": state.provider_allowed,
        "biosphere_route": state.biosphere_route,
        "calculation_path": state.calculation_path,
        "role_reason": state.role_reason,
        "risk_level": state.risk_level,
        "requires_human_check": state.requires_human_check,
        "authoritative": state.authoritative,
        "route_class": state.route_class,
        "fallback_status": state.fallback_status,
    }

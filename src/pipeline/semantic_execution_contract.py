from __future__ import annotations

"""
Semantic execution contract hard gate for LLM-LCA pipeline.

Purpose
-------
This module turns LCI semantic roles into deterministic execution
contracts before provider mapping / BW2 execution. It prevents internal
foreground connectors, conversion/yield rows, co-product allocation rows,
and other non-external exchanges from being silently mapped to ecoinvent
activities simply because a provider can be found.

Design rule
-----------
First decide what a row *is allowed to do* in LCIA. Only then map it.

Allowed by default:
  - external_technosphere_input -> technosphere exchange
  - direct_biosphere_emission -> biosphere exchange

Excluded by default:
  - foreground_internal_connector
  - conversion_or_yield_relation
  - coproduct_allocation_relation
  - foreground_product_output
  - informational_record
  - internal_recycle_or_onsite_supply
  - scenario_driver_or_parameter

The module is intentionally conservative. Explicit YAML/source overrides can
allow background feedstock markets, but only when such an override is present
in metadata or record fields.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable
import csv
import json
import os
import re


EXTERNAL_TECHNOSPHERE = "external_technosphere_input"
BIOSPHERE_EMISSION = "direct_biosphere_emission"
FOREGROUND_OUTPUT = "foreground_product_output"
FOREGROUND_CONNECTOR = "foreground_internal_connector"
CONVERSION_RELATION = "conversion_or_yield_relation"
COPRODUCT_RELATION = "coproduct_allocation_relation"
INTERNAL_RECYCLE = "internal_recycle_or_onsite_supply"
SCENARIO_PARAMETER = "scenario_driver_or_parameter"
INFORMATIONAL = "informational_record"
UNKNOWN = "unknown_requires_review"


CONNECTOR_CATEGORIES = {
    "intermediate_biomass_feedstock",
    "foreground_connector",
    "foreground_connector_or_normalization_relation",
    "conversion_chain_diagnostic",
    "normalization_relation",
    "internal_intermediate",
    "intermediate_product",
    "internal_material_transfer",
}

CONNECTOR_SEMANTIC_CATEGORIES = {
    "foreground_connector_or_normalization_relation",
    "foreground_internal_connector",
    "conversion_chain_relation",
    "internal_intermediate",
    "internal_material_transfer",
}

CONNECTOR_NOTE_PATTERNS = [
    r"\bintermediate\s+feed\b",
    r"\bintermediate\s+flow\b",
    r"\binternal\s+(material\s+)?transfer\b",
    r"\bforeground\s+connector\b",
    r"\bconversion[-\s]?chain\s+diagnostic\b",
    r"\bretain\s+for\s+conversion[-\s]?chain\b",
    r"\byield\s+relation\b",
    r"\bnormalization\s+relation\b",
    r"\bscaling\s+relation\b",
    r"\bexpanded\s+below\b",
    r"\binputs?\s+(?:are\s+)?expanded\b",
    r"\bdo\s+not\s+(?:also\s+)?map\b",
    r"\bexternal\s+input\b",
]

COPRODUCT_PATTERNS = [
    r"\bcoproduct\b",
    r"\bco-product\b",
    r"\bbyproduct\b",
    r"\bby-product\b",
    r"\ballocation\b",
    r"\bcredit\b",
]

OUTPUT_CATEGORIES = {"reference_product", "product", "foreground_output"}
EMISSION_CATEGORIES = {"emission", "emission_air", "emission_water", "emission_soil", "elementary_flow"}
RESOURCE_CONSUMPTION_FLOW_TYPES = {
    "resource_consumption",
    "resource_use",
    "water_consumption",
    "water_use",
    "consumptive_water_use",
}
RESOURCE_CONSUMPTION_CATEGORIES = {
    "water_consumption",
    "water use",
    "consumptive_water_use",
    "freshwater_consumption",
    "resource_consumption",
}
SOLID_WASTE_RESIDUE_CATEGORIES = {
    "solid_waste",
    "solid waste",
}

# Typical explicit feedstock-cultivation rows. If these occur with an
# intermediate biomass feedstock row, foreground/background double-count risk
# is high. The contract itself still excludes the connector based on role; this
# list is used for audit explanation and source alignment.
FEEDSTOCK_FOREGROUND_KEYWORDS = [
    "fertilizer", "fertiliser", "nitrogen", "phosphorus", "potassium",
    "pesticide", "herbicide", "insecticide", "fungicide", "lime", "calcium carbonate",
    "diesel", "cultivation", "field", "n2o", "dinitrogen monoxide", "transport",
]


@dataclass
class ExecutionContract:
    record_id: str | None
    flow_name: str | None
    source_category: str | None
    semantic_category: str | None
    execution_role: str
    accounting_mode: str
    mapping_eligible: bool
    requires_provider: bool
    requires_biosphere_flow: bool
    can_enter_bw2: bool
    include_in_lcia: bool
    bw2_exchange_type: str | None
    bw2_action: str
    exclusion_reason: str | None
    override_allowed: bool
    override_source: str | None
    contract_conflict_flags: list[str]
    evidence: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_str(v: Any) -> str:
    if v is None:
        return ""
    return str(v)


def _lower(v: Any) -> str:
    return _safe_str(v).strip().lower()


def _parse_metadata(record: dict[str, Any]) -> dict[str, Any]:
    md = record.get("metadata")
    if isinstance(md, dict):
        return md
    if isinstance(md, str) and md.strip():
        try:
            obj = json.loads(md)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def _get(record: dict[str, Any], key: str, default: Any = None) -> Any:
    if key in record:
        return record.get(key, default)
    md = _parse_metadata(record)
    if key in md:
        return md.get(key, default)
    semantic_contract = md.get("semantic_contract") if isinstance(md, dict) else None
    if isinstance(semantic_contract, dict):
        if key in semantic_contract:
            return semantic_contract.get(key, default)
        if key == "semantic_category" and "semantic_class" in semantic_contract:
            return semantic_contract.get("semantic_class", default)
    raw = md.get("raw_row") if isinstance(md, dict) else None
    if isinstance(raw, dict) and key in raw:
        return raw.get(key, default)
    norm = md.get("normalization_audit") if isinstance(md, dict) else None
    if isinstance(norm, dict) and key in norm:
        return norm.get(key, default)
    supply = md.get("supply_mode_planning") if isinstance(md, dict) else None
    if isinstance(supply, dict) and key in supply:
        return supply.get(key, default)
    return default


def _text_blob(record: dict[str, Any]) -> str:
    md = _parse_metadata(record)
    parts = []
    for k in [
        "record_id", "flow_name", "flow_type", "direction", "category", "semantic_category",
        "summary_class", "record_role", "notes", "source", "stage", "process_name",
        "review_state", "calculation_path", "mapping_path", "status_reason",
    ]:
        parts.append(_safe_str(_get(record, k, "")))
    # Include raw metadata as text because older artifacts sometimes hide the
    # decisive role/source/category only inside JSON metadata.
    if md:
        try:
            parts.append(json.dumps(md, ensure_ascii=False))
        except Exception:
            parts.append(str(md))
    return "\n".join(parts).lower()


def _row_level_text_blob(record: dict[str, Any]) -> str:
    """Text for row-specific semantic signals only.

    Full metadata often contains case-level source notes such as "recycled
    fibre" or allocation guidance. Those are useful for audit, but they must
    not turn every ordinary input row into an internal recycling exchange.
    """
    md = _parse_metadata(record)
    raw = md.get("raw_row") if isinstance(md.get("raw_row"), dict) else {}
    semantic_contract = md.get("semantic_contract") if isinstance(md.get("semantic_contract"), dict) else {}

    parts = []
    for source in (record, raw, semantic_contract):
        if not isinstance(source, dict):
            continue
        for key in (
            "record_id",
            "flow_name",
            "name",
            "flow_type",
            "direction",
            "category",
            "semantic_category",
            "semantic_class",
            "record_role",
            "summary_class",
            "calculation_route",
            "exclusion_reason",
            "notes",
        ):
            parts.append(_safe_str(source.get(key, "")))
    return "\n".join(parts).lower()


def _boolish(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in {"1", "true", "yes", "y", "allow", "allowed"}:
        return True
    if s in {"0", "false", "no", "n", "deny", "denied"}:
        return False
    return None


def _explicit_background_override(record: dict[str, Any]) -> tuple[bool, str | None]:
    """Return whether YAML/source explicitly permits background feedstock mapping."""
    keys = [
        "allow_background_feedstock_market",
        "use_background_feedstock_market",
        "allow_provider_mapping",
        "include_in_lcia",
        "mapping_eligible",
    ]
    for key in keys:
        val = _get(record, key)
        b = _boolish(val)
        if b is not None:
            # For include_in_lcia/mapping_eligible, True is not necessarily a
            # feedstock-market override. Still preserve it as override source.
            if key in {"allow_background_feedstock_market", "use_background_feedstock_market", "allow_provider_mapping"}:
                return b, key
            if b is False:
                return False, key
    # Some metadata stores overrides in nested source_alignment_profile.
    md = _parse_metadata(record)
    for container_key in ["source_alignment_profile", "execution_contract", "contract_override", "case_overrides"]:
        obj = md.get(container_key)
        if isinstance(obj, dict):
            for key in keys:
                b = _boolish(obj.get(key))
                if b is not None:
                    return b, f"metadata.{container_key}.{key}"
    return False, None


def infer_execution_contract(record: dict[str, Any], *, all_records: Iterable[dict[str, Any]] | None = None) -> ExecutionContract:
    rid = _safe_str(_get(record, "record_id", record.get("record_id"))) or None
    name = _safe_str(_get(record, "flow_name", record.get("name") or record.get("flow_name"))) or None
    category = _lower(_get(record, "category"))
    semantic_category = _lower(_get(record, "semantic_category"))
    flow_type = _lower(_get(record, "flow_type"))
    direction = _lower(_get(record, "direction"))
    summary_class = _lower(_get(record, "summary_class"))
    record_role = _lower(_get(record, "record_role"))
    blob = _text_blob(record)
    row_blob = _row_level_text_blob(record)
    evidence: list[str] = []
    conflicts: list[str] = []

    override_allowed, override_source = _explicit_background_override(record)

    def contract(role: str, action: str, reason: str | None, *, accounting_mode: str = "default",
                 mapping_eligible: bool = False, requires_provider: bool = False,
                 requires_biosphere_flow: bool = False, can_enter_bw2: bool = False,
                 include_in_lcia: bool = False, bw2_exchange_type: str | None = None) -> ExecutionContract:
        return ExecutionContract(
            record_id=rid,
            flow_name=name,
            source_category=category or None,
            semantic_category=semantic_category or None,
            execution_role=role,
            accounting_mode=accounting_mode,
            mapping_eligible=mapping_eligible,
            requires_provider=requires_provider,
            requires_biosphere_flow=requires_biosphere_flow,
            can_enter_bw2=can_enter_bw2,
            include_in_lcia=include_in_lcia,
            bw2_exchange_type=bw2_exchange_type,
            bw2_action=action,
            exclusion_reason=reason,
            override_allowed=override_allowed,
            override_source=override_source,
            contract_conflict_flags=conflicts,
            evidence=evidence,
        )

    # Explicit false overrides always exclude.
    for key in ["include_in_lcia", "allow_provider_mapping", "mapping_eligible"]:
        b = _boolish(_get(record, key))
        if b is False:
            evidence.append(f"explicit_{key}=false")
            return contract(INFORMATIONAL, "exclude_explicit_contract", f"explicit {key}=false")

    # Product/output rows never become external inputs.
    if direction == "output" or flow_type in {"product", "reference_product"} or category in OUTPUT_CATEGORIES:
        evidence.append("direction_or_flow_type_is_output_product")
        return contract(FOREGROUND_OUTPUT, "exclude_foreground_output", "foreground product/reference output is not an external exchange")

    # Direct emissions go to biosphere only. They do not require a technosphere provider.
    if flow_type == "emission" or category in EMISSION_CATEGORIES or "emission_air" in blob or summary_class == "biosphere_emission" or record_role == "biosphere_emission":
        evidence.append("flow_is_direct_biosphere_emission")
        return contract(
            BIOSPHERE_EMISSION,
            "include_biosphere_exchange",
            None,
            accounting_mode="direct_emission",
            mapping_eligible=True,
            requires_provider=False,
            requires_biosphere_flow=True,
            can_enter_bw2=True,
            include_in_lcia=True,
            bw2_exchange_type="biosphere",
        )

    if flow_type in RESOURCE_CONSUMPTION_FLOW_TYPES or category in RESOURCE_CONSUMPTION_CATEGORIES:
        evidence.append("resource_consumption_indicator_detected")
        return contract(
            INFORMATIONAL,
            "exclude_resource_consumption_indicator",
            "resource-consumption indicator is not a technosphere provider demand for the current LCIA method",
            accounting_mode="inventory_indicator_not_gwp_exchange",
        )

    if flow_type == "waste_or_emission" and category in SOLID_WASTE_RESIDUE_CATEGORIES:
        evidence.append("solid_waste_residue_indicator_detected")
        return contract(
            INFORMATIONAL,
            "exclude_solid_waste_residue_indicator",
            "solid waste/residue inventory indicator is not an elementary biosphere flow or technosphere provider demand for the selected GWP calculation",
            accounting_mode="inventory_indicator_not_gwp_exchange",
        )

    # Hard connector exclusion. Explicit background feedstock override can permit mapping,
    # but only for the specific row; by default connector semantics win over provider match.
    category_is_connector = category in CONNECTOR_CATEGORIES
    semantic_is_connector = semantic_category in CONNECTOR_SEMANTIC_CATEGORIES
    note_is_connector = any(re.search(p, blob, flags=re.IGNORECASE) for p in CONNECTOR_NOTE_PATTERNS)
    source_says_connector = any(s in blob for s in ["intermediate_biomass_feedstock", "foreground_connector_or_normalization_relation"])

    if category_is_connector or semantic_is_connector or note_is_connector or source_says_connector:
        evidence.append("connector_signal_detected")
        if category_is_connector:
            evidence.append(f"category={category}")
        if semantic_is_connector:
            evidence.append(f"semantic_category={semantic_category}")
        if note_is_connector:
            evidence.append("notes_or_metadata_indicate_intermediate_or_conversion_relation")
        if override_allowed and override_source in {"allow_background_feedstock_market", "use_background_feedstock_market", "allow_provider_mapping"}:
            evidence.append(f"explicit_background_override={override_source}")
            return contract(
                EXTERNAL_TECHNOSPHERE,
                "include_technosphere_exchange_with_explicit_background_feedstock_override",
                None,
                accounting_mode="background_feedstock_mode_explicit_override",
                mapping_eligible=True,
                requires_provider=True,
                requires_biosphere_flow=False,
                can_enter_bw2=True,
                include_in_lcia=True,
                bw2_exchange_type="technosphere",
            )
        return contract(
            FOREGROUND_CONNECTOR,
            "exclude_foreground_connector",
            "foreground/internal connector or normalization relation; provider mapping is blocked by hard execution contract",
            accounting_mode="foreground_connector_mode",
        )

    semantic_contract_mapping_eligible = _boolish(_get(record, "mapping_eligible"))
    semantic_contract_requires_provider = _boolish(_get(record, "requires_provider"))
    semantic_contract_provider_allowed = _boolish(_get(record, "provider_allowed"))
    semantic_contract_biosphere_route = _boolish(_get(record, "biosphere_route"))
    if (
        record_role == "technosphere_input"
        and semantic_contract_mapping_eligible is True
        and semantic_contract_requires_provider is True
        and semantic_contract_provider_allowed is not False
        and semantic_contract_biosphere_route is not True
    ):
        evidence.append("semantic_contract_explicit_technosphere_input")
        return contract(
            EXTERNAL_TECHNOSPHERE,
            "include_technosphere_exchange",
            None,
            accounting_mode="external_market_supply",
            mapping_eligible=True,
            requires_provider=True,
            requires_biosphere_flow=False,
            can_enter_bw2=True,
            include_in_lcia=True,
            bw2_exchange_type="technosphere",
        )

    # Co-products/allocation rows are not external inputs by default.
    #
    # Important: do NOT scan the entire metadata/blob for generic words such as
    # "allocation" or "co-product", because normal process inputs in the same
    # unit process can carry source notes mentioning allocation. Only explicit
    # row-level role/name/category signals should trigger coproduct exclusion.
    name_l = _lower(name)
    explicit_coproduct_name = any(s in name_l for s in [
        "co-product", "coproduct", "by-product", "byproduct",
        "ddgs", "distillers dried grains", "distiller dried grains",
    ])
    explicit_coproduct_category = any(s in category for s in [
        "co-product", "coproduct", "by-product", "byproduct",
        "avoided_product", "allocation_relation", "coproduct_allocation",
    ])
    explicit_coproduct_role = any(s in record_role for s in [
        "co-product", "coproduct", "by-product", "byproduct",
        "allocation_relation", "avoided_product",
    ]) or any(s in summary_class for s in [
        "co-product", "coproduct", "by-product", "byproduct",
        "allocation_relation", "avoided_product",
    ])

    if explicit_coproduct_name or explicit_coproduct_category or explicit_coproduct_role:
        evidence.append("explicit_row_level_coproduct_or_allocation_signal_detected")
        return contract(
            COPRODUCT_RELATION,
            "exclude_coproduct_allocation_relation",
            "co-product/allocation relation is handled by allocation module, not as external input",
        )

    # Internal recycle/on-site supply rows.
    if any(s in row_blob for s in ["recycled", "recycle", "on-site", "onsite", "internally supplied", "internal supply"]):
        evidence.append("internal_recycle_or_onsite_supply_signal_detected")
        return contract(INTERNAL_RECYCLE, "exclude_internal_recycle_or_onsite_supply", "internal recycle/on-site supply is not an external market input by default")

    # Default technosphere input if it is an input and not excluded.
    if direction == "input" or flow_type == "input" or summary_class == "technosphere_input" or record_role == "technosphere_input":
        evidence.append("default_external_technosphere_input")
        return contract(
            EXTERNAL_TECHNOSPHERE,
            "include_technosphere_exchange",
            None,
            accounting_mode="external_market_supply",
            mapping_eligible=True,
            requires_provider=True,
            requires_biosphere_flow=False,
            can_enter_bw2=True,
            include_in_lcia=True,
            bw2_exchange_type="technosphere",
        )

    evidence.append("unknown_role_requires_review")
    return contract(UNKNOWN, "exclude_unknown_until_reviewed", "row role could not be determined safely")


def is_excluded_by_contract(record: dict[str, Any]) -> bool:
    return not infer_execution_contract(record).include_in_lcia


def is_mapping_eligible_by_contract(record: dict[str, Any]) -> bool:
    return infer_execution_contract(record).mapping_eligible


def contract_dict_for_record(record: dict[str, Any]) -> dict[str, Any]:
    return infer_execution_contract(record).to_dict()


def _flatten_contract_for_csv(c: ExecutionContract) -> dict[str, Any]:
    d = c.to_dict()
    d["contract_conflict_flags"] = ";".join(d.get("contract_conflict_flags") or [])
    d["evidence"] = ";".join(d.get("evidence") or [])
    return d


def load_csv_records(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_contract_report(records: list[dict[str, Any]], *, output_json: str | Path, output_csv: str | Path | None = None) -> dict[str, Any]:
    contracts = [infer_execution_contract(r, all_records=records).to_dict() for r in records]
    summary = {
        "records_total": len(records),
        "include_in_lcia_count": sum(1 for c in contracts if c.get("include_in_lcia")),
        "excluded_count": sum(1 for c in contracts if not c.get("include_in_lcia")),
        "mapping_eligible_count": sum(1 for c in contracts if c.get("mapping_eligible")),
        "foreground_connector_excluded_count": sum(1 for c in contracts if c.get("execution_role") == FOREGROUND_CONNECTOR),
        "biosphere_count": sum(1 for c in contracts if c.get("execution_role") == BIOSPHERE_EMISSION),
        "technosphere_count": sum(1 for c in contracts if c.get("execution_role") == EXTERNAL_TECHNOSPHERE),
    }
    out = {"summary": summary, "contracts": contracts}
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(output_json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    if output_csv:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(_flatten_contract_for_csv(ExecutionContract(**contracts[0]) if contracts else ExecutionContract(None, None, None, None, UNKNOWN, "default", False, False, False, False, False, None, "none", None, False, None, [], [])).keys()) if contracts else ["record_id", "flow_name"]
        # Use stable fieldnames explicitly.
        fieldnames = [
            "record_id", "flow_name", "source_category", "semantic_category", "execution_role", "accounting_mode",
            "mapping_eligible", "requires_provider", "requires_biosphere_flow", "can_enter_bw2", "include_in_lcia",
            "bw2_exchange_type", "bw2_action", "exclusion_reason", "override_allowed", "override_source",
            "contract_conflict_flags", "evidence",
        ]
        with Path(output_csv).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for c in contracts:
                row = dict(c)
                row["contract_conflict_flags"] = ";".join(row.get("contract_conflict_flags") or [])
                row["evidence"] = ";".join(row.get("evidence") or [])
                w.writerow({k: row.get(k) for k in fieldnames})
    return out


def merge_contract_into_record(record: dict[str, Any]) -> dict[str, Any]:
    c = infer_execution_contract(record).to_dict()
    out = dict(record)
    for k, v in c.items():
        out[f"execution_contract_{k}"] = json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
    # Normalize common fields so downstream CSV-based scripts can respect the contract.
    out["contract_execution_role"] = c["execution_role"]
    out["contract_include_in_lcia"] = c["include_in_lcia"]
    out["contract_mapping_eligible"] = c["mapping_eligible"]
    out["contract_bw2_action"] = c["bw2_action"]
    out["contract_exclusion_reason"] = c["exclusion_reason"]
    return out


def apply_contract_to_csv(input_csv: str | Path, output_csv: str | Path, *, output_json: str | Path | None = None) -> dict[str, Any]:
    rows = load_csv_records(input_csv)
    out_rows = [merge_contract_into_record(r) for r in rows]
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for r in out_rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    if not fieldnames:
        fieldnames = ["record_id", "flow_name"]
    with Path(output_csv).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    if output_json:
        return write_contract_report(rows, output_json=output_json)
    return {"summary": {"records_total": len(rows)}}


def detect_contract_violations(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    violations = []
    for r in records:
        c = infer_execution_contract(r)
        blob = _text_blob(r)
        final_accept = any(_lower(_get(r, k)) in {"accept", "direct_accept", "proxy_review_accept"} for k in ["final_status", "resolution_decision", "decision", "review_state"])
        included = _boolish(_get(r, "included_in_lcia"))
        provider = _get(r, "canonical_provider_name") or _get(r, "provider_name") or _get(r, "selected_provider_name") or _get(r, "mapped_activity_or_flow_name")
        if not c.include_in_lcia and (final_accept or included is True or provider):
            violations.append({
                "record_id": c.record_id,
                "flow_name": c.flow_name,
                "execution_role": c.execution_role,
                "bw2_action": c.bw2_action,
                "final_accept_or_provider_found": True,
                "provider": provider,
                "severity": "fatal" if c.execution_role in {FOREGROUND_CONNECTOR, FOREGROUND_OUTPUT, COPRODUCT_RELATION} else "warning",
                "reason": c.exclusion_reason,
                "evidence": ";".join(c.evidence),
            })
    return violations

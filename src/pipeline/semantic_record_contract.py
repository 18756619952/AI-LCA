from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

ROLE_TECHNOSPHERE = "technosphere_input"
ROLE_BIOSPHERE = "biosphere_emission"
ROLE_PRODUCT = "product_output"
ROLE_COPRODUCT = "coproduct_output"
ROLE_NORMALIZATION = "normalization_intermediate"
ROLE_FOREGROUND_CONNECTOR = "foreground_connector"
ROLE_INFORMATIONAL = "informational_record"
ROLE_UNKNOWN_REQUIRED = "unknown_required_input"

BIOSPHERE_CATEGORIES = {"biosphere_emission", "biosphere", "direct_emission", "elementary_flow", "environmental_emission"}
PRODUCT_CATEGORIES = {"target_product_output", "product_output", "reference_product", "main_product"}
COPRODUCT_CATEGORIES = {"coproduct_output", "co_product_output", "co-product_output", "byproduct_output", "by-product_output"}
NORMALIZATION_CATEGORIES = {"normalization_relation", "normalization_intermediate"}
FOREGROUND_CONNECTOR_CATEGORIES = {"foreground_connector", "internal_foreground_connector"}
STRUCTURAL_OR_INFORMATIONAL_CATEGORIES = {"informational_record", "structural_excluded", "lci_sg_excluded", "system_boundary_context"}
RESOURCE_CONSUMPTION_CATEGORIES = {"water_consumption_indicator", "resource_consumption_indicator"}


def lower(x: Any) -> str:
    return str(x or "").strip().lower()


def read_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def iter_dicts(obj: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from iter_dicts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from iter_dicts(v)


def get_first(d: Dict[str, Any], keys: List[str]) -> Any:
    for k in keys:
        if k in d and d[k] not in (None, "", [], {}):
            return d[k]
    return None


def get_nested(d: Dict[str, Any], *paths: str) -> Any:
    for path in paths:
        cur: Any = d
        ok = True
        for part in path.split("."):
            if not isinstance(cur, dict) or part not in cur:
                ok = False
                break
            cur = cur[part]
        if ok and cur not in (None, "", [], {}):
            return cur
    return None


def record_id_of(d: Dict[str, Any]) -> str:
    return str(get_nested(d, "record_id", "id", "source_record_id", "row_id", "context_pack.record_id", "input_record.record_id") or "")


def flow_name_of(d: Dict[str, Any]) -> str:
    return str(get_nested(d, "flow_name", "name", "flow", "original_name", "input_name", "context_pack.flow_name", "input_record.flow_name") or "")


def get_records_container(data: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str]:
    for key in ("requests", "records", "mapping_records", "items"):
        v = data.get(key)
        if isinstance(v, list):
            return v, key
    if isinstance(data.get("mapping"), dict):
        for key in ("requests", "records"):
            v = data["mapping"].get(key)
            if isinstance(v, list):
                return v, f"mapping.{key}"
    return [], ""


def set_records_container(data: Dict[str, Any], key: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not key:
        data["requests"] = records
    elif key.startswith("mapping."):
        _, sub = key.split(".", 1)
        data.setdefault("mapping", {})[sub] = records
    else:
        data[key] = records
    return data


def infer_case_id_from_mapping_path(mapping_path: str | Path) -> str:
    name = Path(mapping_path).name
    if name.startswith("mapping_"):
        stem = name[len("mapping_"):]
        for suffix in ["_gated.json", "_clean.json", "_provider_contract.json", "_selected.json", "_initial.json", "_governed.json"]:
            if stem.endswith(suffix):
                return stem[: -len(suffix)]
    return ""


def collect_record_evidence_by_id(obj: Any) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for d in iter_dicts(obj):
        rid = record_id_of(d)
        if not rid:
            continue
        has_signal = any(get_nested(d, key) not in (None, "", [], {}) for key in [
            "semantic_category", "semantic_class", "flow_class", "category", "record_role", "flow_role",
            "flow_type", "object_type", "direction", "review_state", "decision",
        ])
        if not has_signal:
            continue
        merged = dict(out.get(rid, {}))
        merged.update(d)
        out[rid] = merged
    return out


def select_record_role(evidence: Dict[str, Any]) -> Tuple[str, str]:
    explicit_role = lower(get_first(evidence, ["record_role", "flow_role", "role"]))
    if explicit_role in {ROLE_TECHNOSPHERE, ROLE_BIOSPHERE, ROLE_PRODUCT, ROLE_COPRODUCT, ROLE_NORMALIZATION, ROLE_FOREGROUND_CONNECTOR, ROLE_INFORMATIONAL, ROLE_UNKNOWN_REQUIRED}:
        return explicit_role, "role_from_explicit_upstream_record_role"

    semantic_category = lower(get_first(evidence, ["semantic_category", "semantic_class", "flow_class", "category"]))
    flow_type = lower(get_first(evidence, ["flow_type", "type"]))
    object_type = lower(get_first(evidence, ["object_type"]))
    direction = lower(get_first(evidence, ["direction"]))
    review_state = lower(get_first(evidence, ["review_state"]))
    decision = lower(get_first(evidence, ["decision"]))
    name = lower(flow_name_of(evidence))

    if semantic_category in BIOSPHERE_CATEGORIES:
        return ROLE_BIOSPHERE, "role_from_semantic_category_biosphere"
    if semantic_category in PRODUCT_CATEGORIES:
        return ROLE_PRODUCT, "role_from_semantic_category_product"
    if semantic_category in COPRODUCT_CATEGORIES:
        return ROLE_COPRODUCT, "role_from_semantic_category_coproduct"
    if semantic_category in NORMALIZATION_CATEGORIES:
        return ROLE_NORMALIZATION, "role_from_semantic_category_normalization"
    if semantic_category in FOREGROUND_CONNECTOR_CATEGORIES:
        return ROLE_FOREGROUND_CONNECTOR, "role_from_semantic_category_foreground_connector"
    if semantic_category in STRUCTURAL_OR_INFORMATIONAL_CATEGORIES:
        return ROLE_INFORMATIONAL, "role_from_semantic_category_structural_or_informational"
    if semantic_category in RESOURCE_CONSUMPTION_CATEGORIES:
        return ROLE_INFORMATIONAL, "role_from_semantic_category_resource_consumption_indicator"
    if "lci_sg_excluded" in review_state:
        if "coproduct" in review_state or "co-product" in review_state:
            return ROLE_COPRODUCT, "role_from_lci_sg_excluded_coproduct"
        if "output" in review_state or "product" in review_state:
            return ROLE_PRODUCT, "role_from_lci_sg_excluded_product"
        return ROLE_INFORMATIONAL, "role_from_lci_sg_excluded"
    if "normalization" in review_state:
        return ROLE_NORMALIZATION, "role_from_review_state_normalization"
    if "foreground_connector" in review_state:
        return ROLE_FOREGROUND_CONNECTOR, "role_from_review_state_foreground_connector"
    if direction == "output":
        if "co-product" in name or "coproduct" in name or "byproduct" in name or "by-product" in name:
            return ROLE_COPRODUCT, "role_from_direction_output_coproduct"
        return ROLE_PRODUCT, "role_from_direction_output_product"
    if flow_type in {
        "resource_consumption",
        "resource_use",
        "water_consumption",
        "water_use",
        "consumptive_water_use",
    }:
        return ROLE_INFORMATIONAL, "role_from_flow_type_resource_consumption_indicator"
    if flow_type in {"emission", "biosphere", "direct_emission", "elementary_flow"} or object_type in {"biosphere", "emission", "direct_emission", "elementary_flow"} or direction in {"emission", "output_to_environment", "air", "water", "soil"}:
        return ROLE_BIOSPHERE, "role_from_flow_type_or_direction_emission"
    if flow_type in {"product", "reference_product", "main_product"}:
        return ROLE_PRODUCT, "role_from_flow_type_product"
    if flow_type in {"co_product", "coproduct", "co-product"}:
        return ROLE_COPRODUCT, "role_from_flow_type_coproduct"
    if decision == "exclude":
        return ROLE_INFORMATIONAL, "role_from_excluded_non_required"
    return ROLE_TECHNOSPHERE, "default_required_technosphere_input"


def allowed_roles_for(role: str) -> List[str]:
    if role == ROLE_BIOSPHERE:
        return [ROLE_BIOSPHERE]
    if role in {ROLE_PRODUCT, ROLE_COPRODUCT, ROLE_NORMALIZATION, ROLE_FOREGROUND_CONNECTOR, ROLE_INFORMATIONAL}:
        return [role, ROLE_INFORMATIONAL]
    return [role]


def forbidden_roles_for(role: str) -> List[str]:
    if role in {ROLE_BIOSPHERE, ROLE_PRODUCT, ROLE_COPRODUCT, ROLE_NORMALIZATION, ROLE_FOREGROUND_CONNECTOR, ROLE_INFORMATIONAL}:
        return [ROLE_TECHNOSPHERE, ROLE_UNKNOWN_REQUIRED]
    return []


def semantic_category_of(evidence: Dict[str, Any]) -> str:
    return str(get_first(evidence, ["semantic_category", "semantic_class", "flow_class", "category"]) or "generic_technosphere_input")


def build_contract_records(*, case_id: str, mapping_records: List[Dict[str, Any]], semantic_policy: Any = None, semantic_plan: Any = None, interpreted_rows: List[Dict[str, Any]] | None = None, normalized_rows: List[Dict[str, Any]] | None = None) -> List[Dict[str, Any]]:
    policy_by_id = collect_record_evidence_by_id(semantic_policy)
    plan_by_id = collect_record_evidence_by_id(semantic_plan)
    interpreted_by_id = {record_id_of(r): r for r in (interpreted_rows or []) if record_id_of(r)}
    normalized_by_id = {record_id_of(r): r for r in (normalized_rows or []) if record_id_of(r)}
    records: List[Dict[str, Any]] = []
    for rec in mapping_records:
        rid = record_id_of(rec)
        if not rid:
            continue
        evidence: Dict[str, Any] = {}
        evidence.update(interpreted_by_id.get(rid, {}))
        evidence.update(normalized_by_id.get(rid, {}))
        evidence.update(plan_by_id.get(rid, {}))
        evidence.update(policy_by_id.get(rid, {}))
        evidence.update(rec)
        role, role_reason = select_record_role(evidence)
        semantic_category = semantic_category_of(evidence)
        requires_provider = role in {ROLE_TECHNOSPHERE, ROLE_UNKNOWN_REQUIRED}
        requires_calculation = role in {ROLE_TECHNOSPHERE, ROLE_UNKNOWN_REQUIRED, ROLE_BIOSPHERE}
        if role == ROLE_BIOSPHERE:
            calculation_path_policy = "biosphere_flow_mapping"
        elif role in {ROLE_PRODUCT, ROLE_COPRODUCT, ROLE_NORMALIZATION, ROLE_FOREGROUND_CONNECTOR, ROLE_INFORMATIONAL}:
            calculation_path_policy = "structural_excluded"
        else:
            calculation_path_policy = "provider_mapping_required"
        records.append({
            "case_id": case_id,
            "record_id": rid,
            "flow_name": flow_name_of(evidence) or flow_name_of(rec),
            "amount": get_first(evidence, ["amount", "quantity", "value"]),
            "unit": get_first(evidence, ["unit", "original_unit"]),
            "record_role": role,
            "semantic_category": semantic_category,
            "requires_provider": requires_provider,
            "requires_calculation": requires_calculation,
            "calculation_path_policy": calculation_path_policy,
            "role_source": role_reason,
            "semantic_source": "semantic_mapping_policy" if rid in policy_by_id else "mapping_or_interpreted_lci",
            "allowed_downstream_roles": allowed_roles_for(role),
            "forbidden_downstream_roles": forbidden_roles_for(role),
            "role_confidence": "high" if rid in policy_by_id else "medium",
            "evidence_sources": {
                "semantic_mapping_policy": bool(rid in policy_by_id),
                "semantic_plan": bool(rid in plan_by_id),
                "interpreted_lci": bool(rid in interpreted_by_id),
                "normalized_lci": bool(rid in normalized_by_id),
                "mapping_record": True,
            },
        })
    try:
        from src.pipeline.category_resolution_policy import enrich_contract_record
        records = [enrich_contract_record(r) for r in records]
    except Exception:
        pass

    return records


def load_or_build_contract_for_mapping(mapping_path: str | Path, *, mapping_records: List[Dict[str, Any]] | None = None, output_path: str | Path | None = None) -> Tuple[Dict[str, Dict[str, Any]], str, Dict[str, Any]]:
    mapping_path = Path(mapping_path)
    case_id = infer_case_id_from_mapping_path(mapping_path)
    if not case_id:
        return {}, "", {"status": "no_case_id_inferred"}
    root = Path(".")
    semantic_policy_path = root / "artifacts/input" / f"semantic_mapping_policy_{case_id}.json"
    semantic_plan_path = root / "artifacts/input" / f"semantic_plan_{case_id}.json"
    interpreted_path = root / "artifacts/input" / f"interpreted_lci_{case_id}.csv"
    normalized_path = root / "artifacts/input" / f"normalized_lci_{case_id}.csv"
    if mapping_records is None:
        mapping_data = read_json(mapping_path)
        if not isinstance(mapping_data, dict):
            return {}, "", {"status": "mapping_not_readable", "case_id": case_id}
        mapping_records, _ = get_records_container(mapping_data)
    if output_path is None:
        output_path = root / "artifacts/input" / f"semantic_record_contract_{case_id}.json"
    output_path = Path(output_path)
    contract_records = build_contract_records(
        case_id=case_id,
        mapping_records=mapping_records or [],
        semantic_policy=read_json(semantic_policy_path),
        semantic_plan=read_json(semantic_plan_path),
        interpreted_rows=read_csv_rows(interpreted_path),
        normalized_rows=read_csv_rows(normalized_path),
    )
    metadata: Dict[str, Any] = {
        "schema_version": "semantic_record_contract_v1",
        "case_id": case_id,
        "source_mapping": str(mapping_path),
        "semantic_mapping_policy_path": str(semantic_policy_path) if semantic_policy_path.exists() else "",
        "semantic_plan_path": str(semantic_plan_path) if semantic_plan_path.exists() else "",
        "interpreted_lci_path": str(interpreted_path) if interpreted_path.exists() else "",
        "normalized_lci_path": str(normalized_path) if normalized_path.exists() else "",
        "record_count": len(contract_records),
        "role_counts": {},
        "semantic_category_counts": {},
        "principle": "LLM/rule semantic evidence is converted into a stable per-record contract; downstream stages may add provider/risk evidence but must not silently drift record_role.",
    }
    for r in contract_records:
        metadata["role_counts"][r["record_role"]] = metadata["role_counts"].get(r["record_role"], 0) + 1
        metadata["semantic_category_counts"][r["semantic_category"]] = metadata["semantic_category_counts"].get(r["semantic_category"], 0) + 1
    write_json(output_path, {**metadata, "records": contract_records})
    return {r["record_id"]: r for r in contract_records}, str(output_path), metadata



# N56_SEMANTIC_CONTRACT_SPINE_ATTACH_V1

def _n56_contract_from_semantic_record_contract(contract: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, Any]:
    role = contract.get("record_role")
    requires_provider = bool(contract.get("requires_provider"))
    requires_calculation = bool(contract.get("requires_calculation"))
    calculation_route = str(contract.get("calculation_path_policy") or "")
    mapping_eligible = bool(requires_provider or role == ROLE_BIOSPHERE)

    return {
        "schema_version": "semantic_contract_spine_v1",
        "record_id": contract.get("record_id"),
        "flow_name": contract.get("flow_name") or flow_name_of(record),
        "record_role": role,
        "semantic_class": contract.get("semantic_category") or "generic_technosphere_input",
        "mapping_eligible": mapping_eligible,
        "requires_provider": requires_provider,
        "requires_calculation": requires_calculation,
        "provider_allowed": bool(requires_provider and requires_calculation),
        "biosphere_route": role == ROLE_BIOSPHERE,
        "calculation_route": calculation_route,
        "exclusion_reason": "" if mapping_eligible else "semantic_record_contract_excluded_non_external_exchange",
        "review_required": False,
        "risk_level": None,
        "contract_source": "semantic_record_contract",
    }



def attach_contract_to_record(record: Dict[str, Any], contract_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    rid = record_id_of(record)
    contract = contract_by_id.get(rid)
    if not contract:
        return record
    out = dict(record)
    out["semantic_record_contract"] = contract
    semantic_contract = _n56_contract_from_semantic_record_contract(contract, out)
    out["semantic_contract"] = semantic_contract
    out["record_role"] = semantic_contract.get("record_role")
    out["record_role_contract"] = contract.get("record_role")
    out["semantic_category_contract"] = contract.get("semantic_category")
    out["semantic_class"] = semantic_contract.get("semantic_class")
    out["mapping_eligible"] = semantic_contract.get("mapping_eligible")
    out["requires_provider"] = semantic_contract.get("requires_provider")
    out["requires_calculation"] = semantic_contract.get("requires_calculation")

    policy = out.get("calculation_policy")
    if not isinstance(policy, dict):
        policy = {}
    policy.setdefault("include_in_mapping", bool(semantic_contract.get("mapping_eligible")))
    policy.setdefault("include_in_calculation", bool(semantic_contract.get("requires_calculation")))
    policy.setdefault("calculation_route", semantic_contract.get("calculation_route"))
    if not semantic_contract.get("mapping_eligible"):
        policy.update({
            "include_in_mapping": False,
            "include_in_calculation": bool(semantic_contract.get("biosphere_route")),
            "mapping_quality": "not_external_exchange_by_semantic_contract",
            "veto_reason": semantic_contract.get("exclusion_reason"),
            "policy_source": "semantic_record_contract",
        })
    out["calculation_policy"] = policy
    if not out.get("semantic_category"):
        out["semantic_category"] = contract.get("semantic_category")
    role = contract.get("record_role")
    if role == ROLE_BIOSPHERE:
        out.setdefault("flow_type", "emission")
        out.setdefault("object_type", "biosphere")
        out.setdefault("direction", "emission")
    elif role == ROLE_PRODUCT:
        out.setdefault("flow_type", "product")
        out.setdefault("direction", "output")
    elif role == ROLE_COPRODUCT:
        out.setdefault("flow_type", "co_product")
        out.setdefault("direction", "output")
    elif role == ROLE_NORMALIZATION:
        out.setdefault("object_type", "normalization")
    elif role == ROLE_FOREGROUND_CONNECTOR:
        out.setdefault("object_type", "foreground_connector")
    return out


def audit_role_transitions(*, contract_by_id: Dict[str, Dict[str, Any]], governance_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    errors: List[Dict[str, Any]] = []
    for row in governance_rows:
        rid = record_id_of(row)
        contract = contract_by_id.get(rid)
        if not contract:
            continue
        upstream = contract.get("record_role")
        downstream = row.get("record_role")
        allowed = contract.get("allowed_downstream_roles") or [upstream]
        if downstream not in allowed:
            errors.append({
                "record_id": rid,
                "flow_name": row.get("flow_name") or contract.get("flow_name"),
                "upstream_role": upstream,
                "downstream_role": downstream,
                "allowed_downstream_roles": allowed,
                "forbidden_downstream_roles": contract.get("forbidden_downstream_roles") or [],
                "upstream_semantic_category": contract.get("semantic_category"),
                "governance_status_reason": row.get("status_reason"),
                "error_type": "semantic_role_drift_error",
            })
    return errors
